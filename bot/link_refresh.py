"""Refresh expired Discord CDN attachment links.

Discord attachment URLs are served with expiring signed query parameters
(``?ex=...&is=...&hm=...``). We store the canonical URL without them. Fresh
signed URLs come from re-fetching the original message; if that fails we can ask
Discord to generate a preview by posting the canonical URL and reading
``embed.image.url`` / ``embed.thumbnail.url``.

This module also provides a memory-only, size-capped image fetcher used by the
``recall_image`` tool to re-upload a requested historical image. Nothing is
written to disk or the database.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import discord
import httpx

from .db import repo_messages
from .timeutil import from_iso, now_utc

logger = logging.getLogger(__name__)

FRESH_LINK_TTL_HOURS = 12
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 20 * 1024 * 1024
MAX_VIDEO_BYTES = 9 * 1024 * 1024
MAX_TOTAL_VIDEO_BYTES = 20 * 1024 * 1024
MAX_EXTERNAL_REDIRECTS = 3
_EXTERNAL_PORTS = {None, 80, 443}

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif", ".bmp"}
_IMAGE_EXT_FOR_TYPE = {
    "image/png": ".png",
    "image/apng": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/avif": ".avif",
    "image/bmp": ".bmp",
}
_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".m4v", ".mkv"}
_VIDEO_EXT_FOR_TYPE = {
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "video/x-m4v": ".m4v",
    "video/x-matroska": ".mkv",
}

ProgressCallback = Callable[[int, int, "RefreshOutcome"], Awaitable[None]]


def cached_fresh_url(
    fresh_url: str | None,
    refreshed_at: str | None,
    ttl_hours: int = FRESH_LINK_TTL_HOURS,
) -> str | None:
    """Return the cached signed URL only while it is likely still valid."""
    if not fresh_url or not refreshed_at:
        return None
    refreshed = from_iso(refreshed_at)
    if refreshed is None:
        return None
    if (now_utc() - refreshed).total_seconds() > ttl_hours * 3600:
        return None
    return fresh_url


@dataclass(slots=True)
class RefreshOutcome:
    attachment_id: int
    message_id: int
    filename: str | None
    fresh_url: str | None = None
    error: str | None = None


class LinkRefresher:
    """Resolve canonical CDN URLs to fresh signed URLs (refetch, cache, or preview)."""

    def __init__(self, bot: Any) -> None:
        self.bot = bot
        self._lock = asyncio.Lock()
        self.preview_timeout_seconds = 12.0
        self.delay_seconds = 0.5

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    async def refresh_many(
        self,
        channel: Any,
        rows: list[Any],
        *,
        progress: ProgressCallback | None = None,
    ) -> list[RefreshOutcome]:
        if self.busy:
            raise RuntimeError("A link refresh is already running.")
        outcomes: list[RefreshOutcome] = []
        async with self._lock:
            for index, row in enumerate(rows, start=1):
                outcome = await self.refresh_one(channel, row)
                outcomes.append(outcome)
                if progress is not None:
                    try:
                        await progress(index, len(rows), outcome)
                    except Exception:  # noqa: BLE001 - progress must not abort work
                        logger.exception("Link-refresh progress callback failed")
                if index < len(rows):
                    await asyncio.sleep(self.delay_seconds)
        return outcomes

    async def refresh_one(self, channel: Any, row: Any) -> RefreshOutcome:
        attachment_id = int(row["id"])
        message_id = int(row["message_id"])
        filename = row["filename"]
        url = (row["url"] or "").strip()
        if not url.startswith(("http://", "https://")):
            return RefreshOutcome(
                attachment_id, message_id, filename, error="Attachment has no usable URL."
            )

        try:
            fresh_url, error = await self.resolve_url(row, channel)
            if not fresh_url:
                return RefreshOutcome(
                    attachment_id,
                    message_id,
                    filename,
                    error=error or "Could not resolve a fresh attachment link.",
                )
            async with self.bot.db.atomic() as tx:
                await repo_messages.set_attachment_fresh_url(tx, attachment_id, fresh_url)
            logger.info("Refreshed attachment link %s", attachment_id)
            return RefreshOutcome(attachment_id, message_id, filename, fresh_url=fresh_url)
        except discord.HTTPException as exc:
            logger.warning("Discord error refreshing attachment %s: %s", attachment_id, exc)
            return RefreshOutcome(
                attachment_id, message_id, filename, error=f"Discord error: {exc}"
            )
        except Exception as exc:  # noqa: BLE001 - one failure must not stop a batch
            logger.exception("Failed refreshing attachment %s", attachment_id)
            return RefreshOutcome(attachment_id, message_id, filename, error=str(exc))

    async def resolve_url(
        self, row: Any, fallback_channel: Any = None, *, use_cache: bool = True
    ) -> tuple[str | None, str | None]:
        """Return (fresh_url, error). Tries the original message, then cache, then preview.

        Pass ``use_cache=False`` to force a fresh lookup/relink (used for random
        rerolls so a repeated request cannot reuse a stale signed URL).
        """
        if is_external_attachment_id(row["id"]):
            # External/embedded media has no Discord attachment to re-fetch.
            url = (row["url"] or "").strip()
            if not url.startswith(("http://", "https://")):
                return None, "Attachment has no usable URL."
            if use_cache:
                cached = cached_fresh_url(row["fresh_url"], row["refreshed_at"])
                if cached:
                    return cached, None
            return url, None

        fresh_url = await self._fresh_url_from_original(row)
        if fresh_url:
            return fresh_url, None

        if use_cache:
            cached = cached_fresh_url(row["fresh_url"], row["refreshed_at"])
            if cached:
                return cached, None

        url = (row["url"] or "").strip()
        if not url.startswith(("http://", "https://")):
            return None, "Attachment has no usable URL."
        if fallback_channel is None:
            return None, "Original message unavailable and no cached link."

        helper: Any = None
        try:
            helper = await fallback_channel.send(
                url, allowed_mentions=discord.AllowedMentions.none()
            )
            fresh = await self._wait_for_fresh_url(helper)
            if not fresh:
                return None, "Discord did not produce an embed preview in time."
            return fresh, None
        except discord.HTTPException as exc:
            return None, f"Discord error: {exc}"
        finally:
            if helper is not None:
                try:
                    await helper.delete()
                except discord.HTTPException:
                    logger.debug("Could not delete link-refresh helper message")

    async def _fresh_url_from_original(self, row: Any) -> str | None:
        """Re-fetch the stored message and return its (newly signed) attachment URL."""
        getter = getattr(self.bot, "get_channel", None)
        if getter is None:
            return None
        channel_id = int(row["channel_id"])
        try:
            channel = getter(channel_id)
            if channel is None:
                fetcher = getattr(self.bot, "fetch_channel", None)
                if fetcher is None:
                    return None
                channel = await fetcher(channel_id)
            message = await channel.fetch_message(int(row["message_id"]))
        except (discord.NotFound, discord.Forbidden):
            logger.debug("Original message %s unavailable; using embed fallback", row["message_id"])
            return None
        except Exception:  # noqa: BLE001 - fall back to the preview path
            logger.debug("Could not re-fetch message %s", row["message_id"], exc_info=True)
            return None
        for attachment in message.attachments:
            if int(attachment.id) == int(row["id"]):
                return attachment.url
        return None

    async def _wait_for_fresh_url(self, helper: Any) -> str | None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.preview_timeout_seconds
        while True:
            try:
                message = await helper.fetch()
            except discord.HTTPException:
                return None
            for embed in message.embeds:
                for media in (embed.image, embed.thumbnail):
                    if not media:
                        continue
                    candidate = getattr(media, "url", None) or getattr(
                        media, "proxy_url", None
                    )
                    if candidate and isinstance(candidate, str):
                        return candidate
            if loop.time() >= deadline:
                return None
            await asyncio.sleep(1.0)


def _host_allowed(host: str | None) -> bool:
    host = (host or "").lower()
    if host in {"cdn.discordapp.com", "media.discordapp.net"}:
        return True
    return host.startswith("images-ext-") and host.endswith(".discordapp.net")


def is_external_attachment_id(attachment_id: Any) -> bool:
    """Synthetic external/embedded media rows use negative ids."""
    try:
        return int(attachment_id) < 0
    except (TypeError, ValueError):
        return False


def _is_public_address(value: str) -> bool:
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        return False
    return not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


async def _resolves_to_public_host(host: str, port: int) -> bool:
    """SSRF guard: every resolved address for an external host must be public."""
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        return False
    if not infos:
        return False
    for info in infos:
        if not _is_public_address(str(info[4][0])):
            return False
    return True


async def _validate_fetch_url(url: str, *, allow_external: bool) -> None:
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise ValueError("Invalid media URL.") from exc
    if (parts.scheme or "").lower() not in {"http", "https"} or not parts.hostname:
        raise ValueError("Invalid media URL.")
    host = parts.hostname.lower()
    if _host_allowed(host):
        return
    if not allow_external:
        raise ValueError("Refusing to download from a non-Discord host.")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError("Invalid media URL port.") from exc
    if port not in _EXTERNAL_PORTS:
        raise ValueError("Refusing a non-web port for external media.")
    default_port = 443 if parts.scheme.lower() == "https" else 80
    if not await _resolves_to_public_host(host, port or default_port):
        raise ValueError("Refusing to download from a non-public host.")


def _has_image_extension(filename: str | None) -> bool:
    return bool(filename) and Path(filename).suffix.lower() in _IMAGE_EXTENSIONS


def looks_like_image(content_type: str | None, filename: str | None) -> bool:
    """True when the content type or filename indicates an image attachment."""
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct.startswith("image/"):
        return True
    return _has_image_extension(filename)


def safe_image_filename(filename: str | None, content_type: str | None) -> str:
    """Produce a safe, image-like filename for re-uploading an attachment."""
    base = Path(filename or "").name.strip()
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base)[:100].strip(" .") or "image"
    if Path(base).suffix.lower() not in _IMAGE_EXTENSIONS:
        base = f"{Path(base).stem or 'image'}{_IMAGE_EXT_FOR_TYPE.get((content_type or '').lower(), '.png')}"
    return base


def _has_video_extension(filename: str | None) -> bool:
    return bool(filename) and Path(filename).suffix.lower() in _VIDEO_EXTENSIONS


def looks_like_video(content_type: str | None, filename: str | None) -> bool:
    """True when the content type or filename indicates a video attachment."""
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct.startswith("video/") or ct in {"application/mp4", "application/ogg"}:
        return True
    return _has_video_extension(filename)


def safe_video_filename(filename: str | None, content_type: str | None) -> str:
    """Produce a safe, video-like filename for re-uploading an attachment."""
    base = Path(filename or "").name.strip()
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base)[:100].strip(" .") or "video"
    ct = (content_type or "").split(";")[0].strip().lower()
    if Path(base).suffix.lower() not in _VIDEO_EXTENSIONS:
        base = f"{Path(base).stem or 'video'}{_VIDEO_EXT_FOR_TYPE.get(ct, '.mp4')}"
    return base


async def fetch_video_bytes(
    url: str,
    *,
    max_bytes: int = MAX_VIDEO_BYTES,
    expected_content_type: str | None = None,
    filename: str | None = None,
    client: httpx.AsyncClient | None = None,
    allow_external: bool = False,
) -> tuple[bytes, str]:
    """Download a video memory-only and size-capped.

    Uses the same SSRF guard and redirect validation as :func:`fetch_image_bytes`,
    but accepts only video content types.
    """
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=20.0, follow_redirects=False)
    current = url
    chunks: list[bytes] = []
    content_type = ""
    try:
        for _ in range(MAX_EXTERNAL_REDIRECTS + 1):
            await _validate_fetch_url(current, allow_external=allow_external)
            async with http.stream("GET", current) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("Redirect without a location.")
                    current = urljoin(current, location)
                    continue
                response.raise_for_status()
                final_url = str(response.url)
                if final_url != current:
                    await _validate_fetch_url(final_url, allow_external=allow_external)
                content_type = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
                looks_video = content_type.startswith("video/") or content_type in {
                    "application/mp4",
                    "application/ogg",
                }
                if not looks_video and content_type in {
                    "",
                    "application/octet-stream",
                    "binary/octet-stream",
                }:
                    looks_video = _has_video_extension(filename) or (expected_content_type or "").lower().startswith("video/")
                if not looks_video:
                    raise ValueError(
                        f"Not a video (content-type {content_type or 'unknown'})."
                    )
                total = 0
                async for chunk in response.aiter_bytes(65536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError("Video is too large.")
                    chunks.append(chunk)
                if not chunks:
                    raise ValueError("Empty video response.")
                return b"".join(chunks), content_type or (expected_content_type or "")
        raise ValueError("Too many redirects.")
    finally:
        if owns_client:
            await http.aclose()


async def fetch_image_bytes(
    url: str,
    *,
    max_bytes: int = MAX_IMAGE_BYTES,
    expected_content_type: str | None = None,
    filename: str | None = None,
    client: httpx.AsyncClient | None = None,
    allow_external: bool = False,
) -> tuple[bytes, str]:
    """Download an image memory-only and size-capped.

    Discord CDN hosts are always allowed. Other hosts are only fetched when
    ``allow_external`` is set, and then only when they resolve to public
    addresses over standard web ports (SSRF guard). Redirects are re-validated.
    """
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=20.0, follow_redirects=False)
    current = url
    chunks: list[bytes] = []
    content_type = ""
    try:
        for _ in range(MAX_EXTERNAL_REDIRECTS + 1):
            await _validate_fetch_url(current, allow_external=allow_external)
            async with http.stream("GET", current) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("Redirect without a location.")
                    current = urljoin(current, location)
                    continue
                response.raise_for_status()
                final_url = str(response.url)
                if final_url != current:
                    await _validate_fetch_url(final_url, allow_external=allow_external)
                content_type = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
                looks_image = content_type.startswith("image/")
                if not looks_image and content_type in {"", "application/octet-stream", "binary/octet-stream"}:
                    looks_image = _has_image_extension(filename) or (expected_content_type or "").startswith("image/")
                if not looks_image:
                    raise ValueError(
                        f"Not an image (content-type {content_type or 'unknown'})."
                    )
                total = 0
                async for chunk in response.aiter_bytes(65536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError("Image is too large.")
                    chunks.append(chunk)
                if not chunks:
                    raise ValueError("Empty image response.")
                return b"".join(chunks), content_type or (expected_content_type or "")
        raise ValueError("Too many redirects.")
    finally:
        if owns_client:
            await http.aclose()
