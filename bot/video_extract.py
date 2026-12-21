"""Extract direct video URLs from Discord messages, embeds and social links.

Discord presents many videos as embed metadata rather than attachments:
Tenor/Giphy GIFs carry an MP4 in ``embed.video``, Twitter/X posts often only
surface a thumbnail, and direct ``.mp4`` links can appear in message text. This
module finds those sources and resolves Twitter/X status links to direct video
files using the public FxTwitter/vxtwitter APIs.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import httpx

from .link_refresh import cached_fresh_url

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".m4v", ".mkv"}

FX_API_BASE = "https://api.fxtwitter.com"
VX_API_BASE = "https://api.vxtwitter.com"
RESOLVE_TIMEOUT_SECONDS = 10.0

_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.I)
_URL_TRAILING_PUNCT = ".,;:!?)]}\"'"
_TWITTER_HOSTS = {
    "twitter.com",
    "www.twitter.com",
    "mobile.twitter.com",
    "m.twitter.com",
    "x.com",
    "www.x.com",
    "mobile.x.com",
    "fxtwitter.com",
    "www.fxtwitter.com",
    "vxtwitter.com",
    "www.vxtwitter.com",
    "fixupx.com",
    "www.fixupx.com",
    "fixvx.com",
    "www.fixvx.com",
}
_TWITTER_STATUS_RE = re.compile(
    r"https?://(?:[\w-]+\.)*(?:twitter\.com|x\.com|fxtwitter\.com|vxtwitter\.com|"
    r"fixupx\.com|fixvx\.com)/(?:i/web|[^/\s]+)/status(?:es)?/(\d+)",
    re.I,
)
_TWITTER_STATUS_ID_RE = re.compile(
    r"/(?:i/web|[^/\s]+)/status(?:es)?/(\d+)", re.I
)


def clean_url(raw: str) -> str:
    return (raw or "").strip().rstrip(_URL_TRAILING_PUNCT)


def is_direct_video_url(url: str | None) -> bool:
    """True when a URL path/query points at a downloadable video file."""
    if not url:
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if (parts.scheme or "").lower() not in {"http", "https"} or not parts.hostname:
        return False
    suffix = Path(unquote(parts.path or "")).suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        return True
    query = parse_qs(parts.query or "")
    fmt = str((query.get("format") or [""])[0]).lower().lstrip(".")
    return f".{fmt}" in VIDEO_EXTENSIONS


def filename_from_url(url: str) -> str | None:
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    name = Path(unquote(parts.path or "")).name.strip()
    if not name:
        return None
    if not Path(name).suffix:
        query = parse_qs(parts.query or "")
        fmt = str((query.get("format") or [""])[0]).lower().lstrip(".")
        if fmt:
            name = f"{name}.{fmt}"
    return name


def twitter_status_id(url: str | None) -> str | None:
    """Return the numeric status id for an X/Twitter-family post URL."""
    if not url:
        return None
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if host not in _TWITTER_HOSTS:
        return None
    match = _TWITTER_STATUS_ID_RE.search(parts.path or "")
    return match.group(1) if match else None


def twitter_status_ids(text: str) -> list[str]:
    """Return unique status ids found in arbitrary text (with URLs)."""
    out: list[str] = []
    seen: set[str] = set()
    for match in _TWITTER_STATUS_RE.finditer(text or ""):
        status_id = match.group(1)
        if status_id not in seen:
            seen.add(status_id)
            out.append(status_id)
    return out


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    try:
        value = row[key]
    except (KeyError, IndexError, TypeError):
        return default
    return default if value is None else value


def _media_urls(media: Any) -> tuple[str | None, str | None]:
    direct = getattr(media, "url", None)
    proxy = getattr(media, "proxy_url", None)
    direct = direct if isinstance(direct, str) and direct.startswith(("http://", "https://")) else None
    proxy = proxy if isinstance(proxy, str) and proxy.startswith(("http://", "https://")) else None
    return direct, proxy


def _provider_name(embed: Any) -> str | None:
    provider = getattr(embed, "provider", None)
    name = getattr(provider, "name", None) if provider is not None else None
    if isinstance(name, str) and name.strip():
        return name.strip()
    site = getattr(embed, "site_name", None)
    if isinstance(site, str) and site.strip():
        return site.strip()
    return None


def _attachment_video(att: Any) -> dict[str, Any] | None:
    content_type = (getattr(att, "content_type", None) or "").split(";")[0].strip().lower()
    filename = getattr(att, "filename", None)
    suffix = Path(str(filename or "")).suffix.lower()
    if not (content_type.startswith("video/") or suffix in VIDEO_EXTENSIONS):
        return None
    direct, proxy = _media_urls(att)
    url = direct or proxy
    if not url:
        return None
    return {
        "url": url,
        "fresh_url": proxy if proxy and proxy != url else None,
        "provider": "discord attachment",
        "filename": filename,
        "content_type": content_type or None,
        "size_bytes": getattr(att, "size", None),
        "width": getattr(att, "width", None),
        "height": getattr(att, "height", None),
    }


def _direct_candidate(url: str, *, provider: str, message_id: int | None = None) -> dict[str, Any]:
    return {
        "url": url,
        "fresh_url": None,
        "provider": provider,
        "filename": filename_from_url(url),
        "content_type": None,
        "message_id": message_id,
    }


def candidates_from_live_message(
    message: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Collect (direct video candidates, social post URLs) from a Discord message."""
    candidates: list[dict[str, Any]] = []
    social_urls: list[str] = []
    message_id = getattr(message, "id", None)

    for att in getattr(message, "attachments", None) or []:
        candidate = _attachment_video(att)
        if candidate is not None:
            candidate["message_id"] = message_id
            candidates.append(candidate)

    for embed in getattr(message, "embeds", None) or []:
        provider = _provider_name(embed) or "embed video"
        video = getattr(embed, "video", None)
        if video is not None:
            direct, proxy = _media_urls(video)
            chosen = direct or proxy
            if chosen and is_direct_video_url(chosen):
                candidates.append(
                    {
                        "url": chosen,
                        "fresh_url": proxy if proxy and proxy != chosen else None,
                        "provider": provider,
                        "filename": filename_from_url(chosen),
                        "content_type": None,
                        "message_id": message_id,
                        "width": getattr(video, "width", None),
                        "height": getattr(video, "height", None),
                    }
                )
            elif proxy and is_direct_video_url(proxy):
                candidates.append(
                    {
                        "url": proxy,
                        "fresh_url": None,
                        "provider": provider,
                        "filename": filename_from_url(proxy),
                        "content_type": None,
                        "message_id": message_id,
                        "width": getattr(video, "width", None),
                        "height": getattr(video, "height", None),
                    }
                )
            elif chosen:
                # Non-direct embed target (e.g. a Twitter status or YouTube page).
                social_urls.append(chosen)

        embed_url = getattr(embed, "url", None)
        if isinstance(embed_url, str) and embed_url:
            if is_direct_video_url(embed_url):
                candidates.append(
                    _direct_candidate(embed_url, provider=provider, message_id=message_id)
                )
            elif twitter_status_id(embed_url):
                social_urls.append(embed_url)
        for text_field in (getattr(embed, "description", None),):
            if isinstance(text_field, str) and text_field:
                for match in _URL_RE.finditer(text_field):
                    link = clean_url(match.group(0))
                    if is_direct_video_url(link):
                        candidates.append(
                            _direct_candidate(link, provider=provider, message_id=message_id)
                        )
                    elif twitter_status_id(link):
                        social_urls.append(link)

    content = getattr(message, "content", "") or ""
    for match in _URL_RE.finditer(content):
        link = clean_url(match.group(0))
        if is_direct_video_url(link):
            candidates.append(
                _direct_candidate(link, provider="message link", message_id=message_id)
            )
        elif twitter_status_id(link):
            social_urls.append(link)

    return candidates, social_urls


def candidates_from_stored_message(
    message_row: Any, attachment_rows: list[Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Collect candidates from stored message text and video attachment rows."""
    candidates: list[dict[str, Any]] = []
    social_urls: list[str] = []
    message_id = int(message_row["id"]) if message_row is not None else None

    for row in attachment_rows or []:
        url = _row_get(row, "url")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            continue
        content_type = str(_row_get(row, "content_type") or "").split(";")[0].strip().lower() or None
        filename = _row_get(row, "filename")
        suffix = Path(str(filename or "")).suffix.lower()
        if not (content_type and content_type.startswith("video/")) and suffix not in VIDEO_EXTENSIONS:
            continue
        fresh = cached_fresh_url(
            _row_get(row, "fresh_url"), _row_get(row, "refreshed_at")
        )
        candidates.append(
            {
                "url": url,
                "fresh_url": fresh,
                "provider": "embed video" if int(_row_get(row, "id", 0) or 0) < 0 else "discord attachment",
                "filename": filename,
                "content_type": content_type,
                "size_bytes": _row_get(row, "size_bytes"),
                "width": _row_get(row, "width"),
                "height": _row_get(row, "height"),
                "message_id": int(_row_get(row, "message_id", message_id) or message_id or 0) or None,
                "channel_id": _row_get(row, "channel_id"),
                "attachment_id": int(_row_get(row, "id", 0) or 0) or None,
                "refreshed_at": _row_get(row, "refreshed_at"),
            }
        )

    texts: list[str] = []
    if message_row is not None:
        for key in ("content", "embed_text"):
            value = _row_get(message_row, key)
            if isinstance(value, str) and value:
                texts.append(value)
    for text in texts:
        for match in _URL_RE.finditer(text):
            link = clean_url(match.group(0))
            if is_direct_video_url(link):
                candidates.append(
                    _direct_candidate(link, provider="message link", message_id=message_id)
                )
            elif twitter_status_id(link):
                social_urls.append(link)
        for status_id in twitter_status_ids(text):
            social_urls.append(f"https://x.com/i/status/{status_id}")

    return candidates, social_urls


def _pick_twitter_format(video: dict[str, Any]) -> str | None:
    formats = video.get("formats") or []
    if not isinstance(formats, list):
        return None
    usable: list[dict[str, Any]] = []
    for fmt in formats:
        if not isinstance(fmt, dict):
            continue
        url = str(fmt.get("url") or "").strip()
        if not url:
            continue
        container = str(fmt.get("container") or "").lower()
        path = url.lower().split("?", 1)[0]
        if container == "m3u8" or path.endswith(".m3u8"):
            continue
        if container == "mp4" or path.endswith(".mp4"):
            usable.append(fmt)
    if not usable:
        return None
    h264 = [fmt for fmt in usable if str(fmt.get("codec") or "").lower() == "h264"]
    pool = h264 or usable
    best = max(
        pool,
        key=lambda fmt: (int(fmt.get("bitrate") or 0), int(fmt.get("size") or 0)),
    )
    return str(best.get("url") or "").strip() or None


def _video_url_from_fxtwitter_item(video: dict[str, Any]) -> str | None:
    url = str(video.get("url") or "").strip()
    if url and not url.lower().split("?", 1)[0].endswith(".m3u8"):
        return url
    return _pick_twitter_format(video)


def _videos_from_fxtwitter_payload(data: dict[str, Any]) -> list[dict[str, Any]]:
    status = data.get("status")
    if not isinstance(status, dict):
        status = data.get("tweet")
    if not isinstance(status, dict):
        return []
    media = status.get("media")
    if not isinstance(media, dict):
        return []
    post_url = status.get("url") if isinstance(status.get("url"), str) else None
    title = " ".join(str(status.get("text") or "").split())[:200] or None
    out: list[dict[str, Any]] = []
    videos = media.get("videos")
    if isinstance(videos, list):
        for video in videos:
            if not isinstance(video, dict):
                continue
            url = _video_url_from_fxtwitter_item(video)
            if not url:
                continue
            out.append(
                {
                    "url": url,
                    "provider": "twitter",
                    "content_type": "video/mp4",
                    "filename": filename_from_url(url),
                    "width": video.get("width"),
                    "height": video.get("height"),
                    "duration": video.get("duration"),
                    "title": title,
                    "post_url": post_url,
                }
            )
    external = media.get("external")
    if isinstance(external, dict) and str(external.get("type") or "").lower() == "video":
        url = str(external.get("url") or "").strip()
        if url and is_direct_video_url(url):
            out.append(
                {
                    "url": url,
                    "provider": "twitter",
                    "content_type": "video/mp4",
                    "filename": filename_from_url(url),
                    "width": external.get("width"),
                    "height": external.get("height"),
                    "title": title,
                    "post_url": post_url,
                }
            )
    return out


def _videos_from_vxtwitter_payload(data: dict[str, Any]) -> list[dict[str, Any]]:
    post_url = data.get("tweetURL") if isinstance(data.get("tweetURL"), str) else None
    title = " ".join(str(data.get("text") or "").split())[:200] or None
    out: list[dict[str, Any]] = []
    for item in data.get("media_extended") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("type") or "").lower() not in {"video", "gif"}:
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        size = item.get("size") if isinstance(item.get("size"), dict) else {}
        out.append(
            {
                "url": url,
                "provider": "twitter",
                "content_type": "video/mp4",
                "filename": filename_from_url(url),
                "width": size.get("width"),
                "height": size.get("height"),
                "duration": (
                    float(item["duration_millis"]) / 1000.0
                    if isinstance(item.get("duration_millis"), (int, float))
                    else None
                ),
                "title": title,
                "post_url": post_url,
            }
        )
    return out


async def resolve_twitter_videos(
    status_id: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Resolve an X/Twitter status id to direct video candidates.

    Returns ``(videos, error)``. Tries the FxTwitter API v2 first, then
    vxtwitter as a fallback.
    """
    owns_client = client is None
    http = client or httpx.AsyncClient(
        timeout=RESOLVE_TIMEOUT_SECONDS, follow_redirects=True
    )
    errors: list[str] = []
    try:
        fx_url = f"{FX_API_BASE}/2/status/{status_id}"
        try:
            response = await http.get(fx_url, headers={"accept": "application/json"})
            if response.status_code == 200:
                payload = response.json()
                videos = _videos_from_fxtwitter_payload(
                    payload if isinstance(payload, dict) else {}
                )
                if videos:
                    return videos, None
                errors.append("FxTwitter returned no videos")
            else:
                errors.append(f"FxTwitter HTTP {response.status_code}")
        except (httpx.HTTPError, ValueError) as exc:
            errors.append(f"FxTwitter: {exc}")

        vx_url = f"{VX_API_BASE}/Twitter/status/{status_id}"
        try:
            response = await http.get(vx_url, headers={"accept": "application/json"})
            if response.status_code == 200:
                payload = response.json()
                videos = _videos_from_vxtwitter_payload(
                    payload if isinstance(payload, dict) else {}
                )
                if videos:
                    return videos, None
                errors.append("vxtwitter returned no videos")
            else:
                errors.append(f"vxtwitter HTTP {response.status_code}")
        except (httpx.HTTPError, ValueError) as exc:
            errors.append(f"vxtwitter: {exc}")

        return [], "; ".join(errors) or "Could not resolve a video from that post"
    finally:
        if owns_client:
            await http.aclose()
