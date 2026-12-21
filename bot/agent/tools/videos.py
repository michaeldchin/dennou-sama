"""Extract and attach videos from Discord embeds/attachments and social links."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ...db import repo_messages
from ...ingest.normalize import media_key
from ...link_refresh import MAX_TOTAL_VIDEO_BYTES, fetch_video_bytes, safe_video_filename
from ...video_extract import (
    VIDEO_EXTENSIONS,
    candidates_from_live_message,
    candidates_from_stored_message,
    filename_from_url,
    is_direct_video_url,
    resolve_twitter_videos,
    twitter_status_id,
)
from .registry import Tool, ToolRegistry, integer, object_schema, string

logger = logging.getLogger(__name__)

MAX_VIDEOS_PER_REPLY = 2


def register(registry: ToolRegistry) -> None:
    registry.register(
        Tool(
            name="extract_video",
            description=(
                "Extract and attach the actual video from a Discord message's attachments "
                "or embeds (Twitter/X, Tenor/Giphy GIFs, direct .mp4 links, etc.) or from "
                "a social-media link. It resolves Twitter/X posts to direct video URLs "
                "via fxtwitter/vxtwitter, captures Discord embed video media, downloads "
                "transiently (size-capped) and attaches up to 2 videos to your reply. "
                "Call this when the user asks to get, save, send, download or 'extract "
                "the video' from a message, embed or tweet. message_id defaults to the "
                "current request message. After a successful call write no text unless "
                "the user also asked a separate question; never print raw media URLs."
            ),
            parameters=object_schema(
                {
                    "message_id": integer(
                        "Message containing the video/embed (default: current request message)."
                    ),
                    "url": string(
                        "Direct video URL or social post link (Twitter/X, fxtwitter, vxtwitter)."
                    ),
                    "count": integer("How many videos to attach (1-2, default 1).", 1, 2),
                }
            ),
            handler=extract_video,
        )
    )


async def extract_video(
    ctx: Any,
    message_id: int | None = None,
    url: str | None = None,
    count: int = 1,
) -> dict[str, Any]:
    """LLM tool entry point for video extraction/attachment."""
    requested = _clamp(count, 1, MAX_VIDEOS_PER_REPLY)
    already_staged = len(ctx.pending_files)
    staged_videos = sum(
        1 for name, _ in ctx.pending_files if Path(name).suffix.lower() in VIDEO_EXTENSIONS
    )
    remaining_slots = MAX_VIDEOS_PER_REPLY - already_staged
    if remaining_slots <= 0 or (staged_videos and staged_videos >= requested):
        return {
            "ok": True,
            "attached": [],
            "note": (
                "A video is already attached to this reply. Do not call extract_video "
                "again; just stop and write no text."
            ),
        }
    count = min(requested, remaining_slots)

    direct_candidates: list[dict[str, Any]] = []
    social_urls: list[str] = []
    source_message_id: int | None = None
    stored_row: Any = None

    if url and str(url).strip():
        cleaned = str(url).strip()
        if twitter_status_id(cleaned):
            social_urls.append(cleaned)
        elif is_direct_video_url(cleaned):
            direct_candidates.append(
                {
                    "url": cleaned,
                    "fresh_url": None,
                    "provider": "direct link",
                    "filename": filename_from_url(cleaned),
                    "content_type": None,
                    "message_id": None,
                }
            )
        else:
            return {
                "error": (
                    "That URL is not a direct video file or a supported Twitter/X post."
                ),
                "note": "Pass a .mp4/.webm link or an x.com/twitter.com status link.",
            }
    else:
        target_id = _int_or_none(message_id) or _int_or_none(ctx.message_id)
        if target_id is None:
            latest = await repo_messages.latest_video_attachment(
                ctx.db, ctx.scope_id, channel_id=ctx.channel_id
            )
            if latest is None:
                return {
                    "error": "No video found in this channel's history.",
                    "note": (
                        "Pass message_id (the message with the video/embed) or url "
                        "(a Twitter/X post or direct video link)."
                    ),
                }
            source_message_id = int(latest["message_id"])
            stored_candidates, stored_social = candidates_from_stored_message(None, [latest])
            direct_candidates.extend(stored_candidates)
            social_urls.extend(stored_social)
        else:
            source_message_id = target_id
            stored_row = await repo_messages.get_message(
                ctx.db, ctx.scope_id, int(target_id)
            )
            attachments = await repo_messages.video_attachments_for_message(
                ctx.db, ctx.scope_id, int(target_id)
            )
            stored_candidates, stored_social = candidates_from_stored_message(
                stored_row, attachments
            )
            direct_candidates.extend(stored_candidates)
            social_urls.extend(stored_social)

        if source_message_id is not None:
            live = await _fetch_live_message(ctx, source_message_id, stored_row)
            if live is not None:
                live_candidates, live_social = candidates_from_live_message(live)
                direct_candidates = live_candidates + direct_candidates
                social_urls = live_social + social_urls

        if not direct_candidates and not social_urls:
            return {
                "error": "No video found in that message.",
                "note": (
                    "It may have no video attachment, embed video, or Twitter/X link. "
                    "You can pass a direct video URL instead."
                ),
            }

    # Resolve Twitter/X status links to direct video URLs.
    status_ids: list[str] = []
    seen_ids: set[str] = set()
    for link in social_urls:
        status_id = twitter_status_id(link)
        if status_id and status_id not in seen_ids:
            seen_ids.add(status_id)
            status_ids.append(status_id)
    resolve_errors: list[str] = []
    for status_id in status_ids[:MAX_VIDEOS_PER_REPLY]:
        try:
            videos, error = await resolve_twitter_videos(status_id)
        except Exception as exc:  # noqa: BLE001 - resolver must not crash the tool
            videos, error = [], str(exc)
        if videos:
            direct_candidates.extend(videos)
        elif error:
            resolve_errors.append(error)

    unique = _dedupe_candidates(direct_candidates)
    if not unique:
        detail = f" ({'; '.join(resolve_errors[:2])})" if resolve_errors else ""
        return {
            "error": f"Found a video link but could not extract a direct video{detail}.",
            "note": "The post may have no video, or the resolver may be unavailable.",
        }

    # Upgrade stored attachment URLs to fresh signed URLs where possible.
    resolver = getattr(getattr(ctx, "bot", None), "link_refresher", None)
    if resolver is not None:
        for candidate in unique:
            if candidate.get("fresh_url") or not candidate.get("attachment_id"):
                continue
            row_like = {
                "id": candidate["attachment_id"],
                "message_id": candidate.get("message_id") or source_message_id,
                "channel_id": candidate.get("channel_id") or ctx.channel_id,
                "filename": candidate.get("filename"),
                "url": candidate["url"],
                "fresh_url": None,
                "refreshed_at": candidate.get("refreshed_at"),
            }
            try:
                fresh, _error = await resolver.resolve_url(row_like, None, use_cache=True)
            except Exception:  # noqa: BLE001 - fall back to the stored URL
                fresh = None
            if fresh:
                candidate["fresh_url"] = fresh

    staged: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    total_bytes = sum(len(data) for _, data in ctx.pending_files)

    for candidate in unique:
        if len(staged) >= count:
            break
        urls_to_try: list[str] = []
        for key in ("fresh_url", "url"):
            value = candidate.get(key)
            if (
                isinstance(value, str)
                and value.startswith(("http://", "https://"))
                and value not in urls_to_try
            ):
                urls_to_try.append(value)
        if not urls_to_try:
            continue

        data: bytes | None = None
        content_type = ""
        error: str | None = None
        for target_url in urls_to_try:
            try:
                data, content_type = await fetch_video_bytes(
                    target_url,
                    expected_content_type=candidate.get("content_type"),
                    filename=candidate.get("filename"),
                    allow_external=True,
                )
                error = None
                break
            except Exception as exc:  # noqa: BLE001 - try the next URL variant
                data = None
                error = str(exc)
        if data is None:
            failures.append(_failure(candidate, error or "Could not download the video."))
            continue
        if total_bytes + len(data) > MAX_TOTAL_VIDEO_BYTES:
            failures.append(_failure(candidate, "Total video size cap reached."))
            continue

        name = safe_video_filename(
            candidate.get("filename") or filename_from_url(urls_to_try[0]) or "video",
            content_type or candidate.get("content_type"),
        )
        ctx.pending_files.append((name, data))
        total_bytes += len(data)
        item: dict[str, Any] = {
            "filename": name,
            "content_type": content_type or candidate.get("content_type") or "video/mp4",
            "size_bytes": len(data),
            "provider": candidate.get("provider") or "video",
        }
        if candidate.get("message_id"):
            item["message_id"] = int(candidate["message_id"])
        if candidate.get("post_url"):
            item["post_url"] = candidate["post_url"]
        if candidate.get("title"):
            item["title"] = candidate["title"]
        if candidate.get("duration"):
            item["duration_seconds"] = candidate["duration"]
        staged.append(item)

    if not staged:
        return {
            "error": "Found a video but could not download/attach it.",
            "failures": failures[:3],
            "note": (
                "The video may be larger than the upload cap or unavailable from this "
                "host. Do not print raw media URLs; say you could not fetch it."
            ),
        }

    return {
        "ok": True,
        "attached": staged,
        "count": len(staged),
        "note": (
            "Video attached to this reply. Write no text unless the user also asked a "
            "separate question; never print raw media URLs."
        ),
    }


async def _fetch_live_message(ctx: Any, message_id: int, stored_row: Any) -> Any | None:
    """Best-effort live Discord fetch to see fresh embeds/attachments."""
    bot = getattr(ctx, "bot", None)
    if bot is None:
        return None
    channel_id: int | None = None
    if stored_row is not None:
        try:
            channel_id = int(stored_row["channel_id"])
        except (KeyError, IndexError, TypeError, ValueError):
            channel_id = None
    if channel_id is None:
        channel_id = _int_or_none(ctx.channel_id)
    if channel_id is None:
        return None

    getter = getattr(bot, "get_channel", None)
    channel = getter(channel_id) if callable(getter) else None
    if channel is None:
        fetcher = getattr(bot, "fetch_channel", None)
        if callable(fetcher):
            try:
                channel = await fetcher(channel_id)
            except Exception:  # noqa: BLE001 - fall back to stored data
                return None
    if channel is None:
        return None
    fetch_message = getattr(channel, "fetch_message", None)
    if not callable(fetch_message):
        return None
    try:
        return await fetch_message(int(message_id))
    except Exception:  # noqa: BLE001 - deleted/inaccessible messages use stored data
        logger.debug("Could not fetch live message %s", message_id, exc_info=True)
        return None


def _dedupe_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in candidates:
        url = str(candidate.get("url") or "").strip()
        if not url:
            continue
        key = media_key(url) or url.split("#", 1)[0]
        if key in seen:
            continue
        seen.add(key)
        item = dict(candidate)
        item["url"] = url
        out.append(item)
    return out


def _failure(candidate: dict[str, Any], reason: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "provider": candidate.get("provider") or "video",
        "reason": reason,
    }
    if candidate.get("filename"):
        out["filename"] = candidate["filename"]
    if candidate.get("post_url"):
        out["post_url"] = candidate["post_url"]
    return out


def _clamp(value: Any, default: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(1, min(number, maximum))


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
