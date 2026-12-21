"""Normalize Discord messages into storage/search-friendly rows.

Mentions are rendered to names so the text is searchable ("when did Bob say X"),
while ids are kept for anything that needs them.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit, urlunsplit

import discord

USER_MENTION_RE = re.compile(r"<@!?(\d+)>")
CHANNEL_MENTION_RE = re.compile(r"<#(\d+)>")
ROLE_MENTION_RE = re.compile(r"<@&(\d+)>")

# External/embedded image media is stored as a synthetic attachment row so the
# normal tag/recall/vision tools work on it without any special cases.
_EXTERNAL_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.I)
_DISCORD_PROXY_PATH_RE = re.compile(r"^/external/[^/]+/(https?)/(.+)$", re.I)
_URL_TRAILING_PUNCT = ".,;:!?)]}\"'"

_IMAGE_CONTENT_TYPES = {
    ".png": "image/png",
    ".apng": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".avif": "image/avif",
    ".bmp": "image/bmp",
}

_IMAGE_EXT_FOR_TYPE = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/avif": ".avif",
    "image/bmp": ".bmp",
}

_VIDEO_CONTENT_TYPES = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".m4v": "video/x-m4v",
    ".mkv": "video/x-matroska",
}

_VIDEO_EXT_FOR_TYPE = {
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "video/x-m4v": ".m4v",
    "video/x-matroska": ".mkv",
}

# Pages that need site-specific extraction, not a direct file download.
_NON_DIRECT_VIDEO_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "vimeo.com",
    "www.vimeo.com",
    "player.vimeo.com",
    "tiktok.com",
    "www.tiktok.com",
    "vm.tiktok.com",
    "twitter.com",
    "www.twitter.com",
    "mobile.twitter.com",
    "x.com",
    "www.x.com",
    "instagram.com",
    "www.instagram.com",
    "facebook.com",
    "www.facebook.com",
}


def _is_discord_media_host(host: str | None) -> bool:
    host = (host or "").lower()
    if host in {"cdn.discordapp.com", "media.discordapp.net"}:
        return True
    return host.startswith("images-ext-") and host.endswith(".discordapp.net")


def _unwrap_discord_proxy(parts: Any) -> str | None:
    """Decode ``images-ext-*.discordapp.net/external/<hash>/<url>`` back to its URL."""
    host = (parts.hostname or "").lower()
    if not (host.startswith("images-ext-") and host.endswith(".discordapp.net")):
        return None
    path = unquote(parts.path or "")
    match = _DISCORD_PROXY_PATH_RE.match(path)
    if match is None:
        return None
    return f"{match.group(1).lower()}://{match.group(2)}"


def media_key(url: str | None) -> str | None:
    """Stable identity for an image URL (proxy-unwrapped, query-free)."""
    if not url:
        return None
    raw = url.strip()
    if not raw.startswith(("http://", "https://")):
        return None
    try:
        parts = urlsplit(raw)
    except ValueError:
        return None
    inner = _unwrap_discord_proxy(parts)
    if inner:
        try:
            parts = urlsplit(inner)
        except ValueError:
            return None
    if (parts.scheme or "").lower() not in {"http", "https"} or not parts.hostname:
        return None
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path or "", "", "")
    )


def _image_media_info(url: str, *, declared_image: bool = False) -> tuple[str, str] | None:
    """Return (content_type, filename) when the URL points at an image.

    ``declared_image`` trusts an embed's declared media even when the URL has no
    image-looking extension (e.g. Twitter's ``?format=jpg`` URLs).
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    inner = _unwrap_discord_proxy(parts)
    if inner:
        try:
            parts = urlsplit(inner)
        except ValueError:
            return None
    if (parts.scheme or "").lower() not in {"http", "https"} or not parts.hostname:
        return None
    name = Path(unquote(parts.path or "")).name.strip()
    content_type = _IMAGE_CONTENT_TYPES.get(Path(name).suffix.lower())
    if content_type is None:
        query = parse_qs(parts.query or "")
        fmt = str((query.get("format") or [""])[0]).lower().lstrip(".")
        if fmt:
            content_type = _IMAGE_CONTENT_TYPES.get(f".{fmt}")
            if content_type and name:
                name = f"{Path(name).stem or 'image'}.{fmt}"
    if content_type is None:
        if not declared_image:
            return None
        content_type = "image/png"
    if not name:
        name = f"external{_IMAGE_EXT_FOR_TYPE.get(content_type, '.png')}"
    elif not Path(name).suffix:
        name = f"{name}{_IMAGE_EXT_FOR_TYPE.get(content_type, '.png')}"
    return content_type, name


def _video_media_info(url: str, *, declared_video: bool = False) -> tuple[str, str] | None:
    """Return (content_type, filename) when the URL points at a direct video file."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    inner = _unwrap_discord_proxy(parts)
    if inner:
        try:
            parts = urlsplit(inner)
        except ValueError:
            return None
    if (parts.scheme or "").lower() not in {"http", "https"} or not parts.hostname:
        return None
    name = Path(unquote(parts.path or "")).name.strip()
    content_type = _VIDEO_CONTENT_TYPES.get(Path(name).suffix.lower())
    if content_type is None:
        query = parse_qs(parts.query or "")
        fmt = str((query.get("format") or [""])[0]).lower().lstrip(".")
        if fmt:
            content_type = _VIDEO_CONTENT_TYPES.get(f".{fmt}")
            if content_type and name:
                name = f"{Path(name).stem or 'video'}.{fmt}"
    if content_type is None:
        if not declared_video:
            return None
        host = (parts.hostname or "").lower()
        if host in _NON_DIRECT_VIDEO_HOSTS:
            return None
        content_type = "video/mp4"
    if not name:
        name = f"external{_VIDEO_EXT_FOR_TYPE.get(content_type, '.mp4')}"
    elif not Path(name).suffix:
        name = f"{name}{_VIDEO_EXT_FOR_TYPE.get(content_type, '.mp4')}"
    return content_type, name


def _persisted_media_url(url: str) -> str:
    """Strip Discord's expiring signature params, but keep external query strings"""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if _is_discord_media_host(parts.hostname):
        return strip_url_query(url) or url
    return url.split("#", 1)[0]


def external_attachment_id(message_id: int, key: str) -> int:
    """Deterministic negative id for an external/embedded image attachment.

    Real Discord attachment ids are positive snowflakes, so a negative id can
    never collide. Determinism keeps tags attached across message re-ingest.
    """
    digest = hashlib.sha256(f"{int(message_id)}:{key}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)
    return -(value or 1)


def _media_candidate(media: Any, *, declared_image: bool) -> dict[str, Any] | None:
    direct = getattr(media, "url", None)
    proxy = getattr(media, "proxy_url", None)
    direct = direct if isinstance(direct, str) and direct.startswith(("http://", "https://")) else None
    proxy = proxy if isinstance(proxy, str) and proxy.startswith(("http://", "https://")) else None
    url = direct or proxy
    if not url:
        return None
    info = _image_media_info(url, declared_image=declared_image)
    if info is None and proxy and proxy != url:
        info = _image_media_info(proxy, declared_image=declared_image)
        if info is not None:
            url = proxy
    if info is None:
        return None
    content_type, filename = info
    return {
        "url": url,
        "fresh_url": proxy if proxy and proxy != url else None,
        "content_type": content_type,
        "filename": filename,
        "width": getattr(media, "width", None),
        "height": getattr(media, "height", None),
    }


def _embed_media_candidates(embeds: list[Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for embed in embeds or []:
        embed_type = str(getattr(embed, "type", "") or "").lower()
        image = getattr(embed, "image", None)
        thumbnail = getattr(embed, "thumbnail", None)
        is_media_embed = embed_type in {"image", "gifv", "video"}
        if image is not None:
            candidate = _media_candidate(image, declared_image=True)
            if candidate is not None:
                candidates.append(candidate)
        elif thumbnail is not None:
            # A thumbnail alongside a primary image is usually an icon/logo;
            # only treat it as media when it is the embed's only image.
            candidate = _media_candidate(thumbnail, declared_image=is_media_embed)
            if candidate is not None:
                candidates.append(candidate)
    return candidates


def _content_media_candidates(message: Any) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    content = getattr(message, "content", "") or ""
    for match in _EXTERNAL_URL_RE.finditer(content):
        url = match.group(0).rstrip(_URL_TRAILING_PUNCT)
        info = _image_media_info(url)
        if info is None:
            continue
        content_type, filename = info
        candidates.append(
            {
                "url": url,
                "fresh_url": None,
                "content_type": content_type,
                "filename": filename,
                "width": None,
                "height": None,
            }
        )
    return candidates


def _video_candidate(media: Any) -> dict[str, Any] | None:
    direct = getattr(media, "url", None)
    proxy = getattr(media, "proxy_url", None)
    direct = direct if isinstance(direct, str) and direct.startswith(("http://", "https://")) else None
    proxy = proxy if isinstance(proxy, str) and proxy.startswith(("http://", "https://")) else None
    url = direct or proxy
    if not url:
        return None
    info = _video_media_info(url, declared_video=True)
    if info is None and proxy and proxy != url:
        info = _video_media_info(proxy, declared_video=True)
        if info is not None:
            url = proxy
    if info is None:
        return None
    content_type, filename = info
    return {
        "url": url,
        "fresh_url": proxy if proxy and proxy != url else None,
        "content_type": content_type,
        "filename": filename,
        "width": getattr(media, "width", None),
        "height": getattr(media, "height", None),
    }


def _embed_video_candidates(embeds: list[Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for embed in embeds or []:
        video = getattr(embed, "video", None)
        if video is None:
            continue
        candidate = _video_candidate(video)
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _content_video_candidates(message: Any) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    content = getattr(message, "content", "") or ""
    for match in _EXTERNAL_URL_RE.finditer(content):
        url = match.group(0).rstrip(_URL_TRAILING_PUNCT)
        info = _video_media_info(url)
        if info is None:
            continue
        content_type, filename = info
        candidates.append(
            {
                "url": url,
                "fresh_url": None,
                "content_type": content_type,
                "filename": filename,
                "width": None,
                "height": None,
            }
        )
    return candidates


def strip_url_query(url: str | None) -> str | None:
    """Remove a URL query string, keeping scheme/netloc/path/fragment.

    Discord CDN attachment URLs carry expiring signature parameters
    (``?ex=...&is=...&hm=...``); storing them is noisy and the signature is
    useless later, so we persist the canonical URL instead.
    """
    if not url:
        return url
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if not parts.query:
        return url
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", parts.fragment))


def display_name(user: Any, guild: discord.Guild | None = None) -> str:
    """Best display name for a user in a guild (nickname > global > username)."""
    if guild is not None:
        member = guild.get_member(user.id)
        if member is not None and member.nick:
            return member.nick
    return getattr(user, "global_name", None) or getattr(user, "display_name", None) or getattr(
        user, "name", None
    ) or str(user.id)


def render_mentions(content: str, message: discord.Message | None = None) -> str:
    """Replace <@id>, <#id> and <@&id> with human-readable names."""
    if not content:
        return ""
    guild = getattr(message, "guild", None)
    cached_mentions: dict[str, str] = {}
    if message is not None:
        for user in message.mentions:
            cached_mentions[str(user.id)] = display_name(user, guild)

    def user_sub(match: re.Match[str]) -> str:
        user_id = match.group(1)
        name = cached_mentions.get(user_id)
        if name:
            return f"@{name}"
        if guild is not None:
            member = guild.get_member(int(user_id))
            if member is not None:
                return f"@{display_name(member, guild)}"
        return f"@user:{user_id}"

    def channel_sub(match: re.Match[str]) -> str:
        channel_id = int(match.group(1))
        channel = guild.get_channel(channel_id) if guild is not None else None
        if channel is not None and getattr(channel, "name", None):
            return f"#{channel.name}"
        return f"#channel:{channel_id}"

    def role_sub(match: re.Match[str]) -> str:
        role_id = int(match.group(1))
        role = guild.get_role(role_id) if guild is not None else None
        if role is not None:
            return f"@{role.name}"
        return f"@role:{role_id}"

    content = USER_MENTION_RE.sub(user_sub, content)
    content = CHANNEL_MENTION_RE.sub(channel_sub, content)
    content = ROLE_MENTION_RE.sub(role_sub, content)
    return content


def collect_embed_text(embeds: list[Any]) -> str:
    parts: list[str] = []
    for embed in embeds:
        for value in (embed.title, embed.description, embed.url):
            if value:
                parts.append(str(value))
        for field in getattr(embed, "fields", []) or []:
            name = getattr(field, "name", None)
            value = getattr(field, "value", None)
            if name:
                parts.append(f"{name}: {value or ''}")
    return "\n".join(parts)


def collect_sticker_names(stickers: list[Any]) -> str | None:
    names = [getattr(s, "name", None) for s in stickers or []]
    names = [n for n in names if n]
    return ", ".join(names) if names else None


def collect_poll_text(poll: Any) -> str | None:
    """Flatten a poll question/answers into text (discord.py 2.4+)."""
    if poll is None:
        return None
    question = getattr(poll, "question", None)
    answers = getattr(poll, "answers", None) or []
    texts = [getattr(a, "text", None) for a in answers]
    texts = [t for t in texts if t]
    if not question and not texts:
        return None
    if not texts:
        return f"Poll: {question}"
    return f"Poll: {question} -- " + " | ".join(texts)


def attachment_rows(message: discord.Message, scope_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for att in message.attachments:
        row = {
            "id": att.id,
            "message_id": message.id,
            "scope_id": scope_id,
            "filename": att.filename,
            "content_type": att.content_type,
            "size_bytes": att.size,
            "width": getattr(att, "width", None),
            "height": getattr(att, "height", None),
            "description": getattr(att, "description", None),
            "url": strip_url_query(att.url),
        }
        rows.append(row)
        key = media_key(row["url"])
        if key:
            seen_keys.add(key)

    embeds = list(getattr(message, "embeds", None) or [])
    candidates = _embed_media_candidates(embeds)
    candidates.extend(_content_media_candidates(message))
    candidates.extend(_embed_video_candidates(embeds))
    candidates.extend(_content_video_candidates(message))
    for candidate in candidates:
        key = media_key(candidate["url"])
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        rows.append(
            {
                "id": external_attachment_id(message.id, key),
                "message_id": message.id,
                "scope_id": scope_id,
                "filename": candidate["filename"],
                "content_type": candidate["content_type"],
                "size_bytes": None,
                "width": candidate.get("width"),
                "height": candidate.get("height"),
                "description": None,
                "url": _persisted_media_url(candidate["url"]),
                "fresh_url": candidate.get("fresh_url"),
            }
        )
    return rows


def build_attachment_fts_text(attachments: list[dict[str, Any]], extra_text: str | None) -> str:
    parts: list[str] = []
    for att in attachments:
        bits = [att.get("filename") or ""]
        meta = ", ".join(
            str(v)
            for v in (att.get("content_type"), att.get("size_bytes"))
            if v is not None
        )
        line = f"[attachment: {bits[0]}{f' ({meta})' if meta else ''}]"
        if att.get("description"):
            line += f" {att['description']}"
        parts.append(line)
    if extra_text:
        parts.append(extra_text)
    return "\n".join(parts)


def reaction_counts(message: discord.Message) -> dict[str, int]:
    counts: dict[str, int] = {}
    for reaction in message.reactions:
        emoji = reaction.emoji
        key = str(emoji) if not isinstance(emoji, discord.Emoji) else f"<:{emoji.name}:{emoji.id}>"
        counts[key] = int(reaction.count)
    return counts


def build_author_names(message: discord.Message, aliases: list[str] | None = None) -> str:
    author = message.author
    names = [
        display_name(author, getattr(message, "guild", None)),
        getattr(author, "name", None),
        getattr(author, "global_name", None),
    ]
    if aliases:
        names.extend(aliases)
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append(str(name))
    return " ".join(out)


def message_content(message: discord.Message) -> str:
    content = getattr(message, "content", "") or ""
    system_content = getattr(message, "system_content", None)
    if not content and system_content:
        content = system_content
    return content
