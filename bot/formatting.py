"""Response formatting: citation tokens -> jump links, mention safety, 2000-char cap."""

from __future__ import annotations

import re
from typing import Any

from .db import repo_messages
from .timeutil import local_str

CITATION_RE = re.compile(r"\[\[msg:(\d{5,25})\]\]")
EVERYONE_RE = re.compile(r"@(everyone|here)", re.IGNORECASE)
MAX_REPLY_CHARS = 2000
ZWSP = "\u200b"

MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


async def format_reply(
    db: Any,
    *,
    scope_id: str,
    guild_id: int | None,
    text: str,
    tz: Any,
) -> str:
    """Replace [[msg:id]] citations with jump links valid inside this scope."""
    text = text or ""
    ids = {int(match) for match in CITATION_RE.findall(text)}
    rows = await repo_messages.get_messages_map(db, scope_id, sorted(ids)) if ids else {}

    def replace(match: re.Match[str]) -> str:
        message_id = int(match.group(1))
        row = rows.get(message_id)
        if row is None:
            return ""  # hallucinated or cross-scope id: drop silently
        url = _jump_url(guild_id, int(row["channel_id"]), message_id)
        return f"[{_short_date(row['created_at'], tz)}](<{url}>)"

    text = CITATION_RE.sub(replace, text)
    text = neutralize_mentions(text)
    return cap_reply(text)


def neutralize_mentions(text: str) -> str:
    return EVERYONE_RE.sub(lambda m: f"@{ZWSP}{m.group(1)}", text)


def cap_reply(text: str, limit: int = MAX_REPLY_CHARS) -> str:
    """Trim to a sentence/paragraph boundary under the Discord limit."""
    if len(text) <= limit:
        return text
    window = limit - 10
    for separator in ("\n\n", "\n", ". ", "! ", "? ", " "):
        cut = text.rfind(separator, 0, window)
        if cut > limit // 3:
            return text[:cut].rstrip() + " …"
    return text[: window - 2].rstrip() + " …"


def _jump_url(guild_id: int | None, channel_id: int, message_id: int) -> str:
    if guild_id:
        return f"https://discord.com/channels/{guild_id}/{channel_id}/{message_id}"
    return f"https://discord.com/channels/@me/{channel_id}/{message_id}"


def _short_date(created_at: str, tz: Any) -> str:
    stamp = local_str(created_at, tz, "%Y-%m-%d")
    try:
        year, month, day = stamp.split("-")
        return f"{MONTHS[int(month) - 1]} {int(day)}"
    except (ValueError, IndexError):
        return stamp or "link"
