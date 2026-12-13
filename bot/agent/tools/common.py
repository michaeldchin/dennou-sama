"""Shared helpers for tool implementations (message formatting, time parsing)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from ...db import repo_users
from ...timeutil import ISO_FMT, UTC, local_str, now_utc, parse_iso


async def channel_name_map(ctx: Any) -> dict[int, str]:
    rows = await repo_users.get_scope_channels(ctx.db, ctx.scope_id)
    return {int(row["id"]): (row["name"] or str(row["id"])) for row in rows}


def format_message(
    ctx: Any,
    row: Any,
    channels: dict[int, str],
    max_chars: int = 500,
) -> str:
    """Compact single-line message used in every history tool result.

    Format: ``[msg:<id>] 2026-03-03 14:02 #general Bob: text``
    """
    content = (row["content"] or "").replace("\r", " ").replace("\n", " / ").strip()
    if len(content) > max_chars:
        content = content[:max_chars] + "…"
    if not content:
        content = "[no text]"
    if row["attachment_count"]:
        content += f" [{row['attachment_count']} attachment(s)]"
    if row["deleted"]:
        content += " [deleted]"
    channel = channels.get(int(row["channel_id"]), str(row["channel_id"]))
    ts = local_str(row["created_at"], ctx.tz)
    edited = " (edited)" if row["edited_at"] else ""
    return (
        f"[msg:{row['id']}] {ts} #{channel} "
        f"{row['author_display'] or row['author_id']}{edited}: {content}"
    )


def to_utc_iso(ctx: Any, value: str | None, field: str) -> str | None:
    """Parse a model-supplied datetime string into a UTC ISO string."""
    if value is None or str(value).strip() == "":
        return None
    dt = parse_iso(value, ctx.tz)
    if dt is None:
        raise ValueError(f"{field} must be an ISO-8601 datetime")
    return dt.astimezone(UTC).strftime(ISO_FMT)


def parse_local(ctx: Any, value: str | None):
    if value is None or str(value).strip() == "":
        return None
    return parse_iso(value, ctx.tz)


def clamp_limit(value: int | None, default: int, maximum: int) -> int:
    try:
        number = int(value) if value is not None else default
    except (TypeError, ValueError):
        number = default
    return max(1, min(number, maximum))


def window(
    ctx: Any, after: str | None, before: str | None, default_days: int
) -> tuple[str, str]:
    """Return (after_utc_iso, before_utc_iso), defaulting to the last N days."""
    before_dt = parse_local(ctx, before) or now_utc()
    after_dt = parse_local(ctx, after) or (before_dt - timedelta(days=default_days))
    if after_dt >= before_dt:
        raise ValueError("after must be before before")
    return (
        after_dt.astimezone(UTC).strftime(ISO_FMT),
        before_dt.astimezone(UTC).strftime(ISO_FMT),
    )


def upcoming_window(
    ctx: Any, after: str | None, before: str | None, default_days: int
) -> tuple[Any, Any]:
    """Aware datetimes bounding a future window (default: now .. now + N days)."""
    now = ctx.now()
    before_dt = parse_local(ctx, before) or (now + timedelta(days=default_days))
    after_dt = parse_local(ctx, after) or now
    if after_dt >= before_dt:
        raise ValueError("after must be before before")
    return after_dt, before_dt
