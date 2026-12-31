"""Reminder tools (scheduler-backed)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from ...db import repo_reminders, repo_users
from ...timeutil import UTC, local_str, now_utc
from .calendar import normalize_rrule, validate_rrule
from .common import parse_local
from .registry import Tool, ToolRegistry, boolean, integer, object_schema, string

MAX_PENDING_REMINDERS = 50
MAX_HORIZON = timedelta(days=365 * 5)


def _mentions_everyone(text: str) -> bool:
    lowered = (text or "").lower()
    return "@everyone" in lowered or "@here" in lowered


def register(registry: ToolRegistry) -> None:
    registry.register(
        Tool(
            name="reminder_create",
            description=(
                "Create a reminder. It is posted in the current channel (or another channel in "
                "this scope when channel_id is given) and pings the target user when due. "
                "due_at must be ISO-8601 in the future; convert 'in 2 hours'/'tomorrow at 9' "
                "using the current time from your context. Optional RRULE repeats it (minimum "
                "interval 1 hour for non-owners). The owner may ping @everyone/@here in server "
                "reminders by including it in text or setting mention_everyone."
            ),
            parameters=object_schema(
                {
                    "text": string("What to remind about."),
                    "due_at": string("When it is due, ISO-8601 datetime."),
                    "rrule": string("Optional recurrence RRULE, e.g. 'FREQ=WEEKLY'."),
                    "for_user_id": integer(
                        "Optional user id to remind (default: the requester)."
                    ),
                    "channel_id": integer(
                        "Optional channel id to deliver the reminder in (default: current "
                        "channel). Must be a channel in this scope/server."
                    ),
                    "mention_everyone": boolean(
                        "Owner-only: allow pinging @everyone/@here in this reminder."
                    ),
                },
                required=["text", "due_at"],
            ),
            handler=reminder_create,
        )
    )
    registry.register(
        Tool(
            name="reminder_list",
            description="List pending reminders (default: the requester's own).",
            parameters=object_schema(
                {"user_id": integer("Optional user id (only the owner may list others).")}
            ),
            handler=reminder_list,
        )
    )
    registry.register(
        Tool(
            name="reminder_cancel",
            description=(
                "Cancel a pending reminder by id. Only the reminder's target or the owner "
                "may cancel it."
            ),
            parameters=object_schema(
                {"reminder_id": integer("Reminder id from reminder_list.")},
                required=["reminder_id"],
            ),
            handler=reminder_cancel,
        )
    )


async def reminder_create(
    ctx: Any,
    text: str,
    due_at: str,
    rrule: str | None = None,
    for_user_id: int | None = None,
    channel_id: int | None = None,
    mention_everyone: bool = False,
) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {"error": "Reminder text is required."}
    if len(text) > 500:
        return {"error": "Reminder text is too long (max 500 characters)."}

    due = parse_local(ctx, due_at)
    if due is None:
        return {"error": "due_at is required (ISO-8601 datetime)."}
    now = now_utc()
    if due <= now:
        return {"error": "due_at must be in the future."}
    if due - now > MAX_HORIZON:
        return {"error": "Reminders can be at most about five years out."}

    rrule_text = normalize_rrule(rrule)
    if rrule_text:
        error = validate_rrule(rrule_text, ctx.is_owner)
        if error:
            return {"error": error}

    current_channel_id = int(ctx.channel_id or 0)
    target_channel_id = int(channel_id) if channel_id else current_channel_id
    channel_row = (
        await repo_users.get_channel(ctx.db, target_channel_id) if target_channel_id else None
    )
    if channel_id and target_channel_id != current_channel_id:
        if channel_row is None or channel_row["scope_id"] != ctx.scope_id:
            return {"error": "That channel is not in this scope."}
    in_dm = ctx.scope_id.startswith("dm:") or (
        channel_row is not None and (channel_row["type"] or "") == "dm"
    )

    if mention_everyone:
        if not ctx.is_owner:
            return {"error": "Only the owner can use @everyone in reminders."}
        if in_dm:
            return {"error": "@everyone only works in a server channel."}
    allow_everyone = (
        ctx.is_owner
        and not in_dm
        and (bool(mention_everyone) or _mentions_everyone(text))
    )

    target_id = int(for_user_id) if for_user_id else ctx.requester_id
    pending = await repo_reminders.count_pending_for_user(ctx.db, ctx.scope_id, target_id)
    if pending >= MAX_PENDING_REMINDERS:
        return {
            "error": f"That user already has {pending} pending reminders (max {MAX_PENDING_REMINDERS})."
        }

    async with ctx.db.atomic() as tx:
        reminder_id = await repo_reminders.create_reminder(
            tx,
            scope_id=ctx.scope_id,
            user_id=target_id,
            channel_id=target_channel_id,
            text=text,
            due_at=due.astimezone(UTC).isoformat(timespec="seconds"),
            rrule=rrule_text,
            mention_everyone=allow_everyone,
        )
    if ctx.bot is not None:
        await ctx.bot.scheduler.schedule_reminder(reminder_id)
    return {
        "ok": True,
        "reminder_id": reminder_id,
        "for_user_id": target_id,
        "channel_id": target_channel_id,
        "mention_everyone": allow_everyone,
        "due": due.astimezone(ctx.tz).strftime("%Y-%m-%d %H:%M %Z"),
        "rrule": rrule_text,
        "note": f"The reminder will be delivered in <#{target_channel_id}>.",
    }


async def reminder_list(ctx: Any, user_id: int | None = None) -> dict[str, Any]:
    target = int(user_id) if user_id else ctx.requester_id
    if target != ctx.requester_id and not ctx.is_owner:
        return {"error": "You can only list your own reminders."}
    rows = await repo_reminders.list_pending(
        ctx.db, scope_id=ctx.scope_id, user_id=target
    )
    return {
        "user_id": target,
        "reminders": [
            {
                "reminder_id": row["id"],
                "text": row["text"],
                "due": local_str(row["due_at"], ctx.tz),
                "rrule": row["rrule"],
                "channel_id": row["channel_id"],
                "mention_everyone": bool(row["mention_everyone"]),
            }
            for row in rows
        ],
    }


async def reminder_cancel(ctx: Any, reminder_id: int) -> dict[str, Any]:
    row = await repo_reminders.get_reminder(ctx.db, int(reminder_id))
    if row is None or row["scope_id"] != ctx.scope_id or row["status"] != "pending":
        return {"error": "No pending reminder with that id in this scope."}
    if row["user_id"] != ctx.requester_id and not ctx.is_owner:
        return {"error": "Only the reminder's target or the owner can cancel it."}
    async with ctx.db.atomic() as tx:
        await repo_reminders.cancel_reminder(tx, int(reminder_id))
    if ctx.bot is not None:
        ctx.bot.scheduler.cancel_reminder(int(reminder_id))
    return {"ok": True, "cancelled": int(reminder_id)}
