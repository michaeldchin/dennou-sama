"""Calendar tools (per-scope, optional RRULE recurrence)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from dateutil.rrule import rrulestr

from ...db import repo_calendar
from ...timeutil import UTC, get_zone, parse_iso
from .common import parse_local, upcoming_window
from .registry import (
    Tool,
    ToolRegistry,
    boolean,
    integer,
    object_schema,
    string,
    string_array,
)

MAX_EVENTS_PER_DAY_NON_OWNER = 30
MAX_HORIZON = timedelta(days=365 * 5)


def register(registry: ToolRegistry) -> None:
    registry.register(
        Tool(
            name="calendar_create_event",
            description=(
                "Create a calendar event in this scope (shared server calendar, or the "
                "owner's private DM calendar). Supports recurrence with an RFC5545 RRULE "
                "such as 'FREQ=WEEKLY;BYDAY=FR'. Times must be ISO-8601; if no timezone "
                "offset is given the requester's timezone is assumed."
            ),
            parameters=object_schema(
                {
                    "title": string("Short event title."),
                    "start": string("Start datetime, ISO-8601 (e.g. 2026-03-06T20:00)."),
                    "end": string("Optional end datetime, ISO-8601."),
                    "all_day": boolean("True for an all-day event (uses the start date)."),
                    "rrule": string(
                        "Optional RRULE, e.g. 'FREQ=WEEKLY;BYDAY=FR'. Minimum interval "
                        "1 hour."
                    ),
                    "description": string("Optional details."),
                    "location": string("Optional location."),
                    "remind_minutes_before": integer(
                        "Optional reminder: minutes before the event to post in the channel.",
                        0,
                        10080,
                    ),
                    "attendees": string_array("Optional list of user ids.", "integer"),
                },
                required=["title", "start"],
            ),
            handler=calendar_create_event,
        )
    )
    registry.register(
        Tool(
            name="calendar_list_events",
            description=(
                "List upcoming calendar events in this scope, expanding recurring events "
                "into occurrences. Default window: now to 30 days ahead."
            ),
            parameters=object_schema(
                {
                    "after": string("Window start, ISO-8601. Default now."),
                    "before": string("Window end, ISO-8601. Default now + 30 days."),
                    "query": string("Optional text filter on title/description/location."),
                }
            ),
            handler=calendar_list_events,
        )
    )
    registry.register(
        Tool(
            name="calendar_update_event",
            description=(
                "Update an existing event (creator or owner only). Only pass the fields "
                "that change; for a recurring event this changes the series."
            ),
            parameters=object_schema(
                {
                    "event_id": integer("Event id from calendar_list_events."),
                    "title": string("New title."),
                    "start": string("New start datetime, ISO-8601."),
                    "end": string("New end datetime, ISO-8601."),
                    "all_day": boolean("New all-day flag."),
                    "rrule": string("New RRULE (empty string removes recurrence)."),
                    "description": string("New description."),
                    "location": string("New location."),
                    "remind_minutes_before": integer(
                        "New reminder offset in minutes (0-10080).", 0, 10080
                    ),
                },
                required=["event_id"],
            ),
            handler=calendar_update_event,
        )
    )
    registry.register(
        Tool(
            name="calendar_delete_event",
            description="Cancel/delete an event (creator or owner only).",
            parameters=object_schema(
                {"event_id": integer("Event id from calendar_list_events.")},
                required=["event_id"],
            ),
            handler=calendar_delete_event,
        )
    )


# ------------------------------------------------------------------- handlers
async def calendar_create_event(
    ctx: Any,
    title: str,
    start: str,
    end: str | None = None,
    all_day: bool = False,
    rrule: str | None = None,
    description: str | None = None,
    location: str | None = None,
    remind_minutes_before: int | None = None,
    attendees: list[int] | None = None,
) -> dict[str, Any]:
    title = (title or "").strip()
    if not title:
        return {"error": "Event title is required."}
    if len(title) > 200:
        return {"error": "Event title is too long (max 200 characters)."}

    start_dt = parse_local(ctx, start)
    if start_dt is None:
        return {"error": "start is required (ISO-8601 datetime)."}
    now = ctx.now()
    if abs(start_dt - now) > MAX_HORIZON:
        return {"error": "Event must be within about five years of now."}
    end_dt = parse_local(ctx, end)
    if end_dt is not None and end_dt <= start_dt:
        return {"error": "end must be after start."}

    rrule_text = normalize_rrule(rrule)
    if rrule_text:
        error = validate_rrule(rrule_text, ctx.is_owner)
        if error:
            return {"error": error}

    if not ctx.is_owner:
        from ...timeutil import local_day_bounds

        start_of_day, end_of_day = local_day_bounds(now.date(), ctx.tz)
        created_today = await repo_calendar.count_created_between(
            ctx.db, ctx.scope_id, ctx.requester_id, start_of_day, end_of_day
        )
        if created_today >= MAX_EVENTS_PER_DAY_NON_OWNER:
            return {"error": "You have reached today's limit for creating calendar events."}

    async with ctx.db.atomic() as tx:
        event_id = await repo_calendar.create_event(
            tx,
            scope_id=ctx.scope_id,
            title=title,
            start_at=start_dt.astimezone(UTC).isoformat(timespec="seconds"),
            end_at=end_dt.astimezone(UTC).isoformat(timespec="seconds") if end_dt else None,
            all_day=bool(all_day),
            timezone=ctx.tz.key,
            rrule=rrule_text,
            description=description,
            location=location,
            remind_minutes_before=remind_minutes_before,
            notify_channel_id=ctx.channel_id,
            attendees=[int(a) for a in attendees] if attendees else None,
            created_by=ctx.requester_id,
        )
    return {
        "ok": True,
        "event_id": event_id,
        "title": title,
        "start": start_dt.astimezone(ctx.tz).strftime("%Y-%m-%d %H:%M %Z"),
        "rrule": rrule_text,
        "note": "Recurring events are expanded when listed; reminders will follow.",
    }


async def calendar_list_events(
    ctx: Any,
    after: str | None = None,
    before: str | None = None,
    query: str | None = None,
) -> dict[str, Any]:
    start, end = upcoming_window(ctx, after, before, default_days=30)
    rows = await repo_calendar.list_events(ctx.db, ctx.scope_id)
    query_lower = (query or "").strip().lower()
    occurrences: list[dict[str, Any]] = []
    for row in rows:
        if query_lower:
            haystack = " ".join(
                str(row[key] or "") for key in ("title", "description", "location")
            ).lower()
            if query_lower not in haystack:
                continue
        for occurrence in _occurrences(row, start, end):
            occurrences.append(_event_view(row, occurrence, ctx))
    occurrences.sort(key=lambda item: item["sort_key"])
    for item in occurrences:
        item.pop("sort_key", None)
    return {"events": occurrences[:50], "count": len(occurrences)}


async def calendar_update_event(
    ctx: Any,
    event_id: int,
    title: str | None = None,
    start: str | None = None,
    end: str | None = None,
    all_day: bool | None = None,
    rrule: str | None = None,
    description: str | None = None,
    location: str | None = None,
    remind_minutes_before: int | None = None,
) -> dict[str, Any]:
    row = await repo_calendar.get_event(ctx.db, int(event_id))
    if row is None or row["scope_id"] != ctx.scope_id or row["cancelled"]:
        return {"error": "No such event in this scope."}
    if row["created_by"] != ctx.requester_id and not ctx.is_owner:
        return {"error": "Only the event creator or the owner can change this event."}

    fields: dict[str, Any] = {}
    if title is not None:
        if not title.strip():
            return {"error": "Title cannot be empty."}
        fields["title"] = title.strip()[:200]
    if start is not None:
        start_dt = parse_local(ctx, start)
        if start_dt is None:
            return {"error": "start is not a valid datetime."}
        fields["start_at"] = start_dt.astimezone(UTC).isoformat(timespec="seconds")
    if end is not None:
        end_dt = parse_local(ctx, end)
        fields["end_at"] = (
            end_dt.astimezone(UTC).isoformat(timespec="seconds") if end_dt else None
        )
    if all_day is not None:
        fields["all_day"] = int(bool(all_day))
    if rrule is not None:
        rrule_text = normalize_rrule(rrule)
        if rrule_text:
            error = validate_rrule(rrule_text, ctx.is_owner)
            if error:
                return {"error": error}
        fields["rrule"] = rrule_text or None
    if description is not None:
        fields["description"] = description
    if location is not None:
        fields["location"] = location
    if remind_minutes_before is not None:
        fields["remind_minutes_before"] = int(remind_minutes_before)

    if not fields:
        return {"error": "No fields to update."}
    async with ctx.db.atomic() as tx:
        await repo_calendar.update_event(tx, int(event_id), fields)
    return {"ok": True, "event_id": int(event_id), "updated": sorted(fields)}


async def calendar_delete_event(ctx: Any, event_id: int) -> dict[str, Any]:
    row = await repo_calendar.get_event(ctx.db, int(event_id))
    if row is None or row["scope_id"] != ctx.scope_id:
        return {"error": "No such event in this scope."}
    if row["created_by"] != ctx.requester_id and not ctx.is_owner:
        return {"error": "Only the event creator or the owner can delete this event."}
    async with ctx.db.atomic() as tx:
        await repo_calendar.cancel_event(tx, int(event_id))
    return {"ok": True, "cancelled": int(event_id)}


# ------------------------------------------------------------------- helpers
def normalize_rrule(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    if text.upper().startswith("RRULE:"):
        text = text[6:]
    return text


def validate_rrule(rrule_text: str, is_owner: bool) -> str | None:
    try:
        rrulestr(rrule_text, dtstart=datetime.now(tz=UTC))
    except Exception as exc:  # noqa: BLE001
        return f"Invalid RRULE: {exc}"
    upper = rrule_text.upper()
    if not is_owner and ("FREQ=MINUTELY" in upper or "FREQ=SECONDLY" in upper):
        return "Recurring events must repeat at most hourly (minimum interval 1 hour)."
    return None


def _occurrences(row: Any, start: datetime, end: datetime) -> list[datetime]:
    event_tz = get_zone(row["timezone"], "UTC")
    first = parse_iso(row["start_at"], event_tz)
    if first is None:
        return []
    if not row["rrule"]:
        return [first] if start <= first < end else []
    try:
        rule = rrulestr(row["rrule"], dtstart=first)
    except Exception:  # noqa: BLE001 - bad stored rule should not break listing
        return [first] if start <= first < end else []
    return list(rule.between(start, end, inc=True))[:60]


def _event_view(row: Any, occurrence: datetime, ctx: Any) -> dict[str, Any]:
    all_day = bool(row["all_day"])
    fmt = "%Y-%m-%d (all day)" if all_day else "%Y-%m-%d %H:%M %Z"
    end_text = None
    if row["end_at"]:
        end_dt = parse_iso(row["end_at"], ctx.tz)
        if end_dt:
            duration = end_dt - parse_iso(row["start_at"], ctx.tz)
            end_local = occurrence + duration
            end_text = end_local.strftime("%Y-%m-%d %H:%M %Z")
    return {
        "event_id": row["id"],
        "title": row["title"],
        "start": occurrence.astimezone(ctx.tz).strftime(fmt),
        "end": end_text,
        "location": row["location"],
        "description": row["description"],
        "rrule": row["rrule"],
        "created_by": row["created_by"],
        "remind_minutes_before": row["remind_minutes_before"],
        "sort_key": occurrence,
    }
