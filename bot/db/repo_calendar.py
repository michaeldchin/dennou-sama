"""Repository for per-scope calendar events."""

from __future__ import annotations

import json
from typing import Any, Protocol

from ..timeutil import now_iso


class Executor(Protocol):
    async def execute(self, sql: str, params: Any = ...) -> Any: ...
    async def fetchall(self, sql: str, params: Any = ...) -> list[Any]: ...
    async def fetchone(self, sql: str, params: Any = ...) -> Any | None: ...


async def create_event(
    ex: Executor,
    *,
    scope_id: str,
    title: str,
    start_at: str,
    end_at: str | None,
    all_day: bool,
    timezone: str,
    rrule: str | None,
    description: str | None,
    location: str | None,
    remind_minutes_before: int | None,
    notify_channel_id: int | None,
    attendees: list[int] | None,
    created_by: int,
) -> int:
    cursor = await ex.execute(
        """INSERT INTO calendar_events
             (scope_id, title, description, location, start_at, end_at, all_day,
              timezone, rrule, remind_minutes_before, notify_channel_id, attendees,
              created_by, created_at, cancelled)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)""",
        (
            scope_id, title, description, location, start_at, end_at, int(all_day),
            timezone, rrule, remind_minutes_before, notify_channel_id,
            json.dumps(attendees) if attendees else None, created_by, now_iso(),
        ),
    )
    return int(cursor.lastrowid or 0)


async def get_event(ex: Executor, event_id: int) -> Any | None:
    return await ex.fetchone("SELECT * FROM calendar_events WHERE id = ?", (event_id,))


async def list_events(ex: Executor, scope_id: str, include_cancelled: bool = False) -> list[Any]:
    sql = "SELECT * FROM calendar_events WHERE scope_id = ?"
    if not include_cancelled:
        sql += " AND cancelled = 0"
    return await ex.fetchall(sql + " ORDER BY start_at ASC", (scope_id,))


async def update_event(ex: Executor, event_id: int, fields: dict[str, Any]) -> None:
    allowed = {
        "title", "description", "location", "start_at", "end_at", "all_day",
        "timezone", "rrule", "remind_minutes_before", "notify_channel_id", "attendees",
    }
    updates = {key: value for key, value in fields.items() if key in allowed}
    if not updates:
        return
    assignments = ", ".join(f"{key} = ?" for key in updates)
    await ex.execute(
        f"UPDATE calendar_events SET {assignments} WHERE id = ?",
        (*updates.values(), event_id),
    )


async def cancel_event(ex: Executor, event_id: int) -> None:
    await ex.execute("UPDATE calendar_events SET cancelled = 1 WHERE id = ?", (event_id,))


async def count_created_between(
    ex: Executor, scope_id: str, user_id: int, start_iso: str, end_iso: str
) -> int:
    value = await ex.scalar(
        """SELECT COUNT(*) FROM calendar_events
           WHERE scope_id = ? AND created_by = ? AND created_at >= ? AND created_at < ?""",
        (scope_id, user_id, start_iso, end_iso),
    )
    return int(value or 0)
