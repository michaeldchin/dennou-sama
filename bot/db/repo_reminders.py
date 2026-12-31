"""Repository for reminders."""

from __future__ import annotations

from typing import Any, Protocol

from ..timeutil import now_iso


class Executor(Protocol):
    async def execute(self, sql: str, params: Any = ...) -> Any: ...
    async def fetchall(self, sql: str, params: Any = ...) -> list[Any]: ...
    async def fetchone(self, sql: str, params: Any = ...) -> Any | None: ...
    async def scalar(self, sql: str, params: Any = ...) -> Any: ...


async def create_reminder(
    ex: Executor,
    *,
    scope_id: str,
    user_id: int,
    channel_id: int,
    text: str,
    due_at: str,
    rrule: str | None = None,
    source_message_id: int | None = None,
    mention_everyone: bool = False,
) -> int:
    cursor = await ex.execute(
        """INSERT INTO reminders
             (scope_id, user_id, channel_id, text, due_at, rrule, status, created_at,
              source_message_id, mention_everyone)
           VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)""",
        (
            scope_id,
            user_id,
            channel_id,
            text,
            due_at,
            rrule,
            now_iso(),
            source_message_id,
            int(bool(mention_everyone)),
        ),
    )
    return int(cursor.lastrowid or 0)


async def get_reminder(ex: Executor, reminder_id: int) -> Any | None:
    return await ex.fetchone("SELECT * FROM reminders WHERE id = ?", (reminder_id,))


async def list_pending(
    ex: Executor,
    *,
    scope_id: str | None = None,
    user_id: int | None = None,
    limit: int = 100,
) -> list[Any]:
    conditions = ["status = 'pending'"]
    params: list[Any] = []
    if scope_id:
        conditions.append("scope_id = ?")
        params.append(scope_id)
    if user_id is not None:
        conditions.append("user_id = ?")
        params.append(user_id)
    where = " WHERE " + " AND ".join(conditions)
    return await ex.fetchall(
        f"SELECT * FROM reminders{where} ORDER BY due_at ASC LIMIT ?",
        (*params, max(1, limit)),
    )


async def due_pending(ex: Executor, now: str, limit: int = 50) -> list[Any]:
    return await ex.fetchall(
        """SELECT * FROM reminders
           WHERE status = 'pending' AND due_at <= ?
           ORDER BY due_at ASC LIMIT ?""",
        (now, max(1, limit)),
    )


async def count_pending_for_user(ex: Executor, scope_id: str, user_id: int) -> int:
    value = await ex.scalar(
        """SELECT COUNT(*) FROM reminders
           WHERE scope_id = ? AND user_id = ? AND status = 'pending'""",
        (scope_id, user_id),
    )
    return int(value or 0)


async def set_status(ex: Executor, reminder_id: int, status: str) -> None:
    await ex.execute("UPDATE reminders SET status = ? WHERE id = ?", (status, reminder_id))


async def cancel_reminder(ex: Executor, reminder_id: int) -> bool:
    row = await ex.fetchone(
        "SELECT id FROM reminders WHERE id = ? AND status = 'pending'", (reminder_id,)
    )
    if row is None:
        return False
    await ex.execute("UPDATE reminders SET status = 'cancelled' WHERE id = ?", (reminder_id,))
    return True
