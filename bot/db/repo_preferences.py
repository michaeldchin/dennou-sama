"""Persistent per-user response preferences (how someone wants to be answered)."""

from __future__ import annotations

from typing import Any, Protocol

from ..timeutil import now_iso

MAX_PREFERENCE_CHARS = 500


class Executor(Protocol):
    async def execute(self, sql: str, params: Any = ...) -> Any: ...
    async def fetchone(self, sql: str, params: Any = ...) -> Any | None: ...


async def get_preference(ex: Executor, scope_id: str, user_id: int) -> str | None:
    row = await ex.fetchone(
        """SELECT preference FROM response_preferences
           WHERE scope_id = ? AND user_id = ?""",
        (scope_id, int(user_id)),
    )
    if row is None:
        return None
    text = str(row["preference"]).strip()
    return text or None


async def set_preference(
    ex: Executor,
    scope_id: str,
    user_id: int,
    preference: str,
    *,
    updated_by: int | None = None,
) -> None:
    cleaned = (preference or "").strip()
    if not cleaned:
        raise ValueError("Response preference cannot be empty.")
    if len(cleaned) > MAX_PREFERENCE_CHARS:
        raise ValueError(
            f"Response preference is too long (max {MAX_PREFERENCE_CHARS} characters)."
        )
    await ex.execute(
        """INSERT INTO response_preferences
             (scope_id, user_id, preference, updated_by, updated_at)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(scope_id, user_id) DO UPDATE SET
             preference = excluded.preference,
             updated_by = excluded.updated_by,
             updated_at = excluded.updated_at""",
        (scope_id, int(user_id), cleaned, updated_by, now_iso()),
    )


async def clear_preference(ex: Executor, scope_id: str, user_id: int) -> bool:
    if await get_preference(ex, scope_id, user_id) is None:
        return False
    await ex.execute(
        "DELETE FROM response_preferences WHERE scope_id = ? AND user_id = ?",
        (scope_id, int(user_id)),
    )
    return True
