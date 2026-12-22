"""Key/value settings, blocklist, scheduled tasks and digests."""

from __future__ import annotations

import json
from typing import Any, Protocol

from ..timeutil import now_iso


class Executor(Protocol):
    async def execute(self, sql: str, params: Any = ...) -> Any: ...
    async def fetchall(self, sql: str, params: Any = ...) -> list[Any]: ...
    async def fetchone(self, sql: str, params: Any = ...) -> Any | None: ...
    async def scalar(self, sql: str, params: Any = ...) -> Any: ...


# ------------------------------------------------------------------ kv_settings
async def kv_get(ex: Executor, key: str, default: str | None = None) -> str | None:
    value = await ex.scalar("SELECT value FROM kv_settings WHERE key = ?", (key,))
    return default if value is None else str(value)


async def kv_set(ex: Executor, key: str, value: Any) -> None:
    await ex.execute(
        """INSERT INTO kv_settings(key, value) VALUES (?, ?)
           ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
        (key, "" if value is None else str(value)),
    )


async def kv_delete(ex: Executor, key: str) -> None:
    await ex.execute("DELETE FROM kv_settings WHERE key = ?", (key,))


async def kv_get_int(ex: Executor, key: str, default: int) -> int:
    value = await kv_get(ex, key)
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


async def kv_get_float(ex: Executor, key: str, default: float) -> float:
    value = await kv_get(ex, key)
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------ scope personas
SCOPE_PERSONA_MAX_CHARS = 2000


def _scope_persona_key(scope_id: str) -> str:
    return f"scope_persona:{scope_id}"


async def get_scope_persona(ex: Executor, scope_id: str) -> str | None:
    """Owner-configured extra personality/context for one scope (server/DM)."""
    value = await kv_get(ex, _scope_persona_key(scope_id))
    if value is None:
        return None
    text = str(value).strip()
    return text or None


async def set_scope_persona(ex: Executor, scope_id: str, text: str) -> None:
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Personality context cannot be empty.")
    if len(cleaned) > SCOPE_PERSONA_MAX_CHARS:
        raise ValueError(
            f"Personality context is too long (max {SCOPE_PERSONA_MAX_CHARS} characters)."
        )
    await kv_set(ex, _scope_persona_key(scope_id), cleaned)


async def clear_scope_persona(ex: Executor, scope_id: str) -> bool:
    if await get_scope_persona(ex, scope_id) is None:
        return False
    await kv_delete(ex, _scope_persona_key(scope_id))
    return True


# ------------------------------------------------------ gemini runtime settings
GEMINI_THINKING_LEVEL_KEY = "gemini_thinking_level"


async def get_gemini_thinking_level(ex: Executor) -> str | None:
    value = await kv_get(ex, GEMINI_THINKING_LEVEL_KEY)
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    return cleaned or None


async def set_gemini_thinking_level(ex: Executor, level: str) -> None:
    await kv_set(ex, GEMINI_THINKING_LEVEL_KEY, level)


async def clear_gemini_thinking_level(ex: Executor) -> bool:
    if await get_gemini_thinking_level(ex) is None:
        return False
    await kv_delete(ex, GEMINI_THINKING_LEVEL_KEY)
    return True


GEMINI_IMAGE_THINKING_LEVEL_KEY = "gemini_image_thinking_level"


async def get_gemini_image_thinking_level(ex: Executor) -> str | None:
    value = await kv_get(ex, GEMINI_IMAGE_THINKING_LEVEL_KEY)
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    return cleaned or None


async def set_gemini_image_thinking_level(ex: Executor, level: str) -> None:
    await kv_set(ex, GEMINI_IMAGE_THINKING_LEVEL_KEY, level)


async def clear_gemini_image_thinking_level(ex: Executor) -> bool:
    if await get_gemini_image_thinking_level(ex) is None:
        return False
    await kv_delete(ex, GEMINI_IMAGE_THINKING_LEVEL_KEY)
    return True


# --------------------------------------------------------------- silence mode
async def is_silenced(ex: Executor) -> bool:
    """True when the owner has globally paused non-owner requests."""
    return await kv_get(ex, "silence_mode") == "1"


async def set_silenced(ex: Executor, enabled: bool) -> None:
    await kv_set(ex, "silence_mode", "1" if enabled else "0")


# -------------------------------------------------------------------- blocklist
async def block_user(ex: Executor, user_id: int, reason: str | None = None) -> None:
    await ex.execute(
        """INSERT INTO blocklist(user_id, reason, created_at) VALUES (?, ?, ?)
           ON CONFLICT(user_id) DO UPDATE SET reason = excluded.reason""",
        (user_id, reason, now_iso()),
    )


async def unblock_user(ex: Executor, user_id: int) -> bool:
    row = await ex.fetchone("SELECT user_id FROM blocklist WHERE user_id = ?", (user_id,))
    if row is None:
        return False
    await ex.execute("DELETE FROM blocklist WHERE user_id = ?", (user_id,))
    return True


async def is_blocked(ex: Executor, user_id: int) -> bool:
    return (
        await ex.scalar("SELECT 1 FROM blocklist WHERE user_id = ?", (user_id,))
    ) is not None


async def list_blocked(ex: Executor) -> list[Any]:
    return await ex.fetchall("SELECT * FROM blocklist ORDER BY created_at DESC")


# --------------------------------------------------------------- scheduled tasks
async def create_task(
    ex: Executor,
    *,
    scope_id: str,
    name: str,
    cron: str,
    timezone: str,
    action: str,
    payload: dict[str, Any],
    channel_id: int,
    created_by: int | None,
) -> int:
    cursor = await ex.execute(
        """INSERT INTO scheduled_tasks
             (scope_id, name, cron, timezone, action, payload, channel_id, enabled, created_by)
           VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)""",
        (scope_id, name, cron, timezone, action, json.dumps(payload), channel_id, created_by),
    )
    return int(cursor.lastrowid or 0)


async def list_tasks(ex: Executor, enabled_only: bool = False) -> list[Any]:
    sql = "SELECT * FROM scheduled_tasks"
    if enabled_only:
        sql += " WHERE enabled = 1"
    return await ex.fetchall(sql + " ORDER BY id")


async def get_task(ex: Executor, task_id: int) -> Any | None:
    return await ex.fetchone("SELECT * FROM scheduled_tasks WHERE id = ?", (task_id,))


async def set_task_enabled(ex: Executor, task_id: int, enabled: bool) -> bool:
    row = await ex.fetchone("SELECT id FROM scheduled_tasks WHERE id = ?", (task_id,))
    if row is None:
        return False
    await ex.execute(
        "UPDATE scheduled_tasks SET enabled = ? WHERE id = ?", (int(enabled), task_id)
    )
    return True


async def delete_task(ex: Executor, task_id: int) -> bool:
    row = await ex.fetchone("SELECT id FROM scheduled_tasks WHERE id = ?", (task_id,))
    if row is None:
        return False
    await ex.execute("DELETE FROM scheduled_tasks WHERE id = ?", (task_id,))
    return True


async def touch_task(ex: Executor, task_id: int) -> None:
    await ex.execute(
        "UPDATE scheduled_tasks SET last_run_at = ? WHERE id = ?", (now_iso(), task_id)
    )


# ---------------------------------------------------------------------- digests
async def save_digest(
    ex: Executor,
    *,
    scope_id: str,
    channel_id: int,
    day: str,
    summary: str,
    message_count: int,
) -> None:
    await ex.execute(
        """INSERT INTO digests(scope_id, channel_id, day, summary, message_count, generated_at)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(scope_id, channel_id, day) DO UPDATE SET
             summary = excluded.summary,
             message_count = excluded.message_count,
             generated_at = excluded.generated_at""",
        (scope_id, channel_id, day, summary, message_count, now_iso()),
    )


async def has_digest(ex: Executor, scope_id: str, channel_id: int, day: str) -> bool:
    return (
        await ex.scalar(
            "SELECT 1 FROM digests WHERE scope_id = ? AND channel_id = ? AND day = ?",
            (scope_id, channel_id, day),
        )
    ) is not None


async def get_digests(
    ex: Executor,
    *,
    scope_id: str,
    after_day: str | None = None,
    before_day: str | None = None,
    channel_ids: list[int] | None = None,
    limit: int = 60,
) -> list[Any]:
    conditions = ["scope_id = ?"]
    params: list[Any] = [scope_id]
    if after_day:
        conditions.append("day >= ?")
        params.append(after_day)
    if before_day:
        conditions.append("day <= ?")
        params.append(before_day)
    if channel_ids:
        conditions.append(f"channel_id IN ({','.join('?' for _ in channel_ids)})")
        params.extend(int(c) for c in channel_ids)
    where = " WHERE " + " AND ".join(conditions)
    return await ex.fetchall(
        f"SELECT * FROM digests{where} ORDER BY day DESC, channel_id LIMIT ?",
        (*params, max(1, min(limit, 120))),
    )
