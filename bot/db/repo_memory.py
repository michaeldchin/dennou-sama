"""Repository for scope-local memories: shared group facts and per-user ones."""

from __future__ import annotations

from typing import Any, Protocol

from ..timeutil import now_iso

# Visibility of a memory row.
SHARED = "shared"  # everyone using the scope sees it (default)
PERSONAL = "personal"  # only the user in the row's user_id sees it
VISIBILITIES: tuple[str, ...] = (SHARED, PERSONAL)

# A row is visible to a viewer when it is shared with the scope, or when it is
# personal and the viewer is the subject. Personal rows never reach anyone else,
# so one person's preferences stay out of other people's prompts.
_VISIBLE_TO_VIEWER = "(visibility = 'shared' OR (visibility = 'personal' AND user_id = ?))"


class Executor(Protocol):
    async def execute(self, sql: str, params: Any = ...) -> Any: ...
    async def fetchall(self, sql: str, params: Any = ...) -> list[Any]: ...
    async def fetchone(self, sql: str, params: Any = ...) -> Any | None: ...


async def save_memory(
    ex: Executor,
    *,
    scope_id: str,
    text: str,
    user_id: int | None,
    created_by: int,
    visibility: str = SHARED,
) -> int:
    cursor = await ex.execute(
        """INSERT INTO memories(scope_id, user_id, text, created_by, created_at, visibility)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (scope_id, user_id, text, created_by, now_iso(), visibility),
    )
    return int(cursor.lastrowid or 0)


async def get_memory(ex: Executor, memory_id: int) -> Any | None:
    return await ex.fetchone("SELECT * FROM memories WHERE id = ?", (memory_id,))


async def list_memories(
    ex: Executor, scope_id: str, *, viewer_id: int | None = None, limit: int = 20
) -> list[Any]:
    """Memories in the scope that ``viewer_id`` may see (shared + their own).

    ``viewer_id=None`` means no personal rows are returned; pass the requester's
    id to include the memories that are private to that person.
    """
    if viewer_id is None:
        return await ex.fetchall(
            """SELECT * FROM memories WHERE scope_id = ? AND visibility = 'shared'
               ORDER BY id DESC LIMIT ?""",
            (scope_id, limit),
        )
    return await ex.fetchall(
        f"""SELECT * FROM memories WHERE scope_id = ? AND {_VISIBLE_TO_VIEWER}
            ORDER BY id DESC LIMIT ?""",
        (scope_id, viewer_id, limit),
    )


async def search_memories(
    ex: Executor,
    scope_id: str,
    query: str,
    *,
    viewer_id: int | None = None,
    limit: int = 20,
) -> list[Any]:
    terms = [t for t in query.split() if len(t) >= 2][:6]
    if not terms:
        return await list_memories(ex, scope_id, viewer_id=viewer_id, limit=limit)
    clause = " OR ".join("text LIKE ? ESCAPE '\\'" for _ in terms)
    # Placeholder order: scope_id, viewer_id (visibility filter), then the terms.
    params = [scope_id, viewer_id] + [f"%{_escape_like(t)}%" for t in terms]
    return await ex.fetchall(
        f"""SELECT * FROM memories WHERE scope_id = ? AND {_VISIBLE_TO_VIEWER} AND ({clause})
            ORDER BY id DESC LIMIT ?""",
        (*params, limit),
    )


async def delete_memory(ex: Executor, memory_id: int) -> bool:
    row = await ex.fetchone("SELECT id FROM memories WHERE id = ?", (memory_id,))
    if row is None:
        return False
    await ex.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
    return True


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
