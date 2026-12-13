"""Repository for guilds, channels, users, members, aliases and user settings."""

from __future__ import annotations

import difflib
from typing import Any, Protocol

from ..timeutil import now_iso


class Executor(Protocol):
    async def execute(self, sql: str, params: Any = ...) -> Any: ...
    async def fetchall(self, sql: str, params: Any = ...) -> list[Any]: ...
    async def fetchone(self, sql: str, params: Any = ...) -> Any: ...
    async def scalar(self, sql: str, params: Any = ...) -> Any: ...


# ---------------------------------------------------------------------- guilds
async def upsert_guild(ex: Executor, guild_id: int, name: str | None, joined_at: str | None = None) -> None:
    await ex.execute(
        """INSERT INTO guilds(id, name, joined_at) VALUES (?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET name = excluded.name,
             joined_at = COALESCE(guilds.joined_at, excluded.joined_at)""",
        (guild_id, name, joined_at or now_iso()),
    )


# -------------------------------------------------------------------- channels
async def upsert_channel(
    ex: Executor,
    *,
    channel_id: int,
    scope_id: str,
    guild_id: int | None,
    parent_id: int | None = None,
    name: str | None = None,
    channel_type: str = "text",
    is_archived: int = 0,
) -> None:
    await ex.execute(
        """INSERT INTO channels
             (id, scope_id, guild_id, parent_id, name, type, is_archived)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET
             scope_id = excluded.scope_id,
             guild_id = excluded.guild_id,
             parent_id = excluded.parent_id,
             name = excluded.name,
             type = excluded.type,
             is_archived = excluded.is_archived""",
        (channel_id, scope_id, guild_id, parent_id, name, channel_type, is_archived),
    )


async def get_channel(ex: Executor, channel_id: int) -> Any | None:
    return await ex.fetchone("SELECT * FROM channels WHERE id = ?", (channel_id,))


async def get_scope_channels(ex: Executor, scope_id: str) -> list[Any]:
    return await ex.fetchall(
        "SELECT * FROM channels WHERE scope_id = ? ORDER BY name COLLATE NOCASE",
        (scope_id,),
    )


async def channels_needing_backfill(ex: Executor, scope_id: str | None = None) -> list[Any]:
    sql = "SELECT * FROM channels WHERE backfill_complete = 0"
    params: tuple[Any, ...] = ()
    if scope_id:
        sql += " AND scope_id = ?"
        params = (scope_id,)
    return await ex.fetchall(sql + " ORDER BY id", params)


async def set_channel_backfill_cursor(
    ex: Executor, channel_id: int, before_id: int | None
) -> None:
    await ex.execute(
        "UPDATE channels SET backfill_before_id = ? WHERE id = ?", (before_id, channel_id)
    )


async def mark_channel_backfill_complete(ex: Executor, channel_id: int) -> None:
    await ex.execute(
        "UPDATE channels SET backfill_complete = 1, backfill_before_id = NULL WHERE id = ?",
        (channel_id,),
    )


async def reset_channel_backfill(ex: Executor, channel_id: int, full: bool = False) -> None:
    if full:
        await ex.execute(
            """UPDATE channels SET backfill_before_id = NULL, backfill_complete = 0,
                   last_message_id = NULL WHERE id = ?""",
            (channel_id,),
        )
    else:
        await ex.execute(
            "UPDATE channels SET backfill_before_id = NULL, backfill_complete = 0 WHERE id = ?",
            (channel_id,),
        )


async def touch_channel_last_message(ex: Executor, channel_id: int, message_id: int) -> None:
    await ex.execute(
        """UPDATE channels SET last_message_id =
             MAX(COALESCE(last_message_id, 0), ?) WHERE id = ?""",
        (message_id, channel_id),
    )


async def set_channel_last_message(ex: Executor, channel_id: int, message_id: int) -> None:
    await ex.execute(
        "UPDATE channels SET last_message_id = ? WHERE id = ?", (message_id, channel_id)
    )


# ----------------------------------------------------------------------- users
async def upsert_user(
    ex: Executor,
    user_id: int,
    username: str | None,
    global_name: str | None,
    is_bot: bool = False,
) -> None:
    ts = now_iso()
    await ex.execute(
        """INSERT INTO users(id, username, global_name, is_bot, first_seen, last_seen)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET
             username = excluded.username,
             global_name = excluded.global_name,
             is_bot = excluded.is_bot,
             last_seen = excluded.last_seen""",
        (user_id, username, global_name, int(is_bot), ts, ts),
    )


async def get_user(ex: Executor, user_id: int) -> Any | None:
    return await ex.fetchone("SELECT * FROM users WHERE id = ?", (user_id,))


async def upsert_member(
    ex: Executor,
    guild_id: int,
    user_id: int,
    nickname: str | None,
    joined_at: str | None = None,
) -> None:
    await ex.execute(
        """INSERT INTO members(guild_id, user_id, nickname, joined_at, left_at)
           VALUES (?, ?, ?, ?, NULL)
           ON CONFLICT(guild_id, user_id) DO UPDATE SET
             nickname = excluded.nickname,
             joined_at = COALESCE(members.joined_at, excluded.joined_at),
             left_at = NULL""",
        (guild_id, user_id, nickname, joined_at or now_iso()),
    )


async def mark_member_left(ex: Executor, guild_id: int, user_id: int) -> None:
    await ex.execute(
        "UPDATE members SET left_at = ? WHERE guild_id = ? AND user_id = ?",
        (now_iso(), guild_id, user_id),
    )


# ---------------------------------------------------------------------- aliases
async def add_alias(
    ex: Executor,
    scope_id: str,
    user_id: int,
    alias: str,
    source: str,
    *,
    touch: bool = True,
) -> None:
    alias = alias.strip()
    if not alias or len(alias) > 100:
        return
    ts = now_iso()
    await ex.execute(
        """INSERT INTO aliases(scope_id, user_id, alias, source, first_seen, last_seen)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(scope_id, user_id, alias) DO UPDATE SET
             last_seen = CASE WHEN ? THEN excluded.last_seen ELSE aliases.last_seen END,
             source = CASE WHEN aliases.source = 'manual' THEN aliases.source
                           ELSE excluded.source END""",
        (scope_id, user_id, alias, source, ts, ts, int(touch)),
    )


async def remove_alias(ex: Executor, scope_id: str, user_id: int, alias: str) -> bool:
    row = await ex.fetchone(
        "SELECT id FROM aliases WHERE scope_id = ? AND user_id = ? AND alias = ? COLLATE NOCASE",
        (scope_id, user_id, alias.strip()),
    )
    if row is None:
        return False
    await ex.execute("DELETE FROM aliases WHERE id = ?", (row["id"],))
    return True


async def list_aliases(
    ex: Executor, scope_id: str, user_id: int | None = None
) -> list[Any]:
    if user_id is None:
        return await ex.fetchall(
            "SELECT * FROM aliases WHERE scope_id = ? ORDER BY user_id, alias COLLATE NOCASE",
            (scope_id,),
        )
    return await ex.fetchall(
        """SELECT * FROM aliases WHERE scope_id = ? AND user_id = ?
           ORDER BY alias COLLATE NOCASE""",
        (scope_id, user_id),
    )


# ----------------------------------------------------------------------- roster
async def get_roster(ex: Executor, scope_id: str, limit: int = 100) -> list[dict[str, Any]]:
    """Return one dict per known user in the scope, with all known aliases."""
    if scope_id.startswith("dm:"):
        try:
            user_id = int(scope_id.split(":", 1)[1])
        except (IndexError, ValueError):
            return []
        rows = await ex.fetchall(
            """SELECT u.id AS user_id, u.username, u.global_name, NULL AS nickname
               FROM users u WHERE u.id = ?""",
            (user_id,),
        )
        guild_id = None
    else:
        try:
            guild_id = int(scope_id.split(":", 1)[1])
        except (IndexError, ValueError):
            return []
        rows = await ex.fetchall(
            """SELECT m.user_id, u.username, u.global_name, m.nickname
               FROM members m LEFT JOIN users u ON u.id = m.user_id
               WHERE m.guild_id = ? AND m.left_at IS NULL
               ORDER BY m.user_id LIMIT ?""",
            (guild_id, limit),
        )

    alias_rows = await ex.fetchall(
        "SELECT user_id, alias FROM aliases WHERE scope_id = ?", (scope_id,)
    )
    aliases: dict[int, list[str]] = {}
    for row in alias_rows:
        aliases.setdefault(int(row["user_id"]), []).append(row["alias"])

    out: list[dict[str, Any]] = []
    for row in rows:
        uid = int(row["user_id"])
        out.append(
            {
                "user_id": uid,
                "username": row["username"],
                "global_name": row["global_name"],
                "nickname": row["nickname"],
                "aliases": aliases.get(uid, []),
                "display_name": _display(row["nickname"], row["global_name"], row["username"], uid),
            }
        )
    return out


def _display(nickname: Any, global_name: Any, username: Any, user_id: int) -> str:
    return nickname or global_name or username or str(user_id)


async def is_scope_member(ex: Executor, scope_id: str, user_id: int) -> bool:
    """True when ``user_id`` belongs to the scope (guild member or the DM owner)."""
    if scope_id.startswith("dm:"):
        try:
            return int(scope_id.split(":", 1)[1]) == int(user_id)
        except (IndexError, ValueError):
            return False
    if not scope_id.startswith("g:"):
        return False
    try:
        guild_id = int(scope_id.split(":", 1)[1])
    except (IndexError, ValueError):
        return False
    row = await ex.fetchone(
        "SELECT 1 FROM members WHERE guild_id = ? AND user_id = ? AND left_at IS NULL",
        (guild_id, int(user_id)),
    )
    return row is not None


async def resolve_candidates(
    ex: Executor, scope_id: str, query: str, limit: int = 10
) -> list[dict[str, Any]]:
    """Fuzzy identity resolution across usernames, display names, nicknames, aliases."""
    query = (query or "").strip()
    # On-demand lookups are not capped like the prompt roster.
    roster = await get_roster(ex, scope_id, limit=5000)
    if not query:
        return []

    if query.isdigit():
        for entry in roster:
            if entry["user_id"] == int(query):
                return [{**entry, "score": 1.0, "matched": "user_id"}]
        return []

    q = query.lower()
    results: list[dict[str, Any]] = []
    for entry in roster:
        names: list[tuple[str, str]] = [
            (entry["username"] or "", "username"),
            (entry["global_name"] or "", "global_name"),
            (entry["nickname"] or "", "nickname"),
        ] + [(a, "alias") for a in entry["aliases"]]

        best = 0.0
        matched_name = ""
        matched_source = ""
        for name, source in names:
            if not name:
                continue
            n = name.lower()
            if n == q:
                score = 1.0
            elif n.startswith(q):
                score = 0.92
            elif q in n:
                score = 0.85
            else:
                score = difflib.SequenceMatcher(None, q, n).ratio()
            if score > best:
                best, matched_name, matched_source = score, name, source
        if best >= 0.75:
            results.append({**entry, "score": round(best, 3), "matched": matched_source,
                            "matched_name": matched_name})

    results.sort(key=lambda r: (-r["score"], r["user_id"]))
    return results[:limit]


# --------------------------------------------------------------- user settings
async def set_user_timezone(ex: Executor, user_id: int, tz: str) -> None:
    await ex.execute(
        """INSERT INTO user_settings(user_id, timezone) VALUES (?, ?)
           ON CONFLICT(user_id) DO UPDATE SET timezone = excluded.timezone""",
        (user_id, tz),
    )


async def get_user_timezone(ex: Executor, user_id: int) -> str | None:
    row = await ex.fetchone("SELECT timezone FROM user_settings WHERE user_id = ?", (user_id,))
    return row["timezone"] if row else None
