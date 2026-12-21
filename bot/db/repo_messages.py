"""Repository for messages, attachments, reactions, FTS search and history stats."""

from __future__ import annotations

import re
from datetime import timedelta
from typing import Any, Protocol

from ..timeutil import iso_utc, now_utc

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_FTS_OPERATORS = {"and", "or", "not", "near"}

IMAGE_ATTACHMENT_SQL = (
    "(a.content_type LIKE 'image/%' OR (a.content_type IS NULL AND ("
    "LOWER(a.filename) LIKE '%.png' OR LOWER(a.filename) LIKE '%.jpg' OR "
    "LOWER(a.filename) LIKE '%.jpeg' OR LOWER(a.filename) LIKE '%.gif' OR "
    "LOWER(a.filename) LIKE '%.webp' OR LOWER(a.filename) LIKE '%.avif' OR "
    "LOWER(a.filename) LIKE '%.bmp')))"
)

VIDEO_ATTACHMENT_SQL = (
    "(a.content_type LIKE 'video/%' OR (a.content_type IS NULL AND ("
    "LOWER(a.filename) LIKE '%.mp4' OR LOWER(a.filename) LIKE '%.webm' OR "
    "LOWER(a.filename) LIKE '%.mov' OR LOWER(a.filename) LIKE '%.m4v' OR "
    "LOWER(a.filename) LIKE '%.mkv')))"
)


class Executor(Protocol):
    async def execute(self, sql: str, params: Any = ...) -> Any: ...
    async def executemany(self, sql: str, params: Any = ...) -> Any: ...
    async def fetchall(self, sql: str, params: Any = ...) -> list[Any]: ...
    async def fetchone(self, sql: str, params: Any = ...) -> Any | None: ...
    async def scalar(self, sql: str, params: Any = ...) -> Any: ...


# ---------------------------------------------------------------------- writes
async def upsert_message(
    tx: Any,
    row: dict[str, Any],
    *,
    replace_attachments: bool = True,
    replace_reactions: bool = True,
) -> None:
    """Insert or update a message, its attachments, reactions and FTS row."""
    await tx.execute(
        """INSERT INTO messages
             (id, scope_id, guild_id, channel_id, author_id, author_display, content,
              created_at, edited_at, deleted, reply_to_id, is_bot, is_bot_self,
              attachment_count, embed_text, sticker_names)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET
             content = excluded.content,
             edited_at = excluded.edited_at,
             deleted = excluded.deleted,
             author_display = excluded.author_display,
             attachment_count = excluded.attachment_count,
             embed_text = excluded.embed_text,
             sticker_names = excluded.sticker_names,
             reply_to_id = COALESCE(excluded.reply_to_id, messages.reply_to_id)""",
        (
            row["id"],
            row["scope_id"],
            row.get("guild_id"),
            row["channel_id"],
            row["author_id"],
            row.get("author_display"),
            row.get("content") or "",
            row["created_at"],
            row.get("edited_at"),
            int(row.get("deleted", 0)),
            row.get("reply_to_id"),
            int(row.get("is_bot", 0)),
            int(row.get("is_bot_self", 0)),
            int(row.get("attachment_count", 0)),
            row.get("embed_text"),
            row.get("sticker_names"),
        ),
    )

    message_id = int(row["id"])
    deleted = int(row.get("deleted", 0))

    # FTS is rebuilt for this row on every write.
    await tx.execute("DELETE FROM messages_fts WHERE rowid = ?", (message_id,))
    if not deleted:
        await tx.execute(
            """INSERT INTO messages_fts(rowid, content, author_names, channel_name, attachment_text)
               VALUES (?, ?, ?, ?, ?)""",
            (
                message_id,
                row.get("content") or "",
                row.get("author_names") or "",
                row.get("channel_name") or "",
                row.get("attachment_text") or "",
            ),
        )

    if replace_attachments:
        await tx.execute("DELETE FROM attachments WHERE message_id = ?", (message_id,))
        for att in row.get("attachments") or []:
            await tx.execute(
                """INSERT OR REPLACE INTO attachments
                     (id, message_id, scope_id, filename, content_type, size_bytes,
                      width, height, description, url)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    att["id"],
                    message_id,
                    row["scope_id"],
                    att.get("filename"),
                    att.get("content_type"),
                    att.get("size_bytes"),
                    att.get("width"),
                    att.get("height"),
                    att.get("description"),
                    att.get("url"),
                ),
            )
            fresh_url = att.get("fresh_url")
            if fresh_url:
                # External/embedded media may have a Discord proxy URL that is
                # directly fetchable; cache it like a refreshed attachment link.
                await tx.execute(
                    """INSERT INTO attachment_links(attachment_id, fresh_url, refreshed_at)
                       VALUES (?, ?, ?)
                       ON CONFLICT(attachment_id) DO UPDATE SET
                         fresh_url = excluded.fresh_url,
                         refreshed_at = excluded.refreshed_at""",
                    (att["id"], fresh_url, iso_utc(now_utc())),
                )

    if replace_reactions:
        await tx.execute("DELETE FROM message_reactions WHERE message_id = ?", (message_id,))
        reaction_total = 0
        for emoji, count in (row.get("reactions") or {}).items():
            reaction_total += int(count)
            await tx.execute(
                """INSERT OR REPLACE INTO message_reactions(message_id, scope_id, emoji, count)
                   VALUES (?, ?, ?, ?)""",
                (message_id, row["scope_id"], emoji, int(count)),
            )
        await tx.execute(
            "UPDATE messages SET reaction_count = ? WHERE id = ?",
            (reaction_total, message_id),
        )


async def soft_delete(ex: Executor, message_id: int, scope_id: str) -> bool:
    row = await ex.fetchone(
        "SELECT id FROM messages WHERE id = ? AND scope_id = ?", (message_id, scope_id)
    )
    if row is None:
        return False
    await ex.execute(
        "UPDATE messages SET deleted = 1 WHERE id = ? AND scope_id = ?", (message_id, scope_id)
    )
    await ex.execute("DELETE FROM messages_fts WHERE rowid = ?", (message_id,))
    return True


async def soft_delete_many(ex: Executor, ids: list[int], scope_id: str) -> int:
    count = 0
    for message_id in ids:
        if await soft_delete(ex, int(message_id), scope_id):
            count += 1
    return count


async def set_reactions(ex: Executor, message_id: int, scope_id: str, counts: dict[str, int]) -> None:
    await ex.execute("DELETE FROM message_reactions WHERE message_id = ?", (message_id,))
    total = 0
    for emoji, count in counts.items():
        total += int(count)
        await ex.execute(
            """INSERT OR REPLACE INTO message_reactions(message_id, scope_id, emoji, count)
               VALUES (?, ?, ?, ?)""",
            (message_id, scope_id, emoji, int(count)),
        )
    await ex.execute(
        "UPDATE messages SET reaction_count = ? WHERE id = ?", (total, message_id)
    )


async def set_attachment_fresh_url(
    ex: Executor, attachment_id: int, fresh_url: str
) -> None:
    """Cache a freshly signed CDN URL for an attachment (kept separately so a
    message re-crawl never discards it)."""
    await ex.execute(
        """INSERT INTO attachment_links(attachment_id, fresh_url, refreshed_at)
           VALUES (?, ?, ?)
           ON CONFLICT(attachment_id) DO UPDATE SET
             fresh_url = excluded.fresh_url,
             refreshed_at = excluded.refreshed_at""",
        (int(attachment_id), fresh_url, iso_utc(now_utc())),
    )


async def attachments_to_refresh(
    db: Executor,
    scope_id: str,
    *,
    limit: int = 10,
    images_only: bool = True,
    stale_after_hours: int = 12,
) -> list[Any]:
    """Attachments in a scope whose cached signed URL is missing or stale."""
    cutoff = iso_utc(now_utc() - timedelta(hours=max(1, stale_after_hours)))
    conditions = [
        "a.scope_id = ?",
        "m.scope_id = ?",
        "m.deleted = 0",
        "a.id > 0",
        "a.url IS NOT NULL",
        "a.url != ''",
        "(al.refreshed_at IS NULL OR al.refreshed_at < ?)",
    ]
    params: list[Any] = [scope_id, scope_id, cutoff]
    if images_only:
        conditions.append(IMAGE_ATTACHMENT_SQL)
    rows = await db.fetchall(
        f"""SELECT a.*, m.created_at, m.channel_id, m.author_display,
                   al.fresh_url, al.refreshed_at
            FROM attachments a
            JOIN messages m ON m.id = a.message_id
            LEFT JOIN attachment_links al ON al.attachment_id = a.id
            WHERE {' AND '.join(conditions)}
            ORDER BY COALESCE(al.refreshed_at, '') ASC, m.created_at ASC
            LIMIT ?""",
        (*params, max(1, min(int(limit or 10), 25))),
    )
    return rows


async def attachments_for_message(
    db: Executor,
    scope_id: str,
    message_id: int,
    *,
    images_only: bool = True,
) -> list[Any]:
    """Attachments on one message, with any cached fresh URL, for forced refresh."""
    conditions = [
        "a.scope_id = ?",
        "m.scope_id = ?",
        "a.message_id = ?",
        "m.deleted = 0",
        "a.url IS NOT NULL",
        "a.url != ''",
    ]
    params: list[Any] = [scope_id, scope_id, int(message_id)]
    if images_only:
        conditions.append(IMAGE_ATTACHMENT_SQL)
    return await db.fetchall(
        f"""SELECT a.*, m.created_at, m.channel_id, m.author_display,
                   al.fresh_url, al.refreshed_at
            FROM attachments a
            JOIN messages m ON m.id = a.message_id
            LEFT JOIN attachment_links al ON al.attachment_id = a.id
            WHERE {' AND '.join(conditions)}
            ORDER BY a.id ASC""",
        tuple(params),
    )


async def video_attachments_for_message(
    db: Executor, scope_id: str, message_id: int
) -> list[Any]:
    """Video attachments/embed videos on one message, with any cached fresh URL."""
    return await db.fetchall(
        f"""SELECT a.*, m.created_at, m.channel_id, m.author_display,
                   al.fresh_url, al.refreshed_at
            FROM attachments a
            JOIN messages m ON m.id = a.message_id
            LEFT JOIN attachment_links al ON al.attachment_id = a.id
            WHERE a.scope_id = ? AND m.scope_id = ? AND a.message_id = ?
              AND m.deleted = 0 AND a.url IS NOT NULL AND a.url != ''
              AND {VIDEO_ATTACHMENT_SQL}
            ORDER BY a.id ASC""",
        (scope_id, scope_id, int(message_id)),
    )


async def latest_video_attachment(
    db: Executor, scope_id: str, *, channel_id: int | None = None
) -> Any | None:
    """Most recent video attachment/embed video in a scope (optionally one channel)."""
    conditions = [
        "a.scope_id = ?",
        "m.scope_id = ?",
        "m.deleted = 0",
        "m.is_bot_self = 0",
        VIDEO_ATTACHMENT_SQL,
        "a.url IS NOT NULL",
        "a.url != ''",
    ]
    params: list[Any] = [scope_id, scope_id]
    if channel_id:
        conditions.append("m.channel_id = ?")
        params.append(int(channel_id))
    rows = await db.fetchall(
        f"""SELECT a.*, m.created_at, m.channel_id, m.author_id, m.author_display,
                   al.fresh_url, al.refreshed_at
            FROM attachments a
            JOIN messages m ON m.id = a.message_id
            LEFT JOIN attachment_links al ON al.attachment_id = a.id
            WHERE {' AND '.join(conditions)}
            ORDER BY m.created_at DESC, a.id DESC
            LIMIT 1""",
        tuple(params),
    )
    return rows[0] if rows else None


async def image_attachments(
    db: Executor,
    scope_id: str,
    *,
    author_ids: list[int] | None = None,
    channel_ids: list[int] | None = None,
    after: str | None = None,
    before: str | None = None,
    message_ids: list[int] | None = None,
    exclude_ids: list[int] | None = None,
    order: str = "newest",
    limit: int = 12,
) -> list[Any]:
    """Image attachments in a scope, with deterministic or random ordering.

    ``order`` is ``newest``, ``oldest`` or ``random``. Exclusions are applied in
    SQL so a random roll samples uniformly over the remaining distinct images.
    """
    if message_ids is not None and not message_ids:
        return []

    conditions = [
        "a.scope_id = ?",
        "m.scope_id = ?",
        "m.deleted = 0",
        "m.is_bot_self = 0",
        IMAGE_ATTACHMENT_SQL,
        "a.url IS NOT NULL",
        "a.url != ''",
    ]
    params: list[Any] = [scope_id, scope_id]
    if author_ids:
        conditions.append(f"m.author_id IN ({','.join('?' for _ in author_ids)})")
        params.extend(int(a) for a in author_ids)
    if channel_ids:
        conditions.append(f"m.channel_id IN ({','.join('?' for _ in channel_ids)})")
        params.extend(int(c) for c in channel_ids)
    if after:
        conditions.append("m.created_at >= ?")
        params.append(after)
    if before:
        conditions.append("m.created_at < ?")
        params.append(before)
    if message_ids:
        conditions.append(f"a.message_id IN ({','.join('?' for _ in message_ids)})")
        params.extend(int(m) for m in message_ids)
    if exclude_ids:
        # TTL-pruned history is small; cap anyway to stay well under SQLite limits.
        excluded = [int(a) for a in exclude_ids][:200]
        conditions.append(f"a.id NOT IN ({','.join('?' for _ in excluded)})")
        params.extend(excluded)

    order_sql = {
        "newest": "m.created_at DESC, a.id DESC",
        "oldest": "m.created_at ASC, a.id ASC",
        "random": "RANDOM()",
    }.get(order, "m.created_at DESC, a.id DESC")

    return await db.fetchall(
        f"""SELECT a.*, m.created_at, m.channel_id, m.author_display,
                   al.fresh_url, al.refreshed_at
            FROM attachments a
            JOIN messages m ON m.id = a.message_id
            LEFT JOIN attachment_links al ON al.attachment_id = a.id
            WHERE {' AND '.join(conditions)}
            ORDER BY {order_sql} LIMIT ?""",
        (*params, max(1, min(int(limit or 12), 50))),
    )


# ----------------------------------------------------------------------- reads
MESSAGE_COLUMNS = (
    "m.id, m.scope_id, m.guild_id, m.channel_id, m.author_id, m.author_display, "
    "m.content, m.created_at, m.edited_at, m.deleted, m.reply_to_id, m.is_bot, "
    "m.is_bot_self, m.attachment_count, m.embed_text, m.sticker_names, m.reaction_count"
)


async def get_message(db: Executor, scope_id: str, message_id: int) -> Any | None:
    return await db.fetchone(
        "SELECT * FROM messages WHERE id = ? AND scope_id = ?", (message_id, scope_id)
    )


async def get_messages_map(db: Executor, scope_id: str, ids: list[int]) -> dict[int, Any]:
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    rows = await db.fetchall(
        f"SELECT * FROM messages WHERE scope_id = ? AND id IN ({placeholders})",
        (scope_id, *ids),
    )
    return {int(r["id"]): r for r in rows}


def fts_match_expression(query: str) -> str:
    """Turn free text into a safe FTS5 MATCH expression (OR of prefix terms)."""
    tokens = [t.lower() for t in _TOKEN_RE.findall(query or "")]
    tokens = [t for t in tokens if t not in _FTS_OPERATORS]
    return " OR ".join(f'"{t}"*' for t in tokens)


def _like_terms(query: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(query or "") if t not in _FTS_OPERATORS]


def _filter_conditions(
    *,
    scope_id: str,
    author_ids: list[int] | None,
    channel_ids: list[int] | None,
    after: str | None,
    before: str | None,
    has_attachments: bool,
    include_bots: bool,
) -> tuple[list[str], list[Any]]:
    conditions = ["m.scope_id = ?", "m.deleted = 0"]
    params: list[Any] = [scope_id]
    if author_ids:
        conditions.append(f"m.author_id IN ({','.join('?' for _ in author_ids)})")
        params.extend(int(a) for a in author_ids)
    if channel_ids:
        conditions.append(f"m.channel_id IN ({','.join('?' for _ in channel_ids)})")
        params.extend(int(c) for c in channel_ids)
    if after:
        conditions.append("m.created_at >= ?")
        params.append(after)
    if before:
        conditions.append("m.created_at < ?")
        params.append(before)
    if has_attachments:
        conditions.append("m.attachment_count > 0")
    if not include_bots:
        conditions.append("m.is_bot = 0")
    return conditions, params


async def search_messages(
    db: Executor,
    scope_id: str,
    *,
    query: str | None = None,
    author_ids: list[int] | None = None,
    channel_ids: list[int] | None = None,
    after: str | None = None,
    before: str | None = None,
    has_attachments: bool = False,
    include_bots: bool = False,
    sort: str = "relevance",
    limit: int = 25,
) -> dict[str, Any]:
    """FTS search (with LIKE fallback), always constrained to ``scope_id``."""
    limit = max(1, min(int(limit or 25), 50))
    conditions, params = _filter_conditions(
        scope_id=scope_id,
        author_ids=author_ids,
        channel_ids=channel_ids,
        after=after,
        before=before,
        has_attachments=has_attachments,
        include_bots=include_bots,
    )

    fts = fts_match_expression(query or "")
    source: str
    if fts:
        # CROSS JOIN forces SQLite to drive from the FTS match and look up
        # messages by rowid. Without it, the planner can scan every message in
        # the scope and probe FTS for each one, which is catastrophically slow.
        source = "messages_fts CROSS JOIN messages m ON m.id = messages_fts.rowid"
        conditions.insert(0, "messages_fts MATCH ?")
        params.insert(0, fts)
    else:
        source = "messages m"
        terms = _like_terms(query or "")
        if terms:
            like_clause = " OR ".join("m.content LIKE ? ESCAPE '\\'" for _ in terms)
            conditions.append(f"({like_clause})")
            params.extend(f"%{_escape_like(t)}%" for t in terms)

    where = " WHERE " + " AND ".join(conditions)
    if fts and sort == "relevance":
        order = " ORDER BY bm25(messages_fts), m.created_at DESC"
    elif sort == "oldest":
        order = " ORDER BY m.created_at ASC"
    else:
        order = " ORDER BY m.created_at DESC"

    sql = f"SELECT {MESSAGE_COLUMNS} {_from(source)}{where}{order} LIMIT ?"
    try:
        rows = await db.fetchall(sql, (*params, limit + 1))
    except Exception:  # noqa: BLE001 - malformed FTS should not break the bot
        rows = []

    truncated = len(rows) > limit
    rows = rows[:limit]

    if not rows and query:
        # FTS may miss short tokens/typos; LIKE is cheap at this data size.
        return await _like_search(
            db,
            scope_id=scope_id,
            query=query,
            author_ids=author_ids,
            channel_ids=channel_ids,
            after=after,
            before=before,
            has_attachments=has_attachments,
            include_bots=include_bots,
            sort=sort,
            limit=limit,
        )

    total = await db.scalar(f"SELECT COUNT(*) {_from(source)}{where}", tuple(params))
    return {"rows": rows, "total": int(total or 0), "truncated": truncated}


async def _like_search(
    db: Executor,
    *,
    scope_id: str,
    query: str,
    author_ids: list[int] | None,
    channel_ids: list[int] | None,
    after: str | None,
    before: str | None,
    has_attachments: bool,
    include_bots: bool,
    sort: str,
    limit: int,
) -> dict[str, Any]:
    conditions, params = _filter_conditions(
        scope_id=scope_id,
        author_ids=author_ids,
        channel_ids=channel_ids,
        after=after,
        before=before,
        has_attachments=has_attachments,
        include_bots=include_bots,
    )
    terms = _like_terms(query) or [query.strip()]
    term_clause = " OR ".join("m.content LIKE ? ESCAPE '\\'" for _ in terms)
    conditions.append(f"({term_clause})")
    params.extend(f"%{_escape_like(t)}%" for t in terms)
    where = " WHERE " + " AND ".join(conditions)
    order = " ORDER BY m.created_at ASC" if sort == "oldest" else " ORDER BY m.created_at DESC"
    rows = await db.fetchall(
        f"SELECT {MESSAGE_COLUMNS} FROM messages m{where}{order} LIMIT ?",
        (*params, limit + 1),
    )
    truncated = len(rows) > limit
    total = await db.scalar(f"SELECT COUNT(*) FROM messages m{where}", tuple(params))
    return {"rows": rows[:limit], "total": int(total or 0), "truncated": truncated}


async def popular_messages(
    db: Executor,
    scope_id: str,
    *,
    min_reactions: int = 1,
    after: str | None = None,
    before: str | None = None,
    channel_ids: list[int] | None = None,
    author_ids: list[int] | None = None,
    include_bots: bool = False,
    limit: int = 25,
) -> dict[str, Any]:
    """Messages ranked by total reactions (the "highlights" look-back)."""
    limit = max(1, min(int(limit or 25), 50))
    conditions, params = _filter_conditions(
        scope_id=scope_id,
        author_ids=author_ids,
        channel_ids=channel_ids,
        after=after,
        before=before,
        has_attachments=False,
        include_bots=include_bots,
    )
    conditions.append("m.reaction_count >= ?")
    params.append(max(0, int(min_reactions or 0)))
    where = " WHERE " + " AND ".join(conditions)
    total = await db.scalar(f"SELECT COUNT(*) FROM messages m{where}", tuple(params))
    rows = await db.fetchall(
        f"""SELECT {MESSAGE_COLUMNS} FROM messages m{where}
            ORDER BY m.reaction_count DESC, m.created_at DESC LIMIT ?""",
        (*params, limit + 1),
    )
    truncated = len(rows) > limit
    return {"rows": rows[:limit], "total": int(total or 0), "truncated": truncated}


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _from(source: str) -> str:
    return f" FROM {source}"


async def get_context(
    db: Executor, scope_id: str, message_id: int, before: int = 8, after: int = 8
) -> list[Any] | None:
    """Return the target message plus surrounding messages in the same channel."""
    target = await get_message(db, scope_id, message_id)
    if target is None:
        return None
    before = max(0, min(int(before or 0), 20))
    after = max(0, min(int(after or 0), 20))

    prior = await db.fetchall(
        f"""SELECT {MESSAGE_COLUMNS} FROM messages m
            WHERE m.scope_id = ? AND m.channel_id = ? AND m.deleted = 0
              AND (m.created_at < ? OR (m.created_at = ? AND m.id < ?))
            ORDER BY m.created_at DESC, m.id DESC LIMIT ?""",
        (scope_id, target["channel_id"], target["created_at"], target["created_at"],
         message_id, before),
    )
    following = await db.fetchall(
        f"""SELECT {MESSAGE_COLUMNS} FROM messages m
            WHERE m.scope_id = ? AND m.channel_id = ? AND m.deleted = 0
              AND (m.created_at > ? OR (m.created_at = ? AND m.id > ?))
            ORDER BY m.created_at ASC, m.id ASC LIMIT ?""",
        (scope_id, target["channel_id"], target["created_at"], target["created_at"],
         message_id, after),
    )
    return [*reversed(prior), target, *following]


async def get_messages_in_range(
    db: Executor,
    scope_id: str,
    *,
    after: str,
    before: str,
    channel_ids: list[int] | None = None,
    author_ids: list[int] | None = None,
    limit: int = 300,
) -> dict[str, Any]:
    limit = max(1, min(int(limit or 300), 400))
    conditions, params = _filter_conditions(
        scope_id=scope_id,
        author_ids=author_ids,
        channel_ids=channel_ids,
        after=after,
        before=before,
        has_attachments=False,
        include_bots=False,
    )
    where = " WHERE " + " AND ".join(conditions)
    total = await db.scalar(f"SELECT COUNT(*) FROM messages m{where}", tuple(params))
    rows = await db.fetchall(
        f"""SELECT {MESSAGE_COLUMNS} FROM messages m{where}
            ORDER BY m.created_at ASC, m.id ASC LIMIT ?""",
        (*params, limit),
    )
    return {"rows": rows, "total": int(total or 0), "truncated": int(total or 0) > len(rows)}


async def search_attachments(
    db: Executor,
    scope_id: str,
    *,
    filename_query: str | None = None,
    content_type: str | None = None,
    author_ids: list[int] | None = None,
    after: str | None = None,
    before: str | None = None,
    limit: int = 25,
) -> dict[str, Any]:
    limit = max(1, min(int(limit or 25), 25))
    conditions = ["a.scope_id = ?", "m.scope_id = ?", "m.deleted = 0"]
    params: list[Any] = [scope_id, scope_id]
    if filename_query:
        conditions.append("LOWER(a.filename) LIKE ? ESCAPE '\\'")
        params.append(f"%{_escape_like(filename_query.lower())}%")
    if content_type:
        conditions.append("a.content_type LIKE ?")
        params.append(f"{content_type}%")
    if author_ids:
        conditions.append(f"m.author_id IN ({','.join('?' for _ in author_ids)})")
        params.extend(int(a) for a in author_ids)
    if after:
        conditions.append("m.created_at >= ?")
        params.append(after)
    if before:
        conditions.append("m.created_at < ?")
        params.append(before)
    where = " WHERE " + " AND ".join(conditions)
    total = await db.scalar(
        f"SELECT COUNT(*) FROM attachments a JOIN messages m ON m.id = a.message_id{where}",
        tuple(params),
    )
    rows = await db.fetchall(
        f"""SELECT a.*, m.author_display, m.created_at, m.channel_id,
                   al.fresh_url, al.refreshed_at
            FROM attachments a
            JOIN messages m ON m.id = a.message_id
            LEFT JOIN attachment_links al ON al.attachment_id = a.id{where}
            ORDER BY m.created_at DESC LIMIT ?""",
        (*params, limit),
    )
    return {"rows": rows, "total": int(total or 0), "truncated": int(total or 0) > len(rows)}


async def fetch_for_stats(
    db: Executor,
    scope_id: str,
    *,
    after: str | None = None,
    before: str | None = None,
    author_ids: list[int] | None = None,
    channel_ids: list[int] | None = None,
    query: str | None = None,
) -> list[Any]:
    conditions, params = _filter_conditions(
        scope_id=scope_id,
        author_ids=author_ids,
        channel_ids=channel_ids,
        after=after,
        before=before,
        has_attachments=False,
        include_bots=False,
    )
    source = "messages m"
    fts = fts_match_expression(query or "")
    if fts:
        # Force the FTS-driven join order (see search_messages).
        source = "messages_fts CROSS JOIN messages m ON m.id = messages_fts.rowid"
        conditions.insert(0, "messages_fts MATCH ?")
        params.insert(0, fts)
    elif query:
        terms = _like_terms(query)
        clause = " OR ".join("m.content LIKE ? ESCAPE '\\'" for _ in terms) or "1=0"
        conditions.append(f"({clause})")
        params.extend(f"%{_escape_like(t)}%" for t in terms)
    where = " WHERE " + " AND ".join(conditions)
    return await db.fetchall(
        f"""SELECT m.created_at, m.author_id, m.author_display, m.channel_id
            FROM {source}{where}""",
        tuple(params),
    )


async def list_channels_with_counts(db: Executor, scope_id: str) -> list[Any]:
    return await db.fetchall(
        """SELECT c.id, c.name, c.type, c.parent_id, c.is_archived,
                  COUNT(m.id) AS message_count,
                  MIN(m.created_at) AS first_at, MAX(m.created_at) AS last_at
           FROM channels c
           LEFT JOIN messages m ON m.channel_id = c.id AND m.deleted = 0
           WHERE c.scope_id = ?
           GROUP BY c.id
           ORDER BY message_count DESC, c.name COLLATE NOCASE""",
        (scope_id,),
    )


async def recent_scope_messages(db: Executor, scope_id: str, limit: int = 30) -> list[Any]:
    return await db.fetchall(
        f"""SELECT {MESSAGE_COLUMNS} FROM messages m
            WHERE m.scope_id = ? AND m.deleted = 0
            ORDER BY m.created_at DESC, m.id DESC LIMIT ?""",
        (scope_id, max(1, limit)),
    )


async def recent_channel_messages(
    db: Executor, scope_id: str, channel_id: int, limit: int = 15
) -> list[Any]:
    return await db.fetchall(
        f"""SELECT {MESSAGE_COLUMNS} FROM messages m
            WHERE m.scope_id = ? AND m.channel_id = ? AND m.deleted = 0
            ORDER BY m.created_at DESC, m.id DESC LIMIT ?""",
        (scope_id, channel_id, max(1, limit)),
    )


async def reply_chain(db: Executor, scope_id: str, message_id: int, limit: int = 10) -> list[Any]:
    chain: list[Any] = []
    current = await get_message(db, scope_id, message_id)
    seen: set[int] = set()
    while current is not None and len(chain) < limit:
        chain.append(current)
        parent_id = current["reply_to_id"]
        if not parent_id or int(parent_id) in seen:
            break
        seen.add(int(parent_id))
        current = await get_message(db, scope_id, int(parent_id))
    chain.reverse()
    return chain


async def messages_for_day(
    db: Executor,
    scope_id: str,
    channel_id: int | None,
    start_iso: str,
    end_iso: str,
    limit: int = 500,
) -> list[Any]:
    conditions = ["m.scope_id = ?", "m.deleted = 0", "m.created_at >= ?", "m.created_at < ?"]
    params: list[Any] = [scope_id, start_iso, end_iso]
    if channel_id is not None:
        conditions.append("m.channel_id = ?")
        params.append(channel_id)
    where = " WHERE " + " AND ".join(conditions)
    return await db.fetchall(
        f"""SELECT {MESSAGE_COLUMNS} FROM messages m{where}
            ORDER BY m.created_at ASC, m.id ASC LIMIT ?""",
        (*params, limit),
    )


async def earliest_message_at(db: Executor, scope_id: str, channel_id: int | None = None) -> str | None:
    if channel_id is None:
        value = await db.scalar(
            "SELECT MIN(created_at) FROM messages WHERE scope_id = ? AND deleted = 0",
            (scope_id,),
        )
    else:
        value = await db.scalar(
            """SELECT MIN(created_at) FROM messages
               WHERE scope_id = ? AND channel_id = ? AND deleted = 0""",
            (scope_id, channel_id),
        )
    return value

