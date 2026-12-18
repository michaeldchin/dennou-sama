"""Repository for image tags and image popularity ("the classics").

The bot cannot see images, so tags are the search index for memes: users (or the
model, on request) attach keywords to an attachment id, and recall then matches
those keywords. Popularity is derived from how often the same file was posted
(same canonical CDN URL) plus tag count and how often the bot has sent it.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from ..timeutil import now_iso
from .repo_messages import IMAGE_ATTACHMENT_SQL

MAX_TAG_LEN = 32
MAX_TAGS_PER_CALL = 10

_SPLIT_RE = re.compile(r"[,\s]+")
_INVALID_RE = re.compile(r"[^\w\-+#.]", re.UNICODE)


class Executor(Protocol):
    async def execute(self, sql: str, params: Any = ...) -> Any: ...
    async def fetchall(self, sql: str, params: Any = ...) -> list[Any]: ...
    async def fetchone(self, sql: str, params: Any = ...) -> Any | None: ...


def normalise_tags(raw: Any) -> list[str]:
    """Split user input into clean, de-duplicated, lowercase tags."""
    if raw is None:
        return []
    parts: list[str] = []
    if isinstance(raw, str):
        parts = _SPLIT_RE.split(raw)
    else:
        for item in raw:
            parts.extend(_SPLIT_RE.split(str(item)))

    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        tag = _INVALID_RE.sub("", part.strip().lstrip("#").lower())
        tag = tag.strip("-._")
        if not tag:
            continue
        tag = tag[:MAX_TAG_LEN]
        if tag in seen:
            continue
        seen.add(tag)
        out.append(tag)
        if len(out) >= MAX_TAGS_PER_CALL:
            break
    return out


# ----------------------------------------------------------------------- tags
async def add_tag(
    ex: Executor,
    *,
    scope_id: str,
    attachment_id: int,
    tag: str,
    created_by: int | None,
) -> bool:
    """Add one tag; returns False when it was already there."""
    cursor = await ex.execute(
        """INSERT OR IGNORE INTO image_tags(scope_id, attachment_id, tag, created_by, created_at)
           VALUES (?, ?, ?, ?, ?)""",
        (scope_id, int(attachment_id), tag, created_by, now_iso()),
    )
    return bool(getattr(cursor, "rowcount", 0))


async def remove_tag(
    ex: Executor,
    *,
    scope_id: str,
    attachment_id: int,
    tag: str,
) -> bool:
    """Remove one tag; any member of the scope may modify tags."""
    cursor = await ex.execute(
        "DELETE FROM image_tags WHERE scope_id = ? AND attachment_id = ? AND tag = ?",
        (scope_id, int(attachment_id), tag),
    )
    return bool(getattr(cursor, "rowcount", 0))


async def tags_for_attachment(
    db: Executor, scope_id: str, attachment_id: int
) -> list[str]:
    rows = await db.fetchall(
        """SELECT tag FROM image_tags
           WHERE scope_id = ? AND attachment_id = ? ORDER BY tag""",
        (scope_id, int(attachment_id)),
    )
    return [row["tag"] for row in rows]


# -------------------------------------------------------------- descriptions
async def cached_description(
    db: Executor,
    scope_id: str,
    *,
    attachment_id: int,
    url: str | None = None,
) -> Any | None:
    """Return a cached vision description for an attachment (or its URL)."""
    row = await db.fetchone(
        """SELECT attachment_id, url, description, tags, model, created_at
           FROM image_descriptions
           WHERE scope_id = ? AND attachment_id = ?""",
        (scope_id, int(attachment_id)),
    )
    if row is not None:
        return row
    if url:
        return await db.fetchone(
            """SELECT attachment_id, url, description, tags, model, created_at
               FROM image_descriptions
               WHERE scope_id = ? AND url = ?
               ORDER BY created_at DESC LIMIT 1""",
            (scope_id, url),
        )
    return None


async def save_description(
    ex: Executor,
    *,
    scope_id: str,
    attachment_id: int,
    url: str | None,
    description: str,
    tags: list[str] | None = None,
    model: str | None = None,
) -> None:
    await ex.execute(
        """INSERT INTO image_descriptions
             (scope_id, attachment_id, url, description, tags, model, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(scope_id, attachment_id) DO UPDATE SET
             url = excluded.url,
             description = excluded.description,
             tags = excluded.tags,
             model = excluded.model,
             created_at = excluded.created_at""",
        (
            scope_id,
            int(attachment_id),
            url,
            description,
            json.dumps(tags or []),
            model,
            now_iso(),
        ),
    )


def description_tags(row: Any) -> list[str]:
    """Parse the stored suggested tags for a cached description row."""
    try:
        raw = row["tags"]
    except (KeyError, IndexError, TypeError):
        return []
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return normalise_tags(str(raw))
    if isinstance(parsed, list):
        return [str(tag) for tag in parsed][:MAX_TAGS_PER_CALL]
    return normalise_tags(str(parsed))


async def tags_for_attachments(
    db: Executor, scope_id: str, attachment_ids: list[int]
) -> dict[int, list[str]]:
    if not attachment_ids:
        return {}
    ids = [int(a) for a in attachment_ids][:200]
    rows = await db.fetchall(
        f"""SELECT attachment_id, tag FROM image_tags
            WHERE scope_id = ? AND attachment_id IN ({','.join('?' for _ in ids)})
            ORDER BY tag""",
        (scope_id, *ids),
    )
    out: dict[int, list[str]] = {}
    for row in rows:
        out.setdefault(int(row["attachment_id"]), []).append(row["tag"])
    return out


# ------------------------------------------------------------------ popularity
async def record_recalls(
    ex: Executor, scope_id: str, attachment_ids: list[int]
) -> None:
    stamp = now_iso()
    for attachment_id in attachment_ids:
        await ex.execute(
            """INSERT INTO image_recalls(scope_id, attachment_id, recalls, last_recalled_at)
               VALUES (?, ?, 1, ?)
               ON CONFLICT(scope_id, attachment_id) DO UPDATE SET
                 recalls = image_recalls.recalls + 1,
                 last_recalled_at = excluded.last_recalled_at""",
            (scope_id, int(attachment_id), stamp),
        )


def popularity_score(row: Any) -> int:
    """Reposts matter most, then tags, then how often the bot sent it back."""
    try:
        tags = int(row["tag_count"] or 0)
    except (KeyError, IndexError, TypeError):
        tags = 0
    try:
        recalls = int(row["recalls"] or 0)
    except (KeyError, IndexError, TypeError):
        recalls = 0
    return int(row["reposts"] or 1) * 2 + tags + recalls


async def popular_images(
    db: Executor,
    scope_id: str,
    *,
    channel_ids: list[int] | None = None,
    limit: int = 12,
) -> list[Any]:
    """Images ranked by how often they are referenced (reposted, tagged, recalled)."""
    limit = max(1, min(int(limit or 12), 50))
    params: list[Any] = [scope_id, scope_id]
    channel_clause = ""
    if channel_ids:
        ids = [int(c) for c in channel_ids][:10]
        channel_clause = f" AND m.channel_id IN ({','.join('?' for _ in ids)})"
        params.extend(ids)

    rows = await db.fetchall(
        f"""WITH ranked AS (
                SELECT a.id, a.message_id, a.url, a.filename, a.content_type,
                       a.size_bytes, a.width, a.height, a.description,
                       m.created_at, m.channel_id, m.author_id, m.author_display,
                       al.fresh_url, al.refreshed_at,
                       COUNT(*) OVER (PARTITION BY a.url) AS reposts,
                       ROW_NUMBER() OVER (
                           PARTITION BY a.url ORDER BY m.created_at DESC, a.id DESC
                       ) AS rn
                FROM attachments a
                JOIN messages m ON m.id = a.message_id
                LEFT JOIN attachment_links al ON al.attachment_id = a.id
                WHERE a.scope_id = ? AND m.scope_id = ?
                  AND m.deleted = 0 AND m.is_bot_self = 0
                  AND a.url IS NOT NULL AND a.url != ''
                  AND {IMAGE_ATTACHMENT_SQL}{channel_clause}
            )
            SELECT r.*,
                   (SELECT COUNT(*) FROM image_tags t
                     WHERE t.scope_id = ? AND t.attachment_id = r.id
                   ) AS tag_count,
                   COALESCE((SELECT ir.recalls FROM image_recalls ir
                              WHERE ir.scope_id = ? AND ir.attachment_id = r.id), 0) AS recalls
            FROM ranked r
            WHERE r.rn = 1
            ORDER BY r.reposts DESC, r.created_at DESC
            LIMIT ?""",
        (*params, scope_id, scope_id, max(limit * 3, 12)),
    )
    ordered = sorted(
        rows,
        key=lambda row: (popularity_score(row), row["created_at"], row["id"]),
        reverse=True,
    )
    return ordered[:limit]


# --------------------------------------------------------------- tag searching
async def search_tagged(
    db: Executor,
    scope_id: str,
    terms: list[str],
    *,
    limit: int = 25,
    require_all: bool = False,
) -> list[Any]:
    """Image attachments whose tags match ``terms`` (best matches first).

    With ``require_all`` every term must match at least one tag on the image;
    otherwise any term matches. Rows include popularity metrics (``reposts``,
    ``tag_count``, ``recalls``) for weighted sampling.
    """
    terms = [t for t in terms if t][:6]
    if not terms:
        return []
    limit = max(1, min(int(limit or 25), 100))
    like_params = [f"%{_escape_like(term)}%" for term in terms]
    match_any = " OR ".join("t.tag LIKE ? ESCAPE '\\'" for _ in terms)
    term_hits = ",\n                   ".join(
        f"SUM(CASE WHEN t.tag LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END) AS term_{i}_hits"
        for i in range(len(terms))
    )
    require_clause = ""
    if require_all:
        require_clause = " AND " + " AND ".join(
            f"ts.term_{i}_hits > 0" for i in range(len(terms))
        )
    params: list[Any] = [
        *like_params,
        scope_id,
        *like_params,
        scope_id,
        scope_id,
        scope_id,
        scope_id,
        limit,
    ]
    return await db.fetchall(
        f"""WITH tag_stats AS (
                SELECT t.attachment_id,
                       COUNT(DISTINCT t.tag) AS tag_matches,
                       {term_hits}
                FROM image_tags t
                WHERE t.scope_id = ? AND ({match_any})
                GROUP BY t.attachment_id
            ),
            url_counts AS (
                SELECT a2.url, COUNT(*) AS reposts
                FROM attachments a2
                JOIN messages m2 ON m2.id = a2.message_id
                WHERE a2.scope_id = ? AND m2.scope_id = ?
                  AND m2.deleted = 0 AND m2.is_bot_self = 0
                  AND a2.url IS NOT NULL AND a2.url != ''
                GROUP BY a2.url
            )
            SELECT a.*, m.created_at, m.channel_id, m.author_id, m.author_display,
                   al.fresh_url, al.refreshed_at,
                   ts.tag_matches,
                   COALESCE(uc.reposts, 1) AS reposts,
                   (SELECT COUNT(*) FROM image_tags t2
                     WHERE t2.scope_id = a.scope_id AND t2.attachment_id = a.id
                   ) AS tag_count,
                   COALESCE(ir.recalls, 0) AS recalls
            FROM tag_stats ts
            JOIN attachments a ON a.id = ts.attachment_id
            JOIN messages m ON m.id = a.message_id
            LEFT JOIN attachment_links al ON al.attachment_id = a.id
            LEFT JOIN image_recalls ir
              ON ir.scope_id = a.scope_id AND ir.attachment_id = a.id
            LEFT JOIN url_counts uc ON uc.url = a.url
            WHERE a.scope_id = ? AND m.scope_id = ?
              AND m.deleted = 0 AND m.is_bot_self = 0{require_clause}
            ORDER BY ts.tag_matches DESC, m.created_at DESC
            LIMIT ?""",
        tuple(params),
    )


# ------------------------------------------------------------- target lookups
async def attachment_by_id(
    db: Executor, scope_id: str, attachment_id: int
) -> Any | None:
    rows = await db.fetchall(
        f"""SELECT a.*, m.created_at, m.channel_id, m.author_id, m.author_display,
                   al.fresh_url, al.refreshed_at
            FROM attachments a
            JOIN messages m ON m.id = a.message_id
            LEFT JOIN attachment_links al ON al.attachment_id = a.id
            WHERE a.scope_id = ? AND m.scope_id = ? AND m.deleted = 0
              AND a.id = ? AND {IMAGE_ATTACHMENT_SQL}
            LIMIT 1""",
        (scope_id, scope_id, int(attachment_id)),
    )
    return rows[0] if rows else None


async def latest_image(
    db: Executor, scope_id: str, *, channel_id: int | None = None
) -> Any | None:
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


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
