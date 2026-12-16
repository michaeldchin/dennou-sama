"""Recall images from history and tag them so they can be found again."""

from __future__ import annotations

import random
from typing import Any

from ...db import repo_images, repo_messages
from ...link_refresh import MAX_TOTAL_IMAGE_BYTES, fetch_image_bytes, safe_image_filename
from ...timeutil import local_str
from .common import clamp_limit, to_utc_iso
from .registry import Tool, ToolRegistry, integer, object_schema, string, string_array

MAX_IMAGES_PER_REPLY = 3
MAX_BARE_TAG_WORDS = 5
SORT_MODES = {"relevance", "newest", "oldest", "random", "popular", "weighted"}


def register(registry: ToolRegistry) -> None:
    registry.register(
        Tool(
            name="recall_image",
            description=(
                "Find an image/meme/screenshot in this scope's history and attach the ACTUAL "
                "image file(s) to your reply (Discord re-upload, not a link). Use this whenever "
                "the user asks to see or recall an image. It searches by keywords, author, "
                "channel, date, or a specific message id, refreshes expired CDN links, and "
                "stages up to 3 images. For random/lucky-dip requests omit query and message_id "
                "(or pass sort=random): it samples distinct images and avoids recent rolls. "
                "After calling it, write no text at all: the images are the whole reply "
                "and the server strips any text you add. Never print raw CDN URLs. Call "
                "it at most ONCE per reply; pass count if the user asked for several "
                "images."
            ),
            parameters=object_schema(
                {
                    "query": string(
                        "Keywords to find the image (tags, message text or filename), "
                        "e.g. 'dog meme'."
                    ),
                    "tags": string_array(
                        "Tags saved on the image (see image_tag). Tried before free text."
                    ),
                    "author_ids": string_array("Only images posted by these user ids.", "integer"),
                    "channel_ids": string_array("Only images in these channel ids.", "integer"),
                    "after": string("Only images at/after this ISO-8601 datetime."),
                    "before": string("Only images before this ISO-8601 datetime."),
                    "message_id": integer("Image(s) on this exact message id."),
                    "count": integer("How many images to attach (1-3, default 1).", 1, 3),
                    "sort": string(
                        "Ordering: relevance (default with a query), newest, oldest, "
                        "popular (the images people reference most often), random "
                        "(default without a query; samples distinct images, avoids "
                        "recent rolls, and ignores message_id), or weighted (random "
                        "pick weighted toward higher-popularity images; best with tags).",
                        enum=[
                            "relevance",
                            "newest",
                            "oldest",
                            "popular",
                            "random",
                            "weighted",
                        ],
                    ),
                }
            ),
            handler=recall_image,
        )
    )
    registry.register(
        Tool(
            name="image_tag",
            description=(
                "Attach searchable tags to an image so it can be found again later. You "
                "cannot see images, so tags are how memes become searchable. Use when the "
                "user says 'tag this', 'save this as X' or describes what an image is. "
                "Defaults to the most recent image in the current channel."
            ),
            parameters=object_schema(
                {
                    "tags": string(
                        "1-10 lowercase keywords, comma or space separated, e.g. "
                        "'dog, funny, reaction'."
                    ),
                    "message_id": integer(
                        "Message containing the image (default: the latest image in this "
                        "channel)."
                    ),
                    "attachment_id": integer("Exact attachment id, if known."),
                },
                required=["tags"],
            ),
            handler=image_tag,
        )
    )
    registry.register(
        Tool(
            name="image_untag",
            description=(
                "Remove tags from an image. Only the person who added a tag (or the owner) "
                "may remove it."
            ),
            parameters=object_schema(
                {
                    "tags": string("Tags to remove, comma or space separated."),
                    "message_id": integer(
                        "Message containing the image (default: the latest image in this "
                        "channel)."
                    ),
                    "attachment_id": integer("Exact attachment id, if known."),
                },
                required=["tags"],
            ),
            handler=image_untag,
        )
    )


async def recall_bare_tag(ctx: Any, text: str) -> dict[str, Any] | None:
    """If ``text`` is a bare tag/phrase matching saved tags, stage one image.

    Returns ``None`` when the text does not look like a tag command or matches no
    saved tag, so the caller can fall back to normal chat.
    """
    terms = bare_tag_terms(text)
    if terms is None:
        return None
    matches = await repo_images.search_tagged(
        ctx.db, ctx.scope_id, terms, limit=1, require_all=True
    )
    if not matches:
        return None
    return await recall_images(ctx, tags=terms, sort="weighted", count=1)


def bare_tag_terms(text: str) -> list[str] | None:
    """Return normalized terms if ``text`` looks like a bare tag command."""
    cleaned = (text or "").strip()
    if not cleaned or len(cleaned) > 80:
        return None
    words = cleaned.split()
    if not (1 <= len(words) <= MAX_BARE_TAG_WORDS):
        return None
    if any(ch in cleaned for ch in "\n\r<>@`()[]{}:;"):
        return None
    terms = repo_images.normalise_tags(cleaned)
    if not terms or len(terms) > MAX_BARE_TAG_WORDS:
        return None
    return terms


async def recall_image(
    ctx: Any,
    query: str | None = None,
    author_ids: list[int] | None = None,
    channel_ids: list[int] | None = None,
    after: str | None = None,
    before: str | None = None,
    message_id: int | None = None,
    count: int = 1,
    sort: str | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """LLM tool entry point for image recall."""
    return await recall_images(
        ctx,
        query=query,
        author_ids=author_ids,
        channel_ids=channel_ids,
        after=after,
        before=before,
        message_id=message_id,
        count=count,
        sort=sort,
        tags=tags,
    )


async def recall_images(
    ctx: Any,
    *,
    query: str | None = None,
    author_ids: list[int] | None = None,
    channel_ids: list[int] | None = None,
    after: str | None = None,
    before: str | None = None,
    message_id: int | None = None,
    count: int = 1,
    sort: str | None = None,
    tags: list[str] | None = None,
    use_history: bool = True,
) -> dict[str, Any]:
    """Find images and stage them in ``ctx.pending_files`` (tool and command)."""
    if ctx.bot is None:
        return {"error": "Bot is not running."}

    requested = clamp_limit(count, 1, MAX_IMAGES_PER_REPLY)
    already_staged = len(ctx.pending_files)
    remaining_slots = MAX_IMAGES_PER_REPLY - already_staged
    if remaining_slots <= 0:
        return {
            "ok": True,
            "attached": [],
            "note": (
                "Already attached the maximum number of images for this reply. Do not "
                "call recall_image again."
            ),
        }
    if use_history and already_staged and already_staged >= requested:
        # The model sometimes calls recall_image twice in one turn, which sent two
        # images when the user asked for one. One call per reply; use count for more.
        return {
            "ok": True,
            "attached": [],
            "note": (
                "An image is already attached to this reply. Do not call recall_image "
                "again; just stop and write no text."
            ),
        }
    count = min(requested, remaining_slots)

    author_ids = _ints(author_ids)
    channel_ids = _ints(channel_ids)
    after_iso = to_utc_iso(ctx, after, "after")
    before_iso = to_utc_iso(ctx, before, "before")
    if sort == "random":
        # A random reroll must not be pinned to whatever message the model saw
        # last time; otherwise it keeps posting the same image.
        message_id = None
    sort_mode = _normalise_sort(
        sort, query=query or (" ".join(tags) if tags else None), message_id=message_id
    )

    history = getattr(ctx.bot, "image_history", None)
    exclude_ids: set[int] = set()
    if use_history and history is not None and message_id is None:
        exclude_ids = history.recent(ctx.scope_id, ctx.requester_id)

    async def find(exclusions: set[int]) -> list[Any]:
        return await _find_candidates(
            ctx,
            query=query,
            author_ids=author_ids,
            channel_ids=channel_ids,
            after=after_iso,
            before=before_iso,
            message_id=message_id,
            count=count,
            sort=sort_mode,
            tags=tags,
            exclude_ids=exclusions,
        )

    candidates = await find(exclude_ids)
    pool_reset = False
    if not candidates and exclude_ids:
        # Everything unseen has been posted (small pool): start a new cycle.
        pool_reset = True
        if history is not None:
            history.clear(ctx.scope_id, ctx.requester_id)
        exclude_ids = set()
        candidates = await find(exclude_ids)

    if not candidates:
        return {
            "error": "No matching image found in this scope.",
            "query": query,
            "sort": sort_mode,
            "note": "Try different keywords or a specific message id, or say you could not find it.",
        }

    channel = await _resolve_fallback_channel(ctx)
    resolver = getattr(ctx.bot, "link_refresher", None)
    if resolver is None:
        return {"error": "Image recall is not available right now."}

    staged: list[dict[str, Any]] = []
    staged_ids: list[int] = []
    failures: list[dict[str, Any]] = []
    total_bytes = sum(len(data) for _, data in ctx.pending_files)
    seen: set[int] = set()
    use_cache = sort_mode != "random"

    for row in candidates:
        if len(staged) >= count:
            break
        attachment_id = int(row["id"])
        if attachment_id in seen:
            continue
        seen.add(attachment_id)

        try:
            resolved, error = await resolver.resolve_url(
                row, channel, use_cache=use_cache
            )
        except Exception as exc:  # noqa: BLE001 - continue with other candidates
            resolved, error = None, str(exc)
        if not resolved:
            failures.append(_failure(row, error or "Could not resolve a fresh link."))
            continue

        try:
            data, content_type = await fetch_image_bytes(
                resolved,
                expected_content_type=row["content_type"],
                filename=row["filename"],
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(_failure(row, str(exc)))
            continue

        if total_bytes + len(data) > MAX_TOTAL_IMAGE_BYTES:
            failures.append(_failure(row, "Total image size cap reached."))
            continue

        name = safe_image_filename(row["filename"], content_type)
        ctx.pending_files.append((name, data))
        total_bytes += len(data)
        staged_ids.append(attachment_id)
        staged.append(
            {
                "attachment_id": attachment_id,
                "message_id": int(row["message_id"]),
                "channel_id": int(row["channel_id"]),
                "filename": name,
                "author": row["author_display"],
                "date": local_str(row["created_at"], ctx.tz),
                "content_type": content_type,
                "size_bytes": len(data),
            }
        )

    if not staged:
        return {
            "error": "Found a matching image but could not fetch it.",
            "failures": failures[:5],
            "sort": sort_mode,
        }
    if history is not None:
        history.mark(ctx.scope_id, ctx.requester_id, staged_ids)

    tag_map = await repo_images.tags_for_attachments(ctx.db, ctx.scope_id, staged_ids)
    for item in staged:
        item["tags"] = tag_map.get(int(item["attachment_id"]), [])
    if staged_ids:
        async with ctx.db.atomic() as tx:
            await repo_images.record_recalls(tx, ctx.scope_id, staged_ids)

    return {
        "ok": True,
        "attached": staged,
        "failures": failures[:5],
        "sort": sort_mode,
        "pool_reset": pool_reset,
        "note": (
            "The actual image(s) are attached to your reply. Write no text at all - the "
            "files are the whole reply. Do not call recall_image again in this reply. If "
            "the user asks for another image later, call it again without message_id."
        ),
    }


def _normalise_sort(
    sort: str | None, *, query: str | None, message_id: int | None
) -> str:
    if message_id is not None:
        return "relevance"
    if sort in SORT_MODES:
        return sort
    # No query means a lucky-dip request; random must not mean "newest".
    return "relevance" if query else "random"


async def _find_candidates(
    ctx: Any,
    *,
    query: str | None,
    author_ids: list[int] | None,
    channel_ids: list[int] | None,
    after: str | None,
    before: str | None,
    message_id: int | None,
    count: int,
    sort: str,
    exclude_ids: set[int],
    tags: list[str] | None = None,
) -> list[Any]:
    want = min(12, max(count * 3, count + 2))
    excluded = set(exclude_ids or ())

    if message_id is not None:
        rows = await repo_messages.attachments_for_message(
            ctx.db, ctx.scope_id, int(message_id), images_only=True
        )
        return [row for row in rows if int(row["id"]) not in excluded]

    if sort == "popular":
        popular = await repo_images.popular_images(
            ctx.db, ctx.scope_id, channel_ids=channel_ids, limit=max(want, 12)
        )
        return _filter_rows(
            popular, author_ids, channel_ids, after, before, excluded
        )[:want]

    if sort == "weighted":
        terms = list(
            dict.fromkeys(
                repo_images.normalise_tags(tags or [])
                + repo_images.normalise_tags(query or "")
            )
        )
        if not terms:
            return []
        rows = await repo_images.search_tagged(
            ctx.db, ctx.scope_id, terms, limit=50, require_all=True
        )
        rows = _filter_rows(
            rows, author_ids, channel_ids, after, before, excluded
        )
        return _weighted_sample(rows, count)

    tagged = await _tag_candidates(
        ctx,
        tags=tags,
        query=query,
        author_ids=author_ids,
        channel_ids=channel_ids,
        after=after,
        before=before,
        excluded=excluded,
        want=want,
    )

    if query:
        found = await repo_messages.search_messages(
            ctx.db,
            ctx.scope_id,
            query=query,
            author_ids=author_ids,
            channel_ids=channel_ids,
            after=after,
            before=before,
            has_attachments=True,
            sort="relevance",
            limit=25,
        )
        message_ids = [int(row["id"]) for row in found["rows"]]

        if sort == "relevance":
            candidates: list[Any] = []
            for matched_id in message_ids:
                images = await repo_messages.attachments_for_message(
                    ctx.db, ctx.scope_id, matched_id, images_only=True
                )
                candidates.extend(
                    row for row in images if int(row["id"]) not in excluded
                )
                if len(candidates) >= want:
                    break
        else:
            candidates = await repo_messages.image_attachments(
                ctx.db,
                ctx.scope_id,
                message_ids=message_ids,
                exclude_ids=list(excluded),
                order=sort,
                limit=want,
            )

        if not candidates:
            filename_matches = await repo_messages.search_attachments(
                ctx.db,
                ctx.scope_id,
                filename_query=query,
                author_ids=author_ids,
                after=after,
                before=before,
                limit=max(want * 2, 10),
            )
            rows = [
                row
                for row in filename_matches["rows"]
                if (row["content_type"] or "").startswith("image/")
                and int(row["id"]) not in excluded
                and (not channel_ids or int(row["channel_id"]) in channel_ids)
            ]
            if sort == "random":
                random.shuffle(rows)
            elif sort == "oldest":
                rows.sort(key=lambda row: (row["created_at"], row["id"]))
            else:
                rows.sort(
                    key=lambda row: (row["created_at"], row["id"]), reverse=True
                )
            candidates = rows[:want]
        return _merge(tagged, candidates)[:want]

    if tagged:
        return tagged[:want]

    return await repo_messages.image_attachments(
        ctx.db,
        ctx.scope_id,
        author_ids=author_ids,
        channel_ids=channel_ids,
        after=after,
        before=before,
        exclude_ids=list(excluded),
        order=sort,
        limit=want,
    )


async def _tag_candidates(
    ctx: Any,
    *,
    tags: list[str] | None,
    query: str | None,
    author_ids: list[int] | None,
    channel_ids: list[int] | None,
    after: str | None,
    before: str | None,
    excluded: set[int],
    want: int,
) -> list[Any]:
    """Attachments whose saved tags match the request (best tag match first)."""
    terms = repo_images.normalise_tags(tags or [])
    if query:
        terms.extend(repo_images.normalise_tags(query))
    if not terms:
        return []
    rows = await repo_images.search_tagged(
        ctx.db, ctx.scope_id, terms, limit=max(want * 2, 12)
    )
    return _filter_rows(rows, author_ids, channel_ids, after, before, excluded)[:want]


def _filter_rows(
    rows: list[Any],
    author_ids: list[int] | None,
    channel_ids: list[int] | None,
    after: str | None,
    before: str | None,
    excluded: set[int],
) -> list[Any]:
    """Apply the same author/channel/date/exclusion filters to tag/popular rows."""
    keep: list[Any] = []
    for row in rows:
        if int(row["id"]) in excluded:
            continue
        if author_ids and int(row["author_id"]) not in author_ids:
            continue
        if channel_ids and int(row["channel_id"]) not in channel_ids:
            continue
        created = row["created_at"] or ""
        if after and created < after:
            continue
        if before and created >= before:
            continue
        keep.append(row)
    return keep


def _weighted_sample(rows: list[Any], count: int) -> list[Any]:
    """Sample distinct rows, weighted by image popularity score."""
    pool = list(rows)
    picked: list[Any] = []
    while pool and len(picked) < count:
        weights = [max(1, repo_images.popularity_score(row)) for row in pool]
        chosen = random.choices(pool, weights=weights, k=1)[0]
        picked.append(chosen)
        pool.remove(chosen)
    return picked


def _merge(primary: list[Any], secondary: list[Any]) -> list[Any]:
    out: list[Any] = []
    seen: set[int] = set()
    for row in list(primary) + list(secondary):
        attachment_id = int(row["id"])
        if attachment_id in seen:
            continue
        seen.add(attachment_id)
        out.append(row)
    return out


async def _resolve_target_attachment(
    ctx: Any, *, attachment_id: int | None = None, message_id: int | None = None
) -> tuple[Any | None, str | None]:
    """Pick the image a tag operation applies to: explicit id, message, or latest."""
    if attachment_id:
        row = await repo_images.attachment_by_id(ctx.db, ctx.scope_id, int(attachment_id))
        if row is None:
            return None, "No such image in this scope."
        return row, None
    if message_id:
        rows = await repo_messages.attachments_for_message(
            ctx.db, ctx.scope_id, int(message_id), images_only=True
        )
        if not rows:
            return None, "That message has no image in this scope."
        return rows[0], None
    row = await repo_images.latest_image(ctx.db, ctx.scope_id, channel_id=ctx.channel_id)
    if row is None:
        row = await repo_images.latest_image(ctx.db, ctx.scope_id)
    if row is None:
        return None, "No image found to tag in this scope."
    return row, None


async def image_tag(
    ctx: Any,
    tags: str,
    message_id: int | None = None,
    attachment_id: int | None = None,
) -> dict[str, Any]:
    """Add searchable tags to an image (defaults to the latest in the channel)."""
    terms = repo_images.normalise_tags(tags)
    if not terms:
        return {"error": "Give at least one tag (letters, numbers, - _ + # . only)."}

    row, error = await _resolve_target_attachment(
        ctx, attachment_id=attachment_id, message_id=message_id
    )
    if error or row is None:
        return {"error": error or "No image found."}

    added: list[str] = []
    async with ctx.db.atomic() as tx:
        for tag in terms:
            if await repo_images.add_tag(
                tx,
                scope_id=ctx.scope_id,
                attachment_id=int(row["id"]),
                tag=tag,
                created_by=ctx.requester_id,
            ):
                added.append(tag)
    current = await repo_images.tags_for_attachment(ctx.db, ctx.scope_id, int(row["id"]))
    return {
        "ok": True,
        "attachment_id": int(row["id"]),
        "message_id": int(row["message_id"]),
        "added": added,
        "tags": current,
        "note": (
            "These tags are searchable now: recall_image with the tags (or /image find) "
            "will find this image."
        ),
    }


async def image_untag(
    ctx: Any,
    tags: str,
    message_id: int | None = None,
    attachment_id: int | None = None,
) -> dict[str, Any]:
    """Remove tags from an image. Only the tagger or the owner may remove one."""
    terms = repo_images.normalise_tags(tags)
    if not terms:
        return {"error": "Give at least one tag to remove."}

    row, error = await _resolve_target_attachment(
        ctx, attachment_id=attachment_id, message_id=message_id
    )
    if error or row is None:
        return {"error": error or "No image found."}

    removed: list[str] = []
    async with ctx.db.atomic() as tx:
        for tag in terms:
            if await repo_images.remove_tag(
                tx,
                scope_id=ctx.scope_id,
                attachment_id=int(row["id"]),
                tag=tag,
                created_by=ctx.requester_id,
                allow_any=ctx.is_owner,
            ):
                removed.append(tag)
    if not removed:
        return {
            "error": "No matching tag you may remove (only the tagger or the owner can)."
        }
    current = await repo_images.tags_for_attachment(ctx.db, ctx.scope_id, int(row["id"]))
    return {
        "ok": True,
        "attachment_id": int(row["id"]),
        "message_id": int(row["message_id"]),
        "removed": removed,
        "tags": current,
    }


async def image_tags_info(
    ctx: Any, message_id: int | None = None, attachment_id: int | None = None
) -> dict[str, Any]:
    """Tags (and popularity) for one image; used by the /image command."""
    row, error = await _resolve_target_attachment(
        ctx, attachment_id=attachment_id, message_id=message_id
    )
    if error or row is None:
        return {"error": error or "No image found."}
    tags = await repo_images.tags_for_attachment(ctx.db, ctx.scope_id, int(row["id"]))
    return {
        "ok": True,
        "attachment_id": int(row["id"]),
        "message_id": int(row["message_id"]),
        "filename": row["filename"],
        "tags": tags,
    }


async def _resolve_fallback_channel(ctx: Any) -> Any:
    if not ctx.channel_id:
        return None
    channel = ctx.bot.get_channel(ctx.channel_id)
    if channel is not None:
        return channel
    fetcher = getattr(ctx.bot, "fetch_channel", None)
    if fetcher is None:
        return None
    try:
        return await fetcher(ctx.channel_id)
    except Exception:  # noqa: BLE001 - helper channel is optional
        return None


def _failure(row: Any, error: str) -> dict[str, Any]:
    return {
        "attachment_id": int(row["id"]),
        "message_id": int(row["message_id"]),
        "filename": row["filename"],
        "error": error,
    }


def _ints(values: Any) -> list[int] | None:
    if not values:
        return None
    out: list[int] = []
    for value in values:
        try:
            out.append(int(value))
        except (TypeError, ValueError):
            continue
    return out or None
