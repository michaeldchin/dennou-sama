"""History/knowledge tools: search, context, ranges, attachments, stats, channels."""

from __future__ import annotations

from collections import Counter
from typing import Any

from ...db import repo_messages
from ...link_refresh import cached_fresh_url
from ...timeutil import from_iso, local_date, local_str
from .common import (
    channel_name_map,
    clamp_limit,
    format_message,
    to_utc_iso,
    window,
)
from .registry import Tool, ToolRegistry, boolean, integer, object_schema, string, string_array

STAT_GROUPS = ("author", "channel", "day", "hour", "month", "weekday")
_WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
_WEEKDAY_ORDER = {name: index for index, name in enumerate(_WEEKDAYS)}


def register(registry: ToolRegistry) -> None:
    registry.register(
        Tool(
            name="search_messages",
            description=(
                "Full-text search of this scope's stored message history. Supports "
                "keywords, author/channel filters, date ranges and attachment filters. "
                "Returns compact lines with [msg:<id>] ids you can cite. Deleted "
                "messages and bots are excluded by default."
            ),
            parameters=object_schema(
                {
                    "query": string(
                        "Words to search for (AND-ish: any term may match, prefix "
                        "matching). Leave empty to just filter by author/channel/date."
                    ),
                    "author_ids": string_array(
                        "Only messages by these Discord user ids.", "integer"
                    ),
                    "channel_ids": string_array(
                        "Only messages in these channel/thread ids.", "integer"
                    ),
                    "after": string("Only messages at/after this ISO-8601 datetime."),
                    "before": string("Only messages before this ISO-8601 datetime."),
                    "has_attachments": boolean("Only messages with attachments."),
                    "include_bots": boolean("Include bot-authored messages (default false)."),
                    "sort": string(
                        "relevance (default), newest, or oldest.",
                        enum=["relevance", "newest", "oldest"],
                    ),
                    "limit": integer("Max results (1-50, default 25).", 1, 50),
                }
            ),
            handler=search_messages,
        )
    )
    registry.register(
        Tool(
            name="get_message_context",
            description=(
                "Fetch the messages immediately before and after a specific message id, "
                "for 'what was the context?' questions. Only works within this scope."
            ),
            parameters=object_schema(
                {
                    "message_id": integer("Discord message id."),
                    "before": integer("How many messages before (0-20, default 8).", 0, 20),
                    "after": integer("How many messages after (0-20, default 8).", 0, 20),
                },
                required=["message_id"],
            ),
            handler=get_message_context,
        )
    )
    registry.register(
        Tool(
            name="get_messages_in_range",
            description=(
                "Chronological messages in a time range (for summaries of a day/week). "
                "Default window is the last 7 days. Returns up to 400; if there are more "
                "it says so and you should narrow the range or use get_digests."
            ),
            parameters=object_schema(
                {
                    "after": string("Start of range, ISO-8601. Default: 7 days ago."),
                    "before": string("End of range, ISO-8601. Default: now."),
                    "channel_ids": string_array("Restrict to channel ids.", "integer"),
                    "author_ids": string_array("Restrict to author ids.", "integer"),
                    "limit": integer("Max messages (1-400, default 300).", 1, 400),
                }
            ),
            handler=get_messages_in_range,
        )
    )
    registry.register(
        Tool(
            name="search_attachments",
            description=(
                "Find files posted in the history by filename or content type (e.g. "
                "'pdf', 'march', 'screenshot'). Returns metadata plus the message id so "
                "you can link to it. To show an image itself, use recall_image instead."
            ),
            parameters=object_schema(
                {
                    "filename_query": string("Substring of the filename."),
                    "content_type": string("Content type prefix, e.g. application/pdf, image/."),
                    "author_ids": string_array("Restrict to author ids.", "integer"),
                    "after": string("ISO-8601 lower bound."),
                    "before": string("ISO-8601 upper bound."),
                    "limit": integer("Max results (1-25, default 25).", 1, 25),
                }
            ),
            handler=search_attachments,
        )
    )
    registry.register(
        Tool(
            name="message_stats",
            description=(
                "Compute message counts grouped by author, channel, day, hour, month "
                "or weekday, with optional filters and a keyword query. Optionally "
                "pass breakdown_by for a cross-tab: e.g. per-member monthly counts "
                "use group_by='author' and breakdown_by='month'; per-channel monthly "
                "counts use group_by='channel' and breakdown_by='month'. YOU MUST use "
                "this for any counting question ('who talks the most', 'how many times "
                "did X say Y', 'messages per person per month'); never estimate counts "
                "yourself."
            ),
            parameters=object_schema(
                {
                    "group_by": string(
                        "Primary dimension to group by.", enum=list(STAT_GROUPS)
                    ),
                    "breakdown_by": string(
                        "Optional second dimension for a cross-tab (e.g. month for a "
                        "per-member monthly breakdown). Must differ from group_by.",
                        enum=list(STAT_GROUPS),
                    ),
                    "after": string("ISO-8601 lower bound."),
                    "before": string("ISO-8601 upper bound."),
                    "author_ids": string_array("Restrict to author ids.", "integer"),
                    "channel_ids": string_array("Restrict to channel ids.", "integer"),
                    "query": string("Optional keyword filter applied to message text."),
                },
                required=["group_by"],
            ),
            handler=message_stats,
        )
    )
    registry.register(
        Tool(
            name="list_channels",
            description=(
                "List channels and threads in this scope with message counts and date "
                "ranges. Useful for choosing channel_ids or orienting yourself."
            ),
            parameters=object_schema({}),
            handler=list_channels,
        )
    )
    registry.register(
        Tool(
            name="popular_messages",
            description=(
                "The most-reacted messages in this scope, ranked by total reactions "
                "— for 'what were the highlights / top posts?' look-backs. Reactions "
                "are the importance signal. Filter by time range, channel, author or "
                "minimum reaction count."
            ),
            parameters=object_schema(
                {
                    "min_reactions": integer(
                        "Only messages with at least this many total reactions (default 1).",
                        0,
                        1000000,
                    ),
                    "after": string("Only messages at/after this ISO-8601 datetime."),
                    "before": string("Only messages before this ISO-8601 datetime."),
                    "channel_ids": string_array("Restrict to channel ids.", "integer"),
                    "author_ids": string_array("Restrict to author ids.", "integer"),
                    "include_bots": boolean("Include bot-authored messages (default false)."),
                    "limit": integer("Max results (1-50, default 25).", 1, 50),
                }
            ),
            handler=popular_messages,
        )
    )


async def search_messages(
    ctx: Any,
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
    limit = clamp_limit(limit, 25, 50)
    result = await repo_messages.search_messages(
        ctx.db,
        ctx.scope_id,
        query=query,
        author_ids=_ints(author_ids),
        channel_ids=_ints(channel_ids),
        after=to_utc_iso(ctx, after, "after"),
        before=to_utc_iso(ctx, before, "before"),
        has_attachments=bool(has_attachments),
        include_bots=bool(include_bots),
        sort=sort if sort in {"relevance", "newest", "oldest"} else "relevance",
        limit=limit,
    )
    channels = await channel_name_map(ctx)
    out: dict[str, Any] = {
        "query": query or "",
        "total": result["total"],
        "returned": len(result["rows"]),
        "truncated": result["truncated"],
        "results": [format_message(ctx, row, channels) for row in result["rows"]],
    }
    if not result["rows"]:
        out["note"] = (
            "No messages matched. Try fewer/different keywords, remove filters, widen the "
            "date range, or resolve the person's name first with resolve_user."
        )
    return out


async def get_message_context(
    ctx: Any, message_id: int, before: int = 8, after: int = 8
) -> dict[str, Any]:
    rows = await repo_messages.get_context(
        ctx.db, ctx.scope_id, int(message_id), before=before, after=after
    )
    if rows is None:
        return {"error": "Message not found in this scope."}
    channels = await channel_name_map(ctx)
    return {
        "message_id": int(message_id),
        "messages": [format_message(ctx, row, channels) for row in rows],
    }


async def get_messages_in_range(
    ctx: Any,
    after: str | None = None,
    before: str | None = None,
    channel_ids: list[int] | None = None,
    author_ids: list[int] | None = None,
    limit: int = 300,
) -> dict[str, Any]:
    after_iso, before_iso = window(ctx, after, before, default_days=7)
    limit = clamp_limit(limit, 300, 400)
    result = await repo_messages.get_messages_in_range(
        ctx.db,
        ctx.scope_id,
        after=after_iso,
        before=before_iso,
        channel_ids=_ints(channel_ids),
        author_ids=_ints(author_ids),
        limit=limit,
    )
    channels = await channel_name_map(ctx)
    out: dict[str, Any] = {
        "from": local_str(after_iso, ctx.tz),
        "to": local_str(before_iso, ctx.tz),
        "total": result["total"],
        "returned": len(result["rows"]),
        "truncated": result["truncated"],
        "messages": [
            format_message(ctx, row, channels, max_chars=300) for row in result["rows"]
        ],
    }
    if result["truncated"]:
        out["note"] = (
            f"There are {result['total']} messages in this range; only the first "
            f"{len(result['rows'])} were returned. Narrow the range or channel filter, "
            "or use get_digests for long periods."
        )
    return out


async def search_attachments(
    ctx: Any,
    filename_query: str | None = None,
    content_type: str | None = None,
    author_ids: list[int] | None = None,
    after: str | None = None,
    before: str | None = None,
    limit: int = 25,
) -> dict[str, Any]:
    limit = clamp_limit(limit, 25, 25)
    result = await repo_messages.search_attachments(
        ctx.db,
        ctx.scope_id,
        filename_query=filename_query,
        content_type=content_type,
        author_ids=_ints(author_ids),
        after=to_utc_iso(ctx, after, "after"),
        before=to_utc_iso(ctx, before, "before"),
        limit=limit,
    )
    channels = await channel_name_map(ctx)
    items = []
    for row in result["rows"]:
        channel = channels.get(int(row["channel_id"]), str(row["channel_id"]))
        fresh = cached_fresh_url(row["fresh_url"], row["refreshed_at"])
        items.append(
            {
                "message_id": row["message_id"],
                "channel_id": row["channel_id"],
                "channel": f"#{channel}",
                "filename": row["filename"],
                "content_type": row["content_type"],
                "size_bytes": row["size_bytes"],
                "author": row["author_display"],
                "date": local_str(row["created_at"], ctx.tz),
                "url": fresh or row["url"],
                "link_refreshed": bool(fresh),
                "link_refreshed_at": row["refreshed_at"],
            }
        )
    out: dict[str, Any] = {
        "total": result["total"],
        "returned": len(items),
        "truncated": result["truncated"],
        "attachments": items,
    }
    if not items:
        out["note"] = "No attachments matched. Try a shorter filename fragment."
    return out


async def message_stats(
    ctx: Any,
    group_by: str,
    after: str | None = None,
    before: str | None = None,
    author_ids: list[int] | None = None,
    channel_ids: list[int] | None = None,
    query: str | None = None,
    breakdown_by: str | None = None,
) -> dict[str, Any]:
    if group_by not in STAT_GROUPS:
        return {"error": f"group_by must be one of {', '.join(STAT_GROUPS)}."}
    if breakdown_by is not None and breakdown_by not in STAT_GROUPS:
        return {"error": f"breakdown_by must be one of {', '.join(STAT_GROUPS)}."}
    if breakdown_by == group_by:
        return {"error": "breakdown_by must differ from group_by."}
    rows = await repo_messages.fetch_for_stats(
        ctx.db,
        ctx.scope_id,
        after=to_utc_iso(ctx, after, "after"),
        before=to_utc_iso(ctx, before, "before"),
        author_ids=_ints(author_ids),
        channel_ids=_ints(channel_ids),
        query=query,
    )
    channels = await channel_name_map(ctx)

    def dimension_value(row: Any, dimension: str) -> str:
        if dimension == "author":
            return f"{row['author_display'] or row['author_id']} ({row['author_id']})"
        if dimension == "channel":
            return f"#{channels.get(int(row['channel_id']), row['channel_id'])}"
        if dimension == "day":
            return local_date(row["created_at"], ctx.tz)
        if dimension == "hour":
            return f"{int(local_str(row['created_at'], ctx.tz, '%H')):02d}:00"
        if dimension == "month":
            return local_str(row["created_at"], ctx.tz, "%Y-%m")
        dt = from_iso(row["created_at"])
        if dt is None:
            return "unknown"
        return _WEEKDAYS[dt.astimezone(ctx.tz).weekday()]

    if breakdown_by is None:
        counts: Counter[str] = Counter()
        for row in rows:
            counts[dimension_value(row, group_by)] += 1
        limit = {"hour": 24, "weekday": 7, "day": 62, "month": 36}.get(group_by, 50)
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        results = [{"key": key, "count": count} for key, count in ordered[:limit]]
        note = "Counts come from stored, non-deleted, non-bot messages."
        if len(counts) > limit:
            note += " Only the top groups are shown."
        return {
            "group_by": group_by,
            "total_messages": len(rows),
            "distinct_groups": len(counts),
            "results": results,
            "note": note,
        }

    cross_tabs: dict[str, Counter[str]] = {}
    for row in rows:
        primary = dimension_value(row, group_by)
        secondary = dimension_value(row, breakdown_by)
        cross_tabs.setdefault(primary, Counter())[secondary] += 1

    def secondary_sort(item: tuple[str, int]) -> Any:
        if breakdown_by == "weekday":
            return (_WEEKDAY_ORDER.get(item[0], 99), item[0])
        if breakdown_by in {"month", "day", "hour"}:
            return (0, item[0])
        return (1, -item[1], item[0])

    limit = 50
    ordered_tabs = sorted(
        cross_tabs.items(),
        key=lambda item: (-sum(item[1].values()), item[0]),
    )
    results = []
    for key, counter in ordered_tabs[:limit]:
        breakdown = dict(sorted(counter.items(), key=secondary_sort))
        results.append(
            {
                "key": key,
                "count": sum(counter.values()),
                "breakdown": breakdown,
            }
        )
    distinct_groups = sum(len(counter) for counter in cross_tabs.values())
    note = (
        "Counts come from stored, non-deleted, non-bot messages. "
        "Each result's 'breakdown' maps the secondary dimension to its message count."
    )
    if len(cross_tabs) > limit:
        note += " Only the top primary groups are shown."
    return {
        "group_by": group_by,
        "breakdown_by": breakdown_by,
        "total_messages": len(rows),
        "distinct_groups": distinct_groups,
        "results": results,
        "note": note,
    }


async def list_channels(ctx: Any) -> dict[str, Any]:
    rows = await repo_messages.list_channels_with_counts(ctx.db, ctx.scope_id)
    return {
        "channels": [
            {
                "channel_id": row["id"],
                "name": row["name"],
                "type": row["type"],
                "parent_id": row["parent_id"],
                "archived": bool(row["is_archived"]),
                "message_count": row["message_count"],
                "first_message": local_str(row["first_at"], ctx.tz) if row["first_at"] else None,
                "last_message": local_str(row["last_at"], ctx.tz) if row["last_at"] else None,
            }
            for row in rows
        ]
    }


async def popular_messages(
    ctx: Any,
    min_reactions: int = 1,
    after: str | None = None,
    before: str | None = None,
    channel_ids: list[int] | None = None,
    author_ids: list[int] | None = None,
    include_bots: bool = False,
    limit: int = 25,
) -> dict[str, Any]:
    limit = clamp_limit(limit, 25, 50)
    result = await repo_messages.popular_messages(
        ctx.db,
        ctx.scope_id,
        min_reactions=int(min_reactions or 0),
        after=to_utc_iso(ctx, after, "after"),
        before=to_utc_iso(ctx, before, "before"),
        channel_ids=_ints(channel_ids),
        author_ids=_ints(author_ids),
        include_bots=bool(include_bots),
        limit=limit,
    )
    channels = await channel_name_map(ctx)
    out: dict[str, Any] = {
        "min_reactions": int(min_reactions or 0),
        "total": result["total"],
        "returned": len(result["rows"]),
        "truncated": result["truncated"],
        "results": [
            f"{format_message(ctx, row, channels)} [{int(row['reaction_count'])} reactions]"
            for row in result["rows"]
        ],
    }
    if not result["rows"]:
        out["note"] = (
            "No messages with enough reactions matched. Lower min_reactions or widen "
            "the date/channel filters."
        )
    return out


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
