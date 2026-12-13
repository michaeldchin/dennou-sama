"""Digest tools: read precomputed daily summaries (cheap long-range answers)."""

from __future__ import annotations

from typing import Any

from ...db import repo_settings
from .common import channel_name_map
from .registry import Tool, ToolRegistry, integer, object_schema, string, string_array


def register(registry: ToolRegistry) -> None:
    registry.register(
        Tool(
            name="get_digests",
            description=(
                "Read precomputed daily per-channel summaries (digests). Use this for "
                "long-range questions ('what happened in March', 'summarize last month') "
                "instead of fetching thousands of raw messages."
            ),
            parameters=object_schema(
                {
                    "after": string("Start date, YYYY-MM-DD (inclusive)."),
                    "before": string("End date, YYYY-MM-DD (inclusive)."),
                    "channel_ids": string_array("Optional channel ids.", "integer"),
                    "limit": integer("Max digest rows (1-120, default 60).", 1, 120),
                }
            ),
            handler=get_digests,
        )
    )


async def get_digests(
    ctx: Any,
    after: str | None = None,
    before: str | None = None,
    channel_ids: list[int] | None = None,
    limit: int = 60,
) -> dict[str, Any]:
    rows = await repo_settings.get_digests(
        ctx.db,
        scope_id=ctx.scope_id,
        after_day=(after or "").strip() or None,
        before_day=(before or "").strip() or None,
        channel_ids=[int(c) for c in channel_ids] if channel_ids else None,
        limit=max(1, min(int(limit or 60), 120)),
    )
    channels = await channel_name_map(ctx)
    digests = [
        {
            "day": row["day"],
            "channel": f"#{channels.get(int(row['channel_id']), row['channel_id'])}",
            "channel_id": row["channel_id"],
            "message_count": row["message_count"],
            "summary": row["summary"],
        }
        for row in rows
    ]
    out: dict[str, Any] = {"digests": digests, "count": len(digests)}
    if not digests:
        out["note"] = (
            "No digests exist for that range yet (they are generated nightly or by the "
            "owner's backfill). Use get_messages_in_range for shorter ranges instead."
        )
    return out
