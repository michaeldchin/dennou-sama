"""Identity resolution tool."""

from __future__ import annotations

from typing import Any

from ...db import repo_users
from .registry import Tool, ToolRegistry, object_schema, string


def register(registry: ToolRegistry) -> None:
    registry.register(
        Tool(
            name="resolve_user",
            description=(
                "Resolve a person's name to Discord user ids. Matches username, global "
                "display name, server nickname, past nicknames and manual aliases, "
                "case-insensitively and fuzzily (typos, partial names, real names). "
                "Use this when you are not sure which user the requester means."
            ),
            parameters=object_schema(
                {"name": string("Name, nickname, partial name or alias to look up.")},
                required=["name"],
            ),
            handler=resolve_user,
        )
    )


async def resolve_user(ctx: Any, name: str) -> dict[str, Any]:
    candidates = await repo_users.resolve_candidates(ctx.db, ctx.scope_id, name, limit=10)
    results = [
        {
            "user_id": entry["user_id"],
            "username": entry["username"],
            "display_name": entry["display_name"],
            "nickname": entry["nickname"],
            "aliases": entry["aliases"],
            "match_score": entry["score"],
            "matched_on": entry.get("matched"),
        }
        for entry in candidates
    ]
    out: dict[str, Any] = {"query": name, "candidates": results}
    if not results:
        out["note"] = (
            "No matching user in this scope. The roster in your system prompt may still "
            "help; ask the requester to clarify."
        )
    return out
