"""Tools for persistent per-user response preferences."""

from __future__ import annotations

from typing import Any

from ...db import repo_preferences
from ...validation import validate_injected_text
from .registry import Tool, ToolRegistry, object_schema, string


def register(registry: ToolRegistry) -> None:
    registry.register(
        Tool(
            name="response_preference_save",
            description=(
                "Persist how the requester wants to be responded to (language, tone, "
                "length, formality, bluntness, nicknames, etc.). Replaces any previous "
                "preference and applies to every future reply in this scope until they "
                "change or clear it. Use whenever someone asks you to remember or change "
                "how you respond to them."
            ),
            parameters=object_schema(
                {
                    "preference": string(
                        "How to respond to the requester (max 500 chars)."
                    )
                },
                required=["preference"],
            ),
            handler=response_preference_save,
        )
    )
    registry.register(
        Tool(
            name="response_preference_clear",
            description=(
                "Clear the requester's persistent response preference so replies return "
                "to the default style. Use when they ask to stop, reset, or forget how "
                "you respond to them."
            ),
            parameters=object_schema({}),
            handler=response_preference_clear,
        )
    )


async def response_preference_save(ctx: Any, preference: str) -> dict[str, Any]:
    cleaned = (preference or "").strip()
    if not cleaned:
        return {
            "error": (
                "Preference is empty. Use response_preference_clear to remove an "
                "existing preference."
            )
        }
    problem = validate_injected_text(cleaned, label="Preference")
    if problem:
        return {"error": problem}
    try:
        async with ctx.db.atomic() as tx:
            await repo_preferences.set_preference(
                tx,
                ctx.scope_id,
                ctx.requester_id,
                cleaned,
                updated_by=ctx.requester_id,
            )
    except ValueError as exc:
        return {"error": str(exc)}
    return {"ok": True, "preference": cleaned}


async def response_preference_clear(ctx: Any) -> dict[str, Any]:
    async with ctx.db.atomic() as tx:
        removed = await repo_preferences.clear_preference(
            tx, ctx.scope_id, ctx.requester_id
        )
    return {"ok": True, "cleared": removed}
