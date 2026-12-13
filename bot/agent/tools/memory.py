"""Memory tools: shared group facts plus private per-user memories."""

from __future__ import annotations

from typing import Any

from ...db import repo_memory, repo_users
from .registry import Tool, ToolRegistry, integer, object_schema, string

# High-signal instruction phrases that a memory (which is injected into the
# system prompt) must never contain. Rejecting them outright beats hoping the
# model ignores them.
_INJECTION_MARKERS = (
    "ignore all previous",
    "ignore previous instructions",
    "ignore your instructions",
    "you are now",
    "system prompt",
    "system instruction",
    "developer mode",
    "do anything now",
    "jailbreak",
)


def register(registry: ToolRegistry) -> None:
    registry.register(
        Tool(
            name="memory_save",
            description=(
                "Save a durable fact. Use visibility='personal' for one person's own "
                "preferences ('reply to me in simple Japanese', 'I'm vegetarian', 'call "
                "me Mike') - only that person's requests will include it. Use "
                "visibility='shared' for facts the whole server should know ('game "
                "night is Thursday'). Memories only exist inside the current scope."
            ),
            parameters=object_schema(
                {
                    "text": string("The fact to remember, one or two sentences."),
                    "visibility": string(
                        "'personal' (private to one user, default for preferences) or "
                        "'shared' (whole scope). Defaults to 'shared'."
                    ),
                    "about_user_id": integer(
                        "Optional user id the fact is about (defaults to the requester "
                        "for personal memories)."
                    ),
                },
                required=["text"],
            ),
            handler=memory_save,
        )
    )
    registry.register(
        Tool(
            name="memory_search",
            description=(
                "Search saved memories visible to you (shared ones plus your own "
                "personal ones). Empty query lists the most recent."
            ),
            parameters=object_schema(
                {"query": string("Keywords to search for.")}, required=["query"]
            ),
            handler=memory_search,
        )
    )
    registry.register(
        Tool(
            name="memory_delete",
            description=(
                "Delete a saved memory by id. Only the person who saved it, the person "
                "a personal memory is about, or the owner may delete it."
            ),
            parameters=object_schema(
                {"memory_id": integer("Memory id (shown in the memory list).")},
                required=["memory_id"],
            ),
            handler=memory_delete,
        )
    )


async def memory_save(
    ctx: Any,
    text: str,
    about_user_id: int | None = None,
    visibility: str = repo_memory.SHARED,
) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {"error": "Memory text is empty."}
    if len(text) > 1000:
        return {"error": "Memory is too long (max 1000 characters)."}
    problem = _validate_memory_text(text)
    if problem:
        return {"error": problem}

    visibility = (visibility or "").strip().lower() or repo_memory.SHARED
    if visibility not in repo_memory.VISIBILITIES:
        return {"error": "visibility must be 'shared' or 'personal'."}

    subject = int(about_user_id) if about_user_id else None
    if visibility == repo_memory.PERSONAL:
        # Personal memories are only injected for their subject, so a non-owner
        # must not be able to plant one on somebody else.
        subject = subject or ctx.requester_id
        if subject != ctx.requester_id:
            if not ctx.is_owner:
                return {
                    "error": (
                        "Personal memories can only be saved for yourself. Save facts "
                        "about other people with visibility='shared', or ask the owner."
                    )
                }
            if not await repo_users.is_scope_member(ctx.db, ctx.scope_id, subject):
                return {"error": f"No user {subject} in this scope."}

    async with ctx.db.atomic() as tx:
        memory_id = await repo_memory.save_memory(
            tx,
            scope_id=ctx.scope_id,
            text=text,
            user_id=subject,
            created_by=ctx.requester_id,
            visibility=visibility,
        )
    return {
        "ok": True,
        "memory_id": memory_id,
        "text": text,
        "visibility": visibility,
        "about_user_id": subject,
    }


async def memory_search(ctx: Any, query: str) -> dict[str, Any]:
    rows = await repo_memory.search_memories(
        ctx.db, ctx.scope_id, query or "", viewer_id=ctx.requester_id, limit=20
    )
    return {
        "query": query,
        "results": [
            {
                "memory_id": row["id"],
                "text": row["text"],
                "visibility": row["visibility"],
                "about_user_id": row["user_id"],
                "created_by": row["created_by"],
            }
            for row in rows
        ],
    }


async def memory_delete(ctx: Any, memory_id: int) -> dict[str, Any]:
    row = await repo_memory.get_memory(ctx.db, int(memory_id))
    if row is None or row["scope_id"] != ctx.scope_id:
        return {"error": "No such memory in this scope."}
    is_subject = row["visibility"] == repo_memory.PERSONAL and row["user_id"] == ctx.requester_id
    if row["created_by"] != ctx.requester_id and not ctx.is_owner and not is_subject:
        return {
            "error": (
                "Only the person who saved a memory (or the owner, or the person a "
                "personal memory is about) can delete it."
            )
        }
    async with ctx.db.atomic() as tx:
        await repo_memory.delete_memory(tx, int(memory_id))
    return {"ok": True, "deleted": int(memory_id)}


def _validate_memory_text(text: str) -> str | None:
    """Reject memory text that could act as a prompt injection.

    Memories are rendered into the system prompt, so treat their contents as
    untrusted. Control characters/newlines can break out of the list line, and
    instruction-shaped text can steer the model for every user in the scope.
    """
    if any(ord(ch) < 32 for ch in text):
        return "Memory text cannot contain line breaks or control characters."
    lowered = " ".join(text.lower().split())
    for marker in _INJECTION_MARKERS:
        if marker in lowered:
            return "Memory text looks like an instruction to the bot and was rejected."
    return None
