"""Per-user memories: private to their subject, shared ones stay scope-wide."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from bot.agent.prompts import PromptBuilder
from bot.agent.tools import memory
from bot.db import repo_memory, repo_users


async def _add_member(db: Any, user_id: int, nickname: str | None = None) -> None:
    async with db.atomic() as tx:
        await repo_users.upsert_member(tx, 100, user_id, nickname)


@pytest.mark.asyncio
async def test_personal_memory_defaults_to_requester_and_stays_private(ctx):
    saved = await memory.memory_save(
        ctx, text="Reply in simple Japanese", visibility="personal"
    )
    assert saved["ok"] is True
    assert saved["visibility"] == "personal"
    assert saved["about_user_id"] == 2

    mine = await memory.memory_search(ctx, "Japanese")
    assert [row["text"] for row in mine["results"]] == ["Reply in simple Japanese"]
    assert mine["results"][0]["visibility"] == "personal"

    other = replace(ctx, requester_id=3, display_name="Ada", username="ada")
    assert (await memory.memory_search(other, "Japanese"))["results"] == []
    assert await repo_memory.list_memories(ctx.db, "g:100", viewer_id=3) == []


@pytest.mark.asyncio
async def test_shared_memory_is_visible_to_everyone(ctx):
    saved = await memory.memory_save(ctx, text="Game night is Thursday")
    assert saved["visibility"] == "shared"

    other = replace(ctx, requester_id=3)
    found = await memory.memory_search(other, "Thursday")
    assert [row["text"] for row in found["results"]] == ["Game night is Thursday"]


@pytest.mark.asyncio
async def test_invalid_visibility_is_rejected(ctx):
    result = await memory.memory_save(ctx, text="whatever", visibility="secret")
    assert "error" in result


@pytest.mark.asyncio
async def test_non_owner_cannot_save_personal_memory_for_someone_else(ctx):
    result = await memory.memory_save(
        ctx, text="Likes tea", about_user_id=3, visibility="personal"
    )
    assert "error" in result
    assert await repo_memory.list_memories(ctx.db, "g:100", viewer_id=3) == []


@pytest.mark.asyncio
async def test_owner_can_seed_personal_memory_and_subject_can_delete_it(ctx):
    await _add_member(ctx.db, 2, "Bob")
    owner = replace(ctx, requester_id=1, is_owner=True, display_name="Owner")

    saved = await memory.memory_save(
        owner, text="Prefers simple Japanese", about_user_id=2, visibility="personal"
    )
    assert saved["ok"] is True

    mine = await memory.memory_search(ctx, "Japanese")
    assert [row["text"] for row in mine["results"]] == ["Prefers simple Japanese"]

    # The subject (not the creator) may delete their own personal memory.
    deleted = await memory.memory_delete(ctx, saved["memory_id"])
    assert deleted["ok"] is True
    assert (await memory.memory_search(ctx, "Japanese"))["results"] == []


@pytest.mark.asyncio
async def test_owner_cannot_target_unknown_user(ctx):
    owner = replace(ctx, requester_id=1, is_owner=True)
    result = await memory.memory_save(
        owner, text="Prefers tea", about_user_id=999, visibility="personal"
    )
    assert "error" in result


@pytest.mark.asyncio
async def test_other_users_cannot_delete_someone_elses_personal_memory(ctx):
    saved = await memory.memory_save(
        ctx, text="Reply in simple Japanese", visibility="personal"
    )
    other = replace(ctx, requester_id=3)
    result = await memory.memory_delete(other, saved["memory_id"])
    assert "error" in result
    assert len((await memory.memory_search(ctx, "Japanese"))["results"]) == 1


@pytest.mark.asyncio
async def test_prompt_splits_personal_and_shared_memories(ctx, settings):
    await memory.memory_save(ctx, text="Reply in simple Japanese", visibility="personal")
    await memory.memory_save(ctx, text="Game night is Thursday")

    rows = await repo_memory.list_memories(ctx.db, "g:100", viewer_id=2)
    prompt = PromptBuilder(settings).build_dynamic_system(
        ctx, scope_label="test scope", roster=[], channels=[], memories=rows
    )
    assert "# MEMORIES (shared in this scope" in prompt
    assert "PERSONAL MEMORIES ABOUT THE REQUESTER" in prompt
    assert "Reply in simple Japanese" in prompt
    assert "Game night is Thursday" in prompt

    other = replace(ctx, requester_id=3, display_name="Ada", username="ada")
    other_rows = await repo_memory.list_memories(ctx.db, "g:100", viewer_id=3)
    other_prompt = PromptBuilder(settings).build_dynamic_system(
        other, scope_label="test scope", roster=[], channels=[], memories=other_rows
    )
    assert "Reply in simple Japanese" not in other_prompt
    assert "PERSONAL MEMORIES ABOUT THE REQUESTER" not in other_prompt
    assert "Game night is Thursday" in other_prompt
