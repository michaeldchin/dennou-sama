"""Owner-configured per-server personality context."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from bot.agent.prompts import PromptBuilder
from bot.agent.tools import admin as admin_tools
from bot.db import repo_settings
from bot.invocation import InvocationHandler


@pytest.mark.asyncio
async def test_scope_persona_is_stored_per_scope(db):
    async with db.atomic() as tx:
        await repo_settings.set_scope_persona(tx, "g:1", "  Be a pirate.  ")
    assert await repo_settings.get_scope_persona(db, "g:1") == "Be a pirate."
    assert await repo_settings.get_scope_persona(db, "g:2") is None

    async with db.atomic() as tx:
        assert await repo_settings.clear_scope_persona(tx, "g:1") is True
        assert await repo_settings.clear_scope_persona(tx, "g:1") is False
    assert await repo_settings.get_scope_persona(db, "g:1") is None


@pytest.mark.asyncio
async def test_scope_persona_rejects_empty_and_long_text(db):
    with pytest.raises(ValueError):
        async with db.atomic() as tx:
            await repo_settings.set_scope_persona(tx, "g:1", "   ")
    with pytest.raises(ValueError):
        async with db.atomic() as tx:
            await repo_settings.set_scope_persona(tx, "g:1", "x" * 2001)
    assert await repo_settings.get_scope_persona(db, "g:1") is None


@pytest.mark.asyncio
async def test_admin_persona_tool_sets_and_clears(ctx):
    result = await admin_tools.admin_set_persona(ctx, text="Talk like a pirate.")

    assert result == {"ok": True, "characters": len("Talk like a pirate.")}
    assert (
        await repo_settings.get_scope_persona(ctx.db, ctx.scope_id) == "Talk like a pirate."
    )

    cleared = await admin_tools.admin_set_persona(ctx, clear=True)
    assert cleared == {"ok": True, "cleared": True}
    assert await repo_settings.get_scope_persona(ctx.db, ctx.scope_id) is None

    error = await admin_tools.admin_set_persona(ctx, text="")
    assert "error" in error


def test_dynamic_prompt_includes_server_persona(ctx, settings):
    prompt = PromptBuilder(settings).build_dynamic_system(
        ctx,
        scope_label="test",
        roster=[],
        channels=[],
        memories=[],
        server_persona="Talk like a pirate.",
    )

    assert "# SERVER PERSONALITY (set by the server owner)" in prompt
    assert "Talk like a pirate." in prompt

    default = PromptBuilder(settings).build_dynamic_system(
        ctx, scope_label="test", roster=[], channels=[], memories=[]
    )
    assert "# SERVER PERSONALITY" not in default


@pytest.mark.asyncio
async def test_invocation_loads_scope_persona_into_prompt(ctx, settings):
    async with ctx.db.atomic() as tx:
        await repo_settings.set_scope_persona(tx, ctx.scope_id, "Talk like a pirate.")
    bot = SimpleNamespace(
        db=ctx.db,
        settings=settings,
        prompts=PromptBuilder(settings),
        features=SimpleNamespace(prompt_snippets=list),
    )
    handler = InvocationHandler(bot)
    message = SimpleNamespace(guild=SimpleNamespace(name="Test Server"))

    prompt = await handler._build_dynamic_system(ctx, message, is_dm=False)

    assert "Talk like a pirate." in prompt
