"""Scope isolation is security-critical: every tool must stay inside one scope."""

from __future__ import annotations

from dataclasses import replace

import pytest
from bot.agent.tools import calendar as calendar_tools
from bot.agent.tools import history, memory
from bot.formatting import format_reply


@pytest.mark.asyncio
async def test_search_cannot_see_other_scope(ctx, seed_message):
    await seed_message(message_id=1, content="secret guild one fact", scope_id="g:100")
    await seed_message(
        message_id=2, content="secret guild two fact", scope_id="g:200", guild_id=200, channel_id=300
    )
    await seed_message(message_id=3, content="secret dm fact", scope_id="dm:1", guild_id=None)

    result = await history.search_messages(ctx, query="secret")
    assert result["total"] == 1
    assert "secret guild one fact" in result["results"][0]
    assert all("guild two" not in line for line in result["results"])


@pytest.mark.asyncio
async def test_context_rejects_foreign_message(ctx, seed_message):
    await seed_message(message_id=2, scope_id="g:200", guild_id=200, channel_id=300)
    result = await history.get_message_context(ctx, message_id=2)
    assert "error" in result


@pytest.mark.asyncio
async def test_memory_is_scoped(ctx, seed_message):
    saved = await memory.memory_save(ctx, text="Sam is allergic to shrimp")
    assert saved["ok"] is True

    other = replace(ctx, scope_id="g:200")
    found = await memory.memory_search(other, "shrimp")
    assert found["results"] == []


@pytest.mark.asyncio
async def test_calendar_is_scoped(ctx):
    created = await calendar_tools.calendar_create_event(
        ctx, title="Game night", start="2026-03-06T20:00"
    )
    assert created["ok"] is True

    other = replace(ctx, scope_id="g:200")
    events = await calendar_tools.calendar_list_events(other)
    assert events["events"] == []


@pytest.mark.asyncio
async def test_citation_links_are_dropped_across_scopes(db, ctx, seed_message):
    await seed_message(message_id=111111111111111111, scope_id="g:100", content="mine")
    await seed_message(
        message_id=222222222222222222,
        scope_id="g:200",
        guild_id=200,
        channel_id=300,
        content="theirs",
    )
    text = (
        "See [[msg:111111111111111111]] and [[msg:222222222222222222]] "
        "and [[msg:999999999999999999]]."
    )
    rendered = await format_reply(db, scope_id="g:100", guild_id=100, text=text, tz=ctx.tz)
    assert "[[msg:" not in rendered
    assert "222222222222222222" not in rendered
    assert "999999999999999999" not in rendered
    assert "discord.com/channels/100/200/111111111111111111" in rendered
