"""Reaction-based popularity: stored totals and the popular_messages look-back."""

from __future__ import annotations

import pytest
from bot.agent.tools import history
from bot.db import repo_messages


@pytest.mark.asyncio
async def test_reaction_count_stored_on_upsert(ctx, seed_message):
    await seed_message(message_id=10, reactions={"👍": 3, "🔥": 2})
    row = await repo_messages.get_message(ctx.db, "g:100", 10)
    assert row["reaction_count"] == 5


@pytest.mark.asyncio
async def test_set_reactions_updates_total(ctx, seed_message):
    await seed_message(message_id=10, reactions={"👍": 2})
    async with ctx.db.atomic() as tx:
        await repo_messages.set_reactions(tx, 10, "g:100", {"👍": 4, "🎉": 1})
    row = await repo_messages.get_message(ctx.db, "g:100", 10)
    assert row["reaction_count"] == 5


@pytest.mark.asyncio
async def test_popular_messages_orders_and_filters(ctx, seed_message):
    await seed_message(message_id=1, content="meh", reactions={"👍": 1})
    await seed_message(message_id=2, content="good", reactions={"👍": 4})
    await seed_message(message_id=3, content="best", reactions={"🔥": 10, "👍": 5})
    await seed_message(message_id=4, content="bot", is_bot=1, reactions={"👍": 100})

    result = await repo_messages.popular_messages(ctx.db, "g:100", min_reactions=0)
    assert [int(r["id"]) for r in result["rows"]] == [3, 2, 1]  # bots excluded
    assert result["total"] == 3

    result = await repo_messages.popular_messages(
        ctx.db, "g:100", min_reactions=10, include_bots=True
    )
    assert [int(r["id"]) for r in result["rows"]] == [4, 3]


@pytest.mark.asyncio
async def test_popular_messages_tool(ctx, seed_message, seeded_channel):
    await seed_message(message_id=1, content="meh", reactions={"👍": 1})
    await seed_message(message_id=2, content="good", reactions={"👍": 4})
    result = await history.popular_messages(ctx, min_reactions=0)
    assert result["total"] == 2
    assert "[msg:2]" in result["results"][0]
    assert "[4 reactions]" in result["results"][0]
