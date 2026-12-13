"""Identity resolution across usernames, nicknames and manual aliases."""

from __future__ import annotations

import pytest
from bot.agent.tools import users
from bot.db import repo_users


async def _seed_member(db, guild_id=100, user_id=2, username="bob123", global_name="Bob", nick=None):
    async with db.atomic() as tx:
        await repo_users.upsert_user(tx, user_id, username, global_name)
        await repo_users.upsert_member(tx, guild_id, user_id, nick)


@pytest.mark.asyncio
async def test_resolve_by_username_nickname_and_alias(ctx, db):
    await _seed_member(db, user_id=2, username="bob123", global_name="Bob", nick="Bobby")
    await _seed_member(db, user_id=3, username="sam99", global_name="Sam", nick=None)
    async with db.atomic() as tx:
        await repo_users.add_alias(tx, "g:100", 2, "Robert", "manual")

    for query in ("bob123", "Bobby", "Robert"):
        result = await users.resolve_user(ctx, query)
        assert result["candidates"], query
        assert result["candidates"][0]["user_id"] == 2

    result = await users.resolve_user(ctx, "sam")
    assert result["candidates"][0]["user_id"] == 3


@pytest.mark.asyncio
async def test_fuzzy_typo(ctx, db):
    await _seed_member(db, user_id=2, username="bob123", global_name="Bobby", nick=None)
    result = await users.resolve_user(ctx, "boby")
    assert result["candidates"]
    assert result["candidates"][0]["user_id"] == 2
    assert result["candidates"][0]["match_score"] >= 0.75


@pytest.mark.asyncio
async def test_resolve_by_numeric_id(ctx, db):
    await _seed_member(db, user_id=42, username="zed", global_name="Zed")
    result = await users.resolve_user(ctx, "42")
    assert result["candidates"][0]["user_id"] == 42


@pytest.mark.asyncio
async def test_alias_is_scope_local(ctx, db):
    await _seed_member(db, user_id=2, username="bob123", global_name="Bob")
    async with db.atomic() as tx:
        await repo_users.add_alias(tx, "g:200", 2, "Robert", "manual")

    result = await users.resolve_user(ctx, "Robert")
    assert result["candidates"] == []


@pytest.mark.asyncio
async def test_unknown_name(ctx):
    result = await users.resolve_user(ctx, "nobody")
    assert result["candidates"] == []
    assert "note" in result
