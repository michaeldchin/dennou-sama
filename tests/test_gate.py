"""Gatekeeper: blocklist, daily rate limit, budget and credit availability."""

from __future__ import annotations

import pytest
from bot.db import repo_settings, repo_usage
from bot.gate import Gate


@pytest.fixture
def gate(db, settings):
    return Gate(db, settings)


async def _log_request(db, user_id, cost=0.0, request_id="r1"):
    await repo_usage.log_usage(
        db,
        scope_id="g:100",
        user_id=user_id,
        kind="chat",
        est_cost_usd=cost,
        request_id=request_id,
    )


@pytest.mark.asyncio
async def test_owner_bypasses_limits(gate, ctx, db):
    async with db.atomic() as tx:
        await repo_settings.kv_set(tx, "limit_per_day", 0)
    decision = await gate.check_guild_request(user_id=1)
    assert decision.allowed


@pytest.mark.asyncio
async def test_blocked_user(gate, ctx, db):
    async with db.atomic() as tx:
        await repo_settings.block_user(tx, 2, "spam")
    decision = await gate.check_guild_request(user_id=2)
    assert not decision.allowed
    assert decision.reason == "blocked"


@pytest.mark.asyncio
async def test_daily_rate_limit(gate, ctx, db):
    async with db.atomic() as tx:
        await repo_settings.kv_set(tx, "limit_per_day", 2)
    await _log_request(db, 2, request_id="a")
    await _log_request(db, 2, request_id="b")

    decision = await gate.check_guild_request(user_id=2)
    assert not decision.allowed
    assert decision.reason == "rate_limit"
    assert "limit" in decision.message.lower()


@pytest.mark.asyncio
async def test_multiple_calls_same_request_count_once(gate, ctx, db):
    async with db.atomic() as tx:
        await repo_settings.kv_set(tx, "limit_per_day", 2)
    await _log_request(db, 2, request_id="same")
    await _log_request(db, 2, request_id="same")
    decision = await gate.check_guild_request(user_id=2)
    assert decision.allowed


@pytest.mark.asyncio
async def test_daily_budget(gate, ctx, db):
    async with db.atomic() as tx:
        await repo_settings.kv_set(tx, "daily_budget_usd", "0.10")
        await repo_settings.kv_set(tx, "limit_per_day", 1000)
    await _log_request(db, 2, cost=0.20, request_id="costly")

    decision = await gate.check_guild_request(user_id=2)
    assert not decision.allowed
    assert decision.reason == "budget"


@pytest.mark.asyncio
async def test_llm_unavailable(gate, ctx, db):
    async with db.atomic() as tx:
        await repo_settings.kv_set(tx, "llm_unavailable", "1")
    decision = await gate.check_guild_request(user_id=2)
    assert not decision.allowed
    assert decision.reason == "credits"


@pytest.mark.asyncio
async def test_usage_today(gate, ctx, db):
    await _log_request(db, 2, request_id="x")
    info = await gate.usage_today(2)
    assert info["requests"] == 1
    assert info["is_owner"] is False


@pytest.mark.asyncio
async def test_old_usage_outside_today_does_not_count(gate, ctx, db):
    async with db.atomic() as tx:
        await repo_settings.kv_set(tx, "limit_per_day", 1)
        await tx.execute(
            "INSERT INTO usage_log(ts, user_id, kind, est_cost_usd, request_id) "
            "VALUES ('2020-01-01T00:00:00+00:00', 2, 'chat', 0, 'old')"
        )
    decision = await gate.check_guild_request(user_id=2)
    assert decision.allowed
