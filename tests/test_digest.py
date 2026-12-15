"""Digest generation: local-day windows, storage and usage accounting."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest
from bot.agent.llm import ChatResult
from bot.digest import DigestService


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content
        self.tool_calls = []
        self.reasoning_content = None


class _FakeLLM:
    def __init__(self) -> None:
        self.messages: list[list[dict]] = []

    async def chat(self, messages, **_kwargs) -> ChatResult:
        self.messages.append(messages)
        return ChatResult(_Message("- Bob said hi\n- Amy shared a link"), "fake", 500, 100, 40, 30, 0.001)


@pytest.mark.asyncio
async def test_digest_uses_local_day_and_stores(settings, db, seed_message):
    # 02:00 UTC on Mar 4 is still Mar 3 in America/Chicago (CST, -6).
    await seed_message(
        message_id=1,
        content="late night chat",
        created_at="2026-03-04T02:00:00+00:00",
    )
    await seed_message(
        message_id=2,
        content="next day chat",
        created_at="2026-03-04T15:00:00+00:00",
    )
    llm = _FakeLLM()
    bot = SimpleNamespace(db=db, settings=settings, llm=llm)
    service = DigestService(bot)

    summary = await service.generate_for_day("g:100", 200, date(2026, 3, 3))
    assert summary == "- Bob said hi\n- Amy shared a link"

    row = await db.fetchone("SELECT * FROM digests WHERE scope_id = 'g:100'")
    assert row is not None
    assert row["day"] == "2026-03-03"
    assert row["message_count"] == 1

    prompt = llm.messages[0][1]["content"]
    assert "late night chat" in prompt
    assert "next day chat" not in prompt

    usage = await db.fetchone("SELECT * FROM usage_log WHERE kind = 'digest'")
    assert usage is not None
    assert usage["user_id"] == settings.OWNER_USER_ID


@pytest.mark.asyncio
async def test_digest_skips_empty_day(settings, db):
    bot = SimpleNamespace(db=db, settings=settings, llm=_FakeLLM())
    service = DigestService(bot)
    assert await service.generate_for_day("g:100", 200, date(2026, 3, 3)) is None


@pytest.mark.asyncio
async def test_digest_backfill_yields_to_active_chat(
    settings, db, seed_message, monkeypatch
):
    await seed_message(
        message_id=1,
        content="late night chat",
        created_at="2026-03-04T02:00:00+00:00",
    )
    yielded: list[bool] = []

    async def wait_for_interactive_idle() -> None:
        yielded.append(True)

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("bot.digest.asyncio.sleep", no_sleep)
    bot = SimpleNamespace(
        db=db,
        settings=settings,
        llm=_FakeLLM(),
        wait_for_interactive_idle=wait_for_interactive_idle,
    )
    service = DigestService(bot)
    await service.backfill(days=400)

    assert yielded
