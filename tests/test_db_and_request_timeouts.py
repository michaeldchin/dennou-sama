"""Database read concurrency and whole-request timeout behavior."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest
from bot.invocation import InvocationHandler


@pytest.mark.asyncio
async def test_reads_do_not_wait_for_open_write_transaction(db):
    assert db._read_pool is not None

    async def writer() -> None:
        async with db.atomic() as tx:
            await tx.execute(
                "INSERT OR REPLACE INTO kv_settings(key, value) VALUES ('k', 'v')"
            )
            await asyncio.sleep(0.25)

    task = asyncio.create_task(writer())
    await asyncio.sleep(0.03)

    started = time.monotonic()
    await db.scalar("SELECT value FROM kv_settings WHERE key = 'k'")
    elapsed = time.monotonic() - started

    assert elapsed < 0.15
    await task
    assert await db.scalar("SELECT value FROM kv_settings WHERE key = 'k'") == "v"


@pytest.mark.asyncio
async def test_whole_invocation_is_bounded_by_request_timeout():
    sent: list[tuple[str, dict]] = []

    class _Channel:
        id = 1

        async def send(self, content: str, **kwargs) -> None:
            sent.append((content, kwargs))

    async def slow_inner(message, *, scope_id, is_dm) -> None:
        await asyncio.sleep(1)

    bot = SimpleNamespace(
        settings=SimpleNamespace(
            OWNER_USER_ID=1, LLM_REQUEST_TIMEOUT_SECONDS=0.01
        ),
        db=None,
        begin_interactive=lambda: None,
        end_interactive=lambda: None,
    )
    handler = InvocationHandler(bot)
    handler._handle_inner = slow_inner  # type: ignore[method-assign]
    message = SimpleNamespace(
        id=1,
        author=SimpleNamespace(id=1),
        channel=_Channel(),
    )

    await handler._handle(message, scope_id="g:1", is_dm=False)

    assert len(sent) == 1
    assert "too long" in sent[0][0]
