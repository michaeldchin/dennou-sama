"""Global silence mode: block non-owner requests while background jobs keep running."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from bot.agent.tools import admin as admin_tools
from bot.db import repo_settings
from bot.invocation import InvocationHandler


@pytest.mark.asyncio
async def test_silence_setting_roundtrip(db):
    assert await repo_settings.is_silenced(db) is False
    async with db.atomic() as tx:
        await repo_settings.set_silenced(tx, True)
    assert await repo_settings.is_silenced(db) is True
    async with db.atomic() as tx:
        await repo_settings.set_silenced(tx, False)
    assert await repo_settings.is_silenced(db) is False


@pytest.mark.asyncio
async def test_admin_silence_tool_shows_and_sets(ctx):
    assert await admin_tools.admin_set_silence(ctx) == {"silence_mode": False}
    assert await admin_tools.admin_set_silence(ctx, enabled=True) == {
        "ok": True,
        "silence_mode": True,
    }
    assert await admin_tools.admin_set_silence(ctx) == {"silence_mode": True}


@pytest.mark.asyncio
async def test_silenced_invocation_ignores_non_owner_but_allows_owner(ctx, settings):
    async with ctx.db.atomic() as tx:
        await repo_settings.set_silenced(tx, True)

    bot = SimpleNamespace(
        settings=settings,
        db=ctx.db,
        begin_interactive=lambda: None,
        end_interactive=lambda: None,
    )
    handler = InvocationHandler(bot)
    called: list[int] = []

    async def fake_inner(message, *, scope_id, is_dm):
        called.append(message.author.id)

    handler._handle_inner = fake_inner  # type: ignore[method-assign]

    non_owner = SimpleNamespace(id=1, author=SimpleNamespace(id=ctx.requester_id))
    await handler._handle(non_owner, scope_id=ctx.scope_id, is_dm=False)
    assert called == []

    owner = SimpleNamespace(id=2, author=SimpleNamespace(id=settings.OWNER_USER_ID))
    await handler._handle(owner, scope_id=ctx.scope_id, is_dm=False)
    assert called == [settings.OWNER_USER_ID]


@pytest.mark.asyncio
async def test_silenced_non_owner_dm_gets_no_refusal(ctx, settings):
    async with ctx.db.atomic() as tx:
        await repo_settings.set_silenced(tx, True)

    class _Channel:
        def __init__(self) -> None:
            self.sent: list[object] = []

        async def send(self, *args, **kwargs) -> None:
            self.sent.append((args, kwargs))

    channel = _Channel()
    bot = SimpleNamespace(settings=settings, db=ctx.db)
    handler = InvocationHandler(bot)
    message = SimpleNamespace(author=SimpleNamespace(id=2), channel=channel)

    await handler.refuse_non_owner_dm(message)

    assert channel.sent == []
