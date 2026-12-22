"""Daily Gemini spend alerts: $1/$2 thresholds, fallback pending and concurrency."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from bot.agent.tools import image_gen as image_gen_tools
from bot.db import repo_settings, repo_usage
from bot.gemini_alerts import GeminiSpendMonitor, check_gemini_spend_for_ctx
from bot.image_gen import ImageGenResult


class _Channel:
    def __init__(self, channel_id: int = 200) -> None:
        self.id = channel_id
        self.sent: list[tuple[str, dict]] = []

    async def send(self, content: str, **kwargs) -> None:
        self.sent.append((content, kwargs))


def _bot(db, settings, channel: _Channel | None = None):
    return SimpleNamespace(
        db=db,
        settings=settings,
        get_channel=lambda channel_id: channel if channel and channel.id == channel_id else None,
        fetch_channel=None,
    )


async def _log_gemini_spend(
    db, settings, cost: float, *, kind: str = "vision", request_id: str = "r"
) -> None:
    await repo_usage.log_usage(
        db,
        scope_id="g:100",
        user_id=2,
        kind=kind,
        model="gemini-3.5-flash-lite",
        prompt_tokens=10,
        completion_tokens=10,
        est_cost_usd=cost,
        request_id=request_id,
    )


@pytest.mark.asyncio
async def test_gemini_spend_alert_fires_once_per_dollar(db, settings):
    channel = _Channel()
    monitor = GeminiSpendMonitor(_bot(db, settings, channel))

    await _log_gemini_spend(db, settings, 0.60, request_id="a")
    assert await monitor.check(channel_id=200) == []
    assert channel.sent == []

    # A vision + image-generation call combination crosses $1.
    await _log_gemini_spend(db, settings, 0.45, kind="image_gen", request_id="b")
    assert await monitor.check(channel_id=200) == [1]
    assert len(channel.sent) == 1
    content, kwargs = channel.sent[0]
    assert "<@1>" in content
    assert "$1" in content
    assert "1.05" in content
    assert kwargs["allowed_mentions"].everyone is False

    # Same spend does not re-alert.
    assert await monitor.check(channel_id=200) == []
    assert len(channel.sent) == 1

    # The next dollar gets its own ping.
    await _log_gemini_spend(db, settings, 1.10, request_id="c")
    assert await monitor.check(channel_id=200) == [2]
    assert len(channel.sent) == 2
    assert "$2" in channel.sent[-1][0]


@pytest.mark.asyncio
async def test_gemini_spend_jump_alerts_each_crossed_dollar(db, settings):
    channel = _Channel()
    monitor = GeminiSpendMonitor(_bot(db, settings, channel))
    await _log_gemini_spend(db, settings, 2.30)

    assert await monitor.check(channel_id=200) == [1, 2]
    assert len(channel.sent) == 2
    assert "$1" in channel.sent[0][0]
    assert "$2" in channel.sent[1][0]


@pytest.mark.asyncio
async def test_gemini_spend_alert_falls_back_to_next_invocation(db, settings):
    channel = _Channel()
    monitor = GeminiSpendMonitor(_bot(db, settings, channel))
    await _log_gemini_spend(db, settings, 1.05)

    # No channel available: threshold is claimed and queued.
    assert await monitor.check() == [1]
    assert channel.sent == []

    # Next invocation with a channel delivers the queued ping.
    assert await monitor.check(channel=channel, channel_id=200) == []
    assert len(channel.sent) == 1
    assert "$1" in channel.sent[0][0]

    # Delivered pending alert is not repeated.
    assert await monitor.check(channel=channel, channel_id=200) == []
    assert len(channel.sent) == 1


@pytest.mark.asyncio
async def test_gemini_spend_alert_retries_when_channel_lookup_fails(db, settings):
    logs = _Channel()
    bot = _bot(db, settings, None)

    async def fetch_channel(channel_id: int):
        assert channel_id == 200
        return logs

    bot.fetch_channel = fetch_channel
    monitor = GeminiSpendMonitor(bot)
    await _log_gemini_spend(db, settings, 1.10)

    assert await monitor.check(channel_id=200) == [1]
    assert len(logs.sent) == 1


@pytest.mark.asyncio
async def test_gemini_spend_alert_is_safe_under_concurrent_checks(db, settings):
    channel = _Channel()
    monitor = GeminiSpendMonitor(_bot(db, settings, channel))
    await _log_gemini_spend(db, settings, 1.05)

    results = await asyncio.gather(
        monitor.check(channel_id=200),
        monitor.check(channel_id=200),
        monitor.check(channel=channel, channel_id=200),
    )

    assert sum(len(result) for result in results) == 1
    assert len(channel.sent) == 1


@pytest.mark.asyncio
async def test_gemini_spend_alert_resets_on_new_day(db, settings):
    channel = _Channel()
    monitor = GeminiSpendMonitor(_bot(db, settings, channel))
    async with db.atomic() as tx:
        await repo_settings.kv_set(tx, "gemini_spend_alert_day", "2000-01-01")
        await repo_settings.kv_set(tx, "gemini_spend_alert_threshold", "9")
    await _log_gemini_spend(db, settings, 1.05)

    assert await monitor.check(channel_id=200) == [1]
    assert len(channel.sent) == 1


@pytest.mark.asyncio
async def test_check_helper_uses_context_channel(ctx):
    channel = _Channel(200)
    monitor = GeminiSpendMonitor(_bot(ctx.db, ctx.settings, channel))
    await _log_gemini_spend(ctx.db, ctx.settings, 1.05)
    ctx.bot = SimpleNamespace(gemini_spend=monitor, get_channel=lambda cid: channel)
    ctx.channel_id = 200

    await check_gemini_spend_for_ctx(ctx)

    assert len(channel.sent) == 1
    assert "$1" in channel.sent[0][0]


@pytest.mark.asyncio
async def test_image_generation_tool_triggers_spend_alert(ctx):
    channel = _Channel(200)
    monitor = GeminiSpendMonitor(_bot(ctx.db, ctx.settings, channel))

    class _Service:
        enabled = True

        async def generate(self, images, prompt=None, **kwargs):
            await repo_usage.log_usage(
                ctx.db,
                scope_id=ctx.scope_id,
                user_id=ctx.requester_id,
                kind="image_gen",
                model="gemini-nano-banana-3",
                est_cost_usd=1.05,
            )
            return ImageGenResult(
                images=[(b"png", "image/png")],
                text="",
                model="gemini-nano-banana-3",
                thinking_level="minimal",
                prompt_tokens=10,
                completion_tokens=10,
                latency_ms=1,
                cost_usd=1.05,
            )

    ctx.bot = SimpleNamespace(
        image_gen=_Service(),
        gemini_spend=monitor,
        link_refresher=None,
        get_channel=lambda channel_id: channel if channel_id == 200 else None,
        fetch_channel=None,
    )
    ctx.channel_id = 200

    result = await image_gen_tools.generate_image(ctx, prompt="a neon cat")

    assert result["ok"] is True
    assert len(channel.sent) == 1
    assert "$1" in channel.sent[0][0]
