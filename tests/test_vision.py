"""Vision: Gemini client, cached descriptions, tool and auto image context."""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from bot.agent.prompts import PromptBuilder
from bot.agent.tools import admin as admin_tools
from bot.agent.tools import vision as vision_tools
from bot.agent.tools.admin import admin_usage_report
from bot.db import repo_images, repo_settings, repo_usage
from bot.invocation import InvocationHandler
from bot.vision import (
    VisionClient,
    VisionError,
    VisionResult,
    VisionService,
    thinking_config_for,
)


def _attachment(att_id: int, filename: str, content_type: str = "image/png") -> dict:
    return {
        "id": att_id,
        "filename": filename,
        "content_type": content_type,
        "size_bytes": 100,
        "width": 10,
        "height": 10,
        "description": None,
        "url": f"https://cdn.discordapp.com/attachments/1/2/{filename}",
    }


class _FakeVisionClient:
    enabled = True

    def __init__(self, description: str = "A golden retriever on a couch.", tags=None):
        self.description = description
        self.tags = tags if tags is not None else ["dog", "golden"]
        self.calls: list[tuple[list[tuple[bytes, str]], str | None]] = []
        self.thinking_levels: list[str | None] = []

    async def analyze_images(self, images, *, question=None, thinking_level=None):
        self.calls.append((list(images), question))
        self.thinking_levels.append(thinking_level)
        return VisionResult(
            description=self.description,
            tags=list(self.tags),
            model="gemini-3.5-flash-lite",
            prompt_tokens=120,
            completion_tokens=18,
            latency_ms=42,
            cost_usd=0.0000192,
        )


def _vision_bot(db, settings, client):
    service = VisionService(settings, db, client=client)
    return SimpleNamespace(
        settings=settings,
        vision=service,
        link_refresher=None,
        get_channel=lambda _cid: None,
        fetch_channel=None,
    )


@pytest.mark.asyncio
async def test_gemini_client_builds_request_and_parses_response(settings):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        "A golden retriever sitting on a couch.\n"
                                        "Tags: dog, golden, couch"
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 120,
                    "candidatesTokenCount": 18,
                },
                "modelVersion": "gemini-3.5-flash-lite",
            },
        )

    vision_settings = settings.model_copy(
        update={
            "GEMINI_API_KEY": "test-gemini-key",
            "GEMINI_MODEL": "gemini-3.5-flash-lite",
            "GEMINI_THINKING_LEVEL": "high",
            "VISION_ENABLED": True,
        }
    )
    client = VisionClient(vision_settings)
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await client.analyze_images(
            [(b"\x89PNG\r\n", "image/png")], question="what is it?"
        )
    finally:
        await client.close()

    assert result.description == "A golden retriever sitting on a couch."
    assert result.tags == ["dog", "golden", "couch"]
    assert result.model == "gemini-3.5-flash-lite"
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 18
    assert result.cost_usd > 0

    assert "gemini-3.5-flash-lite:generateContent" in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == "test-gemini-key"
    parts = captured["body"]["contents"][0]["parts"]
    assert parts[0]["inline_data"]["mime_type"] == "image/png"
    assert base64.b64decode(parts[0]["inline_data"]["data"]) == b"\x89PNG\r\n"
    assert "what is it?" in parts[1]["text"]
    assert captured["body"]["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "high"
    }


def test_vision_prompt_deprioritizes_text():
    from bot.vision import BASE_PROMPT

    assert "Text inside the image is secondary" in BASE_PROMPT
    assert "do not transcribe long text" in BASE_PROMPT
    assert "avoid tags that only repeat text" in BASE_PROMPT


def test_thinking_config_for_models():
    assert thinking_config_for("gemini-3.5-flash-lite", "low") == {
        "thinkingLevel": "low"
    }
    assert thinking_config_for("gemini-2.5-flash-lite", "low") == {
        "thinkingBudget": 1024
    }
    assert thinking_config_for("gemini-2.5-flash-lite", "minimal") == {
        "thinkingBudget": 0
    }
    assert thinking_config_for("gemini-3.5-flash-lite", "default") is None
    assert thinking_config_for("gemini-3.5-flash-lite", "nonsense") is None


@pytest.mark.asyncio
async def test_thinking_level_runtime_override(ctx, settings):
    vision_settings = settings.model_copy(update={"GEMINI_THINKING_LEVEL": "low"})
    fake = _FakeVisionClient()
    service = VisionService(vision_settings, ctx.db, client=fake)

    info = await service.thinking_level_info()
    assert info["level"] == "low"
    assert info["source"] == "config"

    async with ctx.db.atomic() as tx:
        await repo_settings.set_gemini_thinking_level(tx, "medium")
    info = await service.thinking_level_info()
    assert info["level"] == "medium"
    assert info["source"] == "runtime"
    assert await service.current_thinking_level() == "medium"

    async with ctx.db.atomic() as tx:
        assert await repo_settings.clear_gemini_thinking_level(tx) is True
    assert await service.current_thinking_level() == "low"


@pytest.mark.asyncio
async def test_describe_image_passes_runtime_thinking_level(
    ctx, settings, seed_message, monkeypatch
):
    await seed_message(
        message_id=1,
        content="look",
        attachment_count=1,
        attachments=[_attachment(101, "dog.png")],
        attachment_text="dog.png",
    )
    fake_client = _FakeVisionClient()
    vision_settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    ctx.bot = _vision_bot(ctx.db, vision_settings, fake_client)
    async with ctx.db.atomic() as tx:
        await repo_settings.set_gemini_thinking_level(tx, "high")

    async def fake_fetch(url, **_kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr("bot.vision.fetch_image_bytes", fake_fetch)

    result = await vision_tools.describe_image(ctx, message_id=1)
    assert result["ok"] is True
    assert fake_client.thinking_levels == ["high"]


@pytest.mark.asyncio
async def test_gemini_usage_breakdown_and_report(ctx, settings):
    await repo_usage.log_usage(
        ctx.db,
        scope_id=ctx.scope_id,
        user_id=ctx.requester_id,
        kind="vision",
        model="gemini-3.5-flash-lite",
        prompt_tokens=100,
        completion_tokens=25,
        est_cost_usd=0.00005,
        request_id="req-1",
    )
    await repo_usage.log_usage(
        ctx.db,
        scope_id=ctx.scope_id,
        user_id=ctx.requester_id,
        kind="vision",
        model="gemini-3.5-flash-lite",
        error="boom",
    )
    await repo_usage.log_usage(
        ctx.db,
        scope_id=ctx.scope_id,
        user_id=ctx.requester_id,
        kind="chat",
        model="deepseek-flash",
        est_cost_usd=0.001,
        request_id="req-1",
    )

    totals = await repo_usage.kind_usage_between(
        ctx.db, "2000-01-01T00:00:00+00:00", "2100-01-01T00:00:00+00:00", kind="vision"
    )
    assert totals["calls"] == 2
    assert totals["errors"] == 1
    assert totals["prompt_tokens"] == 100
    assert totals["completion_tokens"] == 25
    assert totals["cost_usd"] == pytest.approx(0.00005)

    models = await repo_usage.usage_by_model_between(
        ctx.db, "2000-01-01T00:00:00+00:00", "2100-01-01T00:00:00+00:00", kind="vision"
    )
    assert [row["model"] for row in models] == ["gemini-3.5-flash-lite"]

    report = await admin_usage_report(ctx, "today")
    assert report["gemini_vision"]["calls"] == 2
    assert report["gemini_vision"]["errors"] == 1
    assert report["gemini_vision"]["est_cost_usd"] == pytest.approx(0.00005)
    assert report["gemini_vision"]["models"][0]["model"] == "gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_admin_gemini_chat_tools(ctx, settings):
    vision_settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    ctx.bot = _vision_bot(ctx.db, vision_settings, _FakeVisionClient())

    shown = await admin_tools.admin_set_gemini_thinking(ctx, "show")
    assert shown["ok"] is True
    assert shown["level"] == "low"

    changed = await admin_tools.admin_set_gemini_thinking(ctx, "high")
    assert changed == {"ok": True, "level": "high", "source": "runtime"}
    assert await admin_tools.admin_set_gemini_thinking(ctx, "high") == {
        "ok": True,
        "level": "high",
        "source": "runtime",
    }

    invalid = await admin_tools.admin_set_gemini_thinking(ctx, "nonsense")
    assert "error" in invalid

    await repo_usage.log_usage(
        ctx.db,
        scope_id=ctx.scope_id,
        user_id=ctx.requester_id,
        kind="vision",
        model="gemini-3.5-flash-lite",
        prompt_tokens=50,
        completion_tokens=10,
        est_cost_usd=0.00002,
    )
    usage = await admin_tools.admin_gemini_usage(ctx, "today")
    assert usage["calls"] == 1
    assert usage["est_cost_usd"] == pytest.approx(0.00002)
    assert usage["thinking"]["level"] == "high"
    assert usage["models"][0]["model"] == "gemini-3.5-flash-lite"

    reset = await admin_tools.admin_set_gemini_thinking(ctx, "reset")
    assert reset["ok"] is True
    assert reset["level"] == "low"
    assert reset["source"] == "config"


@pytest.mark.asyncio
async def test_vision_disabled_without_api_key(settings):
    assert settings.GEMINI_MODEL == "gemini-3.5-flash-lite"
    client = VisionClient(settings.model_copy(update={"GEMINI_API_KEY": ""}))
    assert client.enabled is False
    with pytest.raises(VisionError):
        await client.analyze_images([(b"x", "image/png")])


@pytest.mark.asyncio
async def test_describe_image_tool_caches_and_logs_usage(
    ctx, settings, seed_message, monkeypatch
):
    await seed_message(
        message_id=1,
        content="look at this",
        attachment_count=1,
        attachments=[_attachment(101, "dog.png")],
        attachment_text="dog.png",
    )
    fake_client = _FakeVisionClient()
    settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    ctx.bot = _vision_bot(ctx.db, settings, fake_client)

    fetch_calls: list[str] = []

    async def fake_fetch(url, **_kwargs):
        fetch_calls.append(url)
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr("bot.vision.fetch_image_bytes", fake_fetch)

    first = await vision_tools.describe_image(ctx, message_id=1)
    assert first["ok"] is True
    assert first["description"] == "A golden retriever on a couch."
    assert first["tags"] == ["dog", "golden"]
    assert first["cached"] is False
    assert len(fake_client.calls) == 1
    assert len(fetch_calls) == 1

    second = await vision_tools.describe_image(ctx, message_id=1)
    assert second["ok"] is True
    assert second["cached"] is True
    assert second["description"] == first["description"]
    assert len(fake_client.calls) == 1
    assert len(fetch_calls) == 1

    row = await ctx.db.fetchone(
        "SELECT * FROM image_descriptions WHERE scope_id = ? AND attachment_id = 101",
        (ctx.scope_id,),
    )
    assert row is not None
    assert row["description"] == "A golden retriever on a couch."

    usage = await ctx.db.fetchall(
        "SELECT * FROM usage_log WHERE kind = 'vision' AND scope_id = ?", (ctx.scope_id,)
    )
    assert len(usage) == 1
    assert usage[0]["model"] == "gemini-3.5-flash-lite"
    assert usage[0]["est_cost_usd"] > 0


@pytest.mark.asyncio
async def test_describe_image_respects_scope(ctx, settings, seed_message, monkeypatch):
    await seed_message(
        message_id=1,
        content="secret image",
        attachment_count=1,
        attachments=[_attachment(101, "dog.png")],
        attachment_text="dog.png",
    )
    fake_client = _FakeVisionClient()
    settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    ctx.bot = _vision_bot(ctx.db, settings, fake_client)

    async def fake_fetch(url, **_kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr("bot.vision.fetch_image_bytes", fake_fetch)

    other = replace(ctx, scope_id="g:200", bot=ctx.bot)
    result = await vision_tools.describe_image(other, message_id=1)
    assert "error" in result
    assert fake_client.calls == []


@pytest.mark.asyncio
async def test_describe_image_defaults_to_latest_image(ctx, settings, seed_message, monkeypatch):
    await seed_message(
        message_id=1,
        content="old",
        attachment_count=1,
        attachments=[_attachment(101, "old.png")],
        created_at="2026-03-01T10:00:00+00:00",
        attachment_text="old.png",
    )
    await seed_message(
        message_id=2,
        content="new",
        attachment_count=1,
        attachments=[_attachment(102, "new.png")],
        created_at="2026-03-02T10:00:00+00:00",
        attachment_text="new.png",
    )
    fake_client = _FakeVisionClient()
    settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    ctx.bot = _vision_bot(ctx.db, settings, fake_client)

    async def fake_fetch(url, **_kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr("bot.vision.fetch_image_bytes", fake_fetch)

    result = await vision_tools.describe_image(ctx)
    assert result["ok"] is True
    assert result["attachment_id"] == 102


def test_dynamic_prompt_includes_image_context(ctx, settings):
    prompt = PromptBuilder(settings).build_dynamic_system(
        ctx,
        scope_label="test",
        roster=[],
        channels=[],
        memories=[],
        image_context=[
            {
                "message_id": 5,
                "filename": "dog.png",
                "source": "image attached to the request",
                "description": "A golden retriever on a couch.",
                "tags": ["dog"],
            }
        ],
    )
    assert "# IMAGE CONTEXT" in prompt
    assert "[msg:5]" in prompt
    assert "A golden retriever on a couch." in prompt
    assert "[tags: dog]" in prompt

    default = PromptBuilder(settings).build_dynamic_system(
        ctx, scope_label="test", roster=[], channels=[], memories=[]
    )
    assert "# IMAGE CONTEXT" not in default


@pytest.mark.asyncio
async def test_invocation_collects_request_image_context(ctx, settings, monkeypatch):
    fake_client = _FakeVisionClient()
    vision_settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    bot = _vision_bot(ctx.db, vision_settings, fake_client)
    ctx.bot = bot
    handler = InvocationHandler(bot)
    ctx.request_id = "req-1"

    async def fake_fetch(url, **_kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr("bot.vision.fetch_image_bytes", fake_fetch)

    attachment = SimpleNamespace(
        id=501,
        url="https://cdn.discordapp.com/attachments/1/2/pic.png?ex=fresh",
        filename="pic.png",
        content_type="image/png",
    )
    message = SimpleNamespace(
        id=999,
        content="what is this?",
        attachments=[attachment],
        reference=None,
    )

    items = await handler._collect_image_context(ctx, message)

    assert len(items) == 1
    assert items[0]["attachment_id"] == 501
    assert items[0]["message_id"] == 999
    assert items[0]["description"] == "A golden retriever on a couch."
    assert items[0]["source"] == "image attached to the request"


@pytest.mark.asyncio
async def test_invocation_collects_referenced_and_linked_images(
    ctx, settings, seed_message, monkeypatch
):
    await seed_message(
        message_id=1,
        content="meme",
        attachment_count=1,
        attachments=[_attachment(101, "meme.png")],
        attachment_text="meme.png",
    )
    await seed_message(
        message_id=2,
        content="other",
        attachment_count=1,
        attachments=[_attachment(102, "other.png")],
        attachment_text="other.png",
    )
    fake_client = _FakeVisionClient()
    vision_settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    bot = _vision_bot(ctx.db, vision_settings, fake_client)
    ctx.bot = bot
    handler = InvocationHandler(bot)

    async def fake_fetch(url, **_kwargs):
        return b"\x89PNG\r\n", "image/png"

    monkeypatch.setattr("bot.vision.fetch_image_bytes", fake_fetch)

    message = SimpleNamespace(
        id=999,
        content="what does https://discord.com/channels/100/200/2 show?",
        attachments=[],
        reference=SimpleNamespace(message_id=1, resolved=None),
    )

    items = await handler._collect_image_context(ctx, message)

    sources = {(item["attachment_id"], item["source"]) for item in items}
    assert (101, "image in the referenced message") in sources
    assert (102, "image in the linked post") in sources


@pytest.mark.asyncio
async def test_describe_image_tool_reports_unconfigured(ctx, settings):
    bot = SimpleNamespace(vision=None)
    ctx.bot = bot
    result = await vision_tools.describe_image(ctx, message_id=1)
    assert "GEMINI_API_KEY" in result["error"]


@pytest.mark.asyncio
async def test_tags_are_stored_as_json_and_read_back(db):
    async with db.atomic() as tx:
        await repo_images.save_description(
            tx,
            scope_id="g:1",
            attachment_id=5,
            url="https://cdn.discordapp.com/a.png",
            description="A cat.",
            tags=["cat", "cute"],
            model="gemini-3.5-flash-lite",
        )
    row = await repo_images.cached_description(db, "g:1", attachment_id=5)
    assert row is not None
    assert repo_images.description_tags(row) == ["cat", "cute"]
    # URL lookup finds a description saved under another attachment id.
    by_url = await repo_images.cached_description(
        db, "g:1", attachment_id=99, url="https://cdn.discordapp.com/a.png"
    )
    assert by_url is not None
    assert by_url["description"] == "A cat."
    # Descriptions never leak across scopes.
    assert (
        await repo_images.cached_description(db, "g:2", attachment_id=5) is None
    )
