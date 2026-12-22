"""Image generation: Gemini Interactions client, tool, limits and admin settings."""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from bot.agent.tools import admin as admin_tools
from bot.agent.tools import image_gen as image_gen_tools
from bot.agent.tools.admin import admin_usage_report
from bot.db import repo_settings, repo_usage
from bot.image_gen import (
    ImageGenClient,
    ImageGenerationService,
    ImageGenError,
    ImageGenResult,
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


class _FakeImageGenClient:
    enabled = True

    def __init__(self, images: list[tuple[bytes, str]] | None = None) -> None:
        self.images = images if images is not None else [(b"\x89PNG-generated", "image/png")]
        self.calls: list[dict] = []

    async def generate_images(self, images, *, prompt=None, thinking_level=None):
        self.calls.append(
            {
                "images": list(images or []),
                "prompt": prompt,
                "thinking_level": thinking_level,
            }
        )
        return ImageGenResult(
            images=list(self.images),
            text="Here is your generated image.",
            model="gemini-nano-banana-3",
            thinking_level=thinking_level or "minimal",
            prompt_tokens=100,
            completion_tokens=1120,
            latency_ms=25,
            cost_usd=0.000458,
        )


def _image_bot(db, settings, client):
    service = ImageGenerationService(settings, db, client=client)
    return SimpleNamespace(
        image_gen=service,
        link_refresher=None,
        get_channel=lambda _cid: None,
        fetch_channel=None,
    )


def test_image_gen_defaults_favor_fast_thinking(settings):
    assert settings.GEMINI_IMAGE_MODEL == "gemini-nano-banana-3"
    assert settings.GEMINI_IMAGE_THINKING_LEVEL == "minimal"
    assert settings.IMAGE_GEN_DAILY_LIMIT == 15
    assert settings.IMAGE_GEN_ENABLED is True


@pytest.mark.asyncio
async def test_image_gen_client_builds_interactions_request_and_parses_response(settings):
    captured: dict = {}
    png_bytes = b"\x89PNG\r\n\x1a\nfake"

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "id": "v1_test",
                "status": "completed",
                "model": "gemini-nano-banana-3",
                "steps": [
                    {
                        "type": "thought",
                        "summary": [{"type": "text", "text": "planning"}],
                    },
                    {
                        "type": "model_output",
                        "content": [
                            {"type": "text", "text": "Here is your image."},
                            {
                                "type": "image",
                                "mime_type": "image/png",
                                "data": base64.b64encode(png_bytes).decode(),
                            },
                        ],
                    },
                ],
                "usage": {
                    "total_input_tokens": 100,
                    "total_output_tokens": 1120,
                    "total_thought_tokens": 50,
                },
            },
        )

    image_settings = settings.model_copy(
        update={
            "GEMINI_API_KEY": "test-gemini-key",
            "GEMINI_IMAGE_MODEL": "gemini-nano-banana-3",
            "GEMINI_IMAGE_THINKING_LEVEL": "minimal",
            "IMAGE_GEN_ENABLED": True,
        }
    )
    client = ImageGenClient(image_settings)
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await client.generate_images(
            [(b"reference-bytes", "image/png")],
            prompt="turn this into a watercolor",
            thinking_level="minimal",
        )
    finally:
        await client.close()

    assert captured["url"] == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert captured["headers"]["x-goog-api-key"] == "test-gemini-key"
    assert captured["headers"]["api-revision"] == "2026-05-20"
    body = captured["body"]
    assert body["model"] == "gemini-nano-banana-3"
    assert body["response_format"] == {"type": "image"}
    assert body["generation_config"] == {"thinking_level": "minimal"}
    parts = body["input"]
    assert parts[0]["type"] == "image"
    assert parts[0]["mime_type"] == "image/png"
    assert base64.b64decode(parts[0]["data"]) == b"reference-bytes"
    assert parts[1] == {"type": "text", "text": "turn this into a watercolor"}

    assert result.images == [(png_bytes, "image/png")]
    assert result.text == "Here is your image."
    assert result.model == "gemini-nano-banana-3"
    assert result.thinking_level == "minimal"
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 1170
    assert result.cost_usd > 0


@pytest.mark.asyncio
async def test_image_gen_client_can_omit_thinking_for_default(settings):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "steps": [
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "image",
                                "mime_type": "image/jpeg",
                                "data": base64.b64encode(b"jpeg").decode(),
                            }
                        ],
                    }
                ]
            },
        )

    image_settings = settings.model_copy(
        update={"GEMINI_API_KEY": "test-key", "GEMINI_IMAGE_THINKING_LEVEL": "default"}
    )
    client = ImageGenClient(image_settings)
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await client.generate_images(prompt="a cat")
    finally:
        await client.close()

    assert "generation_config" not in captured["body"]
    assert result.images == [(b"jpeg", "image/jpeg")]


@pytest.mark.asyncio
async def test_image_gen_client_parses_generate_content_style_response(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": base64.b64encode(b"alt-png").decode(),
                                    }
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3},
            },
        )

    client = ImageGenClient(
        settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    )
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await client.generate_images(prompt="alt response shape")
    finally:
        await client.close()

    assert result.images == [(b"alt-png", "image/png")]
    assert result.prompt_tokens == 7
    assert result.completion_tokens == 3


@pytest.mark.asyncio
async def test_image_thinking_runtime_override_is_independent_of_vision(ctx, settings):
    image_settings = settings.model_copy(
        update={
            "GEMINI_API_KEY": "test-key",
            "GEMINI_THINKING_LEVEL": "high",
            "GEMINI_IMAGE_THINKING_LEVEL": "minimal",
        }
    )
    service = ImageGenerationService(image_settings, ctx.db, client=_FakeImageGenClient())

    info = await service.thinking_level_info()
    assert info["level"] == "minimal"
    assert info["source"] == "config"

    async with ctx.db.atomic() as tx:
        await repo_settings.set_gemini_thinking_level(tx, "high")
        await repo_settings.set_gemini_image_thinking_level(tx, "medium")
    info = await service.thinking_level_info()
    assert info["level"] == "medium"
    assert info["source"] == "runtime"
    assert await service.current_thinking_level() == "medium"

    async with ctx.db.atomic() as tx:
        assert await repo_settings.clear_gemini_image_thinking_level(tx) is True
    assert await service.current_thinking_level() == "minimal"
    # Vision override is untouched.
    assert await repo_settings.get_gemini_thinking_level(ctx.db) == "high"


@pytest.mark.asyncio
async def test_generate_image_tool_uses_request_image_and_stages_result(
    ctx, settings, seed_message, monkeypatch
):
    await seed_message(
        message_id=1,
        content="please edit this",
        attachment_count=1,
        attachments=[_attachment(101, "source.png")],
        attachment_text="source.png",
    )
    image_settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    fake_client = _FakeImageGenClient()
    ctx.bot = _image_bot(ctx.db, image_settings, fake_client)
    ctx.message_id = 1

    async def fake_fetch(url, **_kwargs):
        return b"reference-image", "image/png"

    monkeypatch.setattr("bot.image_gen.fetch_image_bytes", fake_fetch)

    result = await image_gen_tools.generate_image(
        ctx, prompt="turn this into a watercolor painting"
    )

    assert result["ok"] is True
    assert result["count"] == 1
    assert result["thinking_level"] == "minimal"
    assert result["reference_images"][0]["attachment_id"] == 101
    assert result["images"][0]["filename"] == "generated_1.png"
    assert ctx.pending_files == [("generated_1.png", b"\x89PNG-generated")]

    call = fake_client.calls[0]
    assert call["images"] == [(b"reference-image", "image/png")]
    assert call["prompt"] == "turn this into a watercolor painting"
    assert call["thinking_level"] == "minimal"

    usage = await ctx.db.fetchall(
        "SELECT * FROM usage_log WHERE kind = 'image_gen' AND scope_id = ?",
        (ctx.scope_id,),
    )
    assert len(usage) == 1
    assert usage[0]["user_id"] == ctx.requester_id
    assert usage[0]["model"] == "gemini-nano-banana-3"
    assert usage[0]["request_id"] == ctx.request_id


@pytest.mark.asyncio
async def test_generate_image_tool_supports_text_only_and_thinking_overrides(
    ctx, settings
):
    image_settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    fake_client = _FakeImageGenClient()
    ctx.bot = _image_bot(ctx.db, image_settings, fake_client)

    first = await image_gen_tools.generate_image(
        ctx, prompt="think really hard about a neon cyberpunk cat"
    )
    assert first["ok"] is True
    assert fake_client.calls[-1]["thinking_level"] == "high"
    assert first["thinking_level"] == "high"

    ctx.pending_files.clear()
    second = await image_gen_tools.generate_image(
        ctx, prompt="a simple cat", thinking_level="medium"
    )
    assert second["ok"] is True
    assert fake_client.calls[-1]["thinking_level"] == "medium"

    ctx.pending_files.clear()
    third = await image_gen_tools.generate_image(ctx, prompt="a simple cat")
    assert third["ok"] is True
    assert fake_client.calls[-1]["thinking_level"] == "minimal"

    # The original requester text can also request deep thinking.
    ctx.pending_files.clear()
    ctx.request_text = "generate a cat but think really hard about it"
    fourth = await image_gen_tools.generate_image(ctx, prompt="a neon cat")
    assert fourth["ok"] is True
    assert fake_client.calls[-1]["thinking_level"] == "high"


@pytest.mark.asyncio
async def test_generate_image_tool_uses_reply_target_image(ctx, settings, seed_message, monkeypatch):
    await seed_message(
        message_id=2,
        content="a photo",
        attachment_count=1,
        attachments=[_attachment(102, "reply.png")],
        attachment_text="reply.png",
    )
    await seed_message(message_id=3, content="make it blue")
    image_settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    fake_client = _FakeImageGenClient()
    ctx.bot = _image_bot(ctx.db, image_settings, fake_client)
    ctx.message_id = 3
    ctx.reply_to_message_id = 2

    async def fake_fetch(url, **_kwargs):
        return b"reply-image", "image/png"

    monkeypatch.setattr("bot.image_gen.fetch_image_bytes", fake_fetch)

    result = await image_gen_tools.generate_image(ctx, prompt="make it blue")

    assert result["ok"] is True
    assert fake_client.calls[0]["images"] == [(b"reply-image", "image/png")]


@pytest.mark.asyncio
async def test_generate_image_enforces_daily_limit_except_owner(ctx, settings):
    image_settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    fake_client = _FakeImageGenClient()
    ctx.bot = _image_bot(ctx.db, image_settings, fake_client)

    for index in range(15):
        await repo_usage.log_usage(
            ctx.db,
            scope_id=ctx.scope_id,
            user_id=ctx.requester_id,
            kind="image_gen",
            model="gemini-nano-banana-3",
            request_id=f"img-{index}",
        )

    blocked = await image_gen_tools.generate_image(ctx, prompt="a cat")
    assert "error" in blocked
    assert "limit" in blocked["error"].lower()
    assert blocked["reason"] == "image_limit"
    assert fake_client.calls == []

    owner = replace(ctx, requester_id=1, is_owner=True)
    allowed = await image_gen_tools.generate_image(owner, prompt="a cat")
    assert allowed["ok"] is True
    assert len(fake_client.calls) == 1


@pytest.mark.asyncio
async def test_generate_image_is_scope_locked(ctx, settings, seed_message):
    await seed_message(
        message_id=7,
        scope_id="g:200",
        content="secret",
        attachment_count=1,
        attachments=[_attachment(103, "secret.png")],
        attachment_text="secret.png",
    )
    image_settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    fake_client = _FakeImageGenClient()
    ctx.bot = _image_bot(ctx.db, image_settings, fake_client)

    result = await image_gen_tools.generate_image(
        ctx, prompt="edit it", reference_message_ids=[7]
    )

    assert "error" in result
    assert fake_client.calls == []
    assert ctx.pending_files == []


@pytest.mark.asyncio
async def test_generate_image_disabled_without_api_key(ctx, settings):
    disabled = settings.model_copy(update={"GEMINI_API_KEY": "", "IMAGE_GEN_ENABLED": True})
    ctx.bot = _image_bot(ctx.db, disabled, _FakeImageGenClient())
    # The fake client reports enabled; use the real client to test config gating.
    service = ImageGenerationService(disabled, ctx.db)
    ctx.bot.image_gen = service

    result = await image_gen_tools.generate_image(ctx, prompt="a cat")
    assert "GEMINI_API_KEY" in result["error"]
    assert ctx.pending_files == []
    assert service.enabled is False
    with pytest.raises(ImageGenError):
        await service.generate([], "a cat", scope_id=ctx.scope_id, user_id=ctx.requester_id)


@pytest.mark.asyncio
async def test_admin_image_thinking_tool_and_usage_report(ctx, settings):
    image_settings = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    fake_client = _FakeImageGenClient()
    ctx.bot = _image_bot(ctx.db, image_settings, fake_client)

    shown = await admin_tools.admin_set_gemini_image_thinking(ctx, "show")
    assert shown["ok"] is True
    assert shown["level"] == "minimal"

    changed = await admin_tools.admin_set_gemini_image_thinking(ctx, "high")
    assert changed == {"ok": True, "level": "high", "source": "runtime"}
    invalid = await admin_tools.admin_set_gemini_image_thinking(ctx, "nonsense")
    assert "error" in invalid

    await repo_usage.log_usage(
        ctx.db,
        scope_id=ctx.scope_id,
        user_id=ctx.requester_id,
        kind="image_gen",
        model="gemini-nano-banana-3",
        prompt_tokens=80,
        completion_tokens=1120,
        est_cost_usd=0.00045,
    )

    usage = await admin_tools.admin_gemini_usage(ctx, "today")
    assert usage["image_generation"]["calls"] == 1
    assert usage["image_generation"]["est_cost_usd"] == pytest.approx(0.00045)
    assert usage["image_generation"]["models"][0]["model"] == "gemini-nano-banana-3"
    assert usage["image_thinking"]["level"] == "high"

    report = await admin_usage_report(ctx, "today")
    assert report["gemini_image_generation"]["calls"] == 1
    assert report["gemini_image_generation"]["est_cost_usd"] == pytest.approx(0.00045)

    reset = await admin_tools.admin_set_gemini_image_thinking(ctx, "reset")
    assert reset["ok"] is True
    assert reset["level"] == "minimal"
    assert reset["source"] == "config"
