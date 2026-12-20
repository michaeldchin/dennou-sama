"""External/embedded image links are stored as taggable, recallable images."""

from __future__ import annotations

from types import SimpleNamespace

import bot.link_refresh as link_refresh
import httpx
import pytest
from bot.agent.tools import images as images_tool
from bot.db import repo_images
from bot.ingest.normalize import attachment_rows
from bot.link_refresh import LinkRefresher, fetch_image_bytes
from bot.vision import VisionResult, VisionService


def _media(url: str, proxy_url: str | None = None, width: int | None = None, height: int | None = None):
    return SimpleNamespace(url=url, proxy_url=proxy_url, width=width, height=height)


def _fx_message(message_id: int = 42):
    proxy = (
        "https://images-ext-1.discordapp.net/external/abc123/"
        "https/gif.fxtwitter.com/tweet_video/HEJWacmaMAAtH4o.webp"
        "?animated=true&width=320&height=320"
    )
    embed = SimpleNamespace(
        type="rich",
        image=_media(
            "https://gif.fxtwitter.com/tweet_video/HEJWacmaMAAtH4o.webp",
            proxy,
            width=320,
            height=320,
        ),
        # Site/author-style thumbnail must not be mistaken for the media.
        thumbnail=_media("https://assets.fxembed.com/logos/fxtwitter64.png"),
    )
    return SimpleNamespace(
        id=message_id,
        attachments=[],
        embeds=[embed],
        content="https://gif.fxtwitter.com/tweet_video/HEJWacmaMAAtH4o.webp",
    )


def test_attachment_rows_capture_embed_image_and_dedupe_content_url():
    message = _fx_message()
    rows = attachment_rows(message, "g:100")
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] < 0  # synthetic id, never collides with a Discord snowflake
    assert row["content_type"] == "image/webp"
    assert row["filename"] == "HEJWacmaMAAtH4o.webp"
    assert row["url"] == "https://gif.fxtwitter.com/tweet_video/HEJWacmaMAAtH4o.webp"
    assert row["fresh_url"].startswith("https://images-ext-1.discordapp.net/external/")
    assert row["width"] == 320 and row["height"] == 320

    again = attachment_rows(message, "g:100")
    assert again[0]["id"] == row["id"]


def test_attachment_rows_capture_bare_image_url_and_twitter_format():
    message = SimpleNamespace(
        id=77,
        attachments=[],
        embeds=[],
        content=(
            "look https://pbs.twimg.com/media/ABC123?format=jpg&name=small "
            "and https://example.com/not-an-image"
        ),
    )
    rows = attachment_rows(message, "g:100")
    assert len(rows) == 1
    assert rows[0]["content_type"] == "image/jpeg"
    assert rows[0]["filename"] == "ABC123.jpg"
    assert "format=jpg" in rows[0]["url"]
    assert rows[0]["id"] < 0


def test_attachment_rows_capture_direct_image_embed_thumbnail():
    embed = SimpleNamespace(
        type="image",
        image=None,
        thumbnail=_media("https://cdn.example.com/pics/cat.webp"),
    )
    message = SimpleNamespace(id=88, attachments=[], embeds=[embed], content="")
    rows = attachment_rows(message, "g:100")
    assert len(rows) == 1
    assert rows[0]["content_type"] == "image/webp"
    assert rows[0]["filename"] == "cat.webp"


@pytest.mark.asyncio
async def test_external_image_can_be_tagged_and_recalled(
    ctx, seed_message, monkeypatch
):
    rows = attachment_rows(_fx_message(message_id=100), ctx.scope_id)
    await seed_message(
        message_id=100,
        content="https://gif.fxtwitter.com/tweet_video/HEJWacmaMAAtH4o.webp",
        attachment_count=len(rows),
        attachments=rows,
        attachment_text="HEJWacmaMAAtH4o.webp",
    )
    bot = SimpleNamespace(
        link_refresher=LinkRefresher(SimpleNamespace(db=ctx.db)),
        get_channel=lambda _cid: SimpleNamespace(id=200),
        fetch_channel=None,
    )
    ctx.bot = bot

    latest = await repo_images.latest_image(ctx.db, ctx.scope_id, channel_id=200)
    assert int(latest["id"]) == rows[0]["id"]

    tagged = await images_tool.image_tag(ctx, tags="guru")
    assert tagged["ok"] is True
    assert tagged["attachment_id"] == rows[0]["id"]
    assert tagged["tags"] == ["guru"]

    calls: list[tuple[str, bool]] = []

    async def fake_fetch(url, **kwargs):
        calls.append((url, bool(kwargs.get("allow_external"))))
        return b"RIFF....WEBP", "image/webp"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)

    result = await images_tool.recall_image(ctx, tags=["guru"])
    assert result["ok"] is True
    assert result["attached"][0]["attachment_id"] == rows[0]["id"]
    assert ctx.pending_files and ctx.pending_files[0][0].endswith(".webp")
    # The cached Discord proxy URL is used first, with external fetch allowed.
    assert "images-ext-1.discordapp.net" in calls[0][0]
    assert calls[0][1] is True

    # Without the cached proxy, direct external URLs are fetched (random bypasses cache).
    ctx.pending_files.clear()
    reroll = await images_tool.recall_image(ctx, tags=["guru"], sort="random")
    assert reroll["ok"] is True
    assert calls[-1][0] == "https://gif.fxtwitter.com/tweet_video/HEJWacmaMAAtH4o.webp"
    assert calls[-1][1] is True


@pytest.mark.asyncio
async def test_vision_caches_descriptions_for_external_attachments(
    ctx, settings, seed_message, monkeypatch
):
    rows = attachment_rows(_fx_message(message_id=101), ctx.scope_id)

    class _FakeClient:
        enabled = True

        async def analyze_images(self, images, *, question=None, thinking_level=None):
            return VisionResult(
                description="An animated reaction image.",
                tags=["reaction"],
                model="gemini-3.5-flash-lite",
                prompt_tokens=10,
                completion_tokens=5,
                latency_ms=5,
                cost_usd=0.0001,
            )

    service = VisionService(settings.model_copy(update={"GEMINI_API_KEY": "x"}), ctx.db, client=_FakeClient())
    vision_row = {
        "id": rows[0]["id"],
        "message_id": 101,
        "filename": rows[0]["filename"],
        "content_type": rows[0]["content_type"],
        "url": rows[0]["url"],
    }

    async def fake_fetch(url, **kwargs):
        return b"webp-bytes", "image/webp"

    monkeypatch.setattr("bot.vision.fetch_image_bytes", fake_fetch)

    first = await service.describe_row(ctx, vision_row)
    assert first["ok"] is True and first["cached"] is False
    second = await service.describe_row(ctx, vision_row)
    assert second["ok"] is True and second["cached"] is True
    assert second["description"] == "An animated reaction image."


@pytest.mark.asyncio
async def test_fetch_image_bytes_allows_validated_external_hosts(monkeypatch):
    async def public_only(host: str, port: int) -> bool:
        return host == "gif.fxtwitter.com"

    monkeypatch.setattr(link_refresh, "_resolves_to_public_host", public_only)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "image/webp"}, content=b"abc")

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=False
    )
    url = "https://gif.fxtwitter.com/tweet_video/x.webp"

    # External recipients are refused unless explicitly allowed.
    with pytest.raises(ValueError):
        await fetch_image_bytes(url, client=client)

    data, content_type = await fetch_image_bytes(url, client=client, allow_external=True)
    await client.aclose()
    assert data == b"abc"
    assert content_type == "image/webp"


@pytest.mark.asyncio
async def test_fetch_image_bytes_rejects_private_external_and_redirect(monkeypatch):
    async def public_only(host: str, port: int) -> bool:
        return host == "gif.fxtwitter.com"

    monkeypatch.setattr(link_refresh, "_resolves_to_public_host", public_only)

    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(
            302, headers={"location": "http://127.0.0.1/secret.png"}
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=False
    )
    with pytest.raises(ValueError):
        await fetch_image_bytes(
            "https://gif.fxtwitter.com/x.webp", client=client, allow_external=True
        )
    await client.aclose()
    assert seen == ["https://gif.fxtwitter.com/x.webp"]

    with pytest.raises(ValueError):
        await fetch_image_bytes(
            "https://internal.example/x.png", client=None, allow_external=True
        )
    with pytest.raises(ValueError):
        await fetch_image_bytes(
            "https://gif.fxtwitter.com:8443/x.png", client=None, allow_external=True
        )
