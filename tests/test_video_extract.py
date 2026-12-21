"""Video extraction: embed capture, Twitter resolution, staging and safety."""

from __future__ import annotations

from types import SimpleNamespace

import bot.link_refresh as link_refresh
import httpx
import pytest
from bot.agent.tools import videos as videos_tool
from bot.ingest.normalize import attachment_rows
from bot.link_refresh import fetch_video_bytes, safe_video_filename
from bot.video_extract import resolve_twitter_videos, twitter_status_id, twitter_status_ids


def _media(url: str, proxy_url: str | None = None, width: int | None = None, height: int | None = None):
    return SimpleNamespace(url=url, proxy_url=proxy_url, width=width, height=height)


def _video_attachment_row(
    *,
    attachment_id: int = 9001,
    message_id: int = 501,
    filename: str = "clip.mp4",
    content_type: str = "video/mp4",
    url: str = "https://cdn.discordapp.com/attachments/1/2/clip.mp4",
) -> dict[str, object]:
    return {
        "id": attachment_id,
        "message_id": message_id,
        "filename": filename,
        "content_type": content_type,
        "size_bytes": 1234,
        "width": 640,
        "height": 360,
        "description": None,
        "url": url,
    }


def test_attachment_rows_capture_embed_video_and_bare_video_link():
    embed = SimpleNamespace(
        type="gifv",
        video=_media(
            "https://media.tenor.com/abc/clip.mp4",
            "https://images-ext-1.discordapp.net/external/x/https/media.tenor.com/abc/clip.mp4",
            320,
            240,
        ),
        image=None,
        thumbnail=None,
        url="https://tenor.com/view/x",
    )
    message = SimpleNamespace(
        id=55,
        attachments=[],
        embeds=[embed],
        content="also https://cdn.example.com/direct.mp4",
    )
    rows = attachment_rows(message, "g:100")
    video_rows = [row for row in rows if (row["content_type"] or "").startswith("video/")]
    assert len(video_rows) == 2
    assert video_rows[0]["id"] < 0
    assert video_rows[0]["filename"] == "clip.mp4"
    assert video_rows[0]["content_type"] == "video/mp4"
    assert video_rows[0]["fresh_url"].startswith("https://images-ext-1.discordapp.net/external/")
    assert video_rows[0]["url"] == "https://media.tenor.com/abc/clip.mp4"
    assert any(row["url"] == "https://cdn.example.com/direct.mp4" for row in video_rows)


def test_attachment_rows_skip_non_direct_youtube_embed():
    embed = SimpleNamespace(
        type="video",
        video=_media("https://www.youtube.com/embed/abc123"),
        image=None,
        thumbnail=None,
        url="https://www.youtube.com/watch?v=abc123",
    )
    message = SimpleNamespace(id=56, attachments=[], embeds=[embed], content="")
    assert attachment_rows(message, "g:100") == []


def test_twitter_url_parsing():
    assert twitter_status_id("https://x.com/user/status/1234567890?s=20") == "1234567890"
    assert twitter_status_id("https://twitter.com/i/web/status/42") == "42"
    assert twitter_status_id("https://fxtwitter.com/a/status/99") == "99"
    assert twitter_status_id("https://youtube.com/watch?v=1") is None
    assert twitter_status_ids(
        "see https://x.com/a/status/1 and https://vxtwitter.com/b/status/2"
    ) == ["1", "2"]


def test_safe_video_filename():
    assert safe_video_filename("clip", "video/mp4") == "clip.mp4"
    assert safe_video_filename("weird name?.webm", "video/webm") == "weird name_.webm"
    assert safe_video_filename(None, None) == "video.mp4"


@pytest.mark.asyncio
async def test_resolve_twitter_videos_uses_fxtwitter():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "code": 200,
                "status": {
                    "id": "123",
                    "url": "https://x.com/user/status/123",
                    "text": "check this",
                    "media": {
                        "videos": [
                            {
                                "type": "video",
                                "url": "https://video.twimg.com/ext_tw_video/1/pu/vid/720x1280/abc.mp4",
                                "width": 720,
                                "height": 1280,
                                "duration": 12.5,
                                "formats": [
                                    {
                                        "container": "mp4",
                                        "codec": "h264",
                                        "bitrate": 1000,
                                        "size": 100,
                                        "url": "https://video.twimg.com/low.mp4",
                                    },
                                    {
                                        "container": "mp4",
                                        "codec": "h264",
                                        "bitrate": 2000,
                                        "size": 200,
                                        "url": "https://video.twimg.com/high.mp4",
                                    },
                                ],
                            }
                        ]
                    },
                },
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        videos, error = await resolve_twitter_videos("123", client=client)
    finally:
        await client.aclose()

    assert error is None
    assert len(videos) == 1
    assert videos[0]["url"] == "https://video.twimg.com/ext_tw_video/1/pu/vid/720x1280/abc.mp4"
    assert videos[0]["provider"] == "twitter"
    assert videos[0]["post_url"] == "https://x.com/user/status/123"
    assert seen == ["https://api.fxtwitter.com/2/status/123"]


@pytest.mark.asyncio
async def test_resolve_twitter_videos_falls_back_to_vxtwitter():
    def handler(request: httpx.Request) -> httpx.Response:
        if "api.fxtwitter.com" in str(request.url):
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "tweetURL": "https://twitter.com/user/status/777",
                "text": "fallback",
                "media_extended": [
                    {
                        "type": "video",
                        "url": "https://video.twimg.com/fallback.mp4",
                        "size": {"width": 640, "height": 360},
                        "duration_millis": 5000,
                    }
                ],
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        videos, error = await resolve_twitter_videos("777", client=client)
    finally:
        await client.aclose()

    assert error is None
    assert len(videos) == 1
    assert videos[0]["url"] == "https://video.twimg.com/fallback.mp4"
    assert videos[0]["duration"] == 5.0


@pytest.mark.asyncio
async def test_extract_video_from_twitter_url_stages_file(ctx, monkeypatch):
    fetched: list[str] = []

    async def fake_resolve(status_id: str, **kwargs):
        assert status_id == "123"
        return (
            [
                {
                    "url": "https://video.twimg.com/abc.mp4",
                    "provider": "twitter",
                    "content_type": "video/mp4",
                    "filename": "abc.mp4",
                    "post_url": "https://x.com/i/status/123",
                }
            ],
            None,
        )

    async def fake_fetch(url: str, **kwargs):
        fetched.append(url)
        assert kwargs.get("allow_external") is True
        return b"mp4-bytes", "video/mp4"

    monkeypatch.setattr(videos_tool, "resolve_twitter_videos", fake_resolve)
    monkeypatch.setattr(videos_tool, "fetch_video_bytes", fake_fetch)

    result = await videos_tool.extract_video(ctx, url="https://x.com/user/status/123")

    assert result["ok"] is True
    assert result["attached"][0]["filename"] == "abc.mp4"
    assert result["attached"][0]["provider"] == "twitter"
    assert result["attached"][0]["post_url"] == "https://x.com/i/status/123"
    assert ctx.pending_files == [("abc.mp4", b"mp4-bytes")]
    assert fetched == ["https://video.twimg.com/abc.mp4"]


@pytest.mark.asyncio
async def test_extract_video_from_live_message_embed(ctx, seed_message, monkeypatch):
    await seed_message(message_id=501, content="")
    embed = SimpleNamespace(
        type="gifv",
        video=_media(
            "https://media.tenor.com/clip.mp4",
            "https://images-ext-1.discordapp.net/external/x/https/media.tenor.com/clip.mp4",
            320,
            240,
        ),
        url="https://tenor.com/view/x",
        provider=SimpleNamespace(name="Tenor"),
        title=None,
        description=None,
        image=None,
        thumbnail=None,
    )
    live = SimpleNamespace(id=501, attachments=[], embeds=[embed], content="")

    class _Channel:
        id = 200

        async def fetch_message(self, message_id: int):
            assert message_id == 501
            return live

    ctx.bot = SimpleNamespace(
        get_channel=lambda channel_id: _Channel() if channel_id == 200 else None,
        fetch_channel=None,
    )

    fetched: list[str] = []

    async def fake_fetch(url: str, **kwargs):
        fetched.append(url)
        return b"video-bytes", "video/mp4"

    monkeypatch.setattr(videos_tool, "fetch_video_bytes", fake_fetch)

    result = await videos_tool.extract_video(ctx, message_id=501)

    assert result["ok"] is True
    assert result["attached"][0]["filename"] == "clip.mp4"
    assert result["attached"][0]["provider"] == "Tenor"
    assert ctx.pending_files == [("clip.mp4", b"video-bytes")]
    # Prefers the cached Discord proxy URL, then falls back to the direct URL.
    assert fetched[0].startswith("https://images-ext-1.discordapp.net/external/")


@pytest.mark.asyncio
async def test_extract_video_uses_stored_video_attachment(ctx, seed_message, monkeypatch):
    row = _video_attachment_row()
    await seed_message(
        message_id=601,
        content="clip",
        attachment_count=1,
        attachments=[row],
        attachment_text="clip.mp4 video/mp4",
    )

    async def fake_fetch(url: str, **kwargs):
        assert url.endswith("clip.mp4")
        return b"stored-video", "video/mp4"

    monkeypatch.setattr(videos_tool, "fetch_video_bytes", fake_fetch)

    result = await videos_tool.extract_video(ctx, message_id=601)

    assert result["ok"] is True
    assert result["attached"][0]["filename"] == "clip.mp4"
    assert ctx.pending_files == [("clip.mp4", b"stored-video")]


@pytest.mark.asyncio
async def test_extract_video_is_scope_locked(ctx, seed_message):
    row = _video_attachment_row(attachment_id=9002, message_id=602)
    await seed_message(
        message_id=602,
        scope_id="g:200",
        content="clip",
        attachment_count=1,
        attachments=[row],
        attachment_text="clip.mp4 video/mp4",
    )
    ctx.bot = None

    by_id = await videos_tool.extract_video(ctx, message_id=602)
    latest = await videos_tool.extract_video(ctx)

    assert "error" in by_id
    assert "error" in latest
    assert ctx.pending_files == []


@pytest.mark.asyncio
async def test_extract_video_without_message_or_url_uses_latest_in_channel(
    ctx, seed_message, monkeypatch
):
    row = _video_attachment_row(attachment_id=9003, message_id=603)
    await seed_message(
        message_id=603,
        channel_id=200,
        content="clip",
        attachment_count=1,
        attachments=[row],
        attachment_text="clip.mp4 video/mp4",
    )

    async def fake_fetch(url: str, **kwargs):
        return b"latest-video", "video/mp4"

    monkeypatch.setattr(videos_tool, "fetch_video_bytes", fake_fetch)

    result = await videos_tool.extract_video(ctx)

    assert result["ok"] is True
    assert ctx.pending_files == [("clip.mp4", b"latest-video")]


@pytest.mark.asyncio
async def test_extract_video_handles_no_video(ctx, seed_message):
    await seed_message(message_id=604, content="just text")
    ctx.bot = None

    result = await videos_tool.extract_video(ctx, message_id=604)

    assert "error" in result
    assert ctx.pending_files == []


@pytest.mark.asyncio
async def test_fetch_video_bytes_validates_hosts_and_content_type(monkeypatch):
    async def public_only(host: str, port: int) -> bool:
        return host in {"video.twimg.com", "cdn.example.com"}

    monkeypatch.setattr(link_refresh, "_resolves_to_public_host", public_only)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cdn.example.com":
            return httpx.Response(
                200, headers={"content-type": "text/html"}, content=b"<html></html>"
            )
        return httpx.Response(200, headers={"content-type": "video/mp4"}, content=b"mp4")

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=False
    )
    url = "https://video.twimg.com/abc.mp4"
    try:
        # External recipients are refused unless explicitly allowed.
        with pytest.raises(ValueError):
            await fetch_video_bytes(url, client=client)

        data, content_type = await fetch_video_bytes(
            url, client=client, allow_external=True
        )
        assert data == b"mp4"
        assert content_type == "video/mp4"

        # HTML pages are rejected even from an allowed host.
        with pytest.raises(ValueError):
            await fetch_video_bytes(
                "https://cdn.example.com/video.mp4", client=client, allow_external=True
            )
    finally:
        await client.aclose()
