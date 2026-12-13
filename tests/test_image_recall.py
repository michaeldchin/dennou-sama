"""Image recall: staging actual image files and safe CDN downloads."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from bot.agent.tools import images as images_tool
from bot.db import repo_messages
from bot.image_history import RecentImageHistory
from bot.link_refresh import fetch_image_bytes, safe_image_filename


def _attachment(att_id: int, filename: str, content_type: str) -> dict:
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


class _Resolver:
    async def resolve_url(self, row, _channel=None, *, use_cache=True):
        return f"https://cdn.discordapp.com/media/{row['id']}.png", None


class _RecordingResolver(_Resolver):
    def __init__(self) -> None:
        self.calls: list[tuple[int, bool]] = []

    async def resolve_url(self, row, _channel=None, *, use_cache=True):
        self.calls.append((int(row["id"]), use_cache))
        return f"https://cdn.discordapp.com/media/{row['id']}.png", None


def _bot_with_history(resolver, history: RecentImageHistory) -> SimpleNamespace:
    return SimpleNamespace(
        link_refresher=resolver,
        get_channel=lambda _cid: SimpleNamespace(id=200),
        fetch_channel=None,
        image_history=history,
    )


def _fake_bot() -> SimpleNamespace:
    return SimpleNamespace(
        link_refresher=_Resolver(),
        get_channel=lambda _cid: SimpleNamespace(id=200),
        fetch_channel=None,
    )


@pytest.mark.asyncio
async def test_recall_image_stages_actual_files(ctx, seed_message, monkeypatch):
    await seed_message(
        message_id=1,
        content="funny dog meme",
        attachment_count=3,
        attachments=[
            _attachment(101, "dog.png", "image/png"),
            _attachment(102, "cat.gif", "image/gif"),
            _attachment(103, "notes.pdf", "application/pdf"),
        ],
        attachment_text="dog.png cat.gif notes.pdf",
    )
    ctx.bot = _fake_bot()

    async def fake_fetch(url, **_kwargs):
        return b"image-bytes", "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)

    result = await images_tool.recall_image(ctx, count=2)
    assert result["ok"] is True
    assert len(result["attached"]) == 2
    assert len(ctx.pending_files) == 2
    # PDFs are excluded and filenames are safe image names.
    assert all(name.endswith((".png", ".gif")) for name, _ in ctx.pending_files)

    # Only one slot remains (3 max per reply).
    again = await images_tool.recall_image(ctx, count=3)
    assert again["ok"] is True
    assert len(ctx.pending_files) == 3

    exhausted = await images_tool.recall_image(ctx, count=1)
    assert exhausted["attached"] == []
    assert "maximum" in exhausted["note"].lower()


@pytest.mark.asyncio
async def test_random_rolls_are_distinct_and_bypass_cache(ctx, seed_message, monkeypatch):
    await seed_message(
        message_id=10,
        content="meme dump",
        attachment_count=3,
        attachments=[
            _attachment(101, "a.png", "image/png"),
            _attachment(102, "b.png", "image/png"),
            _attachment(103, "c.png", "image/png"),
        ],
        attachment_text="a.png b.png c.png",
    )
    resolver = _RecordingResolver()
    ctx.bot = _bot_with_history(resolver, RecentImageHistory())

    async def fake_fetch(url, **_kwargs):
        return url.encode(), "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)

    picked: list[int] = []
    for _ in range(3):
        ctx.pending_files.clear()
        result = await images_tool.recall_image(ctx, sort="random")
        assert result["ok"] is True
        picked.append(result["attached"][0]["attachment_id"])

    assert len(set(picked)) == 3
    assert all(use_cache is False for _, use_cache in resolver.calls)


@pytest.mark.asyncio
async def test_random_pool_resets_when_all_images_posted(ctx, seed_message, monkeypatch):
    await seed_message(
        message_id=11,
        content="two memes",
        attachment_count=2,
        attachments=[
            _attachment(201, "a.png", "image/png"),
            _attachment(202, "b.png", "image/png"),
        ],
        attachment_text="a.png b.png",
    )
    resolver = _RecordingResolver()
    ctx.bot = _bot_with_history(resolver, RecentImageHistory())

    async def fake_fetch(url, **_kwargs):
        return url.encode(), "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)

    for _ in range(2):
        ctx.pending_files.clear()
        assert (await images_tool.recall_image(ctx, sort="random"))["ok"] is True

    ctx.pending_files.clear()
    third = await images_tool.recall_image(ctx, sort="random")
    assert third["ok"] is True
    assert third["pool_reset"] is True


@pytest.mark.asyncio
async def test_explicit_newest_sort_uses_cached_links(ctx, seed_message, monkeypatch):
    await seed_message(
        message_id=12,
        content="one meme",
        attachment_count=1,
        attachments=[_attachment(301, "newest.png", "image/png")],
        attachment_text="newest.png",
    )
    resolver = _RecordingResolver()
    ctx.bot = _bot_with_history(resolver, RecentImageHistory())

    async def fake_fetch(url, **_kwargs):
        return url.encode(), "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)

    result = await images_tool.recall_image(ctx, sort="newest")
    assert result["sort"] == "newest"
    assert result["attached"][0]["attachment_id"] == 301
    assert all(use_cache is True for _, use_cache in resolver.calls)


@pytest.mark.asyncio
async def test_repository_random_selection_excludes_ids(db, seed_message):
    await seed_message(
        message_id=13,
        content="three memes",
        attachment_count=3,
        attachments=[
            _attachment(401, "a.png", "image/png"),
            _attachment(402, "b.png", "image/png"),
            _attachment(403, "c.png", "image/png"),
        ],
        attachment_text="a.png b.png c.png",
    )
    rows = await repo_messages.image_attachments(
        db, "g:100", exclude_ids=[401], order="random", limit=10
    )
    ids = {int(row["id"]) for row in rows}
    assert ids == {402, 403}


@pytest.mark.asyncio
async def test_recall_image_handles_missing_content_type(ctx, seed_message, monkeypatch):
    await seed_message(
        message_id=4,
        content="old meme",
        attachment_count=1,
        attachments=[_attachment(401, "old-meme.png", None)],
        attachment_text="old-meme.png",
    )
    ctx.bot = _fake_bot()

    async def fake_fetch(url, **_kwargs):
        return b"image-bytes", "image/png"

    monkeypatch.setattr(images_tool, "fetch_image_bytes", fake_fetch)
    result = await images_tool.recall_image(ctx)
    assert result["ok"] is True
    assert len(ctx.pending_files) == 1


@pytest.mark.asyncio
async def test_recall_image_no_match(ctx, seed_message):
    await seed_message(
        message_id=2,
        content="a pdf",
        attachment_count=1,
        attachments=[_attachment(201, "doc.pdf", "application/pdf")],
        attachment_text="doc.pdf",
    )
    ctx.bot = _fake_bot()
    result = await images_tool.recall_image(ctx)
    assert "error" in result


@pytest.mark.asyncio
async def test_recall_image_is_scope_locked(ctx, seed_message, monkeypatch):
    await seed_message(
        message_id=3,
        scope_id="g:200",
        guild_id=200,
        channel_id=300,
        content="other server meme",
        attachment_count=1,
        attachments=[_attachment(301, "secret.png", "image/png")],
        attachment_text="secret.png",
    )
    ctx.bot = _fake_bot()
    monkeypatch.setattr(
        images_tool, "fetch_image_bytes", lambda *a, **k: b"x", raising=False
    )
    result = await images_tool.recall_image(ctx)
    assert "error" in result
    assert ctx.pending_files == []


def test_safe_image_filename():
    assert safe_image_filename("photo", "image/png") == "photo.png"
    assert safe_image_filename("photo.jpg", "image/jpeg") == "photo.jpg"
    cleaned = safe_image_filename("../../evil name?.png", "image/png")
    assert "/" not in cleaned
    assert cleaned.endswith(".png")


@pytest.mark.asyncio
async def test_fetch_image_bytes_happy_path():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "image/png"}, content=b"abc")

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=True
    )
    data, content_type = await fetch_image_bytes(
        "https://cdn.discordapp.com/attachments/1/2/a.png", client=client
    )
    await client.aclose()
    assert data == b"abc"
    assert content_type == "image/png"


@pytest.mark.asyncio
async def test_fetch_image_bytes_rejects_non_discord_host():
    with pytest.raises(ValueError):
        await fetch_image_bytes("https://evil.example/a.png")


@pytest.mark.asyncio
async def test_fetch_image_bytes_rejects_redirect_to_private_host():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "evil.example":
            return httpx.Response(
                200, headers={"content-type": "image/png"}, content=b"abc"
            )
        return httpx.Response(302, headers={"location": "https://evil.example/a.png"})

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=True
    )
    with pytest.raises(ValueError):
        await fetch_image_bytes(
            "https://cdn.discordapp.com/attachments/1/2/a.png", client=client
        )
    await client.aclose()


@pytest.mark.asyncio
async def test_fetch_image_bytes_size_cap_and_content_type():
    def big(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "image/png"}, content=b"x" * 32)

    client = httpx.AsyncClient(transport=httpx.MockTransport(big))
    with pytest.raises(ValueError):
        await fetch_image_bytes(
            "https://cdn.discordapp.com/a.png", max_bytes=16, client=client
        )
    await client.aclose()

    def html(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>")

    client = httpx.AsyncClient(transport=httpx.MockTransport(html))
    with pytest.raises(ValueError):
        await fetch_image_bytes("https://cdn.discordapp.com/a.png", client=client)
    await client.aclose()
