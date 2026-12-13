"""Attachment link refresh: signed-URL regeneration and repository selection."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from bot.db import repo_messages
from bot.link_refresh import LinkRefresher


class _FakeMedia:
    def __init__(self, url: str) -> None:
        self.url = url
        self.proxy_url = url


class _FakeEmbed:
    def __init__(self, url: str) -> None:
        self.image = _FakeMedia(url)
        self.thumbnail = None


class _FakeHelper:
    def __init__(self, message_id: int, fresh_url: str) -> None:
        self.id = message_id
        self.embeds = [_FakeEmbed(fresh_url)]
        self.deleted = False

    async def fetch(self) -> _FakeHelper:
        return self

    async def delete(self) -> None:
        self.deleted = True


class _FakeChannel:
    id = 200

    def __init__(self, fresh_url: str = "https://cdn.discordapp.com/media/photo.png?ex=fresh") -> None:
        self.fresh_url = fresh_url
        self.sent: list[str] = []
        self.helper: _FakeHelper | None = None

    async def send(self, content: str, **_kwargs) -> _FakeHelper:
        self.sent.append(content)
        self.helper = _FakeHelper(1, self.fresh_url)
        return self.helper


async def _seed_attachment(db, seed_message, *, content_type="image/png", scope_id="g:100"):
    await seed_message(
        message_id=42,
        scope_id=scope_id,
        content="here is a photo",
        attachment_count=1,
        attachments=[
            {
                "id": 9001,
                "filename": "photo.png",
                "content_type": content_type,
                "size_bytes": 1234,
                "width": 640,
                "height": 480,
                "description": None,
                "url": "https://cdn.discordapp.com/attachments/111/222/photo.png",
            }
        ],
        attachment_text="photo.png image/png",
    )


@pytest.mark.asyncio
async def test_refresh_regenerates_and_caches_signed_url(db, seed_message):
    await _seed_attachment(db, seed_message)
    rows = await repo_messages.attachments_to_refresh(db, "g:100")
    assert len(rows) == 1
    assert rows[0]["fresh_url"] is None

    bot = SimpleNamespace(db=db)
    refresher = LinkRefresher(bot)
    channel = _FakeChannel()

    outcome = await refresher.refresh_one(channel, rows[0])
    assert outcome.error is None
    assert outcome.fresh_url and "ex=fresh" in outcome.fresh_url
    assert channel.sent == ["https://cdn.discordapp.com/attachments/111/222/photo.png"]
    assert channel.helper is not None and channel.helper.deleted is True

    cached = await db.fetchone(
        "SELECT * FROM attachment_links WHERE attachment_id = 9001"
    )
    assert cached is not None
    assert "ex=fresh" in cached["fresh_url"]

    # A recently refreshed attachment is skipped by bulk selection.
    assert await repo_messages.attachments_to_refresh(db, "g:100") == []

    # Forced refresh of one message still selects it and exposes the cached URL.
    forced = await repo_messages.attachments_for_message(db, "g:100", 42)
    assert len(forced) == 1
    assert forced[0]["fresh_url"] == outcome.fresh_url


@pytest.mark.asyncio
async def test_resolve_url_cache_can_be_bypassed(db, seed_message):
    await _seed_attachment(db, seed_message)
    async with db.atomic() as tx:
        await repo_messages.set_attachment_fresh_url(
            tx, 9001, "https://cdn.discordapp.com/attachments/111/222/photo.png?ex=cached"
        )
    row = (await repo_messages.attachments_for_message(db, "g:100", 42))[0]

    class _DeadChannel:
        async def fetch_message(self, _message_id: int):
            raise RuntimeError("message gone")

    bot = SimpleNamespace(db=db, get_channel=lambda _cid: _DeadChannel())
    refresher = LinkRefresher(bot)

    cached, error = await refresher.resolve_url(row, None)
    assert error is None
    assert cached and "ex=cached" in cached

    bypassed, error = await refresher.resolve_url(row, None, use_cache=False)
    assert bypassed is None
    assert error


@pytest.mark.asyncio
async def test_refresh_prefers_refetching_original_message(db, seed_message):
    await _seed_attachment(db, seed_message)
    rows = await repo_messages.attachments_to_refresh(db, "g:100")

    class _OriginalChannel:
        async def fetch_message(self, message_id: int):
            assert message_id == 42
            return SimpleNamespace(
                attachments=[
                    SimpleNamespace(
                        id=9001,
                        url="https://cdn.discordapp.com/attachments/111/222/photo.png?ex=refetched",
                    )
                ]
            )

    posted: list[str] = []

    class _HelperChannel(_FakeChannel):
        async def send(self, content: str, **kwargs):
            posted.append(content)
            return await super().send(content, **kwargs)

    helper_channel = _HelperChannel()
    bot = SimpleNamespace(
        db=db, get_channel=lambda _cid: _OriginalChannel(), fetch_channel=None
    )
    refresher = LinkRefresher(bot)

    outcome = await refresher.refresh_one(helper_channel, rows[0])
    assert outcome.fresh_url and "ex=refetched" in outcome.fresh_url
    assert posted == []  # no temporary helper message was needed


@pytest.mark.asyncio
async def test_refresh_is_scope_locked(db, seed_message):
    await _seed_attachment(db, seed_message, scope_id="g:200")
    assert await repo_messages.attachments_to_refresh(db, "g:100") == []
    assert await repo_messages.attachments_for_message(db, "g:100", 42) == []


@pytest.mark.asyncio
async def test_images_only_filter(db, seed_message):
    await _seed_attachment(db, seed_message, content_type="application/pdf")
    assert await repo_messages.attachments_to_refresh(db, "g:100", images_only=True) == []
    assert len(await repo_messages.attachments_to_refresh(db, "g:100", images_only=False)) == 1


@pytest.mark.asyncio
async def test_search_attachments_prefers_fresh_url(db, seed_message, ctx):
    from bot.agent.tools import history

    await _seed_attachment(db, seed_message)
    rows = await repo_messages.attachments_to_refresh(db, "g:100")
    refresher = LinkRefresher(SimpleNamespace(db=db))
    await refresher.refresh_one(_FakeChannel(), rows[0])

    result = await history.search_attachments(ctx, filename_query="photo")
    assert result["attachments"][0]["url"].endswith("ex=fresh")
    assert result["attachments"][0]["link_refreshed"] is True
