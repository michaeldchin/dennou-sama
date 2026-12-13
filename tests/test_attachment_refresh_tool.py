"""Admin tool wrapper for attachment link refresh."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from bot.agent.tools import admin as admin_tools
from bot.link_refresh import cached_fresh_url


class _Media:
    def __init__(self, url: str) -> None:
        self.url = url
        self.proxy_url = url


class _Embed:
    def __init__(self, url: str) -> None:
        self.image = _Media(url)
        self.thumbnail = None


class _Helper:
    def __init__(self, fresh_url: str) -> None:
        self.embeds = [_Embed(fresh_url)]

    async def fetch(self):
        return self

    async def delete(self) -> None:
        pass


class _Channel:
    def __init__(self) -> None:
        self.id = 200

    async def send(self, _content: str, **_kwargs) -> _Helper:
        return _Helper("https://cdn.discordapp.com/media/photo.png?ex=fresh")


@pytest.mark.asyncio
async def test_admin_refresh_links_tool(ctx, db, seed_message, seeded_channel):
    await seed_message(
        message_id=77,
        content="photo",
        attachment_count=1,
        attachments=[
            {
                "id": 5555,
                "filename": "photo.png",
                "content_type": "image/png",
                "size_bytes": 100,
                "width": 10,
                "height": 10,
                "description": None,
                "url": "https://cdn.discordapp.com/attachments/1/2/photo.png",
            }
        ],
        attachment_text="photo.png",
    )

    from bot.link_refresh import LinkRefresher

    bot = SimpleNamespace(
        db=db,
        get_channel=lambda _cid: _Channel(),
        fetch_channel=None,
        link_refresher=LinkRefresher(SimpleNamespace(db=db)),
    )
    ctx.bot = bot

    result = await admin_tools.admin_refresh_links(ctx, limit=5)
    assert result["ok"] is True
    assert result["processed"] == 1
    assert result["refreshed"] == 1
    assert result["failed"] == 0

    row = await db.fetchone("SELECT * FROM attachment_links WHERE attachment_id = 5555")
    assert row is not None
    assert "ex=fresh" in row["fresh_url"]
    assert cached_fresh_url(row["fresh_url"], row["refreshed_at"]) == row["fresh_url"]

    # A second run has nothing stale left to process.
    again = await admin_tools.admin_refresh_links(ctx, limit=5)
    assert again["processed"] == 0
