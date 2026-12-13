"""Attachment metadata normalization (expiring CDN query params are stripped)."""

from __future__ import annotations

from types import SimpleNamespace

from bot.ingest.normalize import attachment_rows, strip_url_query


def test_strip_url_query_removes_discord_signature():
    url = (
        "https://cdn.discordapp.com/attachments/111/222/photo.png"
        "?ex=67c0f000&is=67bf9e80&hm=deadbeef"
    )
    assert strip_url_query(url) == "https://cdn.discordapp.com/attachments/111/222/photo.png"


def test_strip_url_query_keeps_urls_without_query():
    url = "https://cdn.discordapp.com/attachments/111/222/photo.png"
    assert strip_url_query(url) == url
    assert strip_url_query("not a url") == "not a url"
    assert strip_url_query("") == ""
    assert strip_url_query(None) is None


def test_strip_url_query_preserves_fragment():
    url = "https://example.com/file.png?ex=1#frag"
    assert strip_url_query(url) == "https://example.com/file.png#frag"


def test_attachment_rows_store_canonical_url():
    attachment = SimpleNamespace(
        id=9001,
        filename="photo.png",
        content_type="image/png",
        size=12345,
        width=640,
        height=480,
        description=None,
        url="https://cdn.discordapp.com/attachments/1/2/photo.png?ex=1&is=2&hm=3",
    )
    message = SimpleNamespace(id=42, attachments=[attachment])

    rows = attachment_rows(message, "g:100")
    assert rows[0]["url"] == "https://cdn.discordapp.com/attachments/1/2/photo.png"
    assert rows[0]["filename"] == "photo.png"
    assert rows[0]["message_id"] == 42
