"""Final reply delivery with optional staged image attachments."""

from __future__ import annotations

import io
from types import SimpleNamespace

import discord
import pytest
from bot.invocation import send_reply


class _Channel:
    def __init__(self) -> None:
        self.sent: list[tuple[str, dict]] = []

    async def send(self, content: str, **kwargs) -> None:
        self.sent.append((content, kwargs))


class _Message:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.channel = _Channel()
        self.replies: list[tuple[str, dict]] = []

    async def reply(self, content: str, **kwargs) -> None:
        if self.fail:
            raise discord.HTTPException(
                SimpleNamespace(status=400, reason="Bad Request"), "bad request"
            )
        self.replies.append((content, kwargs))


@pytest.mark.asyncio
async def test_send_reply_attaches_files():
    message = _Message()
    staged = discord.File(io.BytesIO(b"image"), filename="meme.png")

    await send_reply(message, "here you go", [staged])

    assert len(message.replies) == 1
    content, kwargs = message.replies[0]
    assert content == "here you go"
    assert kwargs["files"] == [staged]
    assert kwargs["mention_author"] is False
    assert kwargs["allowed_mentions"].everyone is False


@pytest.mark.asyncio
async def test_send_reply_falls_back_to_text_when_upload_fails():
    message = _Message(fail=True)
    staged = discord.File(io.BytesIO(b"image"), filename="meme.png")

    await send_reply(message, "here you go", [staged])

    assert len(message.channel.sent) == 1
    content, kwargs = message.channel.sent[0]
    assert "Couldn't attach the image." in content
    assert kwargs["allowed_mentions"].everyone is False
