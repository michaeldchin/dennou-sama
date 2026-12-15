"""Final reply delivery with optional staged image attachments."""

from __future__ import annotations

import io
from types import SimpleNamespace

import discord
import pytest
from bot.invocation import InvocationHandler, send_reply, should_send_silently


class _Settings:
    RESPOND_TO_REPLIES = True
    respond_channel_id_set: set[int] = set()


def _handler() -> InvocationHandler:
    bot = SimpleNamespace(settings=_Settings(), user=SimpleNamespace(id=99))
    return InvocationHandler(bot)


def _reply_message(*, resolved=None, channel=None) -> SimpleNamespace:
    return SimpleNamespace(
        channel=channel or SimpleNamespace(id=1, parent_id=None),
        mentions=[],
        reference=SimpleNamespace(message_id=5, resolved=resolved),
    )


@pytest.mark.asyncio
async def test_should_respond_to_resolved_bot_reply():
    referenced = SimpleNamespace(author=SimpleNamespace(id=99))
    message = _reply_message(resolved=referenced)

    assert await _handler()._should_respond(message) is True


@pytest.mark.asyncio
async def test_should_respond_fetches_unresolved_bot_reply():
    class _Channel:
        id = 1
        parent_id = None

        async def fetch_message(self, message_id: int):
            assert message_id == 5
            return SimpleNamespace(author=SimpleNamespace(id=99))

    message = _reply_message(channel=_Channel())

    assert await _handler()._should_respond(message) is True


@pytest.mark.asyncio
async def test_should_not_respond_to_deleted_referenced_message():
    class _Channel:
        id = 1
        parent_id = None

        async def fetch_message(self, message_id: int):
            raise discord.NotFound(SimpleNamespace(status=404, reason="Not Found"), "gone")

    # A DeletedReferencedMessage has no `author` attribute.
    message = _reply_message(resolved=SimpleNamespace(id=5), channel=_Channel())

    assert await _handler()._should_respond(message) is False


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


@pytest.mark.asyncio
async def test_send_reply_sends_images_without_text():
    message = _Message()
    staged = discord.File(io.BytesIO(b"image"), filename="meme.png")

    await send_reply(message, "", [staged])

    content, kwargs = message.replies[0]
    assert content is None  # no caption at all
    assert kwargs["files"] == [staged]


def test_should_send_silently_follows_setting():
    staged = [object()]
    assert should_send_silently(SimpleNamespace(IMAGE_REPLY_SILENT=True), staged) is True
    assert should_send_silently(SimpleNamespace(IMAGE_REPLY_SILENT=False), staged) is False
    # Missing attribute keeps the default (silent).
    assert should_send_silently(SimpleNamespace(), staged) is True
    # No files means normal text replies.
    assert should_send_silently(SimpleNamespace(IMAGE_REPLY_SILENT=True), []) is False
