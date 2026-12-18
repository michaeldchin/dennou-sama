"""Shared pytest fixtures: temp database, settings, tool context, message seeder."""

from __future__ import annotations

from typing import Any
from zoneinfo import ZoneInfo

import pytest
import pytest_asyncio
from bot.agent.context import ToolContext
from bot.config import Settings
from bot.db import Database, repo_messages


@pytest.fixture
def settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        DISCORD_TOKEN="test-token",
        OWNER_USER_ID=1,
        DEEPSEEK_API_KEY="test-key",
        DEFAULT_TIMEZONE="America/Chicago",
        DB_PATH=":memory:",
        MISINTERPRET_CHANCE=0.0,
    )


@pytest_asyncio.fixture
async def db(tmp_path: Any) -> Database:
    database = Database(tmp_path / "test.db")
    await database.connect()
    yield database
    await database.close()


@pytest.fixture
def ctx(db: Database, settings: Settings) -> ToolContext:
    return ToolContext(
        db=db,
        settings=settings,
        scope_id="g:100",
        guild_id=100,
        channel_id=200,
        requester_id=2,
        is_owner=False,
        tz=ZoneInfo("America/Chicago"),
        display_name="Bob",
        username="bob123",
    )


@pytest.fixture
def seed_message(db: Database):
    async def _seed(
        *,
        message_id: int,
        scope_id: str = "g:100",
        guild_id: int | None = 100,
        channel_id: int = 200,
        author_id: int = 2,
        author_display: str = "Bob",
        content: str = "hello",
        created_at: str = "2026-03-03T20:00:00+00:00",
        is_bot: int = 0,
        attachment_count: int = 0,
        attachments: list[dict[str, Any]] | None = None,
        attachment_text: str = "",
        reactions: dict[str, int] | None = None,
    ) -> None:
        row = {
            "id": message_id,
            "scope_id": scope_id,
            "guild_id": guild_id,
            "channel_id": channel_id,
            "author_id": author_id,
            "author_display": author_display,
            "content": content,
            "created_at": created_at,
            "edited_at": None,
            "deleted": 0,
            "reply_to_id": None,
            "is_bot": is_bot,
            "is_bot_self": 0,
            "attachment_count": attachment_count,
            "embed_text": None,
            "sticker_names": None,
            "author_names": f"{author_display} {author_display.lower()}",
            "channel_name": "general",
            "attachment_text": attachment_text,
            "attachments": attachments or [],
            "reactions": reactions or {},
        }
        async with db.atomic() as tx:
            await repo_messages.upsert_message(tx, row)

    return _seed


@pytest_asyncio.fixture
async def seeded_channel(db: Database) -> None:
    async with db.atomic() as tx:
        await tx.execute(
            "INSERT OR REPLACE INTO channels(id, scope_id, guild_id, name, type) "
            "VALUES (200, 'g:100', 100, 'general', 'text')"
        )
        await tx.execute(
            "INSERT OR REPLACE INTO channels(id, scope_id, guild_id, name, type) "
            "VALUES (300, 'g:200', 200, 'other', 'text')"
        )
