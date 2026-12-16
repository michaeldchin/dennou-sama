"""FTS search, filters, attachment search and statistics."""

from __future__ import annotations

import pytest
from bot.agent.tools import history


@pytest.mark.asyncio
async def test_fts_matches_phrase_and_prefix(ctx, seed_message, seeded_channel):
    await seed_message(message_id=10, content="anyone playing Elden Ring tonight?")
    await seed_message(message_id=11, content="pizza for dinner")
    result = await history.search_messages(ctx, query="elden")
    assert result["total"] == 1
    assert "[msg:10]" in result["results"][0]

    # prefix match
    result = await history.search_messages(ctx, query="eld")
    assert result["total"] == 1


@pytest.mark.asyncio
async def test_fts_search_forces_fts_driven_join_plan(ctx, seed_message, monkeypatch):
    await seed_message(message_id=10, content="best anime")
    seen_sql: list[str] = []
    original_fetchall = ctx.db.fetchall
    original_scalar = ctx.db.scalar

    async def spy_fetchall(sql, params=()):
        seen_sql.append(sql)
        return await original_fetchall(sql, params)

    async def spy_scalar(sql, params=()):
        seen_sql.append(sql)
        return await original_scalar(sql, params)

    monkeypatch.setattr(ctx.db, "fetchall", spy_fetchall)
    monkeypatch.setattr(ctx.db, "scalar", spy_scalar)

    result = await history.search_messages(ctx, query="best")

    assert result["total"] == 1
    fts_sql = [sql for sql in seen_sql if "messages_fts" in sql]
    assert fts_sql
    assert all("messages_fts CROSS JOIN messages m" in sql for sql in fts_sql)


@pytest.mark.asyncio
async def test_search_filters_author_and_deleted(ctx, seed_message, seeded_channel):
    await seed_message(message_id=20, content="alpha bravo", author_id=2, author_display="Bob")
    await seed_message(message_id=21, content="alpha charlie", author_id=3, author_display="Amy")

    result = await history.search_messages(ctx, query="alpha", author_ids=[3])
    assert result["total"] == 1
    assert "[msg:21]" in result["results"][0]

    # soft delete removes it from search
    async with ctx.db.atomic() as tx:
        from bot.db import repo_messages

        await repo_messages.soft_delete(tx, 21, "g:100")
    result = await history.search_messages(ctx, query="alpha", author_ids=[3])
    assert result["total"] == 0


@pytest.mark.asyncio
async def test_attachment_search(ctx, seed_message):
    await seed_message(
        message_id=30,
        content="here is the thing",
        attachment_count=1,
        attachments=[
            {
                "id": 9001,
                "filename": "taxes-2025.pdf",
                "content_type": "application/pdf",
                "size_bytes": 1234,
                "width": None,
                "height": None,
                "description": None,
                "url": "https://cdn.example/x",
            }
        ],
        attachment_text="taxes-2025.pdf application/pdf",
    )
    result = await history.search_attachments(ctx, filename_query="pdf")
    assert result["total"] == 1
    assert result["attachments"][0]["message_id"] == 30

    # the file name is searchable through message search too
    result = await history.search_messages(ctx, query="taxes")
    assert result["total"] == 1


@pytest.mark.asyncio
async def test_message_stats_counts(ctx, seed_message, seeded_channel):
    for i in range(3):
        await seed_message(
            message_id=100 + i,
            content="lol indeed",
            author_id=2,
            author_display="Bob",
            created_at=f"2026-03-0{i + 1}T20:00:00+00:00",
        )
    await seed_message(
        message_id=200,
        content="lol",
        author_id=3,
        author_display="Amy",
        created_at="2026-03-05T20:00:00+00:00",
    )

    result = await history.message_stats(ctx, group_by="author", query="lol")
    assert result["total_messages"] == 4
    assert result["results"][0]["count"] == 3
    assert "Bob" in result["results"][0]["key"]

    by_day = await history.message_stats(ctx, group_by="day")
    assert by_day["distinct_groups"] == 4


@pytest.mark.asyncio
async def test_bots_excluded_by_default(ctx, seed_message):
    await seed_message(message_id=40, content="human words", is_bot=0)
    await seed_message(message_id=41, content="robot words", is_bot=1)
    result = await history.search_messages(ctx, query="words")
    assert result["total"] == 1


@pytest.mark.asyncio
async def test_get_messages_in_range_truncation_flag(ctx, seed_message):
    for i in range(5):
        await seed_message(
            message_id=300 + i, content=f"msg {i}", created_at=f"2026-03-0{i + 1}T12:00:00+00:00"
        )
    result = await history.get_messages_in_range(
        ctx,
        after="2026-03-01T00:00:00+00:00",
        before="2026-03-10T00:00:00+00:00",
        limit=3,
    )
    assert result["total"] == 5
    assert result["returned"] == 3
    assert result["truncated"] is True
