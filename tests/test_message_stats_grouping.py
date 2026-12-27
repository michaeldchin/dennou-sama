"""message_stats: month/weekday grouping and author x month cross-tabs."""

from __future__ import annotations

import pytest
from bot.agent.tools import history


@pytest.mark.asyncio
async def test_message_stats_month_weekday_and_author_month(
    db, ctx, seed_message, seeded_channel
):
    async with db.atomic() as tx:
        await tx.execute(
            "INSERT OR REPLACE INTO channels(id, scope_id, guild_id, name, type) "
            "VALUES (201, 'g:100', 100, 'random', 'text')"
        )
    # 2026-04-01T03:00Z is still 2026-03-31 (Tuesday) in America/Chicago.
    await seed_message(
        message_id=1,
        content="march local",
        author_id=2,
        author_display="Bob",
        channel_id=200,
        created_at="2026-04-01T03:00:00+00:00",
    )
    await seed_message(
        message_id=2,
        content="april bob",
        author_id=2,
        author_display="Bob",
        channel_id=200,
        created_at="2026-04-02T12:00:00+00:00",
    )
    await seed_message(
        message_id=3,
        content="april amy",
        author_id=3,
        author_display="Amy",
        channel_id=201,
        created_at="2026-04-02T15:00:00+00:00",
    )
    await seed_message(
        message_id=4,
        content="may amy",
        author_id=3,
        author_display="Amy",
        channel_id=201,
        created_at="2026-05-01T12:00:00+00:00",
    )

    by_month = await history.message_stats(ctx, group_by="month")
    assert by_month["total_messages"] == 4
    assert by_month["distinct_groups"] == 3
    assert {item["key"]: item["count"] for item in by_month["results"]} == {
        "2026-03": 1,
        "2026-04": 2,
        "2026-05": 1,
    }

    by_weekday = await history.message_stats(ctx, group_by="weekday")
    assert {item["key"]: item["count"] for item in by_weekday["results"]} == {
        "Tuesday": 1,
        "Thursday": 2,
        "Friday": 1,
    }

    member_month = await history.message_stats(
        ctx, group_by="author", breakdown_by="month"
    )
    assert member_month["total_messages"] == 4
    assert member_month["distinct_groups"] == 4
    assert member_month["breakdown_by"] == "month"
    assert member_month["results"] == [
        {
            "key": "Amy (3)",
            "count": 2,
            "breakdown": {"2026-04": 1, "2026-05": 1},
        },
        {
            "key": "Bob (2)",
            "count": 2,
            "breakdown": {"2026-03": 1, "2026-04": 1},
        },
    ]

    channel_month = await history.message_stats(
        ctx, group_by="channel", breakdown_by="month"
    )
    assert {item["key"]: item["breakdown"] for item in channel_month["results"]} == {
        "#general": {"2026-03": 1, "2026-04": 1},
        "#random": {"2026-04": 1, "2026-05": 1},
    }


@pytest.mark.asyncio
async def test_message_stats_rejects_bad_or_duplicate_breakdown(ctx):
    invalid = await history.message_stats(ctx, group_by="author", breakdown_by="nope")
    assert "error" in invalid
    duplicate = await history.message_stats(ctx, group_by="month", breakdown_by="month")
    assert duplicate["error"] == "breakdown_by must differ from group_by."
