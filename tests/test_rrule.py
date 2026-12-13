"""Calendar recurrence, update/delete permissions and validation."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest
from bot.agent.tools import calendar as calendar_tools


def _next_friday_evening(ctx) -> str:
    now = ctx.now()
    days = (4 - now.weekday()) % 7  # Friday
    start = (now + timedelta(days=days)).replace(
        hour=20, minute=0, second=0, microsecond=0
    )
    if start <= now:
        start += timedelta(days=7)
    return start.strftime("%Y-%m-%dT%H:%M:%S")


@pytest.mark.asyncio
async def test_create_and_list_recurring_event(ctx):
    start = _next_friday_evening(ctx)
    created = await calendar_tools.calendar_create_event(
        ctx, title="Game night", start=start, rrule="FREQ=WEEKLY;BYDAY=FR"
    )
    assert created["ok"] is True
    assert created["event_id"] > 0

    end = (ctx.now() + timedelta(days=40)).isoformat()
    listed = await calendar_tools.calendar_list_events(ctx, before=end)
    assert listed["count"] >= 3
    assert all(event["title"] == "Game night" for event in listed["events"])


@pytest.mark.asyncio
async def test_minutely_recurrence_rejected_for_non_owner(ctx):
    start = _next_friday_evening(ctx)
    result = await calendar_tools.calendar_create_event(
        ctx, title="Spam", start=start, rrule="FREQ=MINUTELY"
    )
    assert "error" in result


@pytest.mark.asyncio
async def test_owner_may_use_minutely(ctx):
    start = _next_friday_evening(ctx)
    ctx.is_owner = True
    result = await calendar_tools.calendar_create_event(
        ctx, title="Fine", start=start, rrule="FREQ=HOURLY"
    )
    assert result["ok"] is True


@pytest.mark.asyncio
async def test_update_and_delete_permissions(ctx):
    start = _next_friday_evening(ctx)
    created = await calendar_tools.calendar_create_event(
        ctx, title="Trip", start=start
    )
    event_id = created["event_id"]

    other = replace(ctx, requester_id=3, is_owner=False)
    denied = await calendar_tools.calendar_update_event(other, event_id=event_id, title="Nope")
    assert "error" in denied
    denied_delete = await calendar_tools.calendar_delete_event(other, event_id=event_id)
    assert "error" in denied_delete

    updated = await calendar_tools.calendar_update_event(ctx, event_id=event_id, title="Trip v2")
    assert updated["ok"] is True

    deleted = await calendar_tools.calendar_delete_event(ctx, event_id=event_id)
    assert deleted["ok"] is True

    listed = await calendar_tools.calendar_list_events(ctx)
    assert listed["events"] == []


@pytest.mark.asyncio
async def test_invalid_start_rejected(ctx):
    result = await calendar_tools.calendar_create_event(ctx, title="Bad", start="not-a-date")
    assert "error" in result


@pytest.mark.asyncio
async def test_all_day_event(ctx):
    start = _next_friday_evening(ctx)
    result = await calendar_tools.calendar_create_event(
        ctx, title="Holiday", start=start, all_day=True
    )
    assert result["ok"] is True
    listed = await calendar_tools.calendar_list_events(ctx)
    assert "(all day)" in listed["events"][0]["start"]
