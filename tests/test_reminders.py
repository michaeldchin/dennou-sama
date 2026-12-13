"""Reminder validation, listing and cancellation permissions."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest
from bot.agent.tools import reminders


def _future(ctx, hours: int = 2) -> str:
    return (ctx.now() + timedelta(hours=hours)).isoformat()


@pytest.mark.asyncio
async def test_create_and_list(ctx):
    created = await reminders.reminder_create(ctx, text="take pizza out", due_at=_future(ctx))
    assert created["ok"] is True

    listed = await reminders.reminder_list(ctx)
    assert len(listed["reminders"]) == 1
    assert listed["reminders"][0]["text"] == "take pizza out"


@pytest.mark.asyncio
async def test_past_due_rejected(ctx):
    past = (ctx.now() - timedelta(minutes=5)).isoformat()
    result = await reminders.reminder_create(ctx, text="late", due_at=past)
    assert "error" in result


@pytest.mark.asyncio
async def test_minutely_rrule_rejected_for_non_owner(ctx):
    result = await reminders.reminder_create(
        ctx, text="spam", due_at=_future(ctx), rrule="FREQ=MINUTELY"
    )
    assert "error" in result


@pytest.mark.asyncio
async def test_recurring_hourly_allowed_for_non_owner(ctx):
    result = await reminders.reminder_create(
        ctx, text="water", due_at=_future(ctx), rrule="FREQ=HOURLY"
    )
    assert result["ok"] is True


@pytest.mark.asyncio
async def test_cancel_permissions(ctx):
    created = await reminders.reminder_create(ctx, text="stretch", due_at=_future(ctx))
    reminder_id = created["reminder_id"]

    other = replace(ctx, requester_id=3, is_owner=False)
    denied = await reminders.reminder_cancel(other, reminder_id=reminder_id)
    assert "error" in denied

    # The target may cancel their own reminder.
    ok = await reminders.reminder_cancel(ctx, reminder_id=reminder_id)
    assert ok["ok"] is True


@pytest.mark.asyncio
async def test_owner_can_list_others(ctx):
    await reminders.reminder_create(
        ctx, text="for bob", due_at=_future(ctx), for_user_id=2
    )
    owner = replace(ctx, requester_id=1, is_owner=True)
    listed = await reminders.reminder_list(owner, user_id=2)
    assert len(listed["reminders"]) == 1

    other = replace(ctx, requester_id=3, is_owner=False)
    denied = await reminders.reminder_list(other, user_id=2)
    assert "error" in denied
