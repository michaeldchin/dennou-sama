"""Response formatting: citations, mention neutralisation and the 2000-char cap."""

from __future__ import annotations

import pytest
from bot.formatting import MAX_REPLY_CHARS, cap_reply, format_reply, neutralize_mentions
from bot.timeutil import get_zone


@pytest.mark.asyncio
async def test_citation_rendered_as_jump_link(db, seed_message):
    await seed_message(message_id=123456789012345678, content="hi")
    tz = get_zone("America/Chicago")
    out = await format_reply(
        db, scope_id="g:100", guild_id=100,
        text="As said in [[msg:123456789012345678]]", tz=tz,
    )
    assert out == (
        "As said in [Mar 3](<https://discord.com/channels/100/200/123456789012345678>)"
    )


@pytest.mark.asyncio
async def test_dm_jump_links_use_at_me(db, seed_message):
    await seed_message(
        message_id=123456789012345678, scope_id="dm:1", guild_id=None, channel_id=500
    )
    tz = get_zone("America/Chicago")
    out = await format_reply(
        db, scope_id="dm:1", guild_id=None, text="[[msg:123456789012345678]]", tz=tz
    )
    assert "discord.com/channels/@me/500/123456789012345678" in out


@pytest.mark.asyncio
async def test_invalid_citation_dropped(db):
    tz = get_zone("America/Chicago")
    out = await format_reply(
        db, scope_id="g:100", guild_id=100, text="A [[msg:999999999999999999]] B", tz=tz
    )
    assert "[[msg:" not in out
    assert "999999999999999999" not in out


def test_everyone_here_neutralised():
    out = neutralize_mentions("hi @everyone and @HERE ok")
    assert "@everyone" not in out
    assert "@\u200beveryone" in out
    assert "@\u200bhere" in out.lower()


def test_cap_reply_trims_at_boundary():
    text = ("word " * 500).strip()  # 2499 chars
    out = cap_reply(text)
    assert len(out) <= MAX_REPLY_CHARS
    assert out.endswith("…")


def test_cap_reply_leaves_short_text_alone():
    assert cap_reply("short") == "short"
