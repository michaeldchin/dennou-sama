"""Reply-thread subject vs requester context separation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from bot.agent.prompts import PromptBuilder
from bot.invocation import InvocationHandler

REQUIRED_RULES = (
    "The referenced message is the subject; the requester is who you reply to.",
    "Never merge two threads.",
    "If a message is a bare yes/no/ok, resolve it against the referenced message only.",
)


def test_static_prompt_has_reply_thread_rules(settings):
    text = " ".join(PromptBuilder(settings).static_system.split())
    for sentence in REQUIRED_RULES:
        assert sentence in text


def test_dynamic_prompt_labels_requester(ctx, settings):
    prompt = PromptBuilder(settings).build_dynamic_system(
        ctx, scope_label="test", roster=[], channels=[], memories=[]
    )
    assert "# REQUESTER (who you are replying to)" in prompt
    assert "address them, not another speaker from the conversation context" in prompt


@pytest.mark.asyncio
async def test_conversation_separates_referenced_thread_and_channel_chatter(
    ctx, seed_message
):
    await seed_message(
        message_id=10,
        author_id=3,
        author_display="Alice",
        content="Should we order pizza?",
    )
    await seed_message(
        message_id=11,
        author_id=4,
        author_display="Pho Pounder",
        content="yes",
    )
    async with ctx.db.atomic() as tx:
        await tx.execute("UPDATE messages SET reply_to_id = ? WHERE id = ?", (10, 11))

    handler = InvocationHandler(SimpleNamespace(db=ctx.db))
    message = SimpleNamespace(
        id=99,
        channel=SimpleNamespace(id=200),
        reference=SimpleNamespace(message_id=10),
    )

    blocks = await handler._build_conversation(ctx, message, is_dm=False)

    assert len(blocks) == 1
    content = blocks[0]["content"]
    assert "REFERENCED MESSAGE THREAD" in content
    assert "[msg:10] Alice: Should we order pizza?" in content
    assert "RECENT CHANNEL CONTEXT" in content
    assert "[msg:11] Pho Pounder: yes" in content
    assert "replying to [msg:10] Alice: Should we order pizza?" in content
    for sentence in REQUIRED_RULES:
        assert sentence in content


@pytest.mark.asyncio
async def test_conversation_without_reference_has_no_referenced_block(ctx, seed_message):
    await seed_message(message_id=10, content="hello")
    handler = InvocationHandler(SimpleNamespace(db=ctx.db))
    message = SimpleNamespace(id=99, channel=SimpleNamespace(id=200), reference=None)

    blocks = await handler._build_conversation(ctx, message, is_dm=False)

    content = blocks[0]["content"]
    assert "REFERENCED MESSAGE THREAD" not in content
    assert "RECENT CHANNEL CONTEXT" in content
