"""Build a storage row from a discord.Message and upsert it."""

from __future__ import annotations

from typing import Any

import discord

from ..db import repo_messages, repo_users
from .normalize import (
    attachment_rows,
    build_attachment_fts_text,
    build_author_names,
    collect_embed_text,
    collect_poll_text,
    collect_sticker_names,
    message_content,
    reaction_counts,
    render_mentions,
)


async def build_message_row(
    ex: Any,
    message: discord.Message,
    *,
    scope_id: str,
    bot_user_id: int | None,
    channel_name: str | None = None,
) -> dict[str, Any]:
    """Convert a Discord message into the dict consumed by repo_messages.upsert_message."""
    aliases: list[str] = []
    if not scope_id.startswith("dm:"):
        alias_rows = await repo_users.list_aliases(ex, scope_id, message.author.id)
        aliases = [r["alias"] for r in alias_rows]

    if channel_name is None:
        channel_name = getattr(message.channel, "name", None)
    if channel_name is None:
        channel_row = await repo_users.get_channel(ex, message.channel.id)
        channel_name = channel_row["name"] if channel_row is not None else None

    embeds_text = collect_embed_text(list(message.embeds))
    poll_text = collect_poll_text(getattr(message, "poll", None))
    extra = "\n".join(part for part in (embeds_text, poll_text) if part)
    attachments = attachment_rows(message, scope_id)
    sticker_names = collect_sticker_names(list(message.stickers))

    return {
        "id": message.id,
        "scope_id": scope_id,
        "guild_id": message.guild.id if message.guild is not None else None,
        "channel_id": message.channel.id,
        "author_id": message.author.id,
        "author_display": _display_name(message),
        "content": render_mentions(message_content(message), message),
        "created_at": message.created_at.isoformat(),
        "edited_at": message.edited_at.isoformat() if message.edited_at else None,
        "deleted": 0,
        "reply_to_id": message.reference.message_id if message.reference else None,
        "is_bot": int(message.author.bot),
        "is_bot_self": int(bot_user_id is not None and message.author.id == bot_user_id),
        "attachment_count": len(attachments),
        "embed_text": extra or None,
        "sticker_names": sticker_names,
        "author_names": build_author_names(message, aliases),
        "channel_name": channel_name or "",
        "attachment_text": build_attachment_fts_text(attachments, extra or None),
        "attachments": attachments,
        "reactions": reaction_counts(message),
    }


async def store_discord_message(
    tx: Any,
    message: discord.Message,
    *,
    scope_id: str,
    bot_user_id: int | None,
    channel_name: str | None = None,
    replace_attachments: bool = True,
    replace_reactions: bool = True,
) -> dict[str, Any]:
    row = await build_message_row(
        tx,
        message,
        scope_id=scope_id,
        bot_user_id=bot_user_id,
        channel_name=channel_name,
    )
    await repo_messages.upsert_message(
        tx,
        row,
        replace_attachments=replace_attachments,
        replace_reactions=replace_reactions,
    )
    return row


def _display_name(message: discord.Message) -> str:
    author = message.author
    if message.guild is not None:
        member = message.guild.get_member(author.id)
        if member is not None and member.nick:
            return member.nick
    return getattr(author, "global_name", None) or getattr(author, "name", None) or str(author.id)
