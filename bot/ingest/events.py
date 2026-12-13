"""Live Discord event handlers that keep the local database in sync."""

from __future__ import annotations

import functools
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import discord

from ..db import repo_messages, repo_users
from ..timeutil import dm_scope, guild_scope, now_iso
from .store import store_discord_message

logger = logging.getLogger(__name__)


def _safe(fn: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> None:
        try:
            await fn(*args, **kwargs)
        except Exception:  # noqa: BLE001 - ingestion must never crash the client
            logger.exception("Ingest handler %s failed", fn.__name__)

    return wrapper


# ------------------------------------------------------------------- helpers
def channel_kind(channel: Any) -> str:
    if isinstance(channel, discord.Thread):
        return "forum_post" if isinstance(channel.parent, discord.ForumChannel) else "thread"
    if isinstance(channel, discord.TextChannel):
        return "news" if channel.is_news() else "text"
    if isinstance(channel, (discord.VoiceChannel, discord.StageChannel)):
        return "voice_text"
    if isinstance(channel, discord.ForumChannel):
        return "forum"
    if isinstance(channel, discord.DMChannel):
        return "dm"
    return "text"


async def upsert_channel_obj(tx: Any, channel: Any, scope_id: str) -> None:
    if isinstance(channel, discord.CategoryChannel):
        return
    guild_id = channel.guild.id if getattr(channel, "guild", None) is not None else None
    parent_id = getattr(channel, "parent_id", None) if isinstance(channel, discord.Thread) else None
    is_archived = int(bool(getattr(channel, "archived", False)))
    await repo_users.upsert_channel(
        tx,
        channel_id=channel.id,
        scope_id=scope_id,
        guild_id=guild_id,
        parent_id=parent_id,
        name=getattr(channel, "name", None),
        channel_type=channel_kind(channel),
        is_archived=is_archived,
    )


async def upsert_member_aliases(
    tx: Any, scope_id: str, guild: discord.Guild, member: discord.Member
) -> None:
    await repo_users.upsert_user(
        tx, member.id, member.name, member.global_name, is_bot=member.bot
    )
    await repo_users.upsert_member(
        tx,
        guild.id,
        member.id,
        member.nick,
        joined_at=member.joined_at.isoformat() if member.joined_at else None,
    )
    if member.name:
        await repo_users.add_alias(tx, scope_id, member.id, member.name, "username")
    if member.global_name:
        await repo_users.add_alias(tx, scope_id, member.id, member.global_name, "global_name")
    if member.nick:
        await repo_users.add_alias(tx, scope_id, member.id, member.nick, "nickname")


async def sync_guild(bot: Any, guild: discord.Guild) -> None:
    scope_id = guild_scope(guild.id)
    async with bot.db.atomic() as tx:
        await repo_users.upsert_guild(tx, guild.id, guild.name, joined_at=now_iso())
        for channel in guild.channels:
            await upsert_channel_obj(tx, channel, scope_id)
        for thread in guild.threads:
            await upsert_channel_obj(tx, thread, scope_id)
        for member in guild.members:
            await upsert_member_aliases(tx, scope_id, guild, member)
    logger.info("Synced guild %s (%s) with %d members", guild.name, guild.id, len(guild.members))


async def sync_all_guilds(bot: Any) -> None:
    for guild in bot.guilds:
        try:
            await sync_guild(bot, guild)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to sync guild %s", guild.id)


async def _scope_for_message(bot: Any, message: discord.Message) -> str | None:
    if message.guild is not None:
        return guild_scope(message.guild.id)
    if isinstance(message.channel, discord.DMChannel):
        owner_id = bot.settings.OWNER_USER_ID
        if message.author.id == owner_id or (
            bot.user is not None and message.author.id == bot.user.id
        ):
            bot.owner_dm_channel_id = message.channel.id
            return dm_scope(owner_id)
    return None


async def _scope_for_channel_id(bot: Any, channel_id: int, guild_id: int | None) -> str | None:
    if guild_id:
        return guild_scope(guild_id)
    if getattr(bot, "owner_dm_channel_id", None) == channel_id:
        return dm_scope(bot.settings.OWNER_USER_ID)
    row = await repo_users.get_channel(bot.db, channel_id)
    return row["scope_id"] if row is not None else None


async def _fetch_message(bot: Any, channel_id: int) -> discord.Message | None:
    channel = bot.get_channel(channel_id)
    if channel is None:
        try:
            channel = await bot.fetch_channel(channel_id)
        except (discord.NotFound, discord.Forbidden):
            return None
    return channel


# -------------------------------------------------------------------- events
def register(bot: Any) -> None:
    """Attach all ingestion listeners to the bot instance."""

    @bot.add_listener
    @_safe
    async def on_message(message: discord.Message) -> None:
        scope_id = await _scope_for_message(bot, message)
        if scope_id is None:
            # A DM from someone who is not the owner: refuse at most once per window.
            if isinstance(message.channel, discord.DMChannel) and not message.author.bot:
                await bot.invoker.refuse_non_owner_dm(message)
            return

        async with bot.db.atomic() as tx:
            await upsert_channel_obj(tx, message.channel, scope_id)
            await repo_users.upsert_user(
                tx,
                message.author.id,
                message.author.name,
                getattr(message.author, "global_name", None),
                is_bot=message.author.bot,
            )
            row = await store_discord_message(
                tx,
                message,
                scope_id=scope_id,
                bot_user_id=bot.user.id if bot.user else None,
            )
            await repo_users.touch_channel_last_message(
                tx, message.channel.id, message.id
            )
            if message.guild is not None and isinstance(message.author, discord.Member):
                await repo_users.upsert_member(
                    tx,
                    message.guild.id,
                    message.author.id,
                    message.author.nick,
                )

        await bot.features.run_ingest_hooks(row)
        if not message.author.bot:
            await bot.invoker.maybe_handle(message)

    @bot.add_listener
    @_safe
    async def on_raw_message_edit(payload: discord.RawMessageUpdateEvent) -> None:
        data = payload.data or {}
        if "content" not in data and "embeds" not in data:
            return
        scope_id = await _scope_for_channel_id(bot, payload.channel_id, payload.guild_id)
        if scope_id is None:
            return
        channel = await _fetch_message(bot, payload.channel_id)
        if channel is None:
            return
        try:
            message = await channel.fetch_message(payload.message_id)
        except discord.NotFound:
            async with bot.db.atomic() as tx:
                await repo_messages.soft_delete(tx, payload.message_id, scope_id)
            return
        if message.guild is None and message.author.bot and scope_id.startswith("g:"):
            return
        async with bot.db.atomic() as tx:
            # An edit event carries no attachment list we can trust; keep parts.
            await store_discord_message(
                tx,
                message,
                scope_id=scope_id,
                bot_user_id=bot.user.id if bot.user else None,
                replace_attachments=False,
                replace_reactions=False,
            )
        logger.debug("Updated message %s in %s", payload.message_id, scope_id)

    @bot.add_listener
    @_safe
    async def on_raw_message_delete(payload: discord.RawMessageDeleteEvent) -> None:
        scope_id = await _scope_for_channel_id(bot, payload.channel_id, payload.guild_id)
        if scope_id is None:
            return
        async with bot.db.atomic() as tx:
            await repo_messages.soft_delete(tx, payload.message_id, scope_id)

    @bot.add_listener
    @_safe
    async def on_raw_bulk_message_delete(payload: discord.RawBulkMessageDeleteEvent) -> None:
        scope_id = await _scope_for_channel_id(bot, payload.channel_id, payload.guild_id)
        if scope_id is None:
            return
        async with bot.db.atomic() as tx:
            for message_id in payload.message_ids:
                await repo_messages.soft_delete(tx, int(message_id), scope_id)

    async def _refresh_reactions(payload: Any) -> None:
        scope_id = await _scope_for_channel_id(bot, payload.channel_id, payload.guild_id)
        if scope_id is None:
            return
        channel = await _fetch_message(bot, payload.channel_id)
        if channel is None:
            return
        message = await channel.fetch_message(payload.message_id)
        counts = {str(r.emoji): int(r.count) for r in message.reactions}
        for reaction in message.reactions:
            if isinstance(reaction.emoji, discord.Emoji):
                counts.pop(str(reaction.emoji), None)
                counts[f"<:{reaction.emoji.name}:{reaction.emoji.id}>"] = int(reaction.count)
        async with bot.db.atomic() as tx:
            await repo_messages.set_reactions(tx, message.id, scope_id, counts)

    @bot.add_listener
    @_safe
    async def on_raw_reaction_add(payload: discord.RawReactionActionEvent) -> None:
        await _refresh_reactions(payload)

    @bot.add_listener
    @_safe
    async def on_raw_reaction_remove(payload: discord.RawReactionActionEvent) -> None:
        await _refresh_reactions(payload)

    @bot.add_listener
    @_safe
    async def on_raw_reaction_clear(payload: discord.RawReactionClearEvent) -> None:
        await _refresh_reactions(payload)

    @bot.add_listener
    @_safe
    async def on_raw_reaction_clear_emoji(payload: discord.RawReactionClearEmojiEvent) -> None:
        await _refresh_reactions(payload)

    @bot.add_listener
    @_safe
    async def on_thread_create(thread: discord.Thread) -> None:
        scope_id = guild_scope(thread.guild.id)
        async with bot.db.atomic() as tx:
            await upsert_channel_obj(tx, thread, scope_id)
        if not thread.joined:
            try:
                await thread.join()
            except discord.HTTPException:
                logger.warning("Could not join thread %s", thread.id)
        bot.backfill.start(full=False)

    @bot.add_listener
    @_safe
    async def on_thread_update(before: discord.Thread, after: discord.Thread) -> None:
        scope_id = guild_scope(after.guild.id)
        async with bot.db.atomic() as tx:
            await upsert_channel_obj(tx, after, scope_id)

    @bot.add_listener
    @_safe
    async def on_thread_delete(thread: discord.Thread) -> None:
        await bot.db.execute("UPDATE channels SET is_archived = 1 WHERE id = ?", (thread.id,))

    @bot.add_listener
    @_safe
    async def on_guild_channel_create(channel: Any) -> None:
        if getattr(channel, "guild", None) is None:
            return
        scope_id = guild_scope(channel.guild.id)
        async with bot.db.atomic() as tx:
            await upsert_channel_obj(tx, channel, scope_id)
        if not isinstance(channel, discord.CategoryChannel):
            bot.backfill.start(full=False)

    @bot.add_listener
    @_safe
    async def on_guild_channel_update(before: Any, after: Any) -> None:
        if getattr(after, "guild", None) is None:
            return
        scope_id = guild_scope(after.guild.id)
        async with bot.db.atomic() as tx:
            await upsert_channel_obj(tx, after, scope_id)

    @bot.add_listener
    @_safe
    async def on_guild_channel_delete(channel: Any) -> None:
        await bot.db.execute("UPDATE channels SET is_archived = 1 WHERE id = ?", (channel.id,))

    @bot.add_listener
    @_safe
    async def on_member_join(member: discord.Member) -> None:
        scope_id = guild_scope(member.guild.id)
        async with bot.db.atomic() as tx:
            await upsert_member_aliases(tx, scope_id, member.guild, member)

    @bot.add_listener
    @_safe
    async def on_member_remove(member: discord.Member) -> None:
        async with bot.db.atomic() as tx:
            await repo_users.mark_member_left(tx, member.guild.id, member.id)

    @bot.add_listener
    @_safe
    async def on_member_update(before: discord.Member, after: discord.Member) -> None:
        scope_id = guild_scope(after.guild.id)
        async with bot.db.atomic() as tx:
            await repo_users.upsert_member(
                tx,
                after.guild.id,
                after.id,
                after.nick,
                joined_at=after.joined_at.isoformat() if after.joined_at else None,
            )
            if before.nick and before.nick != after.nick:
                await repo_users.add_alias(
                    tx, scope_id, after.id, before.nick, "nickname_history", touch=False
                )
            if after.nick:
                await repo_users.add_alias(
                    tx, scope_id, after.id, after.nick, "nickname", touch=True
                )
            if after.name:
                await repo_users.add_alias(tx, scope_id, after.id, after.name, "username")
            if after.global_name:
                await repo_users.add_alias(
                    tx, scope_id, after.id, after.global_name, "global_name"
                )

    @bot.add_listener
    @_safe
    async def on_user_update(before: discord.User, after: discord.User) -> None:
        async with bot.db.atomic() as tx:
            await repo_users.upsert_user(
                tx, after.id, after.name, after.global_name, is_bot=after.bot
            )
            rows = await tx.fetchall(
                "SELECT guild_id FROM members WHERE user_id = ?", (after.id,)
            )
            for row in rows:
                scope_id = guild_scope(int(row["guild_id"]))
                if after.name:
                    await repo_users.add_alias(tx, scope_id, after.id, after.name, "username")
                if after.global_name:
                    await repo_users.add_alias(
                        tx, scope_id, after.id, after.global_name, "global_name"
                    )

    @bot.add_listener
    @_safe
    async def on_guild_join(guild: discord.Guild) -> None:
        await sync_guild(bot, guild)
        bot.backfill.start()

    @bot.add_listener
    @_safe
    async def on_ready() -> None:
        if getattr(bot, "_initial_sync_done", False):
            return
        bot._initial_sync_done = True
        logger.info("Logged in as %s (id=%s)", bot.user, getattr(bot.user, "id", "?"))
        await sync_all_guilds(bot)
        await bot.on_ready_setup()
