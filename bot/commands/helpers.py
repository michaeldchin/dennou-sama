"""Shared helpers for slash commands."""

from __future__ import annotations

from typing import Any

import discord

from ..agent.context import ToolContext
from ..db import repo_users
from ..timeutil import dm_scope, get_zone, guild_scope


def scope_id_for(interaction: discord.Interaction) -> str:
    if interaction.guild_id:
        return guild_scope(interaction.guild_id)
    return dm_scope(interaction.user.id)


async def build_ctx(bot: Any, interaction: discord.Interaction) -> ToolContext:
    tz_name = await repo_users.get_user_timezone(bot.db, interaction.user.id)
    tz = get_zone(tz_name, bot.settings.DEFAULT_TIMEZONE)
    display = (
        getattr(interaction.user, "global_name", None) or interaction.user.name or "user"
    )
    return ToolContext(
        db=bot.db,
        settings=bot.settings,
        scope_id=scope_id_for(interaction),
        guild_id=interaction.guild_id,
        channel_id=interaction.channel_id,
        requester_id=interaction.user.id,
        is_owner=interaction.user.id == bot.settings.OWNER_USER_ID,
        tz=tz,
        display_name=display,
        username=interaction.user.name or "",
        bot=bot,
    )


def is_owner(interaction: discord.Interaction) -> bool:
    return interaction.user.id == interaction.client.settings.OWNER_USER_ID  # type: ignore[attr-defined]


async def deny_non_owner(interaction: discord.Interaction) -> None:
    await interaction.response.send_message(
        "That command is owner-only.", ephemeral=True
    )
