"""Owner-only /voice commands: bring Dennou into a Discord voice channel."""

from __future__ import annotations

import logging
from typing import Any

import discord
from discord import app_commands

from .helpers import is_owner

logger = logging.getLogger(__name__)


def setup(bot: Any) -> None:
    group = app_commands.Group(
        name="voice",
        description="Dennou in a Discord voice channel (owner only).",
        guild_only=True,
    )

    @group.command(name="join", description="Join your current voice channel and listen.")
    async def voice_join(interaction: discord.Interaction) -> None:
        if not is_owner(interaction):
            await interaction.response.send_message(
                "That command is owner-only.", ephemeral=True
            )
            return
        manager = getattr(bot, "voice", None)
        if manager is None or not manager.enabled:
            await interaction.response.send_message(
                "Voice is disabled. Set VOICE_ENABLED=true and DEEPSEEK_API_KEY first.",
                ephemeral=True,
            )
            return
        member = interaction.user if isinstance(interaction.user, discord.Member) else None
        channel = getattr(getattr(member, "voice", None), "channel", None)
        if channel is None:
            await interaction.response.send_message(
                "Join a voice channel first.", ephemeral=True
            )
            return
        await interaction.response.defer(ephemeral=True)
        try:
            message = await manager.join(channel, requested_by=interaction.user.id)
        except Exception as exc:  # noqa: BLE001 - report the reason to the owner
            logger.exception("Voice join failed")
            await interaction.followup.send(f"Could not join: {exc}", ephemeral=True)
            return
        await interaction.followup.send(message, ephemeral=True)

    @group.command(name="leave", description="Leave the voice channel.")
    async def voice_leave(interaction: discord.Interaction) -> None:
        if not is_owner(interaction):
            await interaction.response.send_message(
                "That command is owner-only.", ephemeral=True
            )
            return
        manager = getattr(bot, "voice", None)
        if manager is None:
            await interaction.response.send_message("Voice is disabled.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)
        message = await manager.leave(reason="command")
        await interaction.followup.send(message, ephemeral=True)

    @group.command(name="status", description="Show the voice session state.")
    async def voice_status(interaction: discord.Interaction) -> None:
        if not is_owner(interaction):
            await interaction.response.send_message(
                "That command is owner-only.", ephemeral=True
            )
            return
        manager = getattr(bot, "voice", None)
        if manager is None:
            await interaction.response.send_message(
                "Voice is disabled. Set VOICE_ENABLED=true and DEEPSEEK_API_KEY first.",
                ephemeral=True,
            )
            return
        await interaction.response.send_message(await manager.status(), ephemeral=True)

    bot.tree.add_command(group)
