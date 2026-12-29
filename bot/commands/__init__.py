"""Slash command registration."""

from __future__ import annotations

import logging
from typing import Any

from discord import app_commands

from ..db import repo_settings
from . import admin, general, voice

logger = logging.getLogger(__name__)


async def setup_commands(bot: Any) -> None:
    general.setup(bot)
    admin.setup(bot)
    # Always register /voice so it is discoverable; the command itself reports
    # when voice is disabled (VOICE_ENABLED / DEEPSEEK_API_KEY missing).
    voice.setup(bot)
    logger.info(
        "Voice commands registered (/voice join|leave|status); enabled=%s "
        "(VOICE_ENABLED=%s, DEEPSEEK_API_KEY=%s)",
        bool(getattr(bot.settings, "voice_enabled", False)),
        bool(getattr(bot.settings, "VOICE_ENABLED", False)),
        bool(str(getattr(bot.settings, "DEEPSEEK_API_KEY", "") or "").strip()),
    )

    for command in bot.features.commands():
        bot.tree.add_command(command)

    async def global_check(interaction: Any) -> bool:
        if (
            interaction.guild_id is None
            and interaction.user.id != bot.settings.OWNER_USER_ID
        ):
            await interaction.response.send_message(
                "Sorry, you're not privileged to talk to me in DMs. "
                "Mention me in the server instead.",
                ephemeral=True,
            )
            return False
        if (
            interaction.user.id != bot.settings.OWNER_USER_ID
            and await repo_settings.is_silenced(bot.db)
        ):
            await interaction.response.send_message(
                "The bot is in silence mode and isn't accepting requests right now.",
                ephemeral=True,
            )
            return False
        if interaction.user.id != bot.settings.OWNER_USER_ID and await repo_settings.is_blocked(
            bot.db, interaction.user.id
        ):
            await interaction.response.send_message(
                "You're blocked from using me here.", ephemeral=True
            )
            return False
        return True

    # CommandTree.interaction_check is a method (not a decorator), so override it
    # per instance with our plain function.
    bot.tree.interaction_check = global_check  # type: ignore[method-assign]

    @bot.tree.error
    async def on_app_command_error(
        interaction: Any, error: app_commands.AppCommandError
    ) -> None:
        if isinstance(error, app_commands.CheckFailure):
            message = "That command is owner-only."
        else:
            logger.exception("Slash command failed", exc_info=error)
            message = "Something went wrong with that command."
        try:
            if interaction.response.is_done():
                await interaction.followup.send(message, ephemeral=True)
            else:
                await interaction.response.send_message(message, ephemeral=True)
        except Exception:  # noqa: BLE001
            pass
