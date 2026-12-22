"""Owner-only /admin slash commands (deterministic, no LLM)."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

import discord
from discord import app_commands

from ..agent.tools.admin import admin_refresh_links as refresh_links_tool
from ..config import GEMINI_IMAGE_THINKING_LEVELS, GEMINI_THINKING_LEVELS
from ..db import repo_settings, repo_usage
from ..timeutil import get_zone, local_day_bounds, now_utc
from .helpers import build_ctx, is_owner, scope_id_for

OWNER_ONLY = app_commands.check(is_owner)


def setup(bot: Any) -> None:
    admin = app_commands.Group(name="admin", description="Owner-only bot controls.")

    @admin.command(name="block", description="Block a user from using the bot.")
    @OWNER_ONLY
    async def admin_block(
        interaction: discord.Interaction, member: discord.Member, reason: str | None = None
    ) -> None:
        async with bot.db.atomic() as tx:
            await repo_settings.block_user(tx, member.id, reason)
        await interaction.response.send_message(
            f"Blocked {member.display_name} ({member.id}).", ephemeral=True
        )

    @admin.command(name="unblock", description="Unblock a user by id.")
    @OWNER_ONLY
    async def admin_unblock(interaction: discord.Interaction, user_id: str) -> None:
        try:
            uid = int(user_id)
        except ValueError:
            await interaction.response.send_message("user_id must be numeric.", ephemeral=True)
            return
        async with bot.db.atomic() as tx:
            removed = await repo_settings.unblock_user(tx, uid)
        await interaction.response.send_message(
            f"Unblocked {uid}." if removed else "That user was not blocked.", ephemeral=True
        )

    @admin.command(name="blocked", description="List blocked users.")
    @OWNER_ONLY
    async def admin_blocked(interaction: discord.Interaction) -> None:
        rows = await repo_settings.list_blocked(bot.db)
        if not rows:
            await interaction.response.send_message("Nobody is blocked.", ephemeral=True)
            return
        lines = [
            f"• {row['user_id']} — {row['reason'] or 'no reason'} ({row['created_at'][:10]})"
            for row in rows
        ]
        await interaction.response.send_message(
            ("Blocked users:\n" + "\n".join(lines))[:1900], ephemeral=True
        )

    @admin.command(name="limits", description="Show or set per-user daily limits.")
    @OWNER_ONLY
    async def admin_limits(
        interaction: discord.Interaction,
        per_day: int | None = None,
        daily_budget_usd: float | None = None,
    ) -> None:
        if per_day is not None and per_day < 1:
            await interaction.response.send_message(
                "per_day must be at least 1.", ephemeral=True
            )
            return
        if daily_budget_usd is not None and daily_budget_usd < 0:
            await interaction.response.send_message(
                "daily_budget_usd cannot be negative.", ephemeral=True
            )
            return
        changed = False
        async with bot.db.atomic() as tx:
            if per_day is not None:
                await repo_settings.kv_set(tx, "limit_per_day", per_day)
                changed = True
            if daily_budget_usd is not None:
                await repo_settings.kv_set(
                    tx, "daily_budget_usd", f"{daily_budget_usd:.2f}"
                )
                changed = True
        per_day_value = await repo_settings.kv_get_int(
            bot.db, "limit_per_day", bot.settings.USER_RATE_LIMIT_PER_DAY
        )
        budget = await repo_settings.kv_get_float(
            bot.db, "daily_budget_usd", bot.settings.DAILY_BUDGET_USD
        )
        await interaction.response.send_message(
            f"{'Updated. ' if changed else ''}Per-user daily limit: {per_day_value}; "
            f"daily non-owner budget: ${budget:.2f}.",
            ephemeral=True,
        )

    @admin.command(name="usage", description="Usage and cost report.")
    @OWNER_ONLY
    @app_commands.describe(period="today, 7d or 30d.")
    async def admin_usage(interaction: discord.Interaction, period: str = "today") -> None:
        if period not in {"today", "7d", "30d"}:
            await interaction.response.send_message(
                "period must be today, 7d or 30d.", ephemeral=True
            )
            return
        tz = get_zone(bot.settings.DEFAULT_TIMEZONE)
        today = now_utc().astimezone(tz).date()
        days = {"today": 0, "7d": 6, "30d": 29}[period]
        start = local_day_bounds(today - timedelta(days=days), tz)[0]
        end = local_day_bounds(today + timedelta(days=1), tz)[0]
        rows = await repo_usage.usage_by_user(bot.db, start, end)
        totals = await repo_usage.totals_between(bot.db, start, end)
        gemini = await repo_usage.kind_usage_between(bot.db, start, end, kind="vision")
        image_gen = await repo_usage.kind_usage_between(
            bot.db, start, end, kind="image_gen"
        )
        web_search = await repo_usage.kind_usage_between(
            bot.db, start, end, kind="web_search"
        )
        if (
            not rows
            and not gemini["calls"]
            and not image_gen["calls"]
            and not web_search["calls"]
        ):
            await interaction.response.send_message(
                f"No usage in the last {period}.", ephemeral=True
            )
            return
        lines = [
            f"• {row['global_name'] or row['username'] or row['user_id']}: "
            f"{row['requests']} req, {row['prompt_tokens']}+{row['completion_tokens']} tok, "
            f"${float(row['cost_usd']):.4f}"
            for row in rows[:20]
        ] or ["• No DeepSeek chat usage."]
        summary = (
            f"Usage ({period}): {totals['requests']} requests, "
            f"${totals['cost_usd']:.4f} estimated total.\n"
            f"Gemini vision: {gemini['calls']} calls, "
            f"${gemini['cost_usd']:.4f} estimated.\n"
            f"Gemini image generation: {image_gen['calls']} calls, "
            f"${image_gen['cost_usd']:.4f} estimated.\n"
            f"Gemini web search: {web_search['calls']} calls, "
            f"${web_search['cost_usd']:.4f} estimated.\n"
        )
        await interaction.response.send_message(
            (summary + "\n".join(lines))[:1900], ephemeral=True
        )

    @admin.command(name="balance", description="Check the live DeepSeek balance.")
    @OWNER_ONLY
    async def admin_balance(interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=True)
        try:
            info = await bot.llm.get_balance()
        except Exception as exc:  # noqa: BLE001
            await interaction.followup.send(f"Balance check failed: {exc}", ephemeral=True)
            return
        await interaction.followup.send(
            f"Available: {info.is_available}; balance: "
            f"{info.total_balance if info.total_balance is not None else '?'} "
            f"{info.currency or ''}".strip(),
            ephemeral=True,
        )

    @admin.command(name="backfill", description="Re-crawl message history.")
    @OWNER_ONLY
    async def admin_backfill(
        interaction: discord.Interaction, channel: discord.abc.GuildChannel | None = None
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        ids = [channel.id] if channel is not None else None
        count = await bot.backfill.reset(ids, full=False)
        await interaction.followup.send(
            f"Reset {count} channel(s); backfill running.", ephemeral=True
        )

    @admin.command(name="backfill-status", description="Backfill progress.")
    @OWNER_ONLY
    async def admin_backfill_status(interaction: discord.Interaction) -> None:
        status = bot.backfill.status()
        await interaction.response.send_message(
            (
                f"running={status['running']} phase={status['phase']} "
                f"ingested={status['messages_ingested']} channel={status['current_channel']} "
                f"complete={status['channels_complete']}/{status['channels_total']}"
                + (f" error={status['last_error']}" if status["last_error"] else "")
            ),
            ephemeral=True,
        )

    tasks = app_commands.Group(name="tasks", description="Scheduled automations.")

    @tasks.command(name="list", description="List scheduled automations.")
    @OWNER_ONLY
    async def tasks_list(interaction: discord.Interaction) -> None:
        rows = await repo_settings.list_tasks(bot.db)
        if not rows:
            await interaction.response.send_message("No scheduled tasks.", ephemeral=True)
            return
        lines = [
            f"• **{row['id']}** {row['name']} — `{row['cron']}` {row['action']} "
            f"({'on' if row['enabled'] else 'off'})"
            for row in rows
        ]
        await interaction.response.send_message(("\n".join(lines))[:1900], ephemeral=True)

    @tasks.command(name="delete", description="Delete a scheduled automation.")
    @OWNER_ONLY
    async def tasks_delete(interaction: discord.Interaction, task_id: int) -> None:
        async with bot.db.atomic() as tx:
            removed = await repo_settings.delete_task(tx, task_id)
        if removed:
            bot.scheduler.reload_tasks()
        await interaction.response.send_message(
            "Deleted." if removed else "No such task.", ephemeral=True
        )

    @tasks.command(name="toggle", description="Enable/disable a scheduled automation.")
    @OWNER_ONLY
    async def tasks_toggle(interaction: discord.Interaction, task_id: int) -> None:
        row = await repo_settings.get_task(bot.db, task_id)
        if row is None:
            await interaction.response.send_message("No such task.", ephemeral=True)
            return
        enabled = not bool(row["enabled"])
        async with bot.db.atomic() as tx:
            await repo_settings.set_task_enabled(tx, task_id, enabled)
        bot.scheduler.reload_tasks()
        await interaction.response.send_message(
            f"Task {task_id} is now {'enabled' if enabled else 'disabled'}.", ephemeral=True
        )

    admin.add_command(tasks)

    gemini = app_commands.Group(
        name="gemini",
        description="Gemini vision/image-generation/web-search spend and thinking levels.",
    )

    @gemini.command(
        name="usage",
        description="Spend and calls for Gemini vision, image generation and web search.",
    )
    @OWNER_ONLY
    @app_commands.describe(period="today, 7d or 30d.")
    async def gemini_usage(interaction: discord.Interaction, period: str = "today") -> None:
        if period not in {"today", "7d", "30d"}:
            await interaction.response.send_message(
                "period must be today, 7d or 30d.", ephemeral=True
            )
            return
        start, end = _admin_period_bounds(bot.settings, period)
        totals = await repo_usage.kind_usage_between(bot.db, start, end, kind="vision")
        models = await repo_usage.usage_by_model_between(
            bot.db, start, end, kind="vision"
        )
        image_totals = await repo_usage.kind_usage_between(
            bot.db, start, end, kind="image_gen"
        )
        image_models = await repo_usage.usage_by_model_between(
            bot.db, start, end, kind="image_gen"
        )
        search_totals = await repo_usage.kind_usage_between(
            bot.db, start, end, kind="web_search"
        )
        search_models = await repo_usage.usage_by_model_between(
            bot.db, start, end, kind="web_search"
        )
        lines = [
            f"Gemini vision usage ({period}):",
            f"• Calls: {totals['calls']} ({totals['errors']} error(s))",
            f"• Tokens: {totals['prompt_tokens']} in + {totals['completion_tokens']} out",
            f"• Estimated spend: ${totals['cost_usd']:.6f}",
        ]
        if models:
            lines.append("Vision by model:")
            for row in models[:10]:
                lines.append(
                    f"• {row['model'] or 'unknown'}: {row['calls']} calls, "
                    f"${float(row['cost_usd']):.6f}"
                )
        lines.extend(
            [
                f"Gemini image generation usage ({period}):",
                f"• Calls: {image_totals['calls']} ({image_totals['errors']} error(s))",
                f"• Tokens: {image_totals['prompt_tokens']} in + "
                f"{image_totals['completion_tokens']} out",
                f"• Estimated spend: ${image_totals['cost_usd']:.6f}",
            ]
        )
        if image_models:
            lines.append("Image generation by model:")
            for row in image_models[:10]:
                lines.append(
                    f"• {row['model'] or 'unknown'}: {row['calls']} calls, "
                    f"${float(row['cost_usd']):.6f}"
                )
        lines.extend(
            [
                f"Gemini web search usage ({period}):",
                f"• Calls: {search_totals['calls']} ({search_totals['errors']} error(s))",
                f"• Tokens: {search_totals['prompt_tokens']} in + "
                f"{search_totals['completion_tokens']} out",
                f"• Estimated spend: ${search_totals['cost_usd']:.6f} "
                "(includes per-query grounding estimate)",
            ]
        )
        if search_models:
            lines.append("Web search by model:")
            for row in search_models[:10]:
                lines.append(
                    f"• {row['model'] or 'unknown'}: {row['calls']} calls, "
                    f"${float(row['cost_usd']):.6f}"
                )
        vision = getattr(bot, "vision", None)
        if vision is not None and getattr(vision, "enabled", False):
            info = await vision.thinking_level_info()
            lines.append(
                f"Vision thinking level: {info['level']} ({info['source']})"
            )
        else:
            configured = getattr(bot.settings, "GEMINI_THINKING_LEVEL", "low")
            lines.append(f"Vision disabled; configured thinking level: {configured}")
        image_gen = getattr(bot, "image_gen", None)
        if image_gen is not None and getattr(image_gen, "enabled", False):
            info = await image_gen.thinking_level_info()
            lines.append(
                f"Image-generation thinking level: {info['level']} ({info['source']})"
            )
        else:
            configured_image = getattr(
                bot.settings, "GEMINI_IMAGE_THINKING_LEVEL", "minimal"
            )
            lines.append(
                f"Image generation disabled; configured thinking level: {configured_image}"
            )
        lines.append(
            "Estimates use PRICE_GEMINI_* config; Gemini has no balance endpoint."
        )
        await interaction.response.send_message("\n".join(lines)[:1900], ephemeral=True)

    @gemini.command(
        name="thinking",
        description="Show or set the Gemini thinking level (minimal/low/medium/high/default).",
    )
    @OWNER_ONLY
    @app_commands.describe(
        level="minimal, low, medium, high, default (omit thinkingConfig), or reset."
    )
    async def gemini_thinking(
        interaction: discord.Interaction, level: str | None = None
    ) -> None:
        vision = getattr(bot, "vision", None)
        configured = getattr(bot.settings, "GEMINI_THINKING_LEVEL", "low")
        if level is None:
            if vision is not None:
                info = await vision.thinking_level_info()
                text = (
                    f"Gemini thinking level: **{info['level']}** ({info['source']}).\n"
                    f"Config default: {info['config_default']}.\n"
                )
            else:
                text = f"Gemini thinking level: **{configured}** (config).\n"
            text += f"Valid: {', '.join(GEMINI_THINKING_LEVELS)}, or reset."
            await interaction.response.send_message(text, ephemeral=True)
            return
        cleaned = level.strip().lower()
        if cleaned in {"reset", "clear"}:
            async with bot.db.atomic() as tx:
                cleared = await repo_settings.clear_gemini_thinking_level(tx)
            await interaction.response.send_message(
                (
                    f"Reset to config default ({configured})."
                    if cleared
                    else "No runtime override was set."
                ),
                ephemeral=True,
            )
            return
        if cleaned not in GEMINI_THINKING_LEVELS:
            await interaction.response.send_message(
                f"Invalid level `{level}`. Valid: {', '.join(GEMINI_THINKING_LEVELS)}, "
                "or reset.",
                ephemeral=True,
            )
            return
        async with bot.db.atomic() as tx:
            await repo_settings.set_gemini_thinking_level(tx, cleaned)
        await interaction.response.send_message(
            f"Gemini thinking level set to **{cleaned}**.", ephemeral=True
        )

    @gemini.command(
        name="image-thinking",
        description=(
            "Show or set the Gemini image-generation thinking level "
            "(minimal/medium/high/default; independent of vision)."
        ),
    )
    @OWNER_ONLY
    @app_commands.describe(
        level="minimal, medium, high, default (omit thinkingConfig), or reset."
    )
    async def gemini_image_thinking(
        interaction: discord.Interaction, level: str | None = None
    ) -> None:
        image_gen = getattr(bot, "image_gen", None)
        configured = getattr(bot.settings, "GEMINI_IMAGE_THINKING_LEVEL", "minimal")
        if level is None:
            if image_gen is not None:
                info = await image_gen.thinking_level_info()
                text = (
                    f"Gemini image-generation thinking level: **{info['level']}** "
                    f"({info['source']}).\nConfig default: {info['config_default']}.\n"
                )
            else:
                text = (
                    f"Gemini image-generation thinking level: **{configured}** (config).\n"
                )
            text += f"Valid: {', '.join(GEMINI_IMAGE_THINKING_LEVELS)}, or reset."
            await interaction.response.send_message(text, ephemeral=True)
            return
        cleaned = level.strip().lower()
        if cleaned in {"reset", "clear"}:
            async with bot.db.atomic() as tx:
                cleared = await repo_settings.clear_gemini_image_thinking_level(tx)
            await interaction.response.send_message(
                (
                    f"Reset to config default ({configured})."
                    if cleared
                    else "No runtime override was set."
                ),
                ephemeral=True,
            )
            return
        if cleaned not in GEMINI_IMAGE_THINKING_LEVELS:
            await interaction.response.send_message(
                f"Invalid level `{level}`. Valid: "
                f"{', '.join(GEMINI_IMAGE_THINKING_LEVELS)}, or reset.",
                ephemeral=True,
            )
            return
        async with bot.db.atomic() as tx:
            await repo_settings.set_gemini_image_thinking_level(tx, cleaned)
        await interaction.response.send_message(
            f"Gemini image-generation thinking level set to **{cleaned}**.",
            ephemeral=True,
        )

    admin.add_command(gemini)

    @admin.command(name="reload-persona", description="Reload config/persona.txt.")
    @OWNER_ONLY
    async def admin_reload_persona(interaction: discord.Interaction) -> None:
        bot.prompts.reload_persona()
        await interaction.response.send_message("Persona reloaded.", ephemeral=True)

    @admin.command(
        name="silence",
        description="Show or toggle silence mode (blocks non-owner requests; background jobs keep running).",
    )
    @OWNER_ONLY
    @app_commands.describe(
        enabled="True to silence non-owner requests; false to resume. Omit to show status."
    )
    async def admin_silence(
        interaction: discord.Interaction, enabled: bool | None = None
    ) -> None:
        if enabled is None:
            current = await repo_settings.is_silenced(bot.db)
            await interaction.response.send_message(
                f"Silence mode is {'ON' if current else 'OFF'}.", ephemeral=True
            )
            return
        async with bot.db.atomic() as tx:
            await repo_settings.set_silenced(tx, enabled)
        await interaction.response.send_message(
            f"Silence mode {'enabled' if enabled else 'disabled'}.",
            ephemeral=True,
        )

    persona = app_commands.Group(
        name="persona", description="Owner-only per-server personality context."
    )

    @persona.command(name="set", description="Set this server's extra personality context.")
    @OWNER_ONLY
    @app_commands.describe(
        text="Personality/style instructions for this server (max 2000 chars)."
    )
    async def persona_set(interaction: discord.Interaction, text: str) -> None:
        scope = scope_id_for(interaction)
        try:
            async with bot.db.atomic() as tx:
                await repo_settings.set_scope_persona(tx, scope, text)
        except ValueError as exc:
            await interaction.response.send_message(str(exc), ephemeral=True)
            return
        place = "this server" if interaction.guild_id else "this DM"
        await interaction.response.send_message(
            f"Saved personality context for {place} ({len(text.strip())} chars).",
            ephemeral=True,
        )

    @persona.command(name="show", description="Show this server's personality context.")
    @OWNER_ONLY
    async def persona_show(interaction: discord.Interaction) -> None:
        scope = scope_id_for(interaction)
        text = await repo_settings.get_scope_persona(bot.db, scope)
        if not text:
            await interaction.response.send_message(
                "No per-server personality context set; using the default persona.",
                ephemeral=True,
            )
            return
        await interaction.response.send_message(
            ("Current personality context:\n" + text)[:1900], ephemeral=True
        )

    @persona.command(name="clear", description="Clear this server's personality context.")
    @OWNER_ONLY
    async def persona_clear(interaction: discord.Interaction) -> None:
        scope = scope_id_for(interaction)
        async with bot.db.atomic() as tx:
            removed = await repo_settings.clear_scope_persona(tx, scope)
        await interaction.response.send_message(
            "Cleared." if removed else "Nothing to clear.", ephemeral=True
        )

    admin.add_command(persona)

    @admin.command(name="feature", description="Show or set optional-feature settings.")
    @OWNER_ONLY
    async def admin_feature(
        interaction: discord.Interaction,
        name: str,
        key: str | None = None,
        value: str | None = None,
    ) -> None:
        name = name.strip().lower()
        if not bot.features.is_enabled(name):
            enabled = ", ".join(bot.features.enabled_names()) or "none"
            await interaction.response.send_message(
                f"Feature {name!r} is not enabled. Enabled: {enabled}.", ephemeral=True
            )
            return
        scope = scope_id_for(interaction)
        if key is None:
            settings = await bot.features.settings_for(scope, name)
            await interaction.response.send_message(
                json.dumps(settings, indent=2)[:1900], ephemeral=True
            )
            return
        if value is None:
            await interaction.response.send_message(
                "Provide key and value to set a setting.", ephemeral=True
            )
            return
        await bot.features.configure(scope, name, key, value)
        await interaction.response.send_message(
            f"Set {name}.{key} = {value}.", ephemeral=True
        )

    @admin.command(name="digest-backfill", description="Build historical daily digests.")
    @OWNER_ONLY
    async def admin_digest_backfill(
        interaction: discord.Interaction, days: int = 365
    ) -> None:
        days = max(1, min(int(days), 1095))
        started = bot.digests.schedule_backfill(days)
        await interaction.response.send_message(
            f"Digest backfill {'started' if started else 'already running'} for {days} days.",
            ephemeral=True,
        )

    @admin.command(
        name="refresh-links",
        description="Regenerate fresh Discord CDN links for stored image attachments.",
    )
    @OWNER_ONLY
    @app_commands.describe(
        limit="Max attachments this run (1-15, default 10).",
        channel="Channel for temporary helper messages (default: here).",
    )
    async def admin_refresh_links_cmd(
        interaction: discord.Interaction,
        limit: int = 10,
        channel: discord.abc.GuildChannel | None = None,
    ) -> None:
        await interaction.response.defer(ephemeral=True)
        ctx = await build_ctx(bot, interaction)
        last_update = 0

        async def progress(done: int, total: int, _outcome: Any) -> None:
            nonlocal last_update
            if done == total or done - last_update >= 5:
                last_update = done
                try:
                    await interaction.edit_original_response(
                        content=f"Refreshing links… {done}/{total}"
                    )
                except discord.HTTPException:
                    pass

        result = await refresh_links_tool(
            ctx,
            limit=limit,
            channel_id=channel.id if channel else None,
            _progress=progress,
        )
        if "error" in result:
            content = f"Refresh failed: {result['error']}"
        elif not result.get("processed"):
            content = result.get("note", "No attachments need refreshing.")
        else:
            content = (
                f"Processed {result['processed']}: **{result['refreshed']}** refreshed, "
                f"**{result['failed']}** failed."
            )
            if result.get("failures"):
                lines = [
                    f"• {f['attachment_id']} ({f['filename']}): {f['error']}"
                    for f in result["failures"][:5]
                ]
                content += "\n" + "\n".join(lines)
        await interaction.edit_original_response(content=content[:1900])

    bot.tree.add_command(admin)


def _admin_period_bounds(settings: Any, period: str) -> tuple[str, str]:
    tz = get_zone(settings.DEFAULT_TIMEZONE)
    today = now_utc().astimezone(tz).date()
    days = {"today": 0, "7d": 6, "30d": 29}[period]
    start = local_day_bounds(today - timedelta(days=days), tz)[0]
    end = local_day_bounds(today + timedelta(days=1), tz)[0]
    return start, end
