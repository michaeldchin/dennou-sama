"""Everyday slash commands (no LLM): help, aliases, timezone, reminders, calendar, usage."""

from __future__ import annotations

import io
from datetime import timedelta
from typing import Any

import discord
from discord import app_commands

from ..agent.tools import images as image_tools
from ..db import repo_calendar, repo_preferences, repo_reminders, repo_users
from ..link_refresh import looks_like_image
from ..timeutil import get_zone, local_str
from ..validation import validate_injected_text
from .helpers import build_ctx, is_owner, scope_id_for

COMMON_TIMEZONES = [
    "America/New_York",
    "America/Chicago",
    "America/Denver",
    "America/Los_Angeles",
    "America/Anchorage",
    "Pacific/Honolulu",
    "Europe/London",
    "Europe/Dublin",
    "Europe/Paris",
    "Europe/Berlin",
    "Europe/Madrid",
    "Europe/Rome",
    "Europe/Amsterdam",
    "Europe/Stockholm",
    "Europe/Warsaw",
    "Europe/Istanbul",
    "Africa/Cairo",
    "Asia/Jerusalem",
    "Asia/Dubai",
    "Asia/Kolkata",
    "Asia/Singapore",
    "Asia/Tokyo",
    "Asia/Seoul",
    "Australia/Sydney",
    "Australia/Perth",
    "Pacific/Auckland",
    "UTC",
]

HELP_TEXT = """**What I can do**
• Answer questions and chat, and search the live web when I need current info.
• Search the server's history: "when did Bob first mention Elden Ring?", "summarize #general this week", "who talks the most?", "find the pdf Sam sent in March".
• Remember things: "remember that Sam is allergic to shrimp".
• Calendar: "add game night every Friday at 8pm", "what's on the calendar this week?".
• Reminders: "remind me in 2 hours to take the pizza out", "remind @bob tomorrow at 9 about the game".
• Images: "post dog", "share that image where the cat is screaming", "tag this image as funny", "describe this screenshot". Use an action word like post/share/send/show to fetch one.
• Image generation: "generate an image of a neon cyberpunk cat", or attach/reply to an image and say "make this look like a watercolor painting".
• Web search: "what happened in the news today?", "what's the latest version of Python?".
• Videos: "get the video from this tweet", "download this video" (from an embed or attachment), or pass a Twitter/X link.
• General help: writing, code, math, brainstorming.

**Tips**
• Mention me (@Dennou-sama) with a request, or reply to one of my messages.
• Add aliases with `/alias add` so I recognise real names ("Robert" → @bobby).
• Set your timezone with `/tz set` for correct dates in answers.
• Set how I respond to you with `/preference set reply in simple Japanese`.
• `/calendar` and `/reminders` list things without using AI credits.

**Example prompts**
• "@Dennou-sama what did we decide about the trip?"
• "@Dennou-sama summarize #general yesterday in 5 bullets"
• "@Dennou-sama remind me Friday at 5 to buy snacks"
"""


def setup(bot: Any) -> None:
    @bot.tree.command(name="help", description="What this bot can do, with example prompts.")
    async def help_command(interaction: discord.Interaction) -> None:
        await interaction.response.send_message(HELP_TEXT, ephemeral=True)

    alias_group = app_commands.Group(name="alias", description="Manage names the bot recognises.")

    @alias_group.command(name="add", description="Add an alias (e.g. a real first name).")
    @app_commands.describe(
        alias="The alias to add, e.g. 'Robert'.",
        user="Who the alias belongs to (default: you; only the owner may set others').",
    )
    async def alias_add(
        interaction: discord.Interaction, alias: str, user: discord.User | None = None
    ) -> None:
        target = user or interaction.user
        if target.id != interaction.user.id and not is_owner(interaction):
            await interaction.response.send_message(
                "Only the owner can add aliases for other people.", ephemeral=True
            )
            return
        alias = alias.strip()
        if not alias or len(alias) > 100:
            await interaction.response.send_message(
                "Alias must be 1-100 characters.", ephemeral=True
            )
            return
        async with bot.db.atomic() as tx:
            await repo_users.add_alias(tx, scope_id_for(interaction), target.id, alias, "manual")
        await interaction.response.send_message(
            f"Added alias **{alias}** for {target.display_name}.", ephemeral=True
        )

    @alias_group.command(name="remove", description="Remove one of your aliases.")
    async def alias_remove(
        interaction: discord.Interaction, alias: str, user: discord.User | None = None
    ) -> None:
        target = user or interaction.user
        if target.id != interaction.user.id and not is_owner(interaction):
            await interaction.response.send_message(
                "Only the owner can remove other people's aliases.", ephemeral=True
            )
            return
        async with bot.db.atomic() as tx:
            removed = await repo_users.remove_alias(
                tx, scope_id_for(interaction), target.id, alias
            )
        await interaction.response.send_message(
            "Removed." if removed else "No such alias.", ephemeral=True
        )

    @alias_group.command(name="list", description="List aliases for you (or someone else).")
    async def alias_list(
        interaction: discord.Interaction, user: discord.User | None = None
    ) -> None:
        target = user or interaction.user
        if target.id != interaction.user.id and not is_owner(interaction):
            await interaction.response.send_message(
                "Only the owner can list other people's aliases.", ephemeral=True
            )
            return
        rows = await repo_users.list_aliases(bot.db, scope_id_for(interaction), target.id)
        if not rows:
            await interaction.response.send_message("No aliases yet.", ephemeral=True)
            return
        text = "\n".join(f"• {row['alias']} ({row['source']})" for row in rows)
        await interaction.response.send_message(
            f"Aliases for {target.display_name}:\n{text}"[:1900], ephemeral=True
        )

    bot.tree.add_command(alias_group)

    tz_group = app_commands.Group(name="tz", description="Your timezone.")

    @tz_group.command(name="set", description="Set your IANA timezone.")
    @app_commands.describe(iana="IANA timezone, e.g. America/Chicago.")
    async def tz_set(interaction: discord.Interaction, iana: str) -> None:
        try:
            zone = get_zone(iana)
            if zone.key != iana:
                raise ValueError(iana)
        except Exception:  # noqa: BLE001
            await interaction.response.send_message(
                f"`{iana}` is not a valid IANA timezone.", ephemeral=True
            )
            return
        async with bot.db.atomic() as tx:
            await repo_users.set_user_timezone(tx, interaction.user.id, zone.key)
        await interaction.response.send_message(
            f"Timezone set to **{zone.key}**.", ephemeral=True
        )

    @tz_set.autocomplete("iana")
    async def tz_autocomplete(
        interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        current = current.lower()
        matches = [zone for zone in COMMON_TIMEZONES if current in zone.lower()]
        return [app_commands.Choice(name=zone, value=zone) for zone in matches[:25]]

    bot.tree.add_command(tz_group)

    @bot.tree.command(name="reminders", description="List your pending reminders.")
    async def reminders_command(interaction: discord.Interaction) -> None:
        ctx = await build_ctx(bot, interaction)
        rows = await repo_reminders.list_pending(
            bot.db, scope_id=ctx.scope_id, user_id=interaction.user.id
        )
        if not rows:
            await interaction.response.send_message("No pending reminders.", ephemeral=True)
            return
        lines = [
            f"• **{row['id']}** — {local_str(row['due_at'], ctx.tz)} — {row['text']}"
            + (f" ({row['rrule']})" if row["rrule"] else "")
            for row in rows
        ]
        await interaction.response.send_message(
            ("Pending reminders:\n" + "\n".join(lines))[:1900], ephemeral=True
        )

    @bot.tree.command(name="calendar", description="Upcoming calendar events in this scope.")
    @app_commands.describe(days="How many days ahead to list (1-90, default 7).")
    async def calendar_command(interaction: discord.Interaction, days: int = 7) -> None:
        days = max(1, min(int(days), 90))
        ctx = await build_ctx(bot, interaction)
        rows = await repo_calendar.list_events(bot.db, ctx.scope_id)
        from dateutil.rrule import rrulestr

        from ..timeutil import from_iso

        now = ctx.now()
        end = now + timedelta(days=days)
        items: list[tuple[Any, Any]] = []
        for row in rows:
            first = from_iso(row["start_at"])
            if first is None:
                continue
            if row["rrule"]:
                try:
                    rule = rrulestr(row["rrule"], dtstart=first)
                    occurrences = rule.between(now, end, inc=True)
                except Exception:  # noqa: BLE001
                    occurrences = []
            else:
                occurrences = [first] if now <= first < end else []
            items.extend((row, occurrence) for occurrence in occurrences)
        if not items:
            await interaction.response.send_message(
                f"No events in the next {days} days.", ephemeral=True
            )
            return
        items.sort(key=lambda item: item[1])
        lines = [
            f"• {occurrence.astimezone(ctx.tz).strftime('%a %b %d %H:%M')} — **{row['title']}**"
            + (f" @ {row['location']}" if row["location"] else "")
            for row, occurrence in items[:40]
        ]
        await interaction.response.send_message(
            (f"Next {days} days:\n" + "\n".join(lines))[:1900], ephemeral=True
        )

    image_group = app_commands.Group(
        name="image", description="Find, tag and browse saved images."
    )

    @image_group.command(name="find", description="Fetch saved images matching a description.")
    @app_commands.describe(
        query="What to look for, e.g. 'dog meme' or a saved tag.",
        count="How many images to show (1-3, default 1).",
    )
    async def image_find(
        interaction: discord.Interaction, query: str, count: int = 1
    ) -> None:
        await interaction.response.defer()
        ctx = await build_ctx(bot, interaction)
        count = max(1, min(int(count), 3))
        result = await image_tools.recall_images(
            ctx, query=query, count=count, use_history=False
        )
        prefix = None
        if not result.get("ok"):
            # Nothing matched the words: fall back to the server's classics.
            fallback = await image_tools.recall_images(
                ctx, sort="popular", count=count, use_history=False
            )
            if fallback.get("ok"):
                result = fallback
                prefix = "No direct match — here are the most-referenced images:"
        await _send_images(
            interaction, ctx, result, empty=f"No image matched **{query}**.", prefix=prefix
        )

    @image_group.command(name="top", description="Images people reference most often here.")
    @app_commands.describe(count="How many images to show (1-3, default 3).")
    async def image_top(interaction: discord.Interaction, count: int = 3) -> None:
        await interaction.response.defer()
        ctx = await build_ctx(bot, interaction)
        result = await image_tools.recall_images(
            ctx, sort="popular", count=max(1, min(int(count), 3)), use_history=False
        )
        await _send_images(
            interaction, ctx, result, empty="No images saved in this server yet."
        )

    @image_group.command(name="tag", description="Tag an image so it can be found later.")
    @app_commands.describe(
        tags="1-10 keywords, comma or space separated, e.g. 'dog, funny'.",
        message_id="Message with the image (default: the latest image in this channel).",
    )
    async def image_tag_command(
        interaction: discord.Interaction, tags: str, message_id: int | None = None
    ) -> None:
        ctx = await build_ctx(bot, interaction)
        result = await image_tools.image_tag(ctx, tags=tags, message_id=message_id)
        await interaction.response.send_message(
            _tag_summary(result, verb="Tagged"), ephemeral=True
        )

    @image_group.command(name="untag", description="Remove tags from an image.")
    @app_commands.describe(
        tags="Keywords to remove, comma or space separated.",
        message_id="Message with the image (default: the latest image in this channel).",
    )
    async def image_untag_command(
        interaction: discord.Interaction, tags: str, message_id: int | None = None
    ) -> None:
        ctx = await build_ctx(bot, interaction)
        result = await image_tools.image_untag(ctx, tags=tags, message_id=message_id)
        await interaction.response.send_message(
            _tag_summary(result, verb="Removed"), ephemeral=True
        )

    @image_group.command(name="tags", description="Show the tags saved on an image.")
    @app_commands.describe(
        message_id="Message with the image (default: the latest image in this channel)."
    )
    async def image_tags_command(
        interaction: discord.Interaction, message_id: int | None = None
    ) -> None:
        ctx = await build_ctx(bot, interaction)
        result = await image_tools.image_tags_info(ctx, message_id=message_id)
        if "error" in result:
            await interaction.response.send_message(result["error"], ephemeral=True)
            return
        tags = ", ".join(result["tags"]) or "none yet"
        await interaction.response.send_message(
            f"**{result['filename']}** (message {result['message_id']}) — tags: {tags}",
            ephemeral=True,
        )

    @image_group.command(
        name="describe",
        description="Describe what an image shows using a vision model.",
    )
    @app_commands.describe(
        message_id="Message with the image (default: the latest image in this channel).",
        question="Optional question about the image (e.g. 'what breed is the dog?').",
        attachment="Analyze this image attachment directly instead of a stored image.",
    )
    async def image_describe(
        interaction: discord.Interaction,
        message_id: int | None = None,
        question: str | None = None,
        attachment: discord.Attachment | None = None,
    ) -> None:
        vision = getattr(bot, "vision", None)
        if vision is None or not getattr(vision, "enabled", False):
            await interaction.response.send_message(
                "Image understanding is not configured. Set GEMINI_API_KEY to enable it.",
                ephemeral=True,
            )
            return
        if attachment is not None and not looks_like_image(
            getattr(attachment, "content_type", None) or "",
            getattr(attachment, "filename", None),
        ):
            await interaction.response.send_message(
                "That attachment is not an image.", ephemeral=True
            )
            return

        await interaction.response.defer(ephemeral=True)
        ctx = await build_ctx(bot, interaction)
        if attachment is not None:
            result = await vision.describe_live_attachment(
                ctx, attachment, question=question
            )
        else:
            result = await vision.describe_target(
                ctx, message_id=message_id, question=question
            )
        if not result.get("ok"):
            await interaction.followup.send(
                str(result.get("error") or "Could not analyze that image."),
                ephemeral=True,
            )
            return
        lines = [str(result.get("description") or "").strip()]
        tags = result.get("tags") or []
        if tags:
            lines.append("Tags: " + ", ".join(str(tag) for tag in tags))
        if result.get("cached"):
            lines.append("_(cached)_")
        await interaction.followup.send("\n".join(lines)[:1900], ephemeral=True)

    bot.tree.add_command(image_group)

    usage_group = app_commands.Group(name="usage", description="Your usage.")

    @usage_group.command(name="me", description="Your requests today and the limits.")
    async def usage_me(interaction: discord.Interaction) -> None:
        info = await bot.gate.usage_today(interaction.user.id)
        await interaction.response.send_message(
            f"Requests today: **{info['requests']}** / {info['limit']}\n"
            f"Images generated today: **{info['images']}** / {info['image_limit']}\n"
            f"Daily non-owner budget: ${info['daily_budget_usd']:.2f} "
            f"(spent ${info['non_owner_spend_usd']:.2f})\n"
            f"Owner: {'yes — limits do not apply' if info['is_owner'] else 'no'}",
            ephemeral=True,
        )

    preference_group = app_commands.Group(
        name="preference",
        description="Persistent instructions for how the bot should respond to you.",
    )

    @preference_group.command(
        name="set",
        description="Set how the bot should respond to you in this server (persists until changed).",
    )
    @app_commands.describe(
        text="How you want to be answered, e.g. 'reply in Japanese' or 'be blunt' (max 500 chars)."
    )
    async def preference_set(interaction: discord.Interaction, text: str) -> None:
        scope = scope_id_for(interaction)
        cleaned = (text or "").strip()
        problem = validate_injected_text(cleaned, label="Preference")
        if problem:
            await interaction.response.send_message(problem, ephemeral=True)
            return
        try:
            async with bot.db.atomic() as tx:
                await repo_preferences.set_preference(
                    tx,
                    scope,
                    interaction.user.id,
                    cleaned,
                    updated_by=interaction.user.id,
                )
        except ValueError as exc:
            await interaction.response.send_message(str(exc), ephemeral=True)
            return
        await interaction.response.send_message(
            "Saved your response preference for this server. It applies until you "
            "change or clear it.",
            ephemeral=True,
        )

    @preference_group.command(
        name="show", description="Show your persistent response preference here."
    )
    async def preference_show(interaction: discord.Interaction) -> None:
        scope = scope_id_for(interaction)
        text = await repo_preferences.get_preference(bot.db, scope, interaction.user.id)
        if not text:
            await interaction.response.send_message(
                "No response preference set here.", ephemeral=True
            )
            return
        await interaction.response.send_message(
            ("Your response preference:\n" + text)[:1900], ephemeral=True
        )

    @preference_group.command(
        name="clear", description="Clear your persistent response preference here."
    )
    async def preference_clear(interaction: discord.Interaction) -> None:
        scope = scope_id_for(interaction)
        async with bot.db.atomic() as tx:
            removed = await repo_preferences.clear_preference(
                tx, scope, interaction.user.id
            )
        await interaction.response.send_message(
            "Cleared." if removed else "Nothing to clear.", ephemeral=True
        )

    bot.tree.add_command(preference_group)

    bot.tree.add_command(usage_group)


async def _send_images(
    interaction: discord.Interaction,
    ctx: Any,
    result: dict[str, Any],
    *,
    empty: str,
    prefix: str | None = None,
) -> None:
    """Send the staged images as attachments (public followup after a defer)."""
    if not result.get("ok"):
        await interaction.followup.send(
            result.get("error") or empty, ephemeral=True
        )
        return
    files: list[discord.File] = []
    for filename, data in ctx.pending_files:
        try:
            files.append(discord.File(io.BytesIO(data), filename=filename))
        except Exception:  # noqa: BLE001 - one bad file must not block the reply
            continue
    if files and bool(getattr(ctx.settings, "IMAGE_REPLY_SILENT", True)):
        # Same rule as chat: fetched images are the whole reply.
        await interaction.followup.send(files=files)
        return
    lines = []
    for item in result.get("attached", []):
        line = f"• {item['filename']}"
        if item.get("tags"):
            line += " — " + ", ".join(f"`{tag}`" for tag in item["tags"])
        lines.append(line)
    content = "\n".join(lines) or "Here you go:"
    if prefix:
        content = f"{prefix}\n{content}"
    await interaction.followup.send(content=content[:1900], files=files)


def _tag_summary(result: dict[str, Any], *, verb: str) -> str:
    if "error" in result:
        return str(result["error"])
    changed = result.get("added") or result.get("removed") or []
    tags = ", ".join(result.get("tags") or []) or "none"
    head = f"{verb}: {', '.join(changed)}" if changed else f"{verb}: nothing new"
    return f"{head}\nThis image now has: {tags}"
