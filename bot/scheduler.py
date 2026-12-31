"""APScheduler setup: reminders, event reminders, tasks, digests, balance, backups."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import timedelta
from typing import Any
from zoneinfo import ZoneInfo

import discord
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from dateutil.rrule import rrulestr

from .agent.context import ToolContext
from .db import repo_memory, repo_preferences, repo_reminders, repo_settings, repo_users
from .formatting import format_reply
from .timeutil import from_iso, get_zone, now_iso, now_utc, parse_iso

logger = logging.getLogger(__name__)

REMINDER_TIMEOUT_SECONDS = 25.0
DISCORD_CALL_TIMEOUT_SECONDS = 20.0
_TIMEOUT_ERRORS = (TimeoutError, vars(asyncio)["TimeoutError"])


class BotScheduler:
    def __init__(self, bot: Any) -> None:
        self.bot = bot
        self.db = bot.db
        self.settings = bot.settings
        self.tz = ZoneInfo(self.settings.DEFAULT_TIMEZONE)
        self.scheduler = AsyncIOScheduler(timezone=self.tz)
        self._started = False

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._started:
            return
        self.scheduler.add_job(
            self.sweep_reminders, "interval", seconds=60, id="reminder_sweep",
            max_instances=1, coalesce=True,
        )
        self.scheduler.add_job(
            self.sweep_event_reminders, "interval", seconds=60, id="event_reminder_sweep",
            max_instances=1, coalesce=True,
        )
        self.scheduler.add_job(
            self.check_balance, "interval",
            minutes=max(5, int(self.settings.BALANCE_CHECK_MINUTES)),
            id="balance_monitor", max_instances=1, coalesce=True,
        )
        self.scheduler.add_job(
            self.run_backup, CronTrigger(hour=self.settings.BACKUP_HOUR_LOCAL, minute=5, timezone=self.tz),
            id="db_backup", max_instances=1, coalesce=True,
        )
        if self.settings.DIGEST_ENABLED:
            self.scheduler.add_job(
                self.run_nightly_digests,
                CronTrigger(
                    hour=self.settings.DIGEST_HOUR_LOCAL,
                    minute=self.settings.DIGEST_MINUTE_LOCAL,
                    timezone=self.tz,
                ),
                id="nightly_digests", max_instances=1, coalesce=True,
            )
        self.scheduler.start()
        self._started = True
        logger.info("Scheduler started")

    async def shutdown(self) -> None:
        if self._started:
            self.scheduler.shutdown(wait=False)
            self._started = False

    # --------------------------------------------------------------- reminders
    async def reload_reminders(self) -> None:
        rows = await repo_reminders.list_pending(self.db, limit=500)
        for row in rows:
            await self.schedule_reminder(int(row["id"]))
        await self.sweep_reminders()

    async def schedule_reminder(self, reminder_id: int) -> None:
        row = await repo_reminders.get_reminder(self.db, reminder_id)
        if row is None or row["status"] != "pending":
            return
        due = from_iso(row["due_at"])
        if due is None:
            return
        run_at = due if due > now_utc() else now_utc() + timedelta(seconds=1)
        try:
            self.scheduler.add_job(
                self.deliver_reminder,
                "date",
                run_date=run_at,
                args=[reminder_id],
                id=f"reminder:{reminder_id}",
                replace_existing=True,
                misfire_grace_time=3600,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Could not schedule reminder %s", reminder_id)

    def cancel_reminder(self, reminder_id: int) -> None:
        try:
            self.scheduler.remove_job(f"reminder:{reminder_id}")
        except Exception:  # noqa: BLE001 - job may not exist
            pass

    async def sweep_reminders(self) -> None:
        try:
            rows = await repo_reminders.due_pending(self.db, now_iso(), limit=100)
            for row in rows:
                try:
                    await asyncio.wait_for(
                        self.deliver_reminder(int(row["id"])),
                        timeout=REMINDER_TIMEOUT_SECONDS,
                    )
                except _TIMEOUT_ERRORS:
                    logger.warning("Reminder %s delivery timed out", row["id"])
        except Exception:  # noqa: BLE001
            logger.exception("Reminder sweep failed")

    async def deliver_reminder(self, reminder_id: int) -> None:
        row = await repo_reminders.get_reminder(self.db, reminder_id)
        if row is None or row["status"] != "pending":
            return
        due = from_iso(row["due_at"])
        now = now_utc()
        if due is not None and due > now + timedelta(seconds=5):
            return

        channel = await self._resolve_channel(int(row["channel_id"]))
        if channel is None:
            logger.warning("Reminder %s channel missing; cancelling", reminder_id)
            async with self.db.atomic() as tx:
                await repo_reminders.set_status(tx, reminder_id, "cancelled")
            return

        late = due is not None and (now - due).total_seconds() > 120
        suffix = " (late)" if late else ""
        user_id = int(row["user_id"])
        if isinstance(channel, discord.DMChannel):
            content = f"⏰ Reminder: {row['text']}{suffix}"
            allowed = discord.AllowedMentions.none()
        else:
            content = f"⏰ <@{user_id}> reminder: {row['text']}{suffix}"
            allowed = discord.AllowedMentions(
                everyone=bool(row["mention_everyone"]),
                roles=False,
                users=[discord.Object(id=user_id)],
            )
        try:
            await asyncio.wait_for(
                channel.send(content, allowed_mentions=allowed),
                timeout=DISCORD_CALL_TIMEOUT_SECONDS,
            )
        except _TIMEOUT_ERRORS:
            logger.warning("Timed out delivering reminder %s", reminder_id)
            return
        except discord.HTTPException:
            logger.exception("Failed to deliver reminder %s", reminder_id)
            return

        async with self.db.atomic() as tx:
            await repo_reminders.set_status(tx, reminder_id, "sent")
            next_due = _next_occurrence(row, now)
            new_id = None
            if next_due is not None:
                new_id = await repo_reminders.create_reminder(
                    tx,
                    scope_id=row["scope_id"],
                    user_id=user_id,
                    channel_id=int(row["channel_id"]),
                    text=row["text"],
                    due_at=next_due.isoformat(timespec="seconds"),
                    rrule=row["rrule"],
                    source_message_id=row["source_message_id"],
                    mention_everyone=bool(row["mention_everyone"]),
                )
        if next_due is not None and new_id is not None:
            await self.schedule_reminder(int(new_id))
        logger.info("Delivered reminder %s (recurring=%s)", reminder_id, bool(row["rrule"]))

    # ---------------------------------------------------------- event reminders
    async def sweep_event_reminders(self) -> None:
        try:
            rows = await self.db.fetchall(
                """SELECT * FROM calendar_events
                   WHERE cancelled = 0 AND remind_minutes_before IS NOT NULL"""
            )
            now = now_utc()
            for row in rows:
                try:
                    await asyncio.wait_for(
                        self._maybe_notify_event(row, now),
                        timeout=REMINDER_TIMEOUT_SECONDS,
                    )
                except _TIMEOUT_ERRORS:
                    logger.warning("Event reminder %s timed out", row["id"])
        except Exception:  # noqa: BLE001
            logger.exception("Event reminder sweep failed")

    async def _maybe_notify_event(self, row: Any, now: Any) -> None:
        minutes = int(row["remind_minutes_before"] or 0)
        event_tz = get_zone(row["timezone"], "UTC")
        first = parse_iso(row["start_at"], event_tz)
        if first is None:
            return
        if row["rrule"]:
            try:
                rule = rrulestr(row["rrule"], dtstart=first)
                occurrences = rule.between(now - timedelta(days=1), now + timedelta(days=2), inc=True)
            except Exception:  # noqa: BLE001
                return
        else:
            occurrences = [first]

        for occurrence in occurrences:
            remind_at = occurrence - timedelta(minutes=minutes)
            if not (remind_at <= now <= remind_at + timedelta(seconds=90)):
                continue
            marker = f"evt_notified:{row['id']}:{occurrence.isoformat()}"
            if await repo_settings.kv_get(self.db, marker):
                continue
            channel = await self._resolve_channel(int(row["notify_channel_id"] or 0))
            if channel is None:
                continue
            when = occurrence.astimezone(self.tz).strftime("%a %b %d %H:%M %Z")
            text = f"⏰ **{row['title']}** starts {when} (in {minutes} min)."
            if row["location"]:
                text += f" Location: {row['location']}"
            try:
                await asyncio.wait_for(
                    channel.send(text, allowed_mentions=discord.AllowedMentions.none()),
                    timeout=DISCORD_CALL_TIMEOUT_SECONDS,
                )
            except _TIMEOUT_ERRORS:
                logger.warning("Event reminder send timed out for %s", row["id"])
                continue
            except discord.HTTPException:
                logger.exception("Failed to post event reminder for %s", row["id"])
                continue
            await repo_settings.kv_set(self.db, marker, "1")

    # ------------------------------------------------------------------- tasks
    def reload_tasks(self) -> None:
        for job in self.scheduler.get_jobs():
            if job.id.startswith("task:"):
                job.remove()
        # Fire-and-forget: scheduling needs the DB, so schedule via a task.
        self.scheduler.add_job(
            self._reload_tasks_async, "date", run_date=now_utc() + timedelta(seconds=1),
            id="tasks_reload", replace_existing=True,
        )

    async def _reload_tasks_async(self) -> None:
        rows = await repo_settings.list_tasks(self.db, enabled_only=True)
        for row in rows:
            self._add_task_job(row)
        logger.info("Loaded %d scheduled tasks", len(rows))

    def _add_task_job(self, row: Any) -> None:
        try:
            trigger = CronTrigger.from_crontab(
                row["cron"], timezone=ZoneInfo(row["timezone"] or self.settings.DEFAULT_TIMEZONE)
            )
        except (ValueError, TypeError):
            logger.error("Task %s has an invalid cron %r", row["id"], row["cron"])
            return
        self.scheduler.add_job(
            self.run_task,
            trigger,
            args=[int(row["id"])],
            id=f"task:{row['id']}",
            replace_existing=True,
            misfire_grace_time=3600,
            coalesce=True,
            max_instances=1,
        )

    async def run_task(self, task_id: int) -> None:
        row = await repo_settings.get_task(self.db, task_id)
        if row is None or not row["enabled"]:
            return
        payload = json.loads(row["payload"] or "{}")
        channel = await self._resolve_channel(int(row["channel_id"]))
        if channel is None:
            logger.warning("Task %s channel %s unavailable", task_id, row["channel_id"])
            return
        try:
            if row["action"] == "post_message":
                text = str(payload.get("text") or "").strip()
                if text:
                    await channel.send(
                        text[:1900], allowed_mentions=discord.AllowedMentions.none()
                    )
            elif row["action"] == "llm_prompt":
                await self._run_llm_task(row, channel, str(payload.get("prompt") or ""))
            elif row["action"] == "digest":
                await self._run_digest_task(row, channel, payload)
            else:
                logger.warning("Task %s has unknown action %r", task_id, row["action"])
            async with self.db.atomic() as tx:
                await repo_settings.touch_task(tx, task_id)
        except Exception:  # noqa: BLE001
            logger.exception("Scheduled task %s failed", task_id)

    async def _run_llm_task(self, row: Any, channel: Any, prompt: str) -> None:
        if not prompt.strip():
            return
        scope_id = row["scope_id"]
        owner_id = self.settings.OWNER_USER_ID
        tz = get_zone(self.settings.DEFAULT_TIMEZONE, "UTC")
        ctx = ToolContext(
            db=self.db,
            settings=self.settings,
            scope_id=scope_id,
            guild_id=(int(scope_id.split(":", 1)[1]) if scope_id.startswith("g:") else None),
            channel_id=int(row["channel_id"]),
            requester_id=owner_id,
            is_owner=True,
            tz=tz,
            display_name=self.settings.OWNER_USERNAME,
            username=self.settings.OWNER_USERNAME,
            bot=self.bot,
        )
        roster = await repo_users.get_roster(self.db, scope_id)
        channels = await repo_users.get_scope_channels(self.db, scope_id)
        memories = await repo_memory.list_memories(
            self.db, scope_id, viewer_id=ctx.requester_id, limit=20
        )
        server_persona = await repo_settings.get_scope_persona(self.db, scope_id)
        response_preference = await repo_preferences.get_preference(
            self.db, scope_id, ctx.requester_id
        )
        dynamic = self.bot.prompts.build_dynamic_system(
            ctx,
            scope_label="Scheduled automation for this scope.",
            roster=roster,
            channels=channels,
            memories=memories,
            feature_snippets=self.bot.features.prompt_snippets(),
            server_persona=server_persona,
            response_preference=response_preference,
        )
        run = await self.bot.runner.run(
            ctx, dynamic_system=dynamic, request_text=prompt, kind="scheduled"
        )
        if run.error or not run.text:
            logger.error("Scheduled LLM task failed: %s", run.error)
            return
        text = await format_reply(
            self.db,
            scope_id=scope_id,
            guild_id=ctx.guild_id,
            text=run.text,
            tz=tz,
        )
        await channel.send(text, allowed_mentions=discord.AllowedMentions.none())

    async def _run_digest_task(self, row: Any, channel: Any, payload: dict[str, Any]) -> None:
        yesterday = now_utc().astimezone(self.tz).date() - timedelta(days=1)
        target_channel = int(payload.get("channel_id") or row["channel_id"])
        summary = await self.bot.digests.generate_for_day(
            row["scope_id"], target_channel, yesterday, force=bool(payload.get("force"))
        )
        if summary:
            await channel.send(
                f"**Daily digest — {yesterday.isoformat()}**\n{summary}"[:1900],
                allowed_mentions=discord.AllowedMentions.none(),
            )

    # ------------------------------------------------------------------- jobs
    async def check_balance(self) -> None:
        await self.bot.monitor.check()

    async def run_backup(self) -> None:
        try:
            await self.db.backup(self.settings.backup_dir, keep=self.settings.BACKUP_KEEP)
        except Exception:  # noqa: BLE001
            logger.exception("Database backup failed")

    async def run_nightly_digests(self) -> None:
        try:
            await self.bot.digests.run_nightly()
        except Exception:  # noqa: BLE001
            logger.exception("Nightly digest job failed")

    async def on_backfill_finished(self) -> None:
        if not self.settings.DIGEST_ENABLED:
            return
        started = self.bot.digests.schedule_backfill(365)
        logger.info("Historical digest backfill started=%s", started)

    # ---------------------------------------------------------------- helpers
    async def _resolve_channel(self, channel_id: int) -> Any | None:
        if not channel_id:
            return None
        channel = self.bot.get_channel(channel_id)
        if channel is not None:
            return channel
        try:
            return await asyncio.wait_for(
                self.bot.fetch_channel(channel_id),
                timeout=DISCORD_CALL_TIMEOUT_SECONDS,
            )
        except _TIMEOUT_ERRORS:
            logger.warning("Timed out resolving channel %s", channel_id)
            return None
        except (discord.NotFound, discord.Forbidden, discord.HTTPException):
            return None


def _next_occurrence(row: Any, after: Any) -> Any | None:
    if not row["rrule"]:
        return None
    due = from_iso(row["due_at"])
    if due is None:
        return None
    try:
        rule = rrulestr(row["rrule"], dtstart=due)
    except Exception:  # noqa: BLE001
        return None
    return rule.after(after, inc=False)
