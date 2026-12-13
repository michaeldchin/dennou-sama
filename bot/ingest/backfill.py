"""Resumable history backfill + catch-up of messages missed while offline."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import discord

from ..db import repo_users
from ..timeutil import guild_scope, now_iso
from .events import upsert_channel_obj
from .store import store_discord_message

logger = logging.getLogger(__name__)

PAGE_SIZE = 100
PAGE_SLEEP_SECONDS = 0.5


class BackfillWorker:
    """Crawls history for every channel the bot can read; safe to restart anytime."""

    def __init__(self, bot: Any) -> None:
        self.bot = bot
        self.db = bot.db
        self._task: asyncio.Task[None] | None = None
        self._full_run = True
        self._status: dict[str, Any] = {
            "running": False,
            "phase": "idle",
            "current_channel": None,
            "messages_ingested": 0,
            "channels_complete": 0,
            "channels_total": 0,
            "started_at": None,
            "finished_at": None,
            "last_error": None,
        }

    # ------------------------------------------------------------------ api
    def start(self, *, full: bool = True) -> None:
        """Start the worker. ``full`` also runs catch-up and archived-thread discovery."""
        if self._task is not None and not self._task.done():
            return
        self._full_run = full
        self._task = asyncio.create_task(self._run(), name="backfill-worker")

    def status(self) -> dict[str, Any]:
        return dict(self._status)

    async def stop(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def reset(self, channel_ids: list[int] | None = None, full: bool = False) -> int:
        """Reset cursors so a re-crawl happens. Returns number of channels reset."""
        if self.running:
            await self.stop()
        if channel_ids:
            ids = [int(c) for c in channel_ids]
        else:
            rows = await self.db.fetchall(
                "SELECT id FROM channels WHERE type != 'dm' AND guild_id IS NOT NULL"
            )
            ids = [int(r["id"]) for r in rows]
        async with self.db.atomic() as tx:
            for channel_id in ids:
                await repo_users.reset_channel_backfill(tx, channel_id, full=full)
        self.start()
        return len(ids)

    # ------------------------------------------------------------- internals
    async def _run(self) -> None:
        self._status.update(
            running=True,
            phase="discovering",
            started_at=now_iso(),
            finished_at=None,
            last_error=None,
            messages_ingested=0,
            channels_complete=0,
            channels_total=0,
        )
        logger.info("Backfill worker starting (full=%s)", self._full_run)
        try:
            if self._full_run:
                try:
                    await self._discover_archived_threads()
                except Exception:  # noqa: BLE001 - thread discovery is best-effort
                    logger.exception("Archived-thread discovery failed")
                await self._catch_up_all()
            await self._backfill_all()
            self._status.update(phase="done", finished_at=now_iso())
            logger.info(
                "Backfill finished: %d messages ingested",
                self._status["messages_ingested"],
            )
            try:
                await self.bot.on_backfill_finished()
            except Exception:  # noqa: BLE001
                logger.exception("on_backfill_finished hook failed")
        except Exception as exc:  # noqa: BLE001 - never crash the bot
            self._status["last_error"] = repr(exc)
            logger.exception("Backfill worker crashed")
        finally:
            self._status["running"] = False

    async def _discover_archived_threads(self) -> None:
        """Register archived public (and private, if permitted) threads as channels."""
        for guild in self.bot.guilds:
            scope_id = guild_scope(guild.id)
            for channel in guild.channels:
                if not isinstance(channel, (discord.TextChannel, discord.ForumChannel)):
                    continue
                if not hasattr(channel, "archived_threads"):
                    continue

                if isinstance(channel, discord.ForumChannel):
                    try:
                        async for thread in channel.archived_threads(limit=None):
                            async with self.db.atomic() as tx:
                                await upsert_channel_obj(tx, thread, scope_id)
                    except discord.HTTPException:
                        logger.exception("Failed listing archived threads for %s", channel.id)
                    await asyncio.sleep(0.2)
                    continue

                for private in (False, True):
                    try:
                        async for thread in channel.archived_threads(
                            limit=None, private=private
                        ):
                            async with self.db.atomic() as tx:
                                await upsert_channel_obj(tx, thread, scope_id)
                    except discord.Forbidden:
                        if private:
                            logger.debug(
                                "No manage_threads permission for private threads in %s",
                                channel.id,
                            )
                    except discord.HTTPException:
                        logger.exception("Failed listing archived threads for %s", channel.id)
                    await asyncio.sleep(0.2)

    async def _resolve_channel(self, channel_id: int) -> Any | None:
        channel = self.bot.get_channel(channel_id)
        if channel is not None:
            return channel
        try:
            return await self.bot.fetch_channel(channel_id)
        except (discord.NotFound, discord.Forbidden):
            return None

    async def _catch_up_all(self) -> None:
        self._status["phase"] = "catch-up"
        rows = await self.db.fetchall(
            """SELECT * FROM channels
               WHERE backfill_complete = 1 AND last_message_id IS NOT NULL
                 AND type != 'dm'"""
        )
        for row in rows:
            channel = await self._resolve_channel(int(row["id"]))
            if channel is None:
                continue
            try:
                await self._catch_up_channel(row, channel)
            except (discord.Forbidden, discord.NotFound):
                logger.warning("Cannot catch up channel %s", row["id"])
            except Exception:  # noqa: BLE001 - one bad channel must not stop the rest
                logger.exception("Catch-up failed for channel %s", row["id"])

    async def _catch_up_channel(self, row: Any, channel: Any) -> None:
        last_id = int(row["last_message_id"])
        cursor = last_id
        scope_id = row["scope_id"]
        while True:
            batch = [
                m
                async for m in channel.history(
                    limit=PAGE_SIZE, after=discord.Object(id=cursor), oldest_first=True
                )
            ]
            if not batch:
                break
            async with self.db.atomic() as tx:
                for message in batch:
                    await store_discord_message(
                        tx,
                        message,
                        scope_id=scope_id,
                        bot_user_id=self.bot.user.id if self.bot.user else None,
                    )
                cursor = batch[-1].id
                await repo_users.set_channel_last_message(tx, channel.id, cursor)
            self._status["messages_ingested"] += len(batch)
            self._status["current_channel"] = getattr(channel, "name", str(channel.id))
            logger.info("Caught up %d messages in %s", len(batch), channel.id)
            await asyncio.sleep(PAGE_SLEEP_SECONDS)

    async def _backfill_all(self) -> None:
        self._status["phase"] = "backfill"
        seen: set[int] = set()
        while True:
            pending = [
                row
                for row in await repo_users.channels_needing_backfill(self.db)
                if int(row["id"]) not in seen
            ]
            if not pending:
                break
            self._status["channels_total"] += len(pending)
            for row in pending:
                seen.add(int(row["id"]))
                await self._backfill_pending_row(row)

    async def _backfill_pending_row(self, row: Any) -> None:
        if row["type"] == "dm":
            async with self.db.atomic() as tx:
                await repo_users.mark_channel_backfill_complete(tx, int(row["id"]))
            return
        try:
            await self._backfill_channel(row)
        except Exception:  # noqa: BLE001 - keep crawling other channels
            logger.exception("Unexpected backfill failure for channel %s", row["id"])
            async with self.db.atomic() as tx:
                await repo_users.mark_channel_backfill_complete(tx, int(row["id"]))

    async def _backfill_channel(self, row: Any) -> None:
        channel_id = int(row["id"])
        channel = await self._resolve_channel(channel_id)
        if channel is None:
            async with self.db.atomic() as tx:
                await repo_users.mark_channel_backfill_complete(tx, channel_id)
            return

        scope_id = row["scope_id"]
        self._status["current_channel"] = getattr(channel, "name", str(channel_id))
        cursor = int(row["backfill_before_id"]) if row["backfill_before_id"] else None

        if not hasattr(channel, "history"):
            # Forum/category channels hold no messages of their own; their threads
            # are separate channel rows.
            async with self.db.atomic() as tx:
                await repo_users.mark_channel_backfill_complete(tx, channel_id)
            return

        logger.info("Backfilling #%s (%s) from %s", self._status["current_channel"], channel_id, cursor)

        try:
            if isinstance(channel, discord.Thread) and not channel.joined:
                try:
                    await channel.join()
                except discord.HTTPException:
                    pass
            while True:
                before = discord.Object(id=cursor) if cursor else None
                batch = [
                    m
                    async for m in channel.history(
                        limit=PAGE_SIZE, before=before, oldest_first=False
                    )
                ]
                if not batch:
                    break
                async with self.db.atomic() as tx:
                    for message in batch:
                        await store_discord_message(
                            tx,
                            message,
                            scope_id=scope_id,
                            bot_user_id=self.bot.user.id if self.bot.user else None,
                        )
                        await repo_users.touch_channel_last_message(
                            tx, channel_id, message.id
                        )
                    cursor = batch[-1].id
                    await repo_users.set_channel_backfill_cursor(tx, channel_id, cursor)
                self._status["messages_ingested"] += len(batch)
                logger.info(
                    "Backfilled %d messages in #%s (cursor=%s)",
                    len(batch),
                    self._status["current_channel"],
                    cursor,
                )
                await asyncio.sleep(PAGE_SLEEP_SECONDS)
        except (discord.Forbidden, discord.NotFound):
            logger.warning("Skipping channel %s: no access", channel_id)
        except discord.HTTPException:
            logger.exception("Backfill failed for channel %s", channel_id)

        async with self.db.atomic() as tx:
            await repo_users.mark_channel_backfill_complete(tx, channel_id)
        self._status["channels_complete"] += 1

