"""Nightly and historical daily digests (cheap long-range summarization)."""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from .db import repo_messages, repo_settings, repo_usage
from .timeutil import get_zone, local_day_bounds, local_day_index, local_str, now_utc

logger = logging.getLogger(__name__)

DIGEST_SYSTEM_PROMPT = """You summarize one day of Discord chat for a small private friend server.
Write 5-10 compact bullet points covering: who was active, topics and decisions,
notable links/attachments, and any plans. Be concrete and use display names as written.
Do not invent anything that is not in the log. Do not use @everyone/@here. Keep it under
1200 characters. Plain markdown bullets only, no preamble."""


class DigestService:
    def __init__(self, bot: Any) -> None:
        self.bot = bot
        self.db = bot.db
        self.settings = bot.settings
        self.tz = get_zone(self.settings.DEFAULT_TIMEZONE, "UTC")
        self._backfill_task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------ public
    def schedule_backfill(self, days: int) -> bool:
        if self._backfill_task is not None and not self._backfill_task.done():
            return False
        self._backfill_task = asyncio.create_task(self.backfill(days), name="digest-backfill")
        return True

    @property
    def backfilling(self) -> bool:
        return self._backfill_task is not None and not self._backfill_task.done()

    async def _yield_to_chat(self) -> None:
        """Wait until no live chat request is running before spending LLM calls."""
        waiter = getattr(self.bot, "wait_for_interactive_idle", None)
        if waiter is not None:
            await waiter()

    async def run_nightly(self) -> None:
        """Generate digests for yesterday for every channel that had messages."""
        yesterday = now_utc().astimezone(self.tz).date() - timedelta(days=1)
        start, end = local_day_bounds(yesterday, self.tz)
        rows = await self.db.fetchall(
            """SELECT scope_id, channel_id, COUNT(*) AS n
               FROM messages
               WHERE deleted = 0 AND created_at >= ? AND created_at < ?
               GROUP BY scope_id, channel_id""",
            (start, end),
        )
        logger.info("Generating nightly digests for %d channel-day pairs", len(rows))
        for row in rows:
            await self._yield_to_chat()
            try:
                await self.generate_for_day(
                    row["scope_id"], int(row["channel_id"]), yesterday
                )
            except Exception:  # noqa: BLE001
                logger.exception("Digest generation failed for %s/%s", row["scope_id"], row["channel_id"])
            await asyncio.sleep(1.0)

    async def backfill(self, days: int = 365) -> None:
        cutoff = now_utc().astimezone(self.tz).date() - timedelta(days=max(1, days))
        logger.info("Starting digest backfill since %s", cutoff)
        scopes = await self.db.fetchall(
            "SELECT DISTINCT scope_id FROM messages WHERE deleted = 0"
        )
        generated = 0
        for scope_row in scopes:
            scope_id = scope_row["scope_id"]
            if await repo_settings.kv_get(self.db, "llm_unavailable") == "1":
                logger.warning("Stopping digest backfill: LLM marked unavailable")
                return
            earliest = await repo_messages.earliest_message_at(self.db, scope_id)
            if earliest is None:
                continue
            start_day = max(cutoff, date.fromisoformat(local_day_index(earliest, self.tz)))
            rows = await self.db.fetchall(
                """SELECT channel_id, created_at FROM messages
                   WHERE scope_id = ? AND deleted = 0 AND created_at >= ?""",
                (scope_id, local_day_bounds(start_day, self.tz)[0]),
            )
            by_channel: dict[int, set[str]] = defaultdict(set)
            for row in rows:
                by_channel[int(row["channel_id"])].add(local_day_index(row["created_at"], self.tz))

            for channel_id, day_strings in by_channel.items():
                for day_string in sorted(day_strings, reverse=True):
                    day = date.fromisoformat(day_string)
                    if await repo_settings.has_digest(self.db, scope_id, channel_id, day_string):
                        continue
                    await self._yield_to_chat()
                    try:
                        summary = await self.generate_for_day(scope_id, channel_id, day)
                    except Exception:  # noqa: BLE001
                        logger.exception("Digest backfill failed for %s/%s/%s", scope_id, channel_id, day)
                        continue
                    if summary:
                        generated += 1
                    await asyncio.sleep(1.2)
                    if await repo_settings.kv_get(self.db, "llm_unavailable") == "1":
                        logger.warning("Stopping digest backfill: LLM marked unavailable")
                        return
        logger.info("Digest backfill finished: %d digests generated", generated)

    async def generate_for_day(
        self,
        scope_id: str,
        channel_id: int,
        day: date,
        *,
        force: bool = False,
    ) -> str | None:
        day_string = day.isoformat()
        if not force and await repo_settings.has_digest(self.db, scope_id, channel_id, day_string):
            return None
        start, end = local_day_bounds(day, self.tz)
        limit = int(self.settings.DIGEST_MAX_MESSAGES)
        rows = await repo_messages.messages_for_day(
            self.db, scope_id, channel_id, start, end, limit=limit + 1
        )
        if not rows:
            return None
        truncated = len(rows) > limit
        rows = rows[:limit]

        lines: list[str] = []
        for row in rows:
            content = (row["content"] or "").replace("\n", " / ")[:400]
            if not content:
                continue
            hhmm = local_str(row["created_at"], self.tz, "%H:%M")
            lines.append(f"{hhmm} {row['author_display']}: {content}")
        if truncated:
            lines.append(f"[log truncated at {limit} messages]")
        if not lines:
            return None

        prompt = (
            f"Channel id {channel_id}, local day {day_string} "
            f"({self.settings.DEFAULT_TIMEZONE}).\n\n" + "\n".join(lines)
        )
        try:
            chat = await self.bot.llm.chat(
                [
                    {"role": "system", "content": DIGEST_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=700,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Digest LLM call failed for %s/%s", scope_id, channel_id)
            return None

        summary = (chat.message.content or "").strip()
        if not summary:
            return None
        async with self.db.atomic() as tx:
            await repo_settings.save_digest(
                tx,
                scope_id=scope_id,
                channel_id=channel_id,
                day=day_string,
                summary=summary,
                message_count=len(rows),
            )
            await repo_usage.log_usage(
                tx,
                scope_id=scope_id,
                user_id=self.settings.OWNER_USER_ID,
                kind="digest",
                model=chat.model,
                prompt_tokens=chat.prompt_tokens,
                cached_tokens=chat.cached_tokens,
                completion_tokens=chat.completion_tokens,
                est_cost_usd=chat.cost_usd,
                latency_ms=chat.latency_ms,
                request_id=None,
            )
        logger.info("Stored digest %s/%s/%s", scope_id, channel_id, day_string)
        return summary
