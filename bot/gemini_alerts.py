"""Owner alerts when daily Gemini spend crosses $1, $2, $3, ...

Spend is estimated from local ``usage_log`` rows for Gemini calls (vision and
image generation). No Gemini API request is made to check it. Alert state and
any undelivered alerts are persisted in ``kv_settings`` so restarts and
concurrent invocations do not duplicate pings.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import discord

from .db import repo_settings, repo_usage
from .timeutil import get_zone, local_day_bounds, now_utc

logger = logging.getLogger(__name__)

GEMINI_USAGE_KINDS = ("vision", "image_gen", "web_search")
ALERT_STEP_USD = 1.0
KEY_DAY = "gemini_spend_alert_day"
KEY_THRESHOLD = "gemini_spend_alert_threshold"
KEY_PENDING = "gemini_spend_alert_pending"


async def check_gemini_spend_for_ctx(ctx: Any) -> None:
    """Trigger an alert check for a tool/service context that has a bot."""
    monitor = getattr(getattr(ctx, "bot", None), "gemini_spend", None)
    if monitor is None:
        return
    await monitor.check(
        channel_id=getattr(ctx, "channel_id", None),
        scope_id=getattr(ctx, "scope_id", None),
    )


class GeminiSpendMonitor:
    def __init__(self, bot: Any) -> None:
        self.bot = bot
        self.db = bot.db
        self.settings = bot.settings
        self.tz = get_zone(getattr(bot.settings, "DEFAULT_TIMEZONE", "UTC"), "UTC")
        self._locks: dict[Any, asyncio.Lock] = {}

    def _lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        lock = self._locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[loop] = lock
        return lock

    async def check(
        self,
        *,
        channel: Any = None,
        channel_id: int | None = None,
        scope_id: str | None = None,
    ) -> list[int]:
        """Claim newly crossed thresholds and deliver pending owner pings."""
        try:
            async with self._lock():
                return await self._check_locked(
                    channel=channel, channel_id=channel_id, scope_id=scope_id
                )
        except Exception:  # noqa: BLE001 - alerts must never break requests
            logger.exception("Gemini spend alert check failed")
            return []

    async def _check_locked(
        self,
        *,
        channel: Any = None,
        channel_id: int | None = None,
        scope_id: str | None = None,
    ) -> list[int]:
        today_dt = now_utc().astimezone(self.tz).date()
        today = today_dt.isoformat()
        start, end = local_day_bounds(today_dt, self.tz)
        spend = await repo_usage.sum_cost_for_kinds_between(
            self.db, start, end, kinds=GEMINI_USAGE_KINDS
        )
        # Tiny epsilon avoids missing an exact threshold due to float sums.
        target = int((spend + 1e-9) // ALERT_STEP_USD)

        new_thresholds: list[int] = []
        pending: list[dict[str, Any]] = []
        async with self.db.atomic() as tx:
            stored_day = await repo_settings.kv_get(tx, KEY_DAY)
            last_threshold = await _kv_int(tx, KEY_THRESHOLD, 0)
            if stored_day != today:
                last_threshold = 0
            pending = _load_pending(await repo_settings.kv_get(tx, KEY_PENDING))
            if target > last_threshold:
                for threshold in range(last_threshold + 1, target + 1):
                    pending.append(
                        {
                            "threshold": threshold,
                            "spend": round(spend, 4),
                            "day": today,
                            "scope_id": scope_id,
                        }
                    )
                    new_thresholds.append(threshold)
                await repo_settings.kv_set(tx, KEY_DAY, today)
                await repo_settings.kv_set(tx, KEY_THRESHOLD, str(target))
                await repo_settings.kv_set(
                    tx, KEY_PENDING, json.dumps(pending)
                )

        if not pending:
            return []

        target_channel = await self._resolve_channel(channel, channel_id)
        if target_channel is None:
            return new_thresholds

        delivered_keys: set[tuple[str, int]] = set()
        for item in pending:
            try:
                await target_channel.send(
                    self._alert_text(item, today),
                    allowed_mentions=discord.AllowedMentions(
                        everyone=False, roles=False
                    ),
                )
                delivered_keys.add(
                    (str(item.get("day") or ""), int(item.get("threshold") or 0))
                )
            except Exception:  # noqa: BLE001 - keep pending for next invocation
                logger.warning("Could not send Gemini spend alert", exc_info=True)

        if delivered_keys:
            async with self.db.atomic() as tx:
                # Re-read so alerts appended by another caller are preserved.
                latest = _load_pending(await repo_settings.kv_get(tx, KEY_PENDING))
                keep = [
                    item
                    for item in latest
                    if (str(item.get("day") or ""), int(item.get("threshold") or 0))
                    not in delivered_keys
                ]
                await repo_settings.kv_set(tx, KEY_PENDING, json.dumps(keep))

        return new_thresholds

    def _alert_text(self, item: dict[str, Any], today: str) -> str:
        owner_id = int(getattr(self.settings, "OWNER_USER_ID", 0) or 0)
        mention = f"<@{owner_id}> " if owner_id else ""
        threshold = item.get("threshold")
        spend = float(item.get("spend") or 0.0)
        day = str(item.get("day") or today)
        when = "today" if day == today else f"on {day}"
        return (
            f"{mention}Gemini spend {when} passed **${threshold}** "
            f"(estimated ~${spend:.2f} so far, from token usage)."
        )

    async def _resolve_channel(self, channel: Any, channel_id: int | None) -> Any | None:
        if channel is not None and callable(getattr(channel, "send", None)):
            return channel
        if channel_id is None:
            return None
        getter = getattr(self.bot, "get_channel", None)
        resolved = getter(int(channel_id)) if callable(getter) else None
        if resolved is not None:
            return resolved
        fetcher = getattr(self.bot, "fetch_channel", None)
        if callable(fetcher):
            try:
                return await fetcher(int(channel_id))
            except Exception:  # noqa: BLE001 - fall back to pending delivery later
                return None
        return None


async def _kv_int(tx: Any, key: str, default: int) -> int:
    raw = await repo_settings.kv_get(tx, key)
    try:
        return int(raw) if raw is not None else default
    except (TypeError, ValueError):
        return default


def _load_pending(raw: str | None) -> list[dict[str, Any]]:
    if not raw:
        return []
    try:
        loaded = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    if not isinstance(loaded, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for item in loaded:
        if not isinstance(item, dict):
            continue
        try:
            threshold = int(item.get("threshold"))
        except (TypeError, ValueError):
            continue
        day = str(item.get("day") or "")
        key = (day, threshold)
        if key in seen:
            continue
        seen.add(key)
        cleaned = dict(item)
        cleaned["threshold"] = threshold
        out.append(cleaned)
    return out
