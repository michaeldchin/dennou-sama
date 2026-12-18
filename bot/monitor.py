"""DeepSeek balance monitoring and low-credit alerts (section 14)."""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from typing import Any

from .db import repo_settings, repo_usage
from .timeutil import from_iso, now_iso, now_utc

logger = logging.getLogger(__name__)


class BalanceMonitor:
    def __init__(self, bot: Any) -> None:
        self.bot = bot
        self.db = bot.db
        self.settings = bot.settings

    async def check(self) -> None:
        if not str(getattr(self.settings, "DEEPSEEK_API_KEY", "") or "").strip():
            logger.debug("Skipping DeepSeek balance check; DEEPSEEK_API_KEY not set")
            return
        try:
            info = await self.bot.llm.get_balance()
        except Exception:  # noqa: BLE001 - never crash on a monitor failure
            logger.exception("Balance check failed")
            return

        await repo_settings.kv_set(self.db, "last_balance_at", now_iso())
        if info.total_balance is not None:
            await repo_settings.kv_set(self.db, "last_balance_usd", f"{info.total_balance:.4f}")

        if not info.is_available:
            await repo_settings.kv_set(self.db, "llm_unavailable", "1")
            await self._alert_unavailable()
            return

        await repo_settings.kv_set(self.db, "llm_unavailable", "0")
        if info.total_balance is None:
            return

        thresholds = self.settings.balance_thresholds
        alerted = await self._get_alerted()
        # A top-up raises the balance above thresholds again -> allow re-alerting.
        reset = {t for t in alerted if info.total_balance >= t}
        alerted -= reset

        for threshold in thresholds:
            if info.total_balance < threshold and threshold not in alerted:
                alerted.add(threshold)
                await self._alert_low_balance(info.total_balance, threshold)
        await self._set_alerted(alerted)

    async def _alert_low_balance(self, balance: float, threshold: float) -> None:
        burn = await self._daily_burn()
        forecast = ""
        if burn > 0:
            days = balance / burn
            forecast = f" (about {days:.1f} days at the current 7-day burn rate)"
        await self.bot.notify_owner(
            f"DeepSeek balance low: ${balance:.2f} remaining, below the ${threshold:g} "
            f"threshold{forecast}."
        )

    async def _alert_unavailable(self) -> None:
        last = await repo_settings.kv_get(self.db, "llm_unavailable_alert_at")
        if last:
            last_dt = from_iso(last)
            if last_dt is not None and (now_utc() - last_dt).total_seconds() < 6 * 3600:
                return
        await self.bot.notify_owner(
            "DeepSeek reports the account has no available balance. I'm refusing AI "
            "requests until it is topped up."
        )
        await repo_settings.kv_set(self.db, "llm_unavailable_alert_at", now_iso())

    async def _daily_burn(self) -> float:
        start = now_utc().replace(hour=0, minute=0, second=0, microsecond=0)
        start_iso = (start - timedelta(days=7)).isoformat()
        spent = await repo_usage.sum_cost_between(self.db, start_iso, now_iso())
        return spent / 7 if spent > 0 else 0.0

    async def _get_alerted(self) -> set[float]:
        raw = await repo_settings.kv_get(self.db, "alerted_thresholds", "[]")
        try:
            values = json.loads(raw or "[]")
            return {float(v) for v in values}
        except (TypeError, ValueError, json.JSONDecodeError):
            return set()

    async def _set_alerted(self, alerted: set[float]) -> None:
        await repo_settings.kv_set(
            self.db, "alerted_thresholds", json.dumps(sorted(alerted))
        )

