"""Cost/abuse gatekeeper: blocklist, daily rate limit, daily budget, credits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .db import repo_settings, repo_usage
from .timeutil import get_zone, human_duration, local_day_bounds, midnight_utc, now_utc


@dataclass(slots=True)
class GateDecision:
    allowed: bool
    reason: str = "ok"
    message: str = ""


ALLOWED = GateDecision(allowed=True)


class Gate:
    def __init__(self, db: Any, settings: Any) -> None:
        self.db = db
        self.settings = settings
        self.tz = get_zone(settings.DEFAULT_TIMEZONE, "UTC")

    async def check_guild_request(self, *, user_id: int) -> GateDecision:
        """Run the gate checks in the order fixed by the plan."""
        if await repo_settings.is_blocked(self.db, user_id):
            return GateDecision(False, "blocked", "You're blocked from using me here.")

        if user_id == self.settings.OWNER_USER_ID:
            return ALLOWED

        start, end = local_day_bounds(now_utc().astimezone(self.tz).date(), self.tz)

        limit = await repo_settings.kv_get_int(
            self.db, "limit_per_day", self.settings.USER_RATE_LIMIT_PER_DAY
        )
        used = await repo_usage.count_requests_between(self.db, user_id, start, end)
        if used >= limit:
            reset_in = human_duration((midnight_utc(self.tz) - now_utc()).total_seconds())
            return GateDecision(
                False,
                "rate_limit",
                f"You've hit today's limit of {limit} requests. Resets in {reset_in} "
                f"(midnight {self.tz.key}).",
            )

        budget = await repo_settings.kv_get_float(
            self.db, "daily_budget_usd", self.settings.DAILY_BUDGET_USD
        )
        spent = await repo_usage.sum_cost_between(
            self.db, start, end, exclude_user_id=self.settings.OWNER_USER_ID
        )
        if spent >= budget:
            return GateDecision(False, "budget", "Daily AI budget reached, try again tomorrow.")

        if await repo_settings.kv_get(self.db, "llm_unavailable") == "1":
            return GateDecision(
                False, "credits", "I'm out of AI credits right now. I've let the owner know."
            )

        return ALLOWED

    async def check_image_generation(self, *, user_id: int) -> GateDecision:
        """Daily per-user image generation limit (owner is exempt)."""
        if await repo_settings.is_blocked(self.db, user_id):
            return GateDecision(False, "blocked", "You're blocked from using me here.")
        if user_id == self.settings.OWNER_USER_ID:
            return ALLOWED

        start, end = local_day_bounds(now_utc().astimezone(self.tz).date(), self.tz)
        limit = int(getattr(self.settings, "IMAGE_GEN_DAILY_LIMIT", 15) or 15)
        used = await repo_usage.count_kind_between(
            self.db, user_id, start, end, kind="image_gen", successful_only=True
        )
        if used >= limit:
            reset_in = human_duration((midnight_utc(self.tz) - now_utc()).total_seconds())
            return GateDecision(
                False,
                "image_limit",
                f"You've hit today's image generation limit of {limit} images. "
                f"Resets in {reset_in} (midnight {self.tz.key}).",
            )
        return ALLOWED

    async def usage_today(self, user_id: int) -> dict[str, Any]:
        start, end = local_day_bounds(now_utc().astimezone(self.tz).date(), self.tz)
        used = await repo_usage.count_requests_between(self.db, user_id, start, end)
        limit = await repo_settings.kv_get_int(
            self.db, "limit_per_day", self.settings.USER_RATE_LIMIT_PER_DAY
        )
        budget = await repo_settings.kv_get_float(
            self.db, "daily_budget_usd", self.settings.DAILY_BUDGET_USD
        )
        spent = await repo_usage.sum_cost_between(
            self.db, start, end, exclude_user_id=self.settings.OWNER_USER_ID
        )
        images = await repo_usage.count_kind_between(
            self.db, user_id, start, end, kind="image_gen", successful_only=True
        )
        image_limit = int(getattr(self.settings, "IMAGE_GEN_DAILY_LIMIT", 15) or 15)
        return {
            "requests": used,
            "limit": limit,
            "daily_budget_usd": round(budget, 2),
            "non_owner_spend_usd": round(spent, 4),
            "images": images,
            "image_limit": image_limit,
            "is_owner": user_id == self.settings.OWNER_USER_ID,
        }
