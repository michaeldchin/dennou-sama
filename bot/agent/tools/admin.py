"""Owner-only admin tools: limits, usage, balance, blocklist, backfill, tasks, aliases."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any
from zoneinfo import ZoneInfo

import discord
from apscheduler.triggers.cron import CronTrigger

from ...config import GEMINI_IMAGE_THINKING_LEVELS, GEMINI_THINKING_LEVELS
from ...db import repo_messages, repo_settings, repo_usage, repo_users
from ...timeutil import get_zone, local_day_bounds
from .common import clamp_limit
from .registry import (
    Tool,
    ToolRegistry,
    boolean,
    integer,
    number,
    object_schema,
    string,
    string_array,
)

PERIODS = ["today", "7d", "30d"]
TASK_ACTIONS = ["post_message", "llm_prompt", "digest"]


def register(registry: ToolRegistry) -> None:
    registry.register(Tool(
        name="admin_block_user",
        description="Owner-only: block a user from using the bot in this server.",
        parameters=object_schema(
            {"user_id": integer("Discord user id."), "reason": string("Optional reason.")},
            required=["user_id"],
        ),
        handler=admin_block_user, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_unblock_user",
        description="Owner-only: unblock a user.",
        parameters=object_schema({"user_id": integer("Discord user id.")}, required=["user_id"]),
        handler=admin_unblock_user, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_list_blocked",
        description="Owner-only: list blocked users.",
        parameters=object_schema({}),
        handler=admin_list_blocked, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_set_limits",
        description=(
            "Owner-only: set the per-user daily request limit and/or the daily non-owner "
            "AI budget in USD."
        ),
        parameters=object_schema({
            "per_day": integer("Requests per user per day.", 1, 100000),
            "daily_budget_usd": number("Daily budget in USD for non-owner usage."),
        }),
        handler=admin_set_limits, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_usage_report",
        description=(
            "Owner-only: usage and estimated cost per user for a period, including "
            "Gemini vision, image generation and web search breakdowns."
        ),
        parameters=object_schema(
            {"period": string("Reporting period.", enum=PERIODS)}, required=["period"]
        ),
        handler=admin_usage_report, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_gemini_usage",
        description=(
            "Owner-only: how much was spent on Gemini vision, image generation and "
            "web search for a period: calls, errors, tokens, per-model breakdown, "
            "estimated USD and current thinking levels."
        ),
        parameters=object_schema(
            {"period": string("Reporting period.", enum=PERIODS)}, required=["period"]
        ),
        handler=admin_gemini_usage, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_set_gemini_thinking",
        description=(
            "Owner-only: show or set the Gemini vision thinking level. Use level="
            "'reset' to clear the runtime override and fall back to config."
        ),
        parameters=object_schema(
            {
                "level": string(
                    "Thinking level, or 'reset' to clear the override.",
                    enum=[*GEMINI_THINKING_LEVELS, "reset"],
                )
            },
            required=["level"],
        ),
        handler=admin_set_gemini_thinking, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_set_gemini_image_thinking",
        description=(
            "Owner-only: show or set the Gemini image-generation thinking level. "
            "This is independent of the vision reading level. Use level='reset' to "
            "clear the runtime override and fall back to config."
        ),
        parameters=object_schema(
            {
                "level": string(
                    "Image-generation thinking level, or 'reset' to clear the override.",
                    enum=[*GEMINI_IMAGE_THINKING_LEVELS, "reset"],
                )
            },
            required=["level"],
        ),
        handler=admin_set_gemini_image_thinking, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_get_balance",
        description="Owner-only: fetch the live DeepSeek account balance.",
        parameters=object_schema({}),
        handler=admin_get_balance, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_set_alias",
        description="Owner-only: add a manual alias (e.g. a real first name) for a user.",
        parameters=object_schema(
            {"user_id": integer("Discord user id."), "alias": string("Alias to add.")},
            required=["user_id", "alias"],
        ),
        handler=admin_set_alias, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_remove_alias",
        description="Owner-only: remove an alias for a user.",
        parameters=object_schema(
            {"user_id": integer("Discord user id."), "alias": string("Alias to remove.")},
            required=["user_id", "alias"],
        ),
        handler=admin_remove_alias, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_set_silence",
        description=(
            "Owner-only: show or toggle global silence mode. When on, the bot ignores "
            "requests from non-owners while indexing, backfill, digests and scheduled "
            "jobs keep running. Omit enabled to read the current status."
        ),
        parameters=object_schema({
            "enabled": boolean("True to silence non-owner requests; false to resume."),
        }),
        handler=admin_set_silence, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_set_persona",
        description=(
            "Owner-only: set or clear this server's extra personality/context (layered "
            "on top of the base persona). Pass clear=true to remove it."
        ),
        parameters=object_schema({
            "text": string("Personality/style context for this server (max 2000 chars)."),
            "clear": boolean("Remove this server's personality context instead."),
        }),
        handler=admin_set_persona, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_backfill",
        description=(
            "Owner-only: (re)crawl message history. Without channel_ids it re-crawls all "
            "channels; full_rescan also resets the newest-message cursor."
        ),
        parameters=object_schema({
            "channel_ids": string_array("Optional channel/thread ids.", "integer"),
            "full_rescan": boolean("Also re-read messages newer than the stored cursor."),
        }),
        handler=admin_backfill, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_backfill_status",
        description="Owner-only: progress of the history backfill worker.",
        parameters=object_schema({}),
        handler=admin_backfill_status, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_task_create",
        description=(
            "Owner-only: create a cron-scheduled automation in this scope. Actions: "
            "post_message (payload {text}), llm_prompt (payload {prompt}), "
            "digest (payload {} or {channel_id}). cron is a 5-field crontab."
        ),
        parameters=object_schema(
            {
                "name": string("Human-readable task name."),
                "cron": string("5-field crontab, e.g. '0 9 * * MON'."),
                "action": string("Action type.", enum=TASK_ACTIONS),
                "payload": {"type": "object", "description": "Action payload.", "additionalProperties": True},
                "channel_id": integer("Channel id to post in."),
            },
            required=["name", "cron", "action", "payload", "channel_id"],
        ),
        handler=admin_task_create, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_task_list",
        description="Owner-only: list scheduled automations.",
        parameters=object_schema({}),
        handler=admin_task_list, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_task_delete",
        description="Owner-only: delete a scheduled automation.",
        parameters=object_schema({"task_id": integer("Task id.")}, required=["task_id"]),
        handler=admin_task_delete, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_task_toggle",
        description="Owner-only: enable/disable a scheduled automation.",
        parameters=object_schema({"task_id": integer("Task id.")}, required=["task_id"]),
        handler=admin_task_toggle, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_announce",
        description=(
            "Owner-only: post a plain message to a channel in this scope (never pings "
            "@everyone/@here)."
        ),
        parameters=object_schema(
            {"channel_id": integer("Channel id."), "text": string("Message text.")},
            required=["channel_id", "text"],
        ),
        handler=admin_announce, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_digest_backfill",
        description=(
            "Owner-only: generate digests for historical days (oldest missing first). "
            "Runs in the background and is resumable."
        ),
        parameters=object_schema(
            {"days": integer("How many days back to cover (1-1095, default 365).", 1, 1095)}
        ),
        handler=admin_digest_backfill, owner_only=True,
    ))
    registry.register(Tool(
        name="admin_refresh_links",
        description=(
            "Owner-only: regenerate fresh Discord CDN links for stored image attachments. "
            "Discord CDN URLs carry expiring signatures; this re-posts each canonical URL, "
            "reads the fresh signed URL from Discord's generated embed, and caches it. "
            "Never downloads file contents. Fresh links expire again; re-run later."
        ),
        parameters=object_schema({
            "limit": integer("Max attachments this run (1-15, default 10).", 1, 15),
            "channel_id": integer("Channel for temporary helper messages (default: current channel)."),
            "message_id": integer("Only refresh attachments on this message."),
            "images_only": boolean("Only image attachments (default true)."),
        }),
        handler=admin_refresh_links, owner_only=True,
    ))


# ------------------------------------------------------------------- handlers
async def admin_block_user(ctx: Any, user_id: int, reason: str | None = None) -> dict[str, Any]:
    async with ctx.db.atomic() as tx:
        await repo_settings.block_user(tx, int(user_id), reason)
    return {"ok": True, "blocked": int(user_id)}


async def admin_unblock_user(ctx: Any, user_id: int) -> dict[str, Any]:
    async with ctx.db.atomic() as tx:
        removed = await repo_settings.unblock_user(tx, int(user_id))
    return {"ok": removed, "unblocked": int(user_id) if removed else None}


async def admin_list_blocked(ctx: Any) -> dict[str, Any]:
    rows = await repo_settings.list_blocked(ctx.db)
    return {
        "blocked": [
            {"user_id": row["user_id"], "reason": row["reason"], "since": row["created_at"]}
            for row in rows
        ]
    }


async def admin_set_limits(
    ctx: Any, per_day: int | None = None, daily_budget_usd: float | None = None
) -> dict[str, Any]:
    if per_day is None and daily_budget_usd is None:
        return {"error": "Pass per_day and/or daily_budget_usd."}
    async with ctx.db.atomic() as tx:
        if per_day is not None:
            if per_day < 1:
                return {"error": "per_day must be at least 1."}
            await repo_settings.kv_set(tx, "limit_per_day", int(per_day))
        if daily_budget_usd is not None:
            if daily_budget_usd < 0:
                return {"error": "daily_budget_usd cannot be negative."}
            await repo_settings.kv_set(tx, "daily_budget_usd", f"{daily_budget_usd:.2f}")
    return {
        "ok": True,
        "per_day": await repo_settings.kv_get_int(ctx.db, "limit_per_day", ctx.settings.USER_RATE_LIMIT_PER_DAY),
        "daily_budget_usd": await repo_settings.kv_get_float(
            ctx.db, "daily_budget_usd", ctx.settings.DAILY_BUDGET_USD
        ),
    }


async def admin_usage_report(ctx: Any, period: str) -> dict[str, Any]:
    if period not in PERIODS:
        return {"error": "period must be today, 7d or 30d."}
    start_iso, end_iso = _period_bounds(ctx, period)
    rows = await repo_usage.usage_by_user(ctx.db, start_iso, end_iso)
    totals = await repo_usage.totals_between(ctx.db, start_iso, end_iso)
    gemini_totals = await repo_usage.kind_usage_between(
        ctx.db, start_iso, end_iso, kind="vision"
    )
    gemini_models = await repo_usage.usage_by_model_between(
        ctx.db, start_iso, end_iso, kind="vision"
    )
    image_totals = await repo_usage.kind_usage_between(
        ctx.db, start_iso, end_iso, kind="image_gen"
    )
    image_models = await repo_usage.usage_by_model_between(
        ctx.db, start_iso, end_iso, kind="image_gen"
    )
    search_totals = await repo_usage.kind_usage_between(
        ctx.db, start_iso, end_iso, kind="web_search"
    )
    search_models = await repo_usage.usage_by_model_between(
        ctx.db, start_iso, end_iso, kind="web_search"
    )
    return {
        "period": period,
        "from": start_iso,
        "to": end_iso,
        "totals": {key: round(value, 6) if isinstance(value, float) else value for key, value in totals.items()},
        "users": [
            {
                "user_id": row["user_id"],
                "name": row["global_name"] or row["username"] or str(row["user_id"]),
                "requests": row["requests"],
                "prompt_tokens": row["prompt_tokens"],
                "cached_tokens": row["cached_tokens"],
                "completion_tokens": row["completion_tokens"],
                "tool_calls": row["tool_calls"],
                "est_cost_usd": round(float(row["cost_usd"]), 6),
            }
            for row in rows
        ],
        "gemini_vision": {
            "calls": gemini_totals["calls"],
            "errors": gemini_totals["errors"],
            "prompt_tokens": gemini_totals["prompt_tokens"],
            "completion_tokens": gemini_totals["completion_tokens"],
            "est_cost_usd": round(gemini_totals["cost_usd"], 6),
            "models": [
                {
                    "model": row["model"],
                    "calls": row["calls"],
                    "errors": row["errors"],
                    "prompt_tokens": row["prompt_tokens"],
                    "completion_tokens": row["completion_tokens"],
                    "est_cost_usd": round(float(row["cost_usd"]), 6),
                }
                for row in gemini_models
            ],
        },
        "gemini_image_generation": {
            "calls": image_totals["calls"],
            "errors": image_totals["errors"],
            "prompt_tokens": image_totals["prompt_tokens"],
            "completion_tokens": image_totals["completion_tokens"],
            "est_cost_usd": round(image_totals["cost_usd"], 6),
            "models": [
                {
                    "model": row["model"],
                    "calls": row["calls"],
                    "errors": row["errors"],
                    "prompt_tokens": row["prompt_tokens"],
                    "completion_tokens": row["completion_tokens"],
                    "est_cost_usd": round(float(row["cost_usd"]), 6),
                }
                for row in image_models
            ],
        },
        "gemini_web_search": {
            "calls": search_totals["calls"],
            "errors": search_totals["errors"],
            "prompt_tokens": search_totals["prompt_tokens"],
            "completion_tokens": search_totals["completion_tokens"],
            "est_cost_usd": round(search_totals["cost_usd"], 6),
            "models": [
                {
                    "model": row["model"],
                    "calls": row["calls"],
                    "errors": row["errors"],
                    "prompt_tokens": row["prompt_tokens"],
                    "completion_tokens": row["completion_tokens"],
                    "est_cost_usd": round(float(row["cost_usd"]), 6),
                }
                for row in search_models
            ],
        },
        "note": "Costs are estimates from configured DeepSeek and Gemini prices.",
    }


async def admin_gemini_usage(ctx: Any, period: str = "today") -> dict[str, Any]:
    """Gemini vision/image-generation spend/call report for the owner."""
    if period not in PERIODS:
        return {"error": "period must be today, 7d or 30d."}
    start_iso, end_iso = _period_bounds(ctx, period)
    totals = await repo_usage.kind_usage_between(
        ctx.db, start_iso, end_iso, kind="vision"
    )
    models = await repo_usage.usage_by_model_between(
        ctx.db, start_iso, end_iso, kind="vision"
    )
    image_totals = await repo_usage.kind_usage_between(
        ctx.db, start_iso, end_iso, kind="image_gen"
    )
    image_models = await repo_usage.usage_by_model_between(
        ctx.db, start_iso, end_iso, kind="image_gen"
    )
    search_totals = await repo_usage.kind_usage_between(
        ctx.db, start_iso, end_iso, kind="web_search"
    )
    search_models = await repo_usage.usage_by_model_between(
        ctx.db, start_iso, end_iso, kind="web_search"
    )
    vision = getattr(ctx.bot, "vision", None)
    if vision is not None and getattr(vision, "enabled", False):
        thinking = await vision.thinking_level_info()
    else:
        thinking = {
            "level": str(getattr(ctx.settings, "GEMINI_THINKING_LEVEL", "low")),
            "source": "config",
        }
    image_gen = getattr(ctx.bot, "image_gen", None)
    if image_gen is not None and getattr(image_gen, "enabled", False):
        image_thinking = await image_gen.thinking_level_info()
    else:
        image_thinking = {
            "level": str(getattr(ctx.settings, "GEMINI_IMAGE_THINKING_LEVEL", "minimal")),
            "source": "config",
        }
    return {
        "period": period,
        "from": start_iso,
        "to": end_iso,
        "calls": totals["calls"],
        "errors": totals["errors"],
        "prompt_tokens": totals["prompt_tokens"],
        "completion_tokens": totals["completion_tokens"],
        "est_cost_usd": round(totals["cost_usd"], 6),
        "models": [
            {
                "model": row["model"],
                "calls": row["calls"],
                "errors": row["errors"],
                "prompt_tokens": row["prompt_tokens"],
                "completion_tokens": row["completion_tokens"],
                "est_cost_usd": round(float(row["cost_usd"]), 6),
            }
            for row in models
        ],
        "thinking": thinking,
        "image_generation": {
            "calls": image_totals["calls"],
            "errors": image_totals["errors"],
            "prompt_tokens": image_totals["prompt_tokens"],
            "completion_tokens": image_totals["completion_tokens"],
            "est_cost_usd": round(image_totals["cost_usd"], 6),
            "models": [
                {
                    "model": row["model"],
                    "calls": row["calls"],
                    "errors": row["errors"],
                    "prompt_tokens": row["prompt_tokens"],
                    "completion_tokens": row["completion_tokens"],
                    "est_cost_usd": round(float(row["cost_usd"]), 6),
                }
                for row in image_models
            ],
        },
        "image_thinking": image_thinking,
        "web_search": {
            "calls": search_totals["calls"],
            "errors": search_totals["errors"],
            "prompt_tokens": search_totals["prompt_tokens"],
            "completion_tokens": search_totals["completion_tokens"],
            "est_cost_usd": round(search_totals["cost_usd"], 6),
            "models": [
                {
                    "model": row["model"],
                    "calls": row["calls"],
                    "errors": row["errors"],
                    "prompt_tokens": row["prompt_tokens"],
                    "completion_tokens": row["completion_tokens"],
                    "est_cost_usd": round(float(row["cost_usd"]), 6),
                }
                for row in search_models
            ],
        },
        "note": (
            "Costs are estimates from configured PRICE_GEMINI_* rates; Gemini has "
            "no live balance endpoint."
        ),
    }


async def admin_set_gemini_image_thinking(ctx: Any, level: str) -> dict[str, Any]:
    """Show/set the Gemini image-generation thinking level (owner-only tool)."""
    cleaned = str(level or "").strip().lower()
    configured = str(getattr(ctx.settings, "GEMINI_IMAGE_THINKING_LEVEL", "minimal"))
    if cleaned in {"", "show"}:
        image_gen = getattr(ctx.bot, "image_gen", None)
        if image_gen is not None:
            return {"ok": True, **await image_gen.thinking_level_info()}
        return {"ok": True, "level": configured, "source": "config"}
    if cleaned in {"reset", "clear"}:
        async with ctx.db.atomic() as tx:
            cleared = await repo_settings.clear_gemini_image_thinking_level(tx)
        return {
            "ok": True,
            "reset": cleared,
            "level": configured,
            "source": "config",
        }
    if cleaned not in GEMINI_IMAGE_THINKING_LEVELS:
        return {
            "error": (
                f"level must be one of {', '.join(GEMINI_IMAGE_THINKING_LEVELS)}, or reset."
            )
        }
    async with ctx.db.atomic() as tx:
        await repo_settings.set_gemini_image_thinking_level(tx, cleaned)
    return {"ok": True, "level": cleaned, "source": "runtime"}


async def admin_set_gemini_thinking(ctx: Any, level: str) -> dict[str, Any]:
    """Show/set the Gemini vision thinking level (owner-only tool)."""
    cleaned = str(level or "").strip().lower()
    if cleaned in {"", "show"}:
        vision = getattr(ctx.bot, "vision", None)
        if vision is not None:
            return {"ok": True, **await vision.thinking_level_info()}
        return {
            "ok": True,
            "level": str(getattr(ctx.settings, "GEMINI_THINKING_LEVEL", "low")),
            "source": "config",
        }
    if cleaned in {"reset", "clear"}:
        async with ctx.db.atomic() as tx:
            cleared = await repo_settings.clear_gemini_thinking_level(tx)
        return {
            "ok": True,
            "reset": cleared,
            "level": str(getattr(ctx.settings, "GEMINI_THINKING_LEVEL", "low")),
            "source": "config",
        }
    if cleaned not in GEMINI_THINKING_LEVELS:
        return {
            "error": (
                f"level must be one of {', '.join(GEMINI_THINKING_LEVELS)}, or reset."
            )
        }
    async with ctx.db.atomic() as tx:
        await repo_settings.set_gemini_thinking_level(tx, cleaned)
    return {"ok": True, "level": cleaned, "source": "runtime"}


async def admin_get_balance(ctx: Any) -> dict[str, Any]:
    if ctx.bot is None:
        return {"error": "Bot is not running."}
    try:
        info = await ctx.bot.llm.get_balance()
    except Exception as exc:  # noqa: BLE001
        return {"error": f"Balance check failed: {exc}"}
    return {
        "is_available": info.is_available,
        "total_balance": info.total_balance,
        "currency": info.currency,
        "raw": info.raw,
    }


async def admin_set_alias(ctx: Any, user_id: int, alias: str) -> dict[str, Any]:
    alias = (alias or "").strip()
    if not alias:
        return {"error": "Alias is empty."}
    async with ctx.db.atomic() as tx:
        await repo_users.add_alias(tx, ctx.scope_id, int(user_id), alias, "manual")
    return {"ok": True, "user_id": int(user_id), "alias": alias}


async def admin_remove_alias(ctx: Any, user_id: int, alias: str) -> dict[str, Any]:
    async with ctx.db.atomic() as tx:
        removed = await repo_users.remove_alias(tx, ctx.scope_id, int(user_id), alias)
    return {"ok": removed, "user_id": int(user_id), "alias": alias}


async def admin_set_silence(ctx: Any, enabled: bool | None = None) -> dict[str, Any]:
    if enabled is None:
        return {"silence_mode": await repo_settings.is_silenced(ctx.db)}
    async with ctx.db.atomic() as tx:
        await repo_settings.set_silenced(tx, bool(enabled))
    return {"ok": True, "silence_mode": bool(enabled)}


async def admin_set_persona(
    ctx: Any, text: str | None = None, clear: bool = False
) -> dict[str, Any]:
    if clear:
        async with ctx.db.atomic() as tx:
            removed = await repo_settings.clear_scope_persona(tx, ctx.scope_id)
        return {"ok": True, "cleared": removed}
    try:
        cleaned = (text or "").strip()
        async with ctx.db.atomic() as tx:
            await repo_settings.set_scope_persona(tx, ctx.scope_id, cleaned)
    except ValueError as exc:
        return {"error": str(exc)}
    return {"ok": True, "characters": len(cleaned)}


async def admin_backfill(
    ctx: Any, channel_ids: list[int] | None = None, full_rescan: bool = False
) -> dict[str, Any]:
    if ctx.bot is None:
        return {"error": "Bot is not running."}
    ids = [int(c) for c in channel_ids] if channel_ids else None
    count = await ctx.bot.backfill.reset(ids, full=bool(full_rescan))
    return {"ok": True, "channels_reset": count, "full_rescan": bool(full_rescan)}


async def admin_backfill_status(ctx: Any) -> dict[str, Any]:
    if ctx.bot is None:
        return {"error": "Bot is not running."}
    return ctx.bot.backfill.status()


async def admin_task_create(
    ctx: Any,
    name: str,
    cron: str,
    action: str,
    payload: dict[str, Any],
    channel_id: int,
) -> dict[str, Any]:
    if action not in TASK_ACTIONS:
        return {"error": f"action must be one of {TASK_ACTIONS}."}
    if not isinstance(payload, dict):
        return {"error": "payload must be an object."}
    tz_name = ctx.settings.DEFAULT_TIMEZONE
    try:
        CronTrigger.from_crontab(cron, timezone=ZoneInfo(tz_name))
    except (ValueError, TypeError) as exc:
        return {"error": f"Invalid cron expression: {exc}"}
    channel = await repo_users.get_channel(ctx.db, int(channel_id))
    if channel is None or channel["scope_id"] != ctx.scope_id:
        return {"error": "That channel is not in this scope."}
    async with ctx.db.atomic() as tx:
        task_id = await repo_settings.create_task(
            tx,
            scope_id=ctx.scope_id,
            name=(name or "")[:100] or "task",
            cron=cron,
            timezone=tz_name,
            action=action,
            payload=payload,
            channel_id=int(channel_id),
            created_by=ctx.requester_id,
        )
    if ctx.bot is not None:
        ctx.bot.scheduler.reload_tasks()
    return {"ok": True, "task_id": task_id}


async def admin_task_list(ctx: Any) -> dict[str, Any]:
    rows = await repo_settings.list_tasks(ctx.db)
    return {
        "tasks": [
            {
                "task_id": row["id"],
                "name": row["name"],
                "cron": row["cron"],
                "timezone": row["timezone"],
                "action": row["action"],
                "payload": json.loads(row["payload"] or "{}"),
                "channel_id": row["channel_id"],
                "enabled": bool(row["enabled"]),
                "last_run_at": row["last_run_at"],
                "scope_id": row["scope_id"],
            }
            for row in rows
        ]
    }


async def admin_task_delete(ctx: Any, task_id: int) -> dict[str, Any]:
    row = await repo_settings.get_task(ctx.db, int(task_id))
    if row is None or row["scope_id"] != ctx.scope_id:
        return {"error": "No such task in this scope."}
    async with ctx.db.atomic() as tx:
        await repo_settings.delete_task(tx, int(task_id))
    if ctx.bot is not None:
        ctx.bot.scheduler.reload_tasks()
    return {"ok": True, "deleted": int(task_id)}


async def admin_task_toggle(ctx: Any, task_id: int) -> dict[str, Any]:
    row = await repo_settings.get_task(ctx.db, int(task_id))
    if row is None or row["scope_id"] != ctx.scope_id:
        return {"error": "No such task in this scope."}
    enabled = not bool(row["enabled"])
    async with ctx.db.atomic() as tx:
        await repo_settings.set_task_enabled(tx, int(task_id), enabled)
    if ctx.bot is not None:
        ctx.bot.scheduler.reload_tasks()
    return {"ok": True, "task_id": int(task_id), "enabled": enabled}


async def admin_announce(ctx: Any, channel_id: int, text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {"error": "Message text is empty."}
    if len(text) > 1900:
        return {"error": "Message too long (max 1900 characters)."}
    channel = await repo_users.get_channel(ctx.db, int(channel_id))
    if channel is None or channel["scope_id"] != ctx.scope_id:
        return {"error": "That channel is not in this scope."}
    if ctx.bot is None:
        return {"error": "Bot is not running."}

    target = ctx.bot.get_channel(int(channel_id))
    if target is None:
        try:
            target = await ctx.bot.fetch_channel(int(channel_id))
        except discord.HTTPException:
            return {"error": "Could not access that channel."}
    await target.send(text, allowed_mentions=discord.AllowedMentions.none())
    return {"ok": True, "channel_id": int(channel_id)}


async def admin_digest_backfill(ctx: Any, days: int = 365) -> dict[str, Any]:
    if ctx.bot is None:
        return {"error": "Bot is not running."}
    days = clamp_limit(days, 365, 1095)
    started = ctx.bot.digests.schedule_backfill(days)
    return {
        "ok": True,
        "requested_days": days,
        "started": started,
        "note": "Historical digests are generated in the background, newest first.",
    }


async def admin_refresh_links(
    ctx: Any,
    limit: int = 10,
    channel_id: int | None = None,
    message_id: int | None = None,
    images_only: bool = True,
    _progress: Any = None,
) -> dict[str, Any]:
    """Regenerate signed CDN URLs for stored images via Discord's embed preview."""
    if ctx.bot is None:
        return {"error": "Bot is not running."}

    target_id = int(channel_id) if channel_id else ctx.channel_id
    if not target_id:
        return {"error": "No channel is available for helper messages."}
    channel_row = await repo_users.get_channel(ctx.db, target_id)
    if channel_row is not None and channel_row["scope_id"] != ctx.scope_id:
        return {"error": "That channel is not in this scope."}
    if channel_row is None and not ctx.scope_id.startswith("dm:"):
        return {"error": "That channel is not in this scope."}
    channel = ctx.bot.get_channel(target_id)
    if channel is None:
        try:
            channel = await ctx.bot.fetch_channel(target_id)
        except discord.HTTPException:
            return {"error": "Could not access that channel."}

    max_rows = clamp_limit(limit, 10, 15)
    if message_id is not None:
        rows = (
            await repo_messages.attachments_for_message(
                ctx.db, ctx.scope_id, int(message_id), images_only=bool(images_only)
            )
        )[:max_rows]
    else:
        rows = await repo_messages.attachments_to_refresh(
            ctx.db,
            ctx.scope_id,
            limit=max_rows,
            images_only=bool(images_only),
        )
    if not rows:
        return {
            "ok": True, "processed": 0, "refreshed": 0, "failed": 0,
            "note": "No attachments need refreshing.",
        }
    if getattr(ctx.bot.link_refresher, "busy", False):
        return {"error": "A link refresh is already running."}

    try:
        outcomes = await ctx.bot.link_refresher.refresh_many(
            channel, rows, progress=_progress
        )
    except RuntimeError as exc:
        return {"error": str(exc)}

    refreshed = [outcome for outcome in outcomes if outcome.fresh_url]
    failed = [outcome for outcome in outcomes if outcome.error]
    return {
        "ok": True,
        "processed": len(outcomes),
        "refreshed": len(refreshed),
        "failed": len(failed),
        "failures": [
            {
                "attachment_id": outcome.attachment_id,
                "message_id": outcome.message_id,
                "filename": outcome.filename,
                "error": outcome.error,
            }
            for outcome in failed[:10]
        ],
        "note": (
            "Fresh signed CDN links are cached for about 12 hours and expire again; "
            "re-run later. No files were downloaded."
        ),
    }


def _period_bounds(ctx: Any, period: str) -> tuple[str, str]:
    tz = get_zone(ctx.settings.DEFAULT_TIMEZONE, "UTC")
    today = ctx.now().astimezone(tz).date()
    if period == "today":
        start_day = today
    elif period == "7d":
        start_day = today - timedelta(days=6)
    else:
        start_day = today - timedelta(days=29)
    start = local_day_bounds(start_day, tz)[0]
    end = local_day_bounds(today + timedelta(days=1), tz)[0]
    return start, end
