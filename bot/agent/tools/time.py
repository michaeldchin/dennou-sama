"""Time and timezone tools."""

from __future__ import annotations

from typing import Any
from zoneinfo import ZoneInfo

from ...db import repo_users
from ...timeutil import UTC, get_zone
from .registry import Tool, ToolRegistry, object_schema, string


def register(registry: ToolRegistry) -> None:
    registry.register(
        Tool(
            name="set_my_timezone",
            description=(
                "Set the requester's IANA timezone (for example 'America/Chicago' or "
                "'Europe/London'). Times in history results and reminders are shown in it."
            ),
            parameters=object_schema(
                {"iana_tz": string("IANA timezone name, e.g. America/New_York.")},
                required=["iana_tz"],
            ),
            handler=set_my_timezone,
        )
    )
    registry.register(
        Tool(
            name="get_current_time",
            description=(
                "Get the current date and time, optionally in a specific IANA timezone. "
                "Use this to resolve relative dates like 'tomorrow' or 'next friday'."
            ),
            parameters=object_schema({"tz": string("Optional IANA timezone to show.")}),
            handler=get_current_time,
        )
    )


async def set_my_timezone(ctx: Any, iana_tz: str) -> dict[str, Any]:
    tz_name = (iana_tz or "").strip()
    try:
        zone = ZoneInfo(tz_name)
    except Exception:  # noqa: BLE001
        return {"error": f"{iana_tz!r} is not a valid IANA timezone."}
    async with ctx.db.atomic() as tx:
        await repo_users.set_user_timezone(tx, ctx.requester_id, zone.key)
    ctx.tz = zone
    return {
        "ok": True,
        "timezone": zone.key,
        "local_time": ctx.now().strftime("%Y-%m-%d %H:%M %Z"),
    }


async def get_current_time(ctx: Any, tz: str | None = None) -> dict[str, Any]:
    zone = ctx.tz
    if tz:
        zone = get_zone(tz, ctx.tz.key)
        if zone.key != tz:
            return {"error": f"{tz!r} is not a valid IANA timezone."}
    now = ctx.now() if zone == ctx.tz else ctx.now().astimezone(zone)
    return {
        "timezone": zone.key,
        "iso": now.isoformat(timespec="seconds"),
        "human": now.strftime("%A, %Y-%m-%d %H:%M %Z"),
        "utc": now.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    }
