"""Small, dependency-light helpers: scope ids, UTC ISO timestamps, local days, parsing."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

# Stored timestamps always carry an explicit UTC offset so they parse as aware.
ISO_FMT = "%Y-%m-%dT%H:%M:%S+00:00"


# ----------------------------------------------------------------------- scopes
def guild_scope(guild_id: int) -> str:
    return f"g:{guild_id}"


def dm_scope(user_id: int) -> str:
    return f"dm:{user_id}"


def is_guild_scope(scope_id: str) -> bool:
    return scope_id.startswith("g:")


def scope_guild_id(scope_id: str) -> int | None:
    if is_guild_scope(scope_id):
        try:
            return int(scope_id.split(":", 1)[1])
        except (IndexError, ValueError):
            return None
    return None


# --------------------------------------------------------------------- timezone
def get_zone(name: str | None, fallback: str = "UTC") -> ZoneInfo:
    for candidate in (name, fallback, "UTC"):
        if not candidate:
            continue
        try:
            return ZoneInfo(candidate)
        except Exception:  # noqa: BLE001 - invalid zone names raise several types
            continue
    return ZoneInfo("UTC")


def ensure_aware(dt: datetime, tz: ZoneInfo) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt


def to_utc(dt: datetime) -> datetime:
    return dt.astimezone(UTC)


def now_utc() -> datetime:
    return datetime.now(tz=UTC)


def iso_utc(dt: datetime) -> str:
    """Serialize to a consistent UTC ISO-8601 string (seconds precision)."""
    return dt.astimezone(UTC).strftime(ISO_FMT)


def now_iso() -> str:
    return iso_utc(now_utc())


def parse_iso(value: str | datetime | date | None, tz: ZoneInfo) -> datetime | None:
    """Parse an ISO-ish string into an aware datetime in ``tz`` (naive input)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return ensure_aware(value, tz)
    if isinstance(value, date):
        return datetime.combine(value, time.min, tzinfo=tz)
    text = str(value).strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        from dateutil import parser as date_parser

        try:
            dt = date_parser.parse(text)
        except (ValueError, OverflowError, TypeError):
            return None
    return ensure_aware(dt, tz)


def from_iso(value: str | None) -> datetime | None:
    """Parse a stored UTC ISO timestamp into an aware datetime."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def local_str(value: str | datetime | None, tz: ZoneInfo, fmt: str = "%Y-%m-%d %H:%M") -> str:
    if value is None:
        return ""
    dt = value if isinstance(value, datetime) else from_iso(value)
    if dt is None:
        return ""
    return dt.astimezone(tz).strftime(fmt)


def local_date(value: str | datetime | None, tz: ZoneInfo) -> str:
    return local_str(value, tz, "%Y-%m-%d")


def local_day_bounds(day: date, tz: ZoneInfo) -> tuple[str, str]:
    """Return (start_iso_utc, end_iso_utc) for a local calendar day."""
    start = datetime.combine(day, time.min, tzinfo=tz)
    end = start + timedelta(days=1)
    return iso_utc(start), iso_utc(end)


def local_day_index(value: str, tz: ZoneInfo) -> str:
    """Local calendar date (YYYY-MM-DD) of a stored UTC timestamp."""
    dt = from_iso(value)
    if dt is None:
        return value[:10]
    return dt.astimezone(tz).strftime("%Y-%m-%d")


def human_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        return f"{hours}h {minutes}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h"


def start_of_local_day_utc(tz: ZoneInfo, at: datetime | None = None) -> str:
    ref = (at or now_utc()).astimezone(tz)
    start = datetime.combine(ref.date(), time.min, tzinfo=tz)
    return iso_utc(start)


def midnight_utc(tz: ZoneInfo, at: datetime | None = None) -> datetime:
    """The next local midnight in UTC (used for 'resets in N hours' messages)."""
    ref = (at or now_utc()).astimezone(tz)
    nxt = datetime.combine(ref.date() + timedelta(days=1), time.min, tzinfo=tz)
    return nxt.astimezone(UTC)
