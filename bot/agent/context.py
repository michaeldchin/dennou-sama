"""Server-built context handed to every LLM tool (the LLM never chooses scope)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from ..timeutil import now_utc


@dataclass(slots=True)
class ToolContext:
    """Trusted context for one request.

    ``scope_id``, ``requester_id`` and ``is_owner`` are set by the bot from the
    Discord event, never from model input.
    """

    db: Any
    settings: Any
    scope_id: str
    guild_id: int | None
    channel_id: int | None
    requester_id: int
    is_owner: bool
    tz: ZoneInfo
    display_name: str
    username: str
    bot: Any = None
    request_id: str | None = None
    # Discord message id of the request that triggered this run, when known.
    message_id: int | None = None
    # If the request is a Discord reply, the message it is replying to.
    reply_to_message_id: int | None = None
    # Original request text (after mention cleanup), for tools like image generation.
    request_text: str | None = None
    # Files staged by tools (filename, bytes); sent with the final reply.
    pending_files: list[tuple[str, bytes]] = field(default_factory=list)

    def now(self) -> datetime:
        return now_utc().astimezone(self.tz)

    def now_iso(self) -> str:
        return self.now().isoformat(timespec="seconds")
