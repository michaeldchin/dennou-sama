"""Core tool registration."""

from __future__ import annotations

from . import (
    admin,
    calendar,
    digests,
    history,
    image_gen,
    images,
    memory,
    preferences,
    reminders,
    time,
    users,
    videos,
    vision,
    web_search,
)
from .registry import Tool, ToolRegistry


def register_core_tools(registry: ToolRegistry) -> None:
    users.register(registry)
    history.register(registry)
    images.register(registry)
    image_gen.register(registry)
    videos.register(registry)
    vision.register(registry)
    web_search.register(registry)
    calendar.register(registry)
    reminders.register(registry)
    memory.register(registry)
    preferences.register(registry)
    time.register(registry)
    digests.register(registry)
    admin.register(registry)


__all__ = ["register_core_tools", "Tool", "ToolRegistry"]
