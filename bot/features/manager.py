"""Feature extension points (section 24.0 of the plan).

The core build ships no optional features. Features live in
``bot/features/<name>/__init__.py`` with a ``register(feature_ctx)`` function and
can add tools, scheduler jobs, slash commands, ingest hooks, migrations and
dynamic-prompt snippets without touching core code.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..agent.tools.registry import Tool, ToolRegistry, object_schema, string
from ..db import repo_settings

logger = logging.getLogger(__name__)

FEATURES_DIR = Path(__file__).parent


@dataclass
class FeatureContext:
    name: str
    bot: Any
    db: Any
    settings: Any
    registry: ToolRegistry
    scheduler: Any = None
    commands: list[Any] = field(default_factory=list)
    ingest_hooks: list[Callable[[dict[str, Any]], Awaitable[None] | None]] = field(
        default_factory=list
    )
    prompt_snippets: list[str] = field(default_factory=list)

    def add_ingest_hook(self, hook: Callable[[dict[str, Any]], Awaitable[None] | None]) -> None:
        self.ingest_hooks.append(hook)

    def add_prompt_snippet(self, snippet: str) -> None:
        self.prompt_snippets.append(snippet)

    def add_command(self, command: Any) -> None:
        self.commands.append(command)


class FeatureManager:
    def __init__(self, bot: Any) -> None:
        self.bot = bot
        self.db = bot.db
        self.settings = bot.settings
        self.registry: ToolRegistry = bot.registry
        self._features: dict[str, FeatureContext] = {}
        self._register_generic_tools()

    # ------------------------------------------------------------------- load
    async def load(self) -> None:
        for name in self.settings.feature_names:
            name = name.strip().lower()
            if not name or name in self._features:
                continue
            module_path = FEATURES_DIR / name
            if not module_path.is_dir():
                logger.error("Feature %r is enabled but %s does not exist", name, module_path)
                continue
            try:
                await self._apply_migrations(name)
                module = importlib.import_module(f"{__package__}.{name}")
                ctx = FeatureContext(
                    name=name,
                    bot=self.bot,
                    db=self.db,
                    settings=self.settings,
                    registry=self.registry,
                    scheduler=self.bot.scheduler,
                )
                result = module.register(ctx)
                if hasattr(result, "__await__"):
                    await result  # type: ignore[misc]
                self._features[name] = ctx
                logger.info("Loaded feature %r with %d tools", name, len(ctx.commands))
            except Exception:  # noqa: BLE001 - a broken feature must not kill the bot
                logger.exception("Failed to load feature %r", name)

    async def _apply_migrations(self, name: str) -> None:
        migrations = sorted((FEATURES_DIR / name / "migrations").glob("*.sql"))
        for sql_file in migrations:
            version = f"feature:{name}:{sql_file.name}"
            if await self.db.is_migration_applied(version):
                continue
            await self.db.apply_sql_file(sql_file, version=version)
            logger.info("Applied feature migration %s", version)

    # ----------------------------------------------------------------- access
    def enabled_names(self) -> list[str]:
        return sorted(self._features)

    def is_enabled(self, name: str) -> bool:
        return name.lower() in self._features

    def commands(self) -> list[Any]:
        out: list[Any] = []
        for feature in self._features.values():
            out.extend(feature.commands)
        return out

    async def run_ingest_hooks(self, row: dict[str, Any]) -> None:
        for feature in self._features.values():
            for hook in feature.ingest_hooks:
                try:
                    result = hook(row)
                    if hasattr(result, "__await__"):
                        await result  # type: ignore[misc]
                except Exception:  # noqa: BLE001
                    logger.exception("Ingest hook failed in feature %r", feature.name)

    def prompt_snippets(self) -> list[str]:
        out: list[str] = []
        for feature in self._features.values():
            out.extend(feature.prompt_snippets)
        return out

    # ------------------------------------------------------- generic settings
    async def configure(self, scope_id: str, feature: str, key: str, value: str) -> None:
        await repo_settings.kv_set(self.db, f"{scope_id}:{feature}:{key}", value)

    async def settings_for(self, scope_id: str, feature: str) -> dict[str, str]:
        prefix = f"{scope_id}:{feature}:"
        rows = await self.db.fetchall(
            "SELECT key, value FROM kv_settings WHERE key LIKE ? ORDER BY key",
            (prefix + "%",),
        )
        return {row["key"][len(prefix):]: row["value"] for row in rows}

    # ------------------------------------------------------------ generic tools
    def _register_generic_tools(self) -> None:
        manager = self

        async def feature_configure(ctx: Any, feature: str, key: str, value: str) -> dict[str, Any]:
            feature = feature.strip().lower()
            if not manager.is_enabled(feature):
                return {
                    "error": f"Feature {feature!r} is not enabled.",
                    "enabled_features": manager.enabled_names(),
                }
            await manager.configure(ctx.scope_id, feature, key, value)
            return {"ok": True, "feature": feature, "key": key, "value": value}

        async def feature_settings(ctx: Any, feature: str) -> dict[str, Any]:
            feature = feature.strip().lower()
            if not manager.is_enabled(feature):
                return {
                    "error": f"Feature {feature!r} is not enabled.",
                    "enabled_features": manager.enabled_names(),
                }
            return {
                "feature": feature,
                "settings": await manager.settings_for(ctx.scope_id, feature),
            }

        self.registry.register(
            Tool(
                name="feature_configure",
                description=(
                    "Owner-only: set a per-scope setting for an enabled optional feature "
                    f"(stored as <scope>:<feature>:<key>). Enabled now: "
                    f"{', '.join(self.settings.feature_names) or 'none'}."
                ),
                parameters=object_schema(
                    {
                        "feature": string("Feature name."),
                        "key": string("Setting key, e.g. channel_id."),
                        "value": string("Setting value (stored as text)."),
                    },
                    required=["feature", "key", "value"],
                ),
                handler=feature_configure,
                owner_only=True,
            )
        )
        self.registry.register(
            Tool(
                name="feature_settings",
                description="Owner-only: view the per-scope settings of an enabled feature.",
                parameters=object_schema(
                    {"feature": string("Feature name.")}, required=["feature"]
                ),
                handler=feature_settings,
                owner_only=True,
            )
        )
