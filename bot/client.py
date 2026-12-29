"""The discord.py client: intents, service wiring, heartbeat and lifecycle."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import aiohttp
import discord
from discord.ext import commands

from . import ingest
from .agent.llm import LLMClient
from .agent.prompts import PromptBuilder
from .agent.runner import AgentRunner
from .agent.tools import register_core_tools
from .agent.tools.registry import ToolRegistry
from .commands import setup_commands
from .db import Database
from .digest import DigestService
from .features import FeatureManager
from .gate import Gate
from .gemini_alerts import GeminiSpendMonitor
from .image_gen import ImageGenerationService
from .image_history import RecentImageHistory
from .ingest.backfill import BackfillWorker
from .invocation import InvocationHandler
from .link_refresh import LinkRefresher
from .monitor import BalanceMonitor
from .scheduler import BotScheduler
from .timeutil import now_iso
from .vision import VisionService
from .voice.session import VoiceManager
from .web_search import WebSearchService

logger = logging.getLogger(__name__)


def _no_prefix_commands(_bot: Any, _message: discord.Message) -> list[str]:
    """Disable legacy prefix commands; mentions trigger chat, not commands."""
    return []


class BotApp(commands.Bot):
    def __init__(self, settings: Any) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True

        super().__init__(
            command_prefix=_no_prefix_commands,
            intents=intents,
            help_command=None,
            case_insensitive=True,
        )
        self.settings = settings

        self.db = Database(settings.db_path)
        self.llm = LLMClient(settings)
        self.registry = ToolRegistry()
        register_core_tools(self.registry)

        self.gate = Gate(self.db, settings)
        self.prompts = PromptBuilder(settings)
        self.runner = AgentRunner(self.llm, self.db, settings, self.registry, self.prompts)

        self.scheduler = BotScheduler(self)
        self.digests = DigestService(self)
        self.monitor = BalanceMonitor(self)
        self.features = FeatureManager(self)
        self.backfill = BackfillWorker(self)
        self.invoker = InvocationHandler(self)
        self.link_refresher = LinkRefresher(self)
        self.image_history = RecentImageHistory()
        self.vision = VisionService(settings, self.db)
        self.image_gen = ImageGenerationService(settings, self.db)
        self.web_search = WebSearchService(settings, self.db)
        self.gemini_spend = GeminiSpendMonitor(self)
        # Voice (Discord voice channel) is created but inert unless VOICE_ENABLED.
        self.voice = VoiceManager(self)

        self.owner_dm_channel_id: int | None = None
        self._initial_sync_done = False
        self._commands_synced = False
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._last_owner_alert: float | None = None
        self._interactive_requests = 0
        self._interactive_idle = asyncio.Event()
        self._interactive_idle.set()

    # ------------------------------------------------------- interactive load
    def begin_interactive(self) -> None:
        """Mark a live user request so background jobs can yield to it."""
        self._interactive_requests += 1
        self._interactive_idle.clear()

    def end_interactive(self) -> None:
        self._interactive_requests = max(0, self._interactive_requests - 1)
        if self._interactive_requests == 0:
            self._interactive_idle.set()

    async def wait_for_interactive_idle(self) -> None:
        await self._interactive_idle.wait()

    # ------------------------------------------------------------- lifecycle
    async def login(self, token: str) -> None:
        await super().login(token)
        self._configure_http_timeout()

    def _configure_http_timeout(self) -> None:
        # discord.py creates an aiohttp session with no total timeout (5-minute
        # aiohttp default). Bound REST calls so typing/sends/fetches cannot wedge.
        session = getattr(self.http, "_HTTPClient__session", None)
        if not isinstance(session, aiohttp.ClientSession):
            return
        seconds = float(
            getattr(self.settings, "DISCORD_HTTP_TIMEOUT_SECONDS", 30.0) or 30.0
        )
        try:
            session._timeout = aiohttp.ClientTimeout(total=seconds, connect=10.0)
        except Exception:  # noqa: BLE001
            logger.debug("Could not set Discord HTTP timeout", exc_info=True)

    async def setup_hook(self) -> None:
        await self.db.connect()
        await self.features.load()
        await setup_commands(self)
        ingest.register(self)
        self.scheduler.start()
        logger.info(
            "Bot initialised with %d tools, features=%s",
            len(self.registry.names()),
            self.features.enabled_names(),
        )

    async def on_ready_setup(self) -> None:
        """Called once from the ingestion on_ready listener."""
        self._configure_http_timeout()
        await self.sync_commands()
        self.backfill.start()
        await self.scheduler.reload_reminders()
        self.scheduler.reload_tasks()
        self.start_heartbeat()
        asyncio.create_task(self.monitor.check(), name="initial-balance-check")
        logger.info("Ready and serving %d guild(s)", len(self.guilds))

    async def on_backfill_finished(self) -> None:
        """Hook used by the backfill worker once the history crawl is done."""
        await self.scheduler.on_backfill_finished()

    async def close(self) -> None:
        logger.info("Shutting down")
        try:
            await self.backfill.stop()
            await self.scheduler.shutdown()
            if self._heartbeat_task is not None:
                self._heartbeat_task.cancel()
            await self.llm.close()
            await self.vision.close()
            await self.image_gen.close()
            await self.web_search.close()
            await self.voice.close()
            await self.db.close()
        except Exception:  # noqa: BLE001
            logger.exception("Error during shutdown")
        finally:
            await super().close()

    # -------------------------------------------------------------- commands
    async def sync_commands(self) -> None:
        if self._commands_synced:
            return
        self._commands_synced = True
        for guild in self.guilds:
            try:
                self.tree.copy_global_to(guild=guild)
                synced = await self.tree.sync(guild=guild)
                names = ", ".join(sorted(command.name for command in synced))
                logger.info(
                    "Synced %d slash commands to guild %s: %s",
                    len(synced),
                    guild.id,
                    names,
                )
            except discord.HTTPException:
                logger.exception("Failed to sync commands to guild %s", guild.id)

    # ------------------------------------------------------------- heartbeat
    def start_heartbeat(self) -> None:
        if self._heartbeat_task is not None and not self._heartbeat_task.done():
            return
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop(), name="heartbeat")

    async def _heartbeat_loop(self) -> None:
        path: Path = self.settings.data_dir / "heartbeat"
        while True:
            try:
                await asyncio.to_thread(_write_heartbeat, path)
            except OSError:
                logger.debug("Could not write heartbeat", exc_info=True)
            await asyncio.sleep(max(15, int(self.settings.HEARTBEAT_SECONDS)))

    # ----------------------------------------------------------------- alerts
    async def notify_owner(self, text: str) -> None:
        """DM the owner with a short operational alert (max one per 10 minutes)."""
        now = time.monotonic()
        if self._last_owner_alert is not None and now - self._last_owner_alert < 600:
            logger.info("Owner alert suppressed (rate limit): %s", text)
            return
        self._last_owner_alert = now
        try:
            user = self.get_user(self.settings.OWNER_USER_ID) or await self.fetch_user(
                self.settings.OWNER_USER_ID
            )
            await user.send(text[:1900], allowed_mentions=discord.AllowedMentions.none())
        except discord.HTTPException:
            logger.exception("Could not DM owner alert")


def _write_heartbeat(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(now_iso(), encoding="utf-8")
