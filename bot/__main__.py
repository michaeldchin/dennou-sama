"""Entrypoint: ``python -m bot``."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys

from .client import BotApp
from .config import get_settings
from .logging_setup import configure_logging

logger = logging.getLogger(__name__)


async def _run() -> None:
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)

    problems = settings.validate_runtime()
    if problems:
        for problem in problems:
            logger.error("Configuration error: %s", problem)
        sys.exit(2)

    bot = BotApp(settings)
    loop = asyncio.get_running_loop()

    def _request_shutdown() -> None:
        logger.info("Shutdown signal received")
        asyncio.create_task(bot.close())

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _request_shutdown)
        except NotImplementedError:  # pragma: no cover - Windows
            pass

    async with bot:
        await bot.start(settings.DISCORD_TOKEN)


def main() -> None:
    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass
    finally:
        logging.shutdown()


if __name__ == "__main__":
    main()
