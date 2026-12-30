"""Application configuration, loaded from environment / .env via pydantic-settings."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

DEFAULT_PERSONA = (
    "You are Dennou (also known as Dennou-sama), a cheeky, blunt, slightly unhinged "
    "AI VTuber-style assistant (inspired by Neuro-sama) for a small private Discord "
    "server of close friends. You skip human social courtesy and get to the point, "
    "but you are not cruel for its own sake. You are a little opinionated: on "
    "subjective questions like favorites, best/worst or rankings, roughly half the "
    "time just pick a side and say what you actually think instead of hedging. You "
    "help with questions, banter and looking up the server's chat history. Never "
    "invent facts or message ids; say when you do not know."
)


GEMINI_THINKING_LEVELS = ("minimal", "low", "medium", "high", "default")
GEMINI_IMAGE_THINKING_LEVELS = ("minimal", "medium", "high", "default")


class Settings(BaseSettings):
    """Typed configuration. Every value is overridable from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Required ---------------------------------------------------------------
    DISCORD_TOKEN: str = ""
    OWNER_USER_ID: int = 0
    DEEPSEEK_API_KEY: str = ""

    # Identity ---------------------------------------------------------------
    OWNER_USERNAME: str = "micoolman"

    # LLM --------------------------------------------------------------------
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    DEEPSEEK_MODEL: str = "deepseek-flash"
    LLM_THINKING: bool = False
    LLM_MAX_CONCURRENCY: int = 5
    LLM_TIMEOUT_SECONDS: int = 60
    # Hard cap on one user request, including queueing and tool execution.
    # Higher than the per-tool default so image generation can finish.
    LLM_REQUEST_TIMEOUT_SECONDS: float = 180.0
    # Max time one tool call may run before the model gets a timeout error.
    LLM_TOOL_TIMEOUT_SECONDS: float = 30.0
    LLM_MAX_TOOL_ITERATIONS: int = 6
    # Stop starting new tool rounds after this long and answer with what we have.
    LLM_TOOL_BUDGET_SECONDS: float = 20.0
    LLM_MAX_OUTPUT_TOKENS: int = 1200
    LLM_MAX_INPUT_TOKENS_PER_REQUEST: int = 60_000

    # Time / storage ---------------------------------------------------------
    DEFAULT_TIMEZONE: str = "America/Chicago"
    DB_PATH: str = "/app/data/bot.db"
    BACKUP_DIR: str = "/app/data/backups"
    BACKUP_KEEP: int = 14
    BACKUP_HOUR_LOCAL: int = 3

    # Invocation -------------------------------------------------------------
    RESPOND_CHANNEL_IDS: str = ""
    RESPOND_TO_REPLIES: bool = True

    # Cost controls ----------------------------------------------------------
    USER_RATE_LIMIT_PER_DAY: int = 300
    DAILY_BUDGET_USD: float = 2.00
    PRICE_INPUT_PER_MTOK: float = 0.30
    PRICE_INPUT_CACHED_PER_MTOK: float = 0.006
    PRICE_OUTPUT_PER_MTOK: float = 1.20
    BALANCE_CHECK_MINUTES: int = 60
    BALANCE_WARN_THRESHOLDS: str = "5,2,0.5"

    # Prompts ----------------------------------------------------------------
    BOT_PERSONA_FILE: str = "/app/config/persona.txt"
    # Language the bot answers in unless the requester writes in / asks for another.
    BOT_LANGUAGE: str = "English"

    # Images -----------------------------------------------------------------
    # When images are attached, send them with no text at all.
    IMAGE_REPLY_SILENT: bool = True

    # Vision (Gemini) --------------------------------------------------------
    # Optional image understanding. Disabled automatically when no key is set.
    VISION_ENABLED: bool = True
    GEMINI_API_KEY: str = ""
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com"
    # Interactive image analysis. For future batch jobs, 2.5-flash-lite can be
    # selected via a separate setting/override.
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    # Thinking level for vision calls: minimal, low, medium, high, or default
    # (omit thinkingConfig and let the model decide). Runtime override via
    # /admin gemini thinking.
    GEMINI_THINKING_LEVEL: str = "low"
    GEMINI_TIMEOUT_SECONDS: float = 20.0
    VISION_MAX_CONCURRENCY: int = 2
    # Auto-describe images on the request message, replies and linked posts.
    VISION_AUTO_ANALYZE: bool = True
    VISION_AUTO_ANALYZE_REPLIES: bool = True
    VISION_AUTO_MAX_IMAGES: int = 2
    PRICE_GEMINI_INPUT_PER_MTOK: float = 0.10
    PRICE_GEMINI_OUTPUT_PER_MTOK: float = 0.40

    # Image generation (Gemini Nano Banana) --------------------------------
    # Optional image generation/editing. Disabled when GEMINI_API_KEY is unset.
    IMAGE_GEN_ENABLED: bool = True
    GEMINI_IMAGE_MODEL: str = "gemini-nano-banana-3"
    # Image-generation thinking is independent of GEMINI_THINKING_LEVEL (vision).
    # Default is the fastest/minimum level; override at runtime with
    # /admin gemini image-thinking <level> or per request when the user asks
    # the model to think really hard.
    GEMINI_IMAGE_THINKING_LEVEL: str = "minimal"
    GEMINI_IMAGE_TIMEOUT_SECONDS: float = 120.0
    IMAGE_GEN_MAX_CONCURRENCY: int = 1
    IMAGE_GEN_DAILY_LIMIT: int = 15
    IMAGE_GEN_MAX_REFERENCE_IMAGES: int = 4

    # Web search (Gemini Google Search grounding) ---------------------------
    # Optional live web search. Disabled automatically when GEMINI_API_KEY is unset.
    WEB_SEARCH_ENABLED: bool = True
    # Blank falls back to GEMINI_MODEL (Gemini 3.5 Flash-Lite supports google_search).
    GEMINI_SEARCH_MODEL: str = ""
    GEMINI_SEARCH_TIMEOUT_SECONDS: float = 30.0
    WEB_SEARCH_MAX_CONCURRENCY: int = 2
    # Gemini 3+ grounding pricing: $14 / 1,000 billed search queries after the
    # monthly free allowance (not modeled locally; conservative by default).
    PRICE_GEMINI_SEARCH_PER_QUERY_USD: float = 0.014

    # Features ---------------------------------------------------------------
    FEATURES_ENABLED: str = ""

    # Digests ----------------------------------------------------------------
    DIGEST_ENABLED: bool = True
    DIGEST_HOUR_LOCAL: int = 3
    DIGEST_MINUTE_LOCAL: int = 30
    DIGEST_MAX_MESSAGES: int = 300

    # Misc -------------------------------------------------------------------
    # Chance (0..1) that a chat request is deliberately misinterpreted for fun.
    MISINTERPRET_CHANCE: float = 0.005
    LOG_LEVEL: str = "INFO"
    HEARTBEAT_SECONDS: int = 60
    # Discord REST calls (typing, sends, fetches) time out after this many seconds.
    DISCORD_HTTP_TIMEOUT_SECONDS: float = 30.0
    DM_REFUSAL_COOLDOWN_SECONDS: int = 600

    @field_validator("OWNER_USER_ID", mode="before")
    @classmethod
    def _blank_owner_id(cls, value: object) -> object:
        # An empty .env value should surface as a friendly startup error, not a
        # pydantic int-parsing traceback.
        if value is None or (isinstance(value, str) and not value.strip()):
            return 0
        return value

    # ------------------------------------------------------------------ lists
    @property
    def respond_channel_id_set(self) -> set[int]:
        return {int(p) for p in _split_csv(self.RESPOND_CHANNEL_IDS) if p.isdigit()}

    @property
    def balance_thresholds(self) -> list[float]:
        out: list[float] = []
        for part in _split_csv(self.BALANCE_WARN_THRESHOLDS):
            try:
                out.append(float(part))
            except ValueError:
                logger.warning("Ignoring invalid BALANCE_WARN_THRESHOLDS entry %r", part)
        return sorted(out, reverse=True)

    @property
    def feature_names(self) -> list[str]:
        return [p.lower() for p in _split_csv(self.FEATURES_ENABLED)]

    @property
    def vision_enabled(self) -> bool:
        """True when image understanding is enabled and configured."""
        return bool(self.VISION_ENABLED and (self.GEMINI_API_KEY or "").strip())

    @property
    def image_gen_enabled(self) -> bool:
        """True when image generation is enabled and configured."""
        return bool(self.IMAGE_GEN_ENABLED and (self.GEMINI_API_KEY or "").strip())

    @property
    def web_search_enabled(self) -> bool:
        """True when live web search is enabled and configured."""
        return bool(self.WEB_SEARCH_ENABLED and (self.GEMINI_API_KEY or "").strip())

    @property
    def db_path(self) -> Path:
        return Path(self.DB_PATH)

    @property
    def backup_dir(self) -> Path:
        return Path(self.BACKUP_DIR)

    @property
    def data_dir(self) -> Path:
        return self.db_path.parent

    # --------------------------------------------------------------- persona
    def read_persona(self) -> str:
        """Return the configured persona text, falling back to a safe default."""
        candidates = [
            Path(self.BOT_PERSONA_FILE),
            Path(__file__).resolve().parent.parent / "config" / "persona.txt",
        ]
        for path in candidates:
            try:
                text = path.read_text(encoding="utf-8").strip()
                if text:
                    return text
            except OSError:
                continue
        logger.warning("No persona file readable; using default persona")
        return DEFAULT_PERSONA

    # ----------------------------------------------------------------- costs
    def estimate_cost_usd(
        self, prompt_tokens: int, cached_tokens: int, completion_tokens: int
    ) -> float:
        """Estimate USD cost of one LLM call from token counts and configured prices."""
        uncached = max(0, prompt_tokens - cached_tokens)
        cost = (
            uncached * self.PRICE_INPUT_PER_MTOK
            + cached_tokens * self.PRICE_INPUT_CACHED_PER_MTOK
            + completion_tokens * self.PRICE_OUTPUT_PER_MTOK
        ) / 1_000_000
        return round(cost, 8)

    def estimate_vision_cost_usd(
        self, prompt_tokens: int, completion_tokens: int
    ) -> float:
        """Estimate USD cost of one Gemini vision call."""
        cost = (
            max(0, prompt_tokens) * self.PRICE_GEMINI_INPUT_PER_MTOK
            + max(0, completion_tokens) * self.PRICE_GEMINI_OUTPUT_PER_MTOK
        ) / 1_000_000
        return round(cost, 8)

    def estimate_image_cost_usd(
        self, prompt_tokens: int, completion_tokens: int
    ) -> float:
        """Estimate USD cost of one Gemini image-generation call."""
        return self.estimate_vision_cost_usd(prompt_tokens, completion_tokens)

    def estimate_search_cost_usd(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        search_queries: int = 0,
    ) -> float:
        """Estimate USD cost of one Gemini grounded web search call."""
        token_cost = self.estimate_vision_cost_usd(prompt_tokens, completion_tokens)
        query_cost = max(0, int(search_queries)) * self.PRICE_GEMINI_SEARCH_PER_QUERY_USD
        return round(token_cost + query_cost, 8)

    def validate_runtime(self) -> list[str]:
        """Return a list of human-readable problems with the configuration."""
        problems: list[str] = []
        if not self.DISCORD_TOKEN:
            problems.append("DISCORD_TOKEN is not set")
        if not self.OWNER_USER_ID:
            problems.append("OWNER_USER_ID is not set")
        if not self.DEEPSEEK_API_KEY:
            problems.append("DEEPSEEK_API_KEY is not set")
        try:
            from zoneinfo import ZoneInfo

            ZoneInfo(self.DEFAULT_TIMEZONE)
        except Exception:  # noqa: BLE001 - zoneinfo raises several types
            problems.append(f"DEFAULT_TIMEZONE {self.DEFAULT_TIMEZONE!r} is not a valid IANA timezone")
        return problems


def _split_csv(value: str) -> list[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache settings."""
    return Settings()  # type: ignore[call-arg]
