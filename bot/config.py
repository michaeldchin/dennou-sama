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
LLM_PROVIDERS = ("deepseek", "gemini")


def normalize_thinking_level(value: str | None) -> str:
    """Return a valid thinking level, falling back to ``default`` (omit)."""
    level = str(value or "").strip().lower()
    return level if level in GEMINI_THINKING_LEVELS else "default"


def normalize_provider(value: str | None) -> str:
    """Return a supported chat provider name (defaults to deepseek)."""
    provider = str(value or "").strip().lower()
    return provider if provider in LLM_PROVIDERS else "deepseek"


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
    # Main chat provider: "deepseek" or "gemini". Can be swapped at runtime
    # with /admin model (stored in kv_settings as llm_provider).
    LLM_PROVIDER: str = "deepseek"
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    DEEPSEEK_MODEL: str = "deepseek-flash"
    LLM_THINKING: bool = False
    LLM_MAX_CONCURRENCY: int = 5
    LLM_TIMEOUT_SECONDS: int = 60
    # Hard cap on one user request, including queueing and tool execution.
    LLM_REQUEST_TIMEOUT_SECONDS: float = 90.0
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
    # Gemini model used when the main chat provider is swapped to Gemini.
    GEMINI_CHAT_MODEL: str = "gemini-3.5-flash-lite"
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

    # Features ---------------------------------------------------------------
    FEATURES_ENABLED: str = ""

    # Digests ----------------------------------------------------------------
    DIGEST_ENABLED: bool = True
    DIGEST_HOUR_LOCAL: int = 3
    DIGEST_MINUTE_LOCAL: int = 30
    DIGEST_MAX_MESSAGES: int = 300

    # Misc -------------------------------------------------------------------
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

    def estimate_gemini_cost_usd(
        self, prompt_tokens: int, completion_tokens: int
    ) -> float:
        """Estimate USD cost of one Gemini call (vision or chat)."""
        cost = (
            max(0, prompt_tokens) * self.PRICE_GEMINI_INPUT_PER_MTOK
            + max(0, completion_tokens) * self.PRICE_GEMINI_OUTPUT_PER_MTOK
        ) / 1_000_000
        return round(cost, 8)

    def estimate_vision_cost_usd(
        self, prompt_tokens: int, completion_tokens: int
    ) -> float:
        """Estimate USD cost of one Gemini vision call."""
        return self.estimate_gemini_cost_usd(prompt_tokens, completion_tokens)

    @property
    def gemini_openai_base_url(self) -> str:
        """Gemini OpenAI-compatible chat endpoint derived from GEMINI_BASE_URL."""
        return self.GEMINI_BASE_URL.rstrip("/") + "/v1beta/openai/"

    def validate_runtime(self) -> list[str]:
        """Return a list of human-readable problems with the configuration."""
        problems: list[str] = []
        if not self.DISCORD_TOKEN:
            problems.append("DISCORD_TOKEN is not set")
        if not self.OWNER_USER_ID:
            problems.append("OWNER_USER_ID is not set")
        provider = normalize_provider(self.LLM_PROVIDER)
        if provider == "gemini":
            if not self.DEEPSEEK_API_KEY:
                logger.warning(
                    "DEEPSEEK_API_KEY is not set; cannot swap back to DeepSeek"
                )
            if not self.GEMINI_API_KEY:
                problems.append("GEMINI_API_KEY is not set for LLM_PROVIDER=gemini")
        else:
            if not self.DEEPSEEK_API_KEY:
                problems.append("DEEPSEEK_API_KEY is not set")
            if not self.GEMINI_API_KEY:
                logger.warning(
                    "GEMINI_API_KEY is not set; Gemini vision/chat swap is disabled"
                )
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
