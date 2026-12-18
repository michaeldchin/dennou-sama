"""LLM client: DeepSeek or Gemini via the OpenAI-compatible SDK.

Supports retries, concurrency, provider swapping (``/admin model``), usage
accounting and the DeepSeek balance endpoint.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx
import openai

from ..config import normalize_provider, normalize_thinking_level
from ..db import repo_settings

logger = logging.getLogger(__name__)

BUSY_NOTICE_AFTER_SECONDS = 8.0
_TIMEOUT_ERRORS = (TimeoutError, vars(asyncio)["TimeoutError"])


class LLMError(RuntimeError):
    """Raised when the model cannot produce a response."""


@dataclass(slots=True)
class ChatResult:
    message: Any
    model: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    latency_ms: int
    cost_usd: float
    provider: str = "deepseek"


@dataclass(slots=True)
class BalanceInfo:
    is_available: bool
    total_balance: float | None
    currency: str | None
    raw: dict[str, Any]


class LLMClient:
    """Thin async wrapper around ``openai.AsyncOpenAI`` for DeepSeek or Gemini."""

    def __init__(self, settings: Any, db: Any = None) -> None:
        self.settings = settings
        self.db = db
        self._clients: dict[str, openai.AsyncOpenAI] = {}
        self._semaphore = asyncio.Semaphore(max(1, int(settings.LLM_MAX_CONCURRENCY)))
        self.last_provider = normalize_provider(
            getattr(settings, "LLM_PROVIDER", "deepseek")
        )
        self.last_model = self.model_for(self.last_provider)

    def model_for(self, provider: str) -> str:
        """Return the configured model id for a chat provider."""
        if normalize_provider(provider) == "gemini":
            return str(
                getattr(self.settings, "GEMINI_CHAT_MODEL", "")
                or getattr(self.settings, "GEMINI_MODEL", "")
                or "gemini-3.5-flash-lite"
            )
        return str(self.settings.DEEPSEEK_MODEL)

    @property
    def client(self) -> openai.AsyncOpenAI:
        """DeepSeek client (kept for callers that expect the legacy property)."""
        return self._client_for("deepseek")

    def _client_for(self, provider: str) -> openai.AsyncOpenAI:
        provider = normalize_provider(provider)
        client = self._clients.get(provider)
        if client is not None:
            return client
        if provider == "gemini":
            api_key = str(getattr(self.settings, "GEMINI_API_KEY", "") or "").strip()
            if not api_key:
                raise LLMError(
                    "GEMINI_API_KEY is not set; cannot use the Gemini chat provider."
                )
            base_url = getattr(self.settings, "gemini_openai_base_url", None) or (
                str(self.settings.GEMINI_BASE_URL).rstrip("/") + "/v1beta/openai/"
            )
            client = openai.AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                max_retries=0,
                timeout=float(self.settings.LLM_TIMEOUT_SECONDS),
            )
        else:
            client = openai.AsyncOpenAI(
                api_key=self.settings.DEEPSEEK_API_KEY,
                base_url=self.settings.DEEPSEEK_BASE_URL,
                max_retries=0,
                timeout=float(self.settings.LLM_TIMEOUT_SECONDS),
            )
        self._clients[provider] = client
        return client

    async def close(self) -> None:
        for client in self._clients.values():
            try:
                await client.close()
            except Exception:  # noqa: BLE001 - best-effort shutdown
                logger.debug("Error closing LLM client", exc_info=True)
        self._clients.clear()

    # -------------------------------------------------------------- provider
    async def _stored_provider(self) -> str | None:
        if self.db is None:
            return None
        try:
            return await repo_settings.get_llm_provider(self.db)
        except Exception:  # noqa: BLE001 - fall back to config
            logger.debug("Could not read llm_provider override", exc_info=True)
            return None

    async def current_provider(self) -> str:
        """Active chat provider: runtime override, then config."""
        stored = await self._stored_provider()
        provider = normalize_provider(
            stored or getattr(self.settings, "LLM_PROVIDER", "deepseek")
        )
        if provider == "gemini" and not str(
            getattr(self.settings, "GEMINI_API_KEY", "") or ""
        ).strip():
            raise LLMError(
                "Gemini chat provider is selected but GEMINI_API_KEY is not set. "
                "Switch back with /admin model deepseek."
            )
        return provider

    async def current_model(self) -> str:
        return self.model_for(await self.current_provider())

    async def provider_status(self) -> dict[str, Any]:
        stored = await self._stored_provider()
        configured = normalize_provider(
            getattr(self.settings, "LLM_PROVIDER", "deepseek")
        )
        provider = normalize_provider(stored or configured)
        return {
            "provider": provider,
            "model": self.model_for(provider),
            "source": "runtime" if stored else "config",
            "override": stored,
            "configured_provider": configured,
            "deepseek_key_set": bool(
                str(getattr(self.settings, "DEEPSEEK_API_KEY", "") or "").strip()
            ),
            "gemini_key_set": bool(
                str(getattr(self.settings, "GEMINI_API_KEY", "") or "").strip()
            ),
        }

    async def _gemini_thinking_level(self) -> str:
        stored = None
        if self.db is not None:
            try:
                stored = await repo_settings.get_gemini_thinking_level(self.db)
            except Exception:  # noqa: BLE001 - fall back to config
                stored = None
        return normalize_thinking_level(
            stored or getattr(self.settings, "GEMINI_THINKING_LEVEL", "low")
        )

    # ------------------------------------------------------------------ chat
    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        busy_notifier: Any = None,
    ) -> ChatResult:
        """Call the active model with retries. Raises ``LLMError`` on failure."""
        provider = await self.current_provider()
        model = self.model_for(provider)
        self.last_provider = provider
        self.last_model = model
        await self._acquire(busy_notifier)
        try:
            return await self._chat_with_retries(
                messages,
                provider=provider,
                model=model,
                tools=tools,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        finally:
            self._semaphore.release()

    async def _acquire(self, notifier: Any) -> None:
        started = time.monotonic()
        try:
            await asyncio.wait_for(
                self._semaphore.acquire(), timeout=BUSY_NOTICE_AFTER_SECONDS
            )
        except _TIMEOUT_ERRORS:
            if notifier is not None:
                try:
                    await notifier()
                except Exception:  # noqa: BLE001
                    logger.exception("busy notifier failed")
            await self._semaphore.acquire()
        waited = time.monotonic() - started
        if waited >= 1.0:
            logger.info("LLM slot acquired after %.1fs queue wait", waited)

    async def _chat_with_retries(
        self,
        messages: list[dict[str, Any]],
        *,
        provider: str,
        model: str,
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None,
        temperature: float | None,
    ) -> ChatResult:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens or self.settings.LLM_MAX_OUTPUT_TOKENS,
        }
        if provider == "gemini":
            level = await self._gemini_thinking_level()
            if level != "default":
                kwargs["reasoning_effort"] = level
            if temperature is not None:
                kwargs["temperature"] = temperature
        else:
            kwargs["extra_body"] = {
                "thinking": {
                    "type": "enabled" if self.settings.LLM_THINKING else "disabled"
                }
            }
            if temperature is not None and not self.settings.LLM_THINKING:
                kwargs["temperature"] = temperature
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        client = self._client_for(provider)
        last_error: Exception | None = None
        for attempt in range(3):
            started = time.monotonic()
            try:
                response = await asyncio.wait_for(
                    client.chat.completions.create(**kwargs),
                    timeout=float(self.settings.LLM_TIMEOUT_SECONDS),
                )
                latency_ms = int((time.monotonic() - started) * 1000)
                return self._to_result(response, latency_ms, provider)
            except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError, TimeoutError) as exc:
                last_error = exc
            except openai.APIStatusError as exc:
                if exc.status_code >= 500:
                    last_error = exc
                else:
                    raise LLMError(f"API error {exc.status_code}: {exc.message}") from exc
            except openai.OpenAIError as exc:
                raise LLMError(str(exc)) from exc

            if attempt < 2:
                delay = 2**attempt
                logger.warning("LLM call failed (%s); retrying in %ss", last_error, delay)
                await asyncio.sleep(delay)

        raise LLMError(f"LLM unavailable after retries: {last_error}")

    def _to_result(self, response: Any, latency_ms: int, provider: str) -> ChatResult:
        usage = getattr(response, "usage", None)
        prompt_tokens = _usage_int(usage, "prompt_tokens")
        completion_tokens = _usage_int(usage, "completion_tokens")
        cached_tokens = _usage_int(usage, "prompt_cache_hit_tokens")
        if not cached_tokens:
            cached_tokens = _usage_int(usage, "cached_tokens")
            details = getattr(usage, "prompt_tokens_details", None)
            if details is not None:
                cached_tokens = int(getattr(details, "cached_tokens", 0) or cached_tokens)
        if provider == "gemini":
            cost = self.settings.estimate_gemini_cost_usd(prompt_tokens, completion_tokens)
        else:
            cost = self.settings.estimate_cost_usd(
                prompt_tokens, cached_tokens, completion_tokens
            )
        return ChatResult(
            message=response.choices[0].message,
            model=getattr(response, "model", None) or self.model_for(provider),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cost_usd=cost,
            provider=provider,
        )

    # --------------------------------------------------------------- balance
    async def get_balance(self) -> BalanceInfo:
        if not str(getattr(self.settings, "DEEPSEEK_API_KEY", "") or "").strip():
            raise LLMError("DEEPSEEK_API_KEY is not set; cannot check DeepSeek balance.")
        url = self.settings.DEEPSEEK_BASE_URL.rstrip("/") + "/user/balance"
        headers = {"Authorization": f"Bearer {self.settings.DEEPSEEK_API_KEY}"}
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()
        infos = data.get("balance_infos") or []
        total: float | None = None
        currency: str | None = None
        for info in infos:
            try:
                value = float(info.get("total_balance", "0"))
            except (TypeError, ValueError):
                continue
            if total is None or value > total:
                total = value
                currency = info.get("currency")
        return BalanceInfo(
            is_available=bool(data.get("is_available", True)),
            total_balance=total,
            currency=currency,
            raw=data,
        )


def _usage_int(usage: Any, name: str) -> int:
    if usage is None:
        return 0
    value = getattr(usage, name, None)
    if value is None:
        extra = getattr(usage, "model_extra", None) or {}
        value = extra.get(name)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0
