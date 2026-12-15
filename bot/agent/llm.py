"""DeepSeek client (OpenAI-compatible): retries, concurrency, usage and balance."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx
import openai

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


@dataclass(slots=True)
class BalanceInfo:
    is_available: bool
    total_balance: float | None
    currency: str | None
    raw: dict[str, Any]


class LLMClient:
    """Thin async wrapper around ``openai.AsyncOpenAI`` configured for DeepSeek."""

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self._client: openai.AsyncOpenAI | None = None
        self._semaphore = asyncio.Semaphore(max(1, int(settings.LLM_MAX_CONCURRENCY)))

    @property
    def client(self) -> openai.AsyncOpenAI:
        if self._client is None:
            self._client = openai.AsyncOpenAI(
                api_key=self.settings.DEEPSEEK_API_KEY,
                base_url=self.settings.DEEPSEEK_BASE_URL,
                max_retries=0,
                timeout=float(self.settings.LLM_TIMEOUT_SECONDS),
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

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
        """Call the model with retries. Raises ``LLMError`` on failure."""
        await self._acquire(busy_notifier)
        try:
            return await self._chat_with_retries(
                messages, tools=tools, max_tokens=max_tokens, temperature=temperature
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
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None,
        temperature: float | None,
    ) -> ChatResult:
        kwargs: dict[str, Any] = {
            "model": self.settings.DEEPSEEK_MODEL,
            "messages": messages,
            "max_tokens": max_tokens or self.settings.LLM_MAX_OUTPUT_TOKENS,
            "extra_body": {
                "thinking": {"type": "enabled" if self.settings.LLM_THINKING else "disabled"}
            },
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if temperature is not None and not self.settings.LLM_THINKING:
            kwargs["temperature"] = temperature

        last_error: Exception | None = None
        for attempt in range(3):
            started = time.monotonic()
            try:
                response = await asyncio.wait_for(
                    self.client.chat.completions.create(**kwargs),
                    timeout=float(self.settings.LLM_TIMEOUT_SECONDS),
                )
                latency_ms = int((time.monotonic() - started) * 1000)
                return self._to_result(response, latency_ms)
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

    def _to_result(self, response: Any, latency_ms: int) -> ChatResult:
        usage = getattr(response, "usage", None)
        prompt_tokens = _usage_int(usage, "prompt_tokens")
        completion_tokens = _usage_int(usage, "completion_tokens")
        cached_tokens = _usage_int(usage, "prompt_cache_hit_tokens")
        if not cached_tokens:
            cached_tokens = _usage_int(usage, "cached_tokens")
            details = getattr(usage, "prompt_tokens_details", None)
            if details is not None:
                cached_tokens = int(getattr(details, "cached_tokens", 0) or cached_tokens)
        cost = self.settings.estimate_cost_usd(prompt_tokens, cached_tokens, completion_tokens)
        return ChatResult(
            message=response.choices[0].message,
            model=getattr(response, "model", self.settings.DEEPSEEK_MODEL),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cost_usd=cost,
        )

    # --------------------------------------------------------------- balance
    async def get_balance(self) -> BalanceInfo:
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
