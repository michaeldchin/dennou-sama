"""The agent loop: prompt assembly, tool execution, usage accounting."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from ..db import repo_usage
from .dsml import extract_dsml_tool_calls, strip_dsml_markup
from .llm import LLMClient, LLMError
from .prompts import PromptBuilder
from .tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

# Tool payloads are re-sent on every later model call, so oversized results
# directly increase latency. Keep them compact and let the model narrow instead.
MAX_TOOL_RESULT_CHARS = 24_000
_TIMEOUT_ERRORS = (TimeoutError, vars(asyncio)["TimeoutError"])


@dataclass(slots=True)
class RunResult:
    text: str = ""
    tool_calls: int = 0
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    llm_seconds: float = 0.0
    tool_seconds: float = 0.0
    tool_names: list[str] = field(default_factory=list)


class AgentRunner:
    def __init__(
        self,
        llm: LLMClient,
        db: Any,
        settings: Any,
        registry: ToolRegistry,
        prompts: PromptBuilder,
    ) -> None:
        self.llm = llm
        self.db = db
        self.settings = settings
        self.registry = registry
        self.prompts = prompts

    async def run(
        self,
        ctx: Any,
        *,
        dynamic_system: str,
        request_text: str,
        conversation: list[dict[str, str]] | None = None,
        kind: str = "chat",
        busy_notifier: Any = None,
        max_output_tokens: int | None = None,
        excluded_tools: Iterable[str] | None = None,
    ) -> RunResult:
        excluded = {str(name) for name in (excluded_tools or ()) if str(name).strip()}
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.prompts.static_system},
            {"role": "system", "content": dynamic_system},
        ]
        if conversation:
            messages.extend(conversation)
        messages.append({"role": "user", "content": request_text})

        result = RunResult()
        max_iterations = max(1, int(self.settings.LLM_MAX_TOOL_ITERATIONS))
        budget_seconds = float(getattr(self.settings, "LLM_TOOL_BUDGET_SECONDS", 20.0) or 0.0)
        started = time.monotonic()
        iteration = 0
        final_retry_used = False

        while True:
            final_iteration = iteration >= max_iterations
            if (
                not final_iteration
                and iteration > 0
                and budget_seconds > 0
                and time.monotonic() - started >= budget_seconds
            ):
                logger.info(
                    "Tool budget (%.1fs) reached after %d iteration(s); forcing final answer",
                    budget_seconds,
                    iteration,
                )
                final_iteration = True
            tools = None
            if not final_iteration:
                tools = [
                    schema
                    for schema in self.registry.schemas(is_owner=ctx.is_owner)
                    if schema["function"]["name"] not in excluded
                ]
            self._shrink(messages)

            call_messages = messages
            if final_iteration:
                # Without tool schemas some models try to emit tool markup as
                # plain text; make it explicit that this pass must answer.
                call_messages = [
                    *messages,
                    {
                        "role": "system",
                        "content": (
                            "Tool calls are unavailable now. Answer the user in plain "
                            "text using only information already gathered. Do not emit "
                            "tool-call markup or DSML."
                        ),
                    },
                ]

            chat_started = time.monotonic()
            try:
                chat = await self.llm.chat(
                    call_messages,
                    tools=tools,
                    busy_notifier=busy_notifier,
                    max_tokens=max_output_tokens,
                )
            except LLMError as exc:
                result.llm_seconds += time.monotonic() - chat_started
                logger.error("LLM failure: %s", exc)
                await self._log_usage(ctx, kind, error=str(exc))
                result.error = str(exc)
                return result
            result.llm_seconds += time.monotonic() - chat_started

            message = chat.message
            raw_content = message.content or ""
            tool_calls = list(getattr(message, "tool_calls", None) or [])
            if not tool_calls:
                leaked_calls, remaining = extract_dsml_tool_calls(raw_content)
                if leaked_calls:
                    logger.warning(
                        "Recovered %d DSML tool call(s) leaked into message content",
                        len(leaked_calls),
                    )
                    tool_calls = leaked_calls
                    raw_content = remaining

            result.calls += 1
            result.prompt_tokens += chat.prompt_tokens
            result.cached_tokens += chat.cached_tokens
            result.completion_tokens += chat.completion_tokens
            result.cost_usd += chat.cost_usd
            await self._log_usage(
                ctx,
                kind,
                prompt_tokens=chat.prompt_tokens,
                cached_tokens=chat.cached_tokens,
                completion_tokens=chat.completion_tokens,
                cost_usd=chat.cost_usd,
                latency_ms=chat.latency_ms,
                tool_calls=len(tool_calls),
            )

            can_run_tools = not (final_iteration and final_retry_used)
            if tool_calls and can_run_tools:
                assistant_message: dict[str, Any] = {
                    "role": "assistant",
                    "content": raw_content.strip(),
                    "tool_calls": [tc.model_dump() for tc in tool_calls],
                }
                reasoning = getattr(message, "reasoning_content", None)
                if reasoning:
                    assistant_message["reasoning_content"] = reasoning
                messages.append(assistant_message)
                # Independent tool calls in one assistant turn can run together;
                # gather preserves the original order for the model.
                tools_started = time.monotonic()
                outputs = await asyncio.gather(
                    *(self._execute_tool(ctx, tool_call, excluded) for tool_call in tool_calls)
                )
                result.tool_seconds += time.monotonic() - tools_started
                for tool_call, tool_output in zip(tool_calls, outputs, strict=True):
                    result.tool_calls += 1
                    result.tool_names.append(tool_call.function.name)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": tool_output,
                        }
                    )
                if final_iteration:
                    final_retry_used = True
                iteration += 1
                continue

            text = strip_dsml_markup(raw_content).strip()
            if not text:
                text = "Sorry, I couldn't come up with an answer to that."
            result.text = text
            return result

    # ------------------------------------------------------------- internals
    async def _execute_tool(
        self, ctx: Any, tool_call: Any, excluded: set[str] | None = None
    ) -> str:
        name = tool_call.function.name
        if excluded and name in excluded:
            return _json({"error": f"Tool {name!r} is not available here."})
        tool = self.registry.get(name)
        if tool is None:
            return _json({"error": f"Unknown tool {name!r}."})
        if tool.owner_only and not ctx.is_owner:
            logger.warning("Non-owner %s attempted owner tool %s", ctx.requester_id, name)
            return _json({"error": "This tool is restricted to the bot owner."})

        try:
            arguments = json.loads(tool_call.function.arguments or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("arguments must be an object")
        except (json.JSONDecodeError, ValueError):
            return _json({"error": "Invalid tool arguments (expected a JSON object)."})

        configured_timeout = getattr(self.settings, "LLM_TOOL_TIMEOUT_SECONDS", 30.0) or 0.0
        tool_timeout = float(
            tool.timeout_seconds
            if getattr(tool, "timeout_seconds", None) is not None
            else configured_timeout
        )
        try:
            if tool_timeout > 0:
                value = await asyncio.wait_for(
                    tool.handler(ctx, **arguments), timeout=tool_timeout
                )
            else:
                value = await tool.handler(ctx, **arguments)
        except _TIMEOUT_ERRORS:
            logger.warning("Tool %s timed out after %.1fs", name, tool_timeout)
            return _json(
                {"error": f"Tool {name} timed out after {tool_timeout:.0f}s."}
            )
        except TypeError as exc:
            logger.warning("Tool %s bad arguments: %s", name, exc)
            return _json({"error": f"Invalid arguments for {name}: {exc}"})
        except Exception as exc:  # noqa: BLE001 - tools must never crash the loop
            logger.exception("Tool %s failed", name)
            return _json({"error": f"Tool {name} failed: {exc}"})

        payload = _json(value)
        if len(payload) > MAX_TOOL_RESULT_CHARS:
            payload = (
                payload[:MAX_TOOL_RESULT_CHARS]
                + " …[truncated by server: narrow the query or use get_digests]"
            )
        return payload

    def _estimate_tokens(self, messages: list[dict[str, Any]]) -> float:
        chars = 0
        for message in messages:
            chars += len(str(message.get("content") or ""))
        return chars / 3.5

    def _shrink(self, messages: list[dict[str, Any]]) -> None:
        """Keep the request under the configured input cap by trimming tool output."""
        cap = int(self.settings.LLM_MAX_INPUT_TOKENS_PER_REQUEST)
        if self._estimate_tokens(messages) <= cap:
            return
        for message in messages[2:-1]:
            content = message.get("content")
            if content and len(str(content)) > 1500:
                message["content"] = str(content)[:1500] + "…[truncated]"
        if self._estimate_tokens(messages) > cap and len(messages) > 3:
            # Last resort: shorten the conversation context, never the request itself.
            for message in messages[2:-1]:
                if message.get("role") in {"user", "assistant"} and message.get("content"):
                    message["content"] = str(message["content"])[:500]
        if self._estimate_tokens(messages) > cap:
            last = messages[-1]
            budget = int(cap * 3.5 * 0.6)
            last["content"] = str(last.get("content") or "")[:budget]

    async def _log_usage(
        self,
        ctx: Any,
        kind: str,
        *,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        latency_ms: int = 0,
        tool_calls: int = 0,
        error: str | None = None,
    ) -> None:
        try:
            await repo_usage.log_usage(
                self.db,
                scope_id=ctx.scope_id,
                user_id=ctx.requester_id,
                kind=kind,
                model=self.settings.DEEPSEEK_MODEL,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
                est_cost_usd=cost_usd,
                tool_calls=tool_calls,
                latency_ms=latency_ms,
                error=error,
                request_id=ctx.request_id,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Failed to write usage log")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)
