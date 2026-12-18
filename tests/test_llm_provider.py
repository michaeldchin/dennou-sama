"""Main chat provider swapping between DeepSeek and Gemini."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from bot.agent.llm import LLMClient, LLMError
from bot.agent.tools import admin as admin_tools
from bot.db import repo_settings


def _response(model: str, content: str = "ok") -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=None, reasoning_content=None)
    usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=20,
        prompt_cache_hit_tokens=0,
        cached_tokens=0,
        prompt_tokens_details=None,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)], usage=usage, model=model
    )


class _FakeCompletions:
    def __init__(self, response: SimpleNamespace) -> None:
        self.response = response
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class _FakeOpenAI:
    def __init__(self, response: SimpleNamespace) -> None:
        self.completions = _FakeCompletions(response)
        self.chat = SimpleNamespace(completions=self.completions)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_llm_client_swaps_provider_and_passes_gemini_reasoning(ctx, settings):
    vision_settings = settings.model_copy(
        update={
            "GEMINI_API_KEY": "gemini-test-key",
            "GEMINI_CHAT_MODEL": "gemini-3.5-flash-lite",
            "GEMINI_THINKING_LEVEL": "medium",
        }
    )
    llm = LLMClient(vision_settings, ctx.db)
    deepseek = _FakeOpenAI(_response("deepseek-flash"))
    gemini = _FakeOpenAI(_response("gemini-3.5-flash-lite"))
    llm._clients = {"deepseek": deepseek, "gemini": gemini}

    tools = [
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "ping",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    first = await llm.chat([{"role": "user", "content": "hi"}], tools=tools)
    assert first.provider == "deepseek"
    assert first.model == "deepseek-flash"
    ds_call = deepseek.completions.calls[0]
    assert ds_call["model"] == "deepseek-flash"
    assert ds_call["extra_body"]["thinking"]["type"] == "disabled"
    assert "reasoning_effort" not in ds_call
    assert ds_call["tools"] == tools
    assert first.cost_usd == vision_settings.estimate_cost_usd(100, 0, 20)

    async with ctx.db.atomic() as tx:
        await repo_settings.set_llm_provider(tx, "gemini")
    status = await llm.provider_status()
    assert status["provider"] == "gemini"
    assert status["source"] == "runtime"
    assert status["gemini_key_set"] is True

    second = await llm.chat([{"role": "user", "content": "hi"}], tools=tools)
    assert second.provider == "gemini"
    assert second.model == "gemini-3.5-flash-lite"
    gm_call = gemini.completions.calls[0]
    assert gm_call["model"] == "gemini-3.5-flash-lite"
    assert gm_call["reasoning_effort"] == "medium"
    assert "extra_body" not in gm_call
    assert gm_call["tools"] == tools
    assert second.cost_usd == vision_settings.estimate_gemini_cost_usd(100, 20)


@pytest.mark.asyncio
async def test_gemini_provider_without_key_raises_clear_error(ctx, settings):
    no_key = settings.model_copy(update={"GEMINI_API_KEY": ""})
    llm = LLMClient(no_key, ctx.db)
    async with ctx.db.atomic() as tx:
        await repo_settings.set_llm_provider(tx, "gemini")

    with pytest.raises(LLMError) as excinfo:
        await llm.chat([{"role": "user", "content": "hi"}])
    assert "GEMINI_API_KEY" in str(excinfo.value)


@pytest.mark.asyncio
async def test_admin_chat_provider_tool_swaps_and_resets(ctx, settings):
    with_key = settings.model_copy(update={"GEMINI_API_KEY": "gemini-test-key"})
    llm = LLMClient(with_key, ctx.db)
    ctx.settings = with_key
    ctx.bot = SimpleNamespace(llm=llm, settings=with_key)

    shown = await admin_tools.admin_set_chat_provider(ctx, "show")
    assert shown["ok"] is True
    assert shown["provider"] == "deepseek"
    assert shown["source"] == "config"

    changed = await admin_tools.admin_set_chat_provider(ctx, "gemini")
    assert changed == {
        "ok": True,
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
        "source": "runtime",
    }
    assert (await llm.provider_status())["provider"] == "gemini"

    invalid = await admin_tools.admin_set_chat_provider(ctx, "nope")
    assert "error" in invalid

    reset = await admin_tools.admin_set_chat_provider(ctx, "reset")
    assert reset["ok"] is True
    assert reset["provider"] == "deepseek"
    assert reset["source"] == "config"


@pytest.mark.asyncio
async def test_admin_chat_provider_rejects_gemini_without_key(ctx, settings):
    no_key = settings.model_copy(update={"GEMINI_API_KEY": ""})
    llm = LLMClient(no_key, ctx.db)
    ctx.bot = SimpleNamespace(llm=llm, settings=no_key)
    result = await admin_tools.admin_set_chat_provider(ctx, "gemini")
    assert "GEMINI_API_KEY" in result["error"]
