"""Gemini Google Search web search: client, service, tool and prompt wiring."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from bot.agent.prompts import PromptBuilder
from bot.agent.tools import web_search as web_search_tools
from bot.gemini_alerts import GeminiSpendMonitor
from bot.web_search import (
    WebSearchClient,
    WebSearchError,
    WebSearchResult,
    WebSearchService,
)


class _FakeSearchClient:
    enabled = True
    model = "gemini-3.5-flash-lite"

    def __init__(self, result: WebSearchResult | None = None) -> None:
        self.result = result or WebSearchResult(
            answer="Python 3.14 shipped on 7 October 2025.",
            sources=[{"title": "python.org", "url": "https://www.python.org/downloads/"}],
            queries=["latest python version"],
            search_queries=1,
            model="gemini-3.5-flash-lite",
            prompt_tokens=20,
            completion_tokens=30,
            latency_ms=5,
            cost_usd=0.01401,
        )
        self.calls: list[str] = []

    async def search(self, query: str) -> WebSearchResult:
        self.calls.append(query)
        return self.result


class _Channel:
    def __init__(self, channel_id: int = 200) -> None:
        self.id = channel_id
        self.sent: list[tuple[str, dict]] = []

    async def send(self, content: str, **kwargs) -> None:
        self.sent.append((content, kwargs))


def test_web_search_defaults_and_cost_estimator(settings):
    assert settings.WEB_SEARCH_ENABLED is True
    assert settings.GEMINI_SEARCH_MODEL == ""
    assert settings.PRICE_GEMINI_SEARCH_PER_QUERY_USD == 0.014
    assert settings.web_search_enabled is False  # no GEMINI_API_KEY in fixture

    enabled = settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    assert enabled.web_search_enabled is True
    # 100 in * 0.10/M + 150 out * 0.40/M = 0.00007, plus 2 queries * 0.014.
    assert enabled.estimate_search_cost_usd(100, 150, 2) == pytest.approx(0.02807)


@pytest.mark.asyncio
async def test_web_search_client_builds_interactions_request_and_parses_response(settings):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "id": "v1_search",
                "status": "completed",
                "model": "gemini-3.5-flash-lite",
                "steps": [
                    {
                        "type": "thought",
                        "summary": [{"type": "text", "text": "Need to search."}],
                    },
                    {
                        "type": "google_search_call",
                        "arguments": {
                            "queries": [
                                "latest python version",
                                "python 3.14 release date",
                            ]
                        },
                    },
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": "Python 3.14 was released on 7 October 2025.",
                                "annotations": [
                                    {
                                        "type": "url_citation",
                                        "url": "https://www.python.org/downloads/",
                                        "title": "python.org",
                                        "start_index": 0,
                                        "end_index": 12,
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://www.python.org/downloads/",
                                        "title": "duplicate",
                                    },
                                ],
                            }
                        ],
                    },
                ],
                "usage": {
                    "total_input_tokens": 100,
                    "total_output_tokens": 120,
                    "total_thought_tokens": 30,
                },
            },
        )

    search_settings = settings.model_copy(
        update={"GEMINI_API_KEY": "test-gemini-key"}
    )
    client = WebSearchClient(search_settings)
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await client.search("latest python version")
    finally:
        await client.close()

    assert captured["url"] == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert captured["headers"]["x-goog-api-key"] == "test-gemini-key"
    assert captured["headers"]["api-revision"] == "2026-05-20"
    body = captured["body"]
    assert body["model"] == "gemini-3.5-flash-lite"
    assert body["tools"] == [{"type": "google_search"}]
    assert "Research query: latest python version" in body["input"]

    assert result.answer == "Python 3.14 was released on 7 October 2025."
    assert result.sources == [
        {"title": "python.org", "url": "https://www.python.org/downloads/"}
    ]
    assert result.queries == ["latest python version", "python 3.14 release date"]
    assert result.search_queries == 2
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 150
    assert result.cost_usd == pytest.approx(0.02807)


@pytest.mark.asyncio
async def test_web_search_client_parses_generate_content_fallback(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Grounded fallback answer."}]
                        },
                        "groundingMetadata": {
                            "webSearchQueries": ["fallback query"],
                            "groundingChunks": [
                                {
                                    "web": {
                                        "uri": "https://example.com/page",
                                        "title": "Example",
                                    }
                                }
                            ],
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 7,
                    "candidatesTokenCount": 3,
                },
            },
        )

    client = WebSearchClient(
        settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    )
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await client.search("fallback")
    finally:
        await client.close()

    assert result.answer == "Grounded fallback answer."
    assert result.sources == [{"title": "Example", "url": "https://example.com/page"}]
    assert result.search_queries == 1
    assert result.prompt_tokens == 7
    assert result.completion_tokens == 3


@pytest.mark.asyncio
async def test_web_search_client_reports_unconfigured_and_api_errors(settings):
    unconfigured = WebSearchClient(settings)
    assert unconfigured.enabled is False
    with pytest.raises(WebSearchError, match="not configured"):
        await unconfigured.search("anything")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "bad search request"}})

    client = WebSearchClient(
        settings.model_copy(update={"GEMINI_API_KEY": "test-key"})
    )
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(WebSearchError, match="bad search request"):
            await client.search("bad")
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_web_search_service_logs_usage_as_web_search(db, settings):
    service = WebSearchService(settings, db, client=_FakeSearchClient())

    result = await service.search(
        query="latest python version",
        scope_id="g:100",
        user_id=2,
        request_id="req-search",
    )

    assert result.answer.startswith("Python 3.14")
    rows = await db.fetchall("SELECT * FROM usage_log WHERE kind = 'web_search'")
    assert len(rows) == 1
    row = rows[0]
    assert row["scope_id"] == "g:100"
    assert row["user_id"] == 2
    assert row["model"] == "gemini-3.5-flash-lite"
    assert row["prompt_tokens"] == 20
    assert row["completion_tokens"] == 30
    assert row["est_cost_usd"] == pytest.approx(0.01401)
    assert row["request_id"] == "req-search"
    assert row["error"] is None


@pytest.mark.asyncio
async def test_web_search_tool_returns_notes_but_leaves_reply_to_deepseek(ctx, settings):
    fake = _FakeSearchClient()
    service = WebSearchService(settings, ctx.db, client=fake)
    ctx.bot = SimpleNamespace(
        web_search=service,
        gemini_spend=None,
        get_channel=lambda _cid: None,
        fetch_channel=None,
    )

    result = await web_search_tools.web_search(ctx, query="latest python version")

    assert result["ok"] is True
    assert result["answer"].startswith("Python 3.14")
    assert result["sources"] == [
        {"title": "python.org", "url": "https://www.python.org/downloads/"}
    ]
    assert "persona" in result["note"]
    assert "preferred" in result["note"]
    assert "do not paste this summary verbatim" in result["note"].lower()
    assert fake.calls == ["latest python version"]


@pytest.mark.asyncio
async def test_web_search_tool_reports_disabled(ctx, settings):
    ctx.bot = SimpleNamespace(web_search=None)
    result = await web_search_tools.web_search(ctx, query="anything")
    assert "error" in result
    assert "not configured" in result["error"]

    disabled_client = _FakeSearchClient()
    disabled_client.enabled = False
    service = WebSearchService(settings, ctx.db, client=disabled_client)
    ctx.bot = SimpleNamespace(web_search=service)
    result = await web_search_tools.web_search(ctx, query="anything")
    assert "error" in result
    assert "not configured" in result["error"]


@pytest.mark.asyncio
async def test_web_search_spend_counts_toward_gemini_alerts(ctx, settings):
    channel = _Channel()
    spend_bot = SimpleNamespace(
        db=ctx.db,
        settings=settings,
        get_channel=lambda channel_id: channel if channel_id == 200 else None,
        fetch_channel=None,
    )
    monitor = GeminiSpendMonitor(spend_bot)
    fake = _FakeSearchClient(
        WebSearchResult(
            answer="Expensive search result.",
            sources=[{"title": "example.com", "url": "https://example.com"}],
            queries=["expensive"],
            search_queries=1,
            model="gemini-3.5-flash-lite",
            cost_usd=1.05,
        )
    )
    service = WebSearchService(settings, ctx.db, client=fake)
    ctx.bot = SimpleNamespace(
        web_search=service,
        gemini_spend=monitor,
        get_channel=lambda channel_id: channel if channel_id == 200 else None,
        fetch_channel=None,
    )

    result = await web_search_tools.web_search(ctx, query="expensive")

    assert result["ok"] is True
    assert len(channel.sent) == 1
    assert "$1" in channel.sent[0][0]


def test_deepseek_prompt_mentions_web_search_and_persona_rewrite(settings):
    prompt = PromptBuilder(settings).static_system
    assert "web_search" in prompt
    assert "no live internet access" not in prompt
    assert "final reply yourself in your persona" in prompt
    assert "Do not copy the research notes verbatim" in prompt
