"""Recovery and sanitization for DeepSeek DSML tool-call markup in text."""

from __future__ import annotations

import json

from bot.agent.dsml import extract_dsml_tool_calls, strip_dsml_markup

LEAKED_CALLS = (
    "<｜｜DSML｜｜ calls>\n"
    '<｜｜DSML｜｜ invoke name="search_messages">\n'
    '<｜｜DSML｜｜ parameter name="query" string="true">best girl</｜｜DSML｜｜ parameter>\n'
    '<｜｜DSML｜｜ parameter name="limit" string="false">30</｜｜DSML｜｜ parameter>\n'
    "</｜｜DSML｜｜ invoke>\n"
    '<｜｜DSML｜｜ invoke name="search_messages">\n'
    '<｜｜DSML｜｜ parameter name="query" string="true">best love live</｜｜DSML｜｜ parameter>\n'
    '<｜｜DSML｜｜ parameter name="limit" string="false">30</｜｜DSML｜｜ parameter>\n'
    "</｜｜DSML｜｜ invoke>\n"
    "</｜｜DSML｜｜ calls>"
)


def test_extracts_dsml_tool_calls_from_content():
    calls, cleaned = extract_dsml_tool_calls(LEAKED_CALLS)

    assert cleaned == ""
    assert [call.function.name for call in calls] == ["search_messages", "search_messages"]
    assert json.loads(calls[0].function.arguments) == {"query": "best girl", "limit": 30}
    assert json.loads(calls[1].function.arguments) == {
        "query": "best love live",
        "limit": 30,
    }


def test_strips_dsml_markup_but_keeps_surrounding_text():
    cleaned = strip_dsml_markup(f"Before {LEAKED_CALLS} after")

    assert "DSML" not in cleaned
    assert "Before" in cleaned
    assert "after" in cleaned


def test_plain_text_is_untouched():
    assert strip_dsml_markup("Just a normal reply.") == "Just a normal reply."
    calls, cleaned = extract_dsml_tool_calls("Just a normal reply.")
    assert calls == []
    assert cleaned == "Just a normal reply."
