"""Deliberate misinterpretation chance and prompt injection."""

from __future__ import annotations

from types import SimpleNamespace

import bot.invocation as invocation
from bot.agent.prompts import PromptBuilder
from bot.invocation import _should_misinterpret


def test_should_misinterpret_rolls_against_configured_chance(monkeypatch):
    settings = SimpleNamespace(MISINTERPRET_CHANCE=0.005)

    monkeypatch.setattr(invocation.random, "random", lambda: 0.004)
    assert _should_misinterpret(settings) is True

    monkeypatch.setattr(invocation.random, "random", lambda: 0.006)
    assert _should_misinterpret(settings) is False

    assert _should_misinterpret(SimpleNamespace(MISINTERPRET_CHANCE=0)) is False


def test_dynamic_prompt_includes_chaos_mode_only_when_triggered(ctx, settings):
    builder = PromptBuilder(settings)
    chaos = builder.build_dynamic_system(
        ctx,
        scope_label="test",
        roster=[],
        channels=[],
        memories=[],
        misinterpret=True,
    )
    assert "# CHAOS MODE" in chaos
    assert "Deliberately misinterpret" in chaos

    normal = builder.build_dynamic_system(
        ctx, scope_label="test", roster=[], channels=[], memories=[]
    )
    assert "# CHAOS MODE" not in normal
