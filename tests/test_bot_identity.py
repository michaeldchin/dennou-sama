"""Bot identity is Dennou / Dennou-sama, never Historian."""

from __future__ import annotations

from bot.agent.prompts import PromptBuilder
from bot.commands.general import HELP_TEXT


def test_static_prompt_and_persona_use_dennou_identity(settings):
    text = PromptBuilder(settings).static_system

    assert "Dennou-sama" in text
    assert "Dennou" in text
    assert 'You are NOT "Historian"' in text
    assert 'You are "Historian"' not in text
    assert "they mean YOU" in text
    assert "Neuro-sama" in text


def test_persona_is_opinionated_on_subjective_questions(settings):
    text = PromptBuilder(settings).static_system

    assert "opinionated" in text
    assert "favorite" in text
    assert "half the time" in text


def test_help_text_mentions_dennou_not_historian():
    assert "@Dennou-sama" in HELP_TEXT
    assert "Historian" not in HELP_TEXT
