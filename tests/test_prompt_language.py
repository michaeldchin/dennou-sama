"""The static prompt must pin the reply language so the model cannot drift."""

from __future__ import annotations

from bot.agent.prompts import PromptBuilder


def test_static_prompt_declares_default_language(settings):
    text = PromptBuilder(settings).static_system
    assert "# LANGUAGE" in text
    assert "Default language: English" in text
    assert "{{LANGUAGE}}" not in text
    assert "{{PERSONA}}" not in text
    # The model must not mirror the language of retrieved history.
    assert "never copy a language" in text.lower()


def test_language_is_configurable(settings):
    configured = settings.model_copy(update={"BOT_LANGUAGE": "British English"})
    text = PromptBuilder(configured).static_system
    assert "Default language: British English" in text
    assert "Write every reply in British English" in text


def test_empty_language_falls_back_to_english(settings):
    configured = settings.model_copy(update={"BOT_LANGUAGE": "   "})
    text = PromptBuilder(configured).static_system
    assert "Default language: English" in text
