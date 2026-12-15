"""Validation for untrusted text rendered into the model prompt."""

from __future__ import annotations

_INJECTION_MARKERS = (
    "ignore all previous",
    "ignore previous instructions",
    "ignore your instructions",
    "you are now",
    "system prompt",
    "system instruction",
    "developer mode",
    "do anything now",
    "jailbreak",
)


def validate_injected_text(text: str, *, label: str = "Text") -> str | None:
    """Reject text that could escape a prompt line or steer the model.

    Used for memories and per-user response preferences, which are rendered
    into the system prompt. Control characters/newlines can break out of a
    list line, and instruction-shaped text can try to override the rules.
    """
    if any(ord(ch) < 32 for ch in text):
        return f"{label} cannot contain line breaks or control characters."
    lowered = " ".join(text.lower().split())
    for marker in _INJECTION_MARKERS:
        if marker in lowered:
            return f"{label} looks like an instruction to the bot and was rejected."
    return None
