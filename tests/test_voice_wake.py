"""Wake-word matching on speech-recognition transcripts."""

from __future__ import annotations

import pytest
from bot.voice.wake import detect_wake_word, normalize_text

WAKE = ["dennou", "dennou sama", "dennou-sama", "denno", "でんのう", "電脳"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Dennou, what's the weather?", "dennou whats the weather"),
        ("  HEY   Dennou-Sama!! ", "hey dennou sama"),
        ("でんのう、元気？", "でんのう 元気"),
        ("", ""),
    ],
)
def test_normalize_text(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


def test_wake_word_at_start_strips_the_name() -> None:
    phrase, rest = detect_wake_word("Dennou, what's the weather?", WAKE)
    assert phrase == "dennou"
    assert rest == "what's the weather?"


def test_wake_word_in_the_middle_is_removed() -> None:
    phrase, rest = detect_wake_word("Hey Dennou what's up", WAKE)
    assert phrase is not None
    assert rest == "Hey what's up"


def test_wake_word_at_end_is_removed_with_trailing_punctuation() -> None:
    phrase, rest = detect_wake_word("what's the weather, dennou?", WAKE)
    assert phrase == "dennou"
    assert rest == "what's the weather"


def test_wake_word_alone_has_empty_remainder() -> None:
    phrase, rest = detect_wake_word("Dennou?", WAKE)
    assert phrase == "dennou"
    assert rest == ""


def test_hyphenated_and_glued_honorific_forms_match() -> None:
    assert detect_wake_word("dennou-sama explain", WAKE)[0] is not None
    assert detect_wake_word("dennousama explain", WAKE)[0] is not None
    assert detect_wake_word("Dennow, are you there", WAKE)[0] == "dennou"


def test_japanese_wake_word_matches() -> None:
    phrase, rest = detect_wake_word("でんのう 今日の天気", WAKE)
    assert phrase == "でんのう"
    assert rest == "今日の天気"


def test_unrelated_words_do_not_wake() -> None:
    assert detect_wake_word("the denominator is zero", WAKE)[0] is None
    assert detect_wake_word("I need a new denim jacket", WAKE)[0] is None
    assert detect_wake_word("", WAKE) == (None, "")


def test_no_wake_words_configured_never_matches() -> None:
    phrase, rest = detect_wake_word("dennou hello", [])
    assert phrase is None
    assert rest == "dennou hello"
