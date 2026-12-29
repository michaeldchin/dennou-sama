"""Conversation state machine and utterance assembly."""

from __future__ import annotations

import pytest
from bot.voice.dialog import (
    ConversationDirector,
    Utterance,
    UtteranceAssembler,
    looks_like_question,
)

WAKE = ["dennou", "denno", "でんのう"]


def make_director(**kwargs: object) -> ConversationDirector:
    defaults: dict[str, object] = {
        "wake_words": WAKE,
        "engaged_idle_seconds": 90.0,
        "max_replies_per_minute": 4,
        "max_followup_replies": 2,
        "followup_window_seconds": 20.0,
    }
    defaults.update(kwargs)
    return ConversationDirector(**defaults)  # type: ignore[arg-type]


def utter(text: str, at: float, *, speaker: int = 1, name: str = "Bob") -> Utterance:
    return Utterance(
        speaker_id=speaker,
        speaker_name=name,
        text=text,
        started_at=at - 0.8,
        ended_at=at,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("what time is it", True),
        ("is it raining?", True),
        ("how's it going", True),
        ("does anyone know the answer", True),
        ("今日の天気は？", True),
        ("なんでそうなるの", True),
        ("tell me a joke", False),
        ("i like turtles", False),
        ("hello", False),
        ("", False),
    ],
)
def test_looks_like_question(text: str, expected: bool) -> None:
    assert looks_like_question(text) is expected


def test_idle_ignores_chatter() -> None:
    director = make_director()
    decision = director.consider(utter("what's the weather?", 100.0))
    assert decision.reply is False
    assert decision.reason == "idle"
    assert director.engaged is False


def test_wake_word_engages_and_answers() -> None:
    director = make_director()
    decision = director.consider(utter("Dennou, what's up?", 100.0))
    assert decision.reply is True
    assert decision.reason == "wake"
    assert decision.text == "what's up?"
    assert decision.wake_only is False
    assert director.engaged is True


def test_wake_word_alone_asks_for_the_request() -> None:
    director = make_director()
    decision = director.consider(utter("Dennou?", 100.0))
    assert decision.reply is True
    assert decision.wake_only is True
    assert decision.text == ""
    assert director.engaged is True


def test_engaged_question_is_answered() -> None:
    director = make_director()
    director.consider(utter("Dennou, hi", 100.0))
    decision = director.consider(utter("what time is it?", 110.0))
    assert decision.reply is True
    assert decision.reason == "question"
    assert decision.text == "what time is it?"


def test_engaged_side_chatter_is_skipped() -> None:
    director = make_director()
    director.consider(utter("Dennou, hi", 100.0))
    decision = director.consider(utter("I really like pizza", 110.0))
    assert decision.reply is False
    assert decision.reason == "chatter"


def test_followups_after_a_reply_are_capped() -> None:
    director = make_director(max_followup_replies=2)
    first = director.consider(utter("Dennou, hi", 100.0))
    director.note_bot_reply(100.0, first)

    second = director.consider(utter("that's cool", 105.0))
    assert second.reply is True
    assert second.reason == "followup"
    director.note_bot_reply(105.0, second)

    third = director.consider(utter("yep", 109.0))
    assert third.reply is True
    assert third.reason == "followup"
    director.note_bot_reply(109.0, third)

    fourth = director.consider(utter("mmhm", 113.0))
    assert fourth.reply is False
    assert fourth.reason == "followup_cap"


def test_question_resets_the_followup_budget() -> None:
    director = make_director(max_followup_replies=1)
    first = director.consider(utter("Dennou, hi", 100.0))
    director.note_bot_reply(100.0, first)
    followup = director.consider(utter("ok", 104.0))
    assert followup.reply is True
    director.note_bot_reply(104.0, followup)

    question = director.consider(utter("what do you mean?", 108.0))
    assert question.reply is True
    assert question.reason == "question"
    director.note_bot_reply(108.0, question)

    # A fresh question re-armed the follow-up budget.
    again = director.consider(utter("alright", 112.0))
    assert again.reply is True
    assert again.reason == "followup"


def test_idle_timeout_requires_the_wake_word_again() -> None:
    director = make_director(engaged_idle_seconds=90.0)
    director.consider(utter("Dennou, hi", 100.0))
    assert director.engaged is True

    decision = director.consider(utter("what time is it?", 200.0))
    assert decision.reply is False
    assert decision.reason == "idle_timeout"
    assert director.engaged is False

    # And it still answers once the name comes back.
    again = director.consider(utter("Dennou, what time is it?", 201.0))
    assert again.reply is True
    assert again.reason == "wake"


def test_rate_limit_caps_replies_per_minute() -> None:
    director = make_director(max_replies_per_minute=2)
    first = director.consider(utter("Dennou, hi", 100.0))
    assert first.reply is True
    director.note_bot_reply(100.0, first)
    second = director.consider(utter("what time is it?", 105.0))
    assert second.reply is True
    director.note_bot_reply(105.0, second)

    third = director.consider(utter("and today?", 110.0))
    assert third.reply is False
    assert third.reason == "rate_limit"

    # After a minute the window clears.
    later = director.consider(utter("and today?", 190.0))
    assert later.reply is True


def test_expire_reports_when_the_conversation_died() -> None:
    director = make_director(engaged_idle_seconds=90.0)
    director.consider(utter("Dennou, hi", 100.0))
    assert director.expire(150.0) is False
    assert director.expire(191.0) is True
    assert director.engaged is False
    assert director.expire(200.0) is False  # already idle


# --------------------------------------------------------------- audio assembly
FRAME = b"\x00\x00\x01\x00" * 960  # 20 ms of 48 kHz stereo s16le


def test_assembler_cuts_an_utterance_on_silence() -> None:
    assembler = UtteranceAssembler(
        endpoint_silence_seconds=1.0, min_seconds=0.2, max_seconds=30.0
    )
    started = [assembler.feed(7, FRAME, t * 0.02) for t in range(25)]
    assert started[0] is True
    assert all(flag is False for flag in started[1:])

    assert assembler.collect(0.5 + 0.5) == []  # only 0.5 s of silence so far
    ready = assembler.collect(0.5 + 1.0)
    assert len(ready) == 1
    item = ready[0]
    assert item.speaker_id == 7
    assert item.pcm == FRAME * 25
    assert item.seconds == pytest.approx(0.5, abs=0.01)


def test_assembler_drops_too_short_blips() -> None:
    assembler = UtteranceAssembler(
        endpoint_silence_seconds=0.5, min_seconds=0.5, max_seconds=30.0
    )
    assert assembler.feed(7, FRAME, 0.0) is True
    assert assembler.collect(2.0) == []


def test_assembler_splits_a_monologue_at_the_max_length() -> None:
    assembler = UtteranceAssembler(
        endpoint_silence_seconds=0.5, min_seconds=0.1, max_seconds=1.0
    )
    now = 0.0
    for _ in range(60):  # 1.2 s of continuous speech
        assembler.feed(7, FRAME, now)
        now += 0.02
    ready = assembler.collect(now)
    assert len(ready) == 1
    assert ready[0].seconds == pytest.approx(1.0, abs=0.01)

    # The next frame starts a fresh utterance.
    assert assembler.feed(7, FRAME, now + 0.01) is True


def test_assembler_tracks_speaking_state() -> None:
    assembler = UtteranceAssembler(endpoint_silence_seconds=1.0, min_seconds=0.1)
    assert assembler.speaking(0.0) is False
    assembler.feed(7, FRAME, 5.0)
    assert assembler.speaking(5.5) is True
    assert assembler.speaking(6.5) is False
