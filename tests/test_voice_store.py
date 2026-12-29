"""Voice transcript persistence (migration 009 + repo_voice)."""

from __future__ import annotations

from typing import Any

from bot.db import repo_voice


async def test_voice_transcript_roundtrip(db: Any) -> None:
    await repo_voice.record_utterance(
        db,
        scope_id="g:100",
        channel_id=555,
        session_id="sess-1",
        speaker_id=2,
        speaker_display="Bob",
        text="hello there",
        replied=True,
    )
    await repo_voice.record_utterance(
        db,
        scope_id="g:200",
        channel_id=556,
        session_id="sess-2",
        speaker_id=3,
        speaker_display="Alice",
        text="other scope",
    )

    rows = await repo_voice.recent_utterances(db, "g:100", limit=10)
    assert len(rows) == 1
    row = rows[0]
    assert row["text"] == "hello there"
    assert row["session_id"] == "sess-1"
    assert row["channel_id"] == 555
    assert row["speaker_id"] == 2
    assert row["speaker_display"] == "Bob"
    assert row["replied"] == 1

    await repo_voice.mark_replied(db, "g:100", int(row["id"]))
    again = await repo_voice.recent_utterances(db, "g:100", limit=10)
    assert again[0]["replied"] == 1

    session_rows = await repo_voice.session_utterances(db, "sess-1")
    assert [entry["text"] for entry in session_rows] == ["hello there"]
