"""Voice-channel transcript persistence (speech recognition output)."""

from __future__ import annotations

from typing import Any

from ..timeutil import now_iso


async def record_utterance(
    ex: Any,
    *,
    scope_id: str,
    channel_id: int,
    session_id: str,
    speaker_id: int,
    speaker_display: str | None,
    text: str,
    replied: bool = False,
    created_at: str | None = None,
) -> None:
    """Store one recognized voice utterance."""
    await ex.execute(
        """INSERT INTO voice_transcripts
             (scope_id, channel_id, session_id, speaker_id, speaker_display,
              text, created_at, replied)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            scope_id,
            int(channel_id),
            session_id,
            int(speaker_id),
            speaker_display,
            text,
            created_at or now_iso(),
            1 if replied else 0,
        ),
    )


async def mark_replied(ex: Any, scope_id: str, transcript_id: int) -> None:
    await ex.execute(
        "UPDATE voice_transcripts SET replied = 1 WHERE id = ? AND scope_id = ?",
        (int(transcript_id), scope_id),
    )


async def recent_utterances(ex: Any, scope_id: str, limit: int = 50) -> list[Any]:
    """Most recent utterances for one scope, newest first."""
    return await ex.fetchall(
        """SELECT * FROM voice_transcripts
           WHERE scope_id = ?
           ORDER BY created_at DESC, id DESC
           LIMIT ?""",
        (scope_id, int(limit)),
    )


async def session_utterances(ex: Any, session_id: str, limit: int = 100) -> list[Any]:
    return await ex.fetchall(
        """SELECT * FROM voice_transcripts
           WHERE session_id = ?
           ORDER BY created_at ASC, id ASC
           LIMIT ?""",
        (session_id, int(limit)),
    )
