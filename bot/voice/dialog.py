"""Voice conversation state machine and audio utterance assembly.

Both pieces are pure logic (no Discord, no I/O) so they can be unit tested:

* :class:`UtteranceAssembler` turns per-speaker 48 kHz stereo PCM frames from
  the Discord voice receiver into finished utterances using silence detection.
* :class:`ConversationDirector` decides when the bot should speak: it wakes on
  a name, keeps following the conversation for a while, and goes quiet again
  when the conversation dies or when it is talking too much.
"""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from .wake import detect_wake_word

_IDLE = "idle"
_ENGAGED = "engaged"

# Discord voice: 48 kHz, 16-bit signed, stereo.
SAMPLE_RATE = 48_000
CHANNELS = 2
SAMPLE_WIDTH = 2
BYTES_PER_SECOND = SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH

_QUESTION_OPENERS = frozenset(
    {
        "what", "who", "whom", "whose", "when", "where", "why", "how", "which",
        "do", "does", "did", "is", "are", "was", "were", "am",
        "can", "could", "will", "would", "should", "shall",
        "have", "has", "had", "anyone", "anybody",
        "isn", "aren", "wasn", "weren", "don", "doesn", "didn",
        "couldn", "won", "wouldn", "shouldn", "hasn", "haven",
    }
)
_QUESTION_PREFIXES = (
    "何", "なに", "いつ", "どこ", "だれ", "誰", "どう", "なぜ", "なんで",
    "什么", "怎么", "为什么", "哪", "谁",
)
_QUESTION_ENDINGS = ("か", "吗", "呢", "嘛")
_CONTRACTION_RE = re.compile(r"'(?:s|re|ve|ll|d|m|t)$")


def looks_like_question(text: str) -> bool:
    """Cheap heuristic for "should the bot answer this?" in a live conversation."""
    stripped = (text or "").strip()
    if not stripped:
        return False
    if "?" in stripped or "？" in stripped:
        return True
    lowered = unicodedata.normalize("NFKC", stripped).lower()
    first = re.split(r"[\s,.;:…!]+", lowered, maxsplit=1)[0]
    first = _CONTRACTION_RE.sub("", first)
    if first in _QUESTION_OPENERS:
        return True
    if any(lowered.startswith(prefix) for prefix in _QUESTION_PREFIXES):
        return True
    return lowered.endswith(_QUESTION_ENDINGS)


@dataclass(slots=True)
class Utterance:
    """One finished spoken utterance, after speech recognition."""

    speaker_id: int
    speaker_name: str
    text: str
    started_at: float
    ended_at: float


@dataclass(slots=True)
class VoiceDecision:
    """Whether the bot should answer, and why (reasons are logged)."""

    reply: bool
    reason: str
    text: str = ""
    wake_only: bool = False
    wake_phrase: str | None = None


class ConversationDirector:
    """Wake word -> ENGAGED -> idle timeout -> wake word again.

    Rules while ENGAGED (in order):

    * a wake word always answers and re-arms the follow-up budget;
    * a question answers;
    * a direct continuation right after the bot spoke answers (the bot is "in
      the thread"), capped at ``max_followup_replies`` in a row;
    * everything else is side chatter and is ignored;
    * ``required`` silence ends the conversation: a non-wake utterance that
      arrives after the idle window is ignored and the bot goes back to IDLE.
    """

    def __init__(
        self,
        *,
        wake_words: Iterable[str],
        engaged_idle_seconds: float = 90.0,
        max_replies_per_minute: int = 4,
        max_followup_replies: int = 2,
        followup_window_seconds: float = 20.0,
    ) -> None:
        self._wake_words = [str(word) for word in (wake_words or ()) if str(word).strip()]
        self._engaged_idle = float(engaged_idle_seconds)
        self._max_per_minute = max(1, int(max_replies_per_minute))
        self._max_followups = max(0, int(max_followup_replies))
        self._followup_window = float(followup_window_seconds)
        self.state = _IDLE
        self.last_activity: float | None = None
        self.last_bot_reply_at: float | None = None
        self._reply_times: deque[float] = deque()
        self._followup_replies = 0

    # ------------------------------------------------------------- state
    @property
    def engaged(self) -> bool:
        return self.state == _ENGAGED

    def reset(self) -> None:
        self.state = _IDLE
        self.last_activity = None
        self.last_bot_reply_at = None
        self._reply_times.clear()
        self._followup_replies = 0

    def _prune(self, now: float) -> None:
        while self._reply_times and now - self._reply_times[0] > 60.0:
            self._reply_times.popleft()

    def replies_in_last_minute(self, now: float) -> int:
        self._prune(now)
        return len(self._reply_times)

    def expire(self, now: float) -> bool:
        """End an ENGAGED conversation that has gone quiet. True if it expired."""
        if self.state != _ENGAGED:
            return False
        if self.last_activity is None or now - self.last_activity <= self._engaged_idle:
            return False
        self.state = _IDLE
        self._followup_replies = 0
        return True

    # ---------------------------------------------------------- decisions
    def consider(self, utterance: Utterance) -> VoiceDecision:
        now = float(utterance.ended_at)
        started = float(utterance.started_at)
        text = (utterance.text or "").strip()

        phrase, remainder = detect_wake_word(text, self._wake_words)
        if phrase:
            self.state = _ENGAGED
            self.last_activity = now
            self._followup_replies = 0
            self._prune(now)
            if len(self._reply_times) >= self._max_per_minute:
                return VoiceDecision(False, "rate_limit")
            rest = remainder.strip()
            return VoiceDecision(
                True, "wake", text=rest, wake_only=not rest, wake_phrase=phrase
            )

        if self.state != _ENGAGED:
            return VoiceDecision(False, "idle")

        # The conversation died before this utterance started.
        if self.last_activity is not None and started - self.last_activity > self._engaged_idle:
            self.state = _IDLE
            self._followup_replies = 0
            return VoiceDecision(False, "idle_timeout")

        self.last_activity = now
        self._prune(now)
        if len(self._reply_times) >= self._max_per_minute:
            return VoiceDecision(False, "rate_limit")

        if not text:
            return VoiceDecision(False, "empty")

        if looks_like_question(text):
            self._followup_replies = 0
            return VoiceDecision(True, "question", text=text)

        bot_spoke_recently = (
            self.last_bot_reply_at is not None
            and 0.0 <= started - self.last_bot_reply_at <= self._followup_window
        )
        if bot_spoke_recently:
            if self._followup_replies >= self._max_followups:
                return VoiceDecision(False, "followup_cap")
            return VoiceDecision(True, "followup", text=text)

        return VoiceDecision(False, "chatter")

    def note_bot_reply(self, now: float, decision: VoiceDecision | None = None) -> None:
        self._reply_times.append(float(now))
        self.last_bot_reply_at = float(now)
        self.last_activity = float(now)
        reason = getattr(decision, "reason", "")
        if reason == "followup":
            self._followup_replies += 1
        elif reason in {"wake", "question"}:
            self._followup_replies = 0


@dataclass(slots=True)
class AssembledUtterance:
    """PCM captured for one speaker between speech start and endpoint silence."""

    speaker_id: int
    pcm: bytes
    started_at: float
    ended_at: float
    seconds: float


@dataclass(slots=True)
class _SpeakerBuffer:
    pcm: bytearray
    started_at: float
    last_audio_at: float


class UtteranceAssembler:
    """Buffer per-speaker PCM and cut utterances on silence.

    The Discord receiver delivers ~20 ms frames per speaker, keyed by user id.
    A speaker's buffer starts when they begin talking and is emitted after
    ``endpoint_silence_seconds`` of no audio (or at ``max_seconds`` for a
    monologue). Utterances shorter than ``min_seconds`` are dropped.
    """

    def __init__(
        self,
        *,
        endpoint_silence_seconds: float = 1.2,
        min_seconds: float = 0.4,
        max_seconds: float = 30.0,
    ) -> None:
        self._endpoint = max(0.1, float(endpoint_silence_seconds))
        self._min_seconds = max(0.0, float(min_seconds))
        self._max_seconds = max(self._endpoint, float(max_seconds))
        self._buffers: dict[int, _SpeakerBuffer] = {}

    @property
    def max_bytes(self) -> int:
        return int(self._max_seconds * BYTES_PER_SECOND)

    def feed(self, speaker_id: int, pcm: bytes, now: float) -> bool:
        """Add PCM for one speaker. Returns True when a new utterance started."""
        if not pcm:
            return False
        buffer = self._buffers.get(speaker_id)
        started = buffer is None
        if buffer is None:
            buffer = _SpeakerBuffer(pcm=bytearray(), started_at=now, last_audio_at=now)
            self._buffers[speaker_id] = buffer
        buffer.pcm.extend(pcm)
        buffer.last_audio_at = now
        return started

    def speaking(self, now: float) -> bool:
        """True when any speaker is mid-utterance (within the endpoint window)."""
        return any(
            now - buffer.last_audio_at < self._endpoint
            for buffer in self._buffers.values()
        )

    def collect(self, now: float) -> list[AssembledUtterance]:
        """Return utterances that ended by silence or reached the length cap."""
        ready: list[AssembledUtterance] = []
        for speaker_id in list(self._buffers):
            buffer = self._buffers[speaker_id]
            duration = len(buffer.pcm) / BYTES_PER_SECOND
            silent_for = now - buffer.last_audio_at
            ended = silent_for >= self._endpoint or duration >= self._max_seconds
            if not ended:
                continue
            del self._buffers[speaker_id]
            if duration < self._min_seconds:
                continue
            ready.append(
                AssembledUtterance(
                    speaker_id=speaker_id,
                    pcm=bytes(buffer.pcm[: self.max_bytes]),
                    started_at=buffer.started_at,
                    ended_at=buffer.last_audio_at,
                    seconds=min(duration, self._max_seconds),
                )
            )
        return ready

    def clear(self) -> None:
        self._buffers.clear()
