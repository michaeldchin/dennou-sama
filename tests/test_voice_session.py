"""Voice session behaviour that does not need a live Discord connection."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import discord
from bot.voice.dialog import VoiceDecision
from bot.voice.session import VoiceSession

FRAME = b"\x00\x00\x01\x00" * 960  # 20 ms of 48 kHz stereo s16le


class _FakeSpeech:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def transcribe(self, audio: bytes, **_: Any) -> Any:
        self.calls.append("transcribe")
        raise AssertionError("transcribe should not be reached")

    async def synthesize(self, text: str, **_: Any) -> bytes:
        self.calls.append("synthesize")
        raise AssertionError("synthesize should not be reached")


class _FakeDb:
    """Enough of the Database for repo_settings lookups (defaults = not silenced)."""

    async def scalar(self, sql: str, params: Any = ()) -> Any:
        return None

    async def fetchone(self, sql: str, params: Any = ()) -> Any:
        return None

    async def fetchall(self, sql: str, params: Any = ()) -> Any:
        return []

    async def execute(self, sql: str, params: Any = ()) -> None:
        return None


class _AllowGate:
    def __init__(self) -> None:
        self.calls = 0

    async def check_guild_request(self, *, user_id: int) -> Any:
        self.calls += 1
        return SimpleNamespace(allowed=True, reason="ok", message="")


def _make_session(settings: Any) -> VoiceSession:
    bot = SimpleNamespace(
        settings=settings,
        db=_FakeDb(),
        gate=_AllowGate(),
        runner=None,
        prompts=None,
        features=None,
        user=None,
    )
    manager = SimpleNamespace(bot=bot, speech=_FakeSpeech(), detach=None)
    guild = SimpleNamespace(id=100, name="server")
    channel = SimpleNamespace(id=555, name="voice", guild=guild, members=[])
    return VoiceSession(manager, channel)  # type: ignore[arg-type]


async def test_speech_during_the_hold_cancels_the_reply(settings: Any) -> None:
    session = _make_session(
        settings.model_copy(update={"VOICE_REPLY_HOLD_SECONDS": 0.15})
    )
    task = asyncio.create_task(
        session._reply(
            ctx=SimpleNamespace(),
            member=SimpleNamespace(id=2),
            display="Bob",
            decision=VoiceDecision(True, "wake", text="what time is it"),
            text="what time is it?",
        )
    )
    await asyncio.sleep(0.05)
    # A human starts talking during the hold window.
    session._on_pcm(7, FRAME)
    await task

    assert session.replies == 0
    assert session.stats["answered"] == 0
    # gate/agent/TTS were never reached
    assert session.bot.gate.calls == 0
    assert session.manager.speech.calls == []
    # the utterance is still remembered for following turns
    assert session._transcript[-1] == ("Bob", "what time is it?")


async def test_wake_only_reply_records_a_bot_turn(settings: Any) -> None:
    session = _make_session(
        settings.model_copy(
            update={"VOICE_REPLY_HOLD_SECONDS": 0.05, "VOICE_WAKE_ONLY_REPLY": "Yeah?"}
        )
    )
    # A wake-only decision skips the agent entirely; without a voice client the
    # TTS step bails out cleanly, but the decision bookkeeping still runs.
    await session._reply(
        ctx=SimpleNamespace(),
        member=SimpleNamespace(id=2),
        display="Bob",
        decision=VoiceDecision(True, "wake", text="", wake_only=True),
        text="Dennou?",
    )
    assert session.replies == 1
    assert session.bot.gate.calls == 1
    assert session.director.last_bot_reply_at is not None
    assert session._transcript[-2] == ("Bob", "Dennou?")
    assert session._transcript[-1][1] == "Yeah?"


def test_on_pcm_marks_speech_start_and_stops_pending_state(settings: Any) -> None:
    session = _make_session(settings)
    assert session._speech_epoch == 0
    session._on_pcm(7, FRAME)
    assert session._speech_epoch == 1
    # Another frame of the same utterance does not re-trigger speech start.
    session._on_pcm(7, FRAME)
    assert session._speech_epoch == 1


def test_closed_session_ignores_late_audio(settings: Any) -> None:
    session = _make_session(settings)
    session._closed = True
    session._on_pcm(7, FRAME)
    assert session._speech_epoch == 0


class _FakeRunner:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    async def run(self, ctx: Any, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            text=self.reply,
            error=None,
            calls=1,
            tool_calls=0,
            prompt_tokens=1,
            completion_tokens=1,
            cached_tokens=0,
            cost_usd=0.0,
        )


def _opus_error() -> discord.opus.OpusError:
    """Build an OpusError without needing libopus loaded (its __init__ uses it)."""
    error = discord.opus.OpusError.__new__(discord.opus.OpusError)
    error.code = 4
    BaseException.__init__(error, "corrupted stream")
    return error


class _FakeDecoder:
    """Stand-in for discord.opus.Decoder: valid frames return fixed PCM."""

    def decode(self, data: Any, *, fec: bool = False) -> bytes:
        if data == b"bad":
            raise _opus_error()
        return b"\x01\x00" * 10


async def test_voice_frame_decodes_and_dispatches(settings: Any, monkeypatch: Any) -> None:
    session = _make_session(settings)
    session._loop = asyncio.get_running_loop()
    monkeypatch.setattr(discord.opus, "Decoder", lambda: _FakeDecoder())
    seen: list[tuple[int, bytes]] = []
    session._on_pcm = lambda uid, pcm: seen.append((uid, pcm))  # type: ignore[method-assign]

    data = SimpleNamespace(opus=b"good", source=SimpleNamespace(id=42))
    session._handle_voice_frame(SimpleNamespace(id=42), data, {})
    await asyncio.sleep(0)

    assert seen == [(42, b"\x01\x00" * 10)]


async def test_voice_frame_drops_corrupt_packet_without_crashing(
    settings: Any, monkeypatch: Any
) -> None:
    session = _make_session(settings)
    session._loop = asyncio.get_running_loop()
    monkeypatch.setattr(discord.opus, "Decoder", lambda: _FakeDecoder())
    seen: list[tuple[int, bytes]] = []
    session._on_pcm = lambda uid, pcm: seen.append((uid, pcm))  # type: ignore[method-assign]

    bad = SimpleNamespace(opus=b"bad", source=SimpleNamespace(id=42))
    session._handle_voice_frame(SimpleNamespace(id=42), bad, {})
    await asyncio.sleep(0)

    # A damaged frame is skipped; the receive loop keeps running.
    assert seen == []
    good = SimpleNamespace(opus=b"good", source=SimpleNamespace(id=42))
    session._handle_voice_frame(SimpleNamespace(id=42), good, {})
    await asyncio.sleep(0)
    assert len(seen) == 1


async def test_voice_frame_decrypts_dave_payload(
    settings: Any, monkeypatch: Any
) -> None:
    session = _make_session(settings)
    session._loop = asyncio.get_running_loop()
    monkeypatch.setattr(discord.opus, "Decoder", lambda: _FakeDecoder())

    class _FakeDave:
        ready = True

        def __init__(self) -> None:
            self.calls: list[tuple[int, Any, bytes]] = []

        def decrypt(self, user_id: int, media_type: Any, payload: bytes) -> bytes:
            self.calls.append((user_id, media_type, payload))
            return b"good"

    dave = _FakeDave()
    session.voice_client = SimpleNamespace(
        _connection=SimpleNamespace(dave_session=dave)
    )
    seen: list[tuple[int, bytes]] = []
    session._on_pcm = lambda uid, pcm: seen.append((uid, pcm))  # type: ignore[method-assign]

    data = SimpleNamespace(opus=b"cipher", source=SimpleNamespace(id=7))
    session._handle_voice_frame(SimpleNamespace(id=7), data, {})
    await asyncio.sleep(0)

    assert dave.calls and dave.calls[0][0] == 7
    assert dave.calls[0][2] == b"cipher"
    assert seen == [(7, b"\x01\x00" * 10)]


def test_decrypt_dave_falls_back_to_raw_on_failure(settings: Any) -> None:
    session = _make_session(settings)

    class _BrokenDave:
        ready = True

        def decrypt(self, user_id: int, media_type: Any, payload: bytes) -> bytes:
            raise RuntimeError("missing key")

    session.voice_client = SimpleNamespace(
        _connection=SimpleNamespace(dave_session=_BrokenDave())
    )
    assert session._decrypt_dave(1, b"raw-opus") == b"raw-opus"


def test_decrypt_dave_is_passthrough_when_session_not_ready(settings: Any) -> None:
    session = _make_session(settings)

    class _NotReady:
        ready = False

        def decrypt(self, *_: Any) -> bytes:  # pragma: no cover - must not run
            raise AssertionError("decrypt must not be called before ready")

    session.voice_client = SimpleNamespace(
        _connection=SimpleNamespace(dave_session=_NotReady())
    )
    assert session._decrypt_dave(1, b"raw-opus") == b"raw-opus"


async def test_voice_agent_uses_spoken_budget_and_trims_chatty_replies(settings: Any) -> None:
    session = _make_session(settings)
    session.bot.runner = _FakeRunner(
        "Here are the steps:\n- first\n- second\n- third. "
        "Then this sentence. And another one!"
    )

    async def _dynamic(ctx: Any) -> str:
        return "dynamic"

    session._build_dynamic_system = _dynamic  # type: ignore[method-assign]
    reply = await session._ask_agent(
        SimpleNamespace(), SimpleNamespace(id=2), VoiceDecision(True, "wake", text="how")
    )

    kwargs = session.bot.runner.calls[0]
    assert kwargs["kind"] == "voice"
    assert kwargs["max_output_tokens"] == settings.VOICE_MAX_OUTPUT_TOKENS
    assert kwargs["excluded_tools"] == settings.voice_excluded_tool_set

    # The chatty markdown/list reply is flattened and cut to spoken form.
    assert "\n" not in reply
    assert "- " not in reply
    assert len(reply) <= settings.VOICE_MAX_REPLY_CHARS
    assert "Then this sentence" not in reply
