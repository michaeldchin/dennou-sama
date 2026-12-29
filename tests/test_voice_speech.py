"""DeepSeek speech client, audio helpers and voice cost estimation."""

from __future__ import annotations

import io
import json
import wave
from typing import Any

import httpx
import pytest
from bot.config import Settings, tts_billed_chars
from bot.voice.session import speakable_text
from bot.voice.speech import (
    SpeechError,
    SpeechService,
    pcm16_mono_to_wav,
    pcm16_stereo_to_mono,
)

BASE_URL = "https://api.deepseek.com"


def _client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url=BASE_URL,
    )


# ------------------------------------------------------------ audio helpers
def test_downmix_stereo_to_mono_halves_the_bytes() -> None:
    stereo = b"\x00\x00\x01\x00" * 480  # 480 frames: left=0, right=1
    mono = pcm16_stereo_to_mono(stereo)
    assert len(mono) == 480 * 2
    assert mono == b"\x00\x00" * 480  # average of 0 and 1 rounds to 0


def test_wav_wrapper_produces_a_valid_header() -> None:
    pcm = b"\x00\x01" * 1600
    wav = pcm16_mono_to_wav(pcm, sample_rate=48_000)
    with wave.open(io.BytesIO(wav), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 48_000
        assert handle.getnframes() == 1600
        assert handle.readframes(handle.getnframes()) == pcm


def test_empty_downmix_is_empty() -> None:
    assert pcm16_stereo_to_mono(b"") == b""


# --------------------------------------------------------- cost estimation
def test_tts_billed_chars_counts_cjk_ideographs_as_two() -> None:
    assert tts_billed_chars("hello") == 5
    assert tts_billed_chars("你好") == 4
    assert tts_billed_chars("") == 0


def test_speech_cost_helpers(settings: Settings) -> None:
    assert settings.estimate_asr_cost_usd(3600.0) == pytest.approx(0.116)
    assert settings.estimate_asr_cost_usd(3.6) == pytest.approx(0.000116)
    assert settings.estimate_tts_cost_usd("hello") == pytest.approx(
        5 / 10_000 * 0.45
    )


# -------------------------------------------------------------- ASR / TTS client
async def test_transcribe_returns_text_and_logs_usage(
    db: Any, settings: Settings, ctx: Any
) -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["content_type"] = request.headers.get("content-type", "")
        seen["body"] = request.content
        return httpx.Response(
            200,
            json={"request_id": "r1", "text": "hello there", "duration_ms": 3200},
        )

    service = SpeechService(settings, db, client=_client(handler))
    result = await service.transcribe(b"RIFF0000WAVE", ctx=ctx)

    assert result.text == "hello there"
    assert result.duration_ms == 3200
    assert seen["method"] == "POST"
    assert seen["url"] == f"{BASE_URL}/v1/tools/asr"
    assert seen["auth"] == "Bearer test-key"
    assert "multipart/form-data" in seen["content_type"]
    assert b"RIFF0000WAVE" in seen["body"]

    row = await db.fetchone(
        "SELECT kind, model, user_id, scope_id, est_cost_usd, error "
        "FROM usage_log ORDER BY id DESC LIMIT 1"
    )
    assert row["kind"] == "voice_asr"
    assert row["model"] == "deepseek-asr"
    assert row["user_id"] == ctx.requester_id
    assert row["scope_id"] == ctx.scope_id
    assert row["est_cost_usd"] == pytest.approx(settings.estimate_asr_cost_usd(3.2))
    assert row["error"] is None


async def test_synthesize_sends_expected_payload(
    db: Any, settings: Settings, ctx: Any
) -> None:
    payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"{BASE_URL}/v1/tools/tts"
        payload.update(json.loads(request.content))
        return httpx.Response(200, content=b"\x00\x01" * 64)

    service = SpeechService(settings, db, client=_client(handler))
    audio = await service.synthesize("hello world", ctx=ctx)

    assert audio == b"\x00\x01" * 64
    assert payload["text"] == "hello world"
    assert payload["voice_id"] == "stella"
    assert payload["format"] == "pcm"
    assert payload["filter_markdown"] is True

    row = await db.fetchone(
        "SELECT kind, model, est_cost_usd, error FROM usage_log ORDER BY id DESC LIMIT 1"
    )
    assert row["kind"] == "voice_tts"
    assert row["model"] == "deepseek-tts:stella"
    assert row["est_cost_usd"] == pytest.approx(
        settings.estimate_tts_cost_usd("hello world")
    )
    assert row["error"] is None


async def test_transcribe_http_error_raises_and_is_logged(
    db: Any, settings: Settings, ctx: Any
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="too many requests in progress")

    service = SpeechService(settings, db, client=_client(handler))
    with pytest.raises(SpeechError, match="429"):
        await service.transcribe(b"RIFF0000WAVE", ctx=ctx)

    row = await db.fetchone(
        "SELECT kind, error FROM usage_log ORDER BY id DESC LIMIT 1"
    )
    assert row["kind"] == "voice_asr"
    assert "429" in (row["error"] or "")


async def test_synthesize_rejects_empty_text(settings: Settings) -> None:
    service = SpeechService(settings, client=_client(lambda request: httpx.Response(200)))
    with pytest.raises(SpeechError):
        await service.synthesize("   ")


async def test_transcribe_rejects_oversized_audio(settings: Settings) -> None:
    service = SpeechService(settings, client=_client(lambda request: httpx.Response(200)))
    with pytest.raises(SpeechError):
        await service.transcribe(b"\x00" * (8 * 1024 * 1024 + 1))


# ------------------------------------------------------------ spoken replies
def test_speakable_text_strips_citations_links_and_markdown() -> None:
    raw = "**Sure!** See [[msg:123]] and https://example.com/x — _cool_."
    cleaned = speakable_text(raw)
    assert "[[msg:123]]" not in cleaned
    assert "https://" not in cleaned
    assert "*" not in cleaned
    assert "a link" in cleaned


def test_speakable_text_truncates_at_a_sentence_boundary() -> None:
    raw = "This is one. " + "word " * 200
    cleaned = speakable_text(raw, max_chars=40)
    assert len(cleaned) <= 41
    assert cleaned.endswith((".", "…"))


def test_speakable_text_flattens_lists_into_sentences() -> None:
    raw = "Try these:\n- ask Bob\n- check #general\n- search the web"
    cleaned = speakable_text(raw, max_sentences=5)
    assert "\n" not in cleaned
    assert "- " not in cleaned
    assert "ask Bob" in cleaned
    # Markdown punctuation is dropped too, so "#general" is spoken as "general".
    assert "check general" in cleaned

    # With the default two-sentence cap the tail of the list is dropped.
    capped = speakable_text(raw)
    assert "search the web" not in capped


def test_speakable_text_strips_emoji_and_extra_sentences() -> None:
    raw = "Hey 😀 that's funny! Bob said so. And also Alice. And Charlie."
    cleaned = speakable_text(raw)
    assert "😀" not in cleaned
    assert "And also Alice" not in cleaned
    assert cleaned == "Hey that's funny! Bob said so."
