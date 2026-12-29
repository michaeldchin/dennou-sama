"""DeepSeek speech APIs: ASR (``POST /v1/tools/asr``) and TTS (``POST /v1/tools/tts``).

Both use the same base URL and API key as the chat model. ASR takes one whole
utterance per request (no streaming); TTS returns raw 16-bit mono PCM at 24 kHz
(or WAV) in the response body.
"""

from __future__ import annotations

import array
import asyncio
import io
import logging
import time
import wave
from dataclasses import dataclass
from typing import Any

import httpx

from ..db import repo_usage

logger = logging.getLogger(__name__)

ASR_PATH = "/v1/tools/asr"
TTS_PATH = "/v1/tools/tts"

# Discord voice audio is 48 kHz stereo; the ASR accepts WAV up to 48 kHz.
WAV_SAMPLE_RATE = 48_000
SAMPLE_WIDTH = 2  # bytes per sample (16-bit PCM)
# Raw PCM returned by DeepSeek TTS: 16-bit mono at 24 kHz.
TTS_PCM_SAMPLE_RATE = 24_000

# Documented request limits.
ASR_MAX_BYTES = 8 * 1024 * 1024
ASR_MAX_SECONDS = 120.0
TTS_MAX_CHARS = 10_000
TTS_MAX_BYTES = 64 * 1024


class SpeechError(Exception):
    """A DeepSeek speech request failed (network, HTTP error or bad payload)."""


@dataclass(slots=True)
class Transcript:
    text: str
    duration_ms: int = 0


# --------------------------------------------------------------- audio helpers
def pcm16_stereo_to_mono(pcm: bytes) -> bytes:
    """Downmix 16-bit stereo PCM to mono (average of both channels)."""
    if not pcm:
        return b""
    try:
        import audioop  # Python <= 3.12; ``audioop-lts`` on newer versions
    except ImportError:  # pragma: no cover - only on Python without audioop
        audioop = None
    if audioop is not None:
        return audioop.tomono(pcm, SAMPLE_WIDTH, 0.5, 0.5)

    # Fallback without audioop.
    if len(pcm) % (SAMPLE_WIDTH * 2):
        pcm = pcm[: len(pcm) - (len(pcm) % (SAMPLE_WIDTH * 2))]
    samples = array.array("h")
    samples.frombytes(pcm)
    if len(samples) % 2:
        samples.pop()
    mono = array.array(
        "h",
        ((samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples), 2)),
    )
    return mono.tobytes()


def pcm16_mono_to_wav(pcm: bytes, *, sample_rate: int = WAV_SAMPLE_RATE) -> bytes:
    """Wrap 16-bit mono PCM in a WAV container (what ASR expects)."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(SAMPLE_WIDTH)
        wav.setframerate(int(sample_rate))
        wav.writeframes(pcm or b"")
    return buffer.getvalue()


def pcm16_mono_seconds(pcm: bytes, *, sample_rate: int = WAV_SAMPLE_RATE) -> float:
    return (len(pcm) / (SAMPLE_WIDTH * sample_rate)) if pcm else 0.0


# ------------------------------------------------------------------- service
class SpeechService:
    """Thin client for DeepSeek ASR and TTS with usage/cost logging."""

    def __init__(self, settings: Any, db: Any = None, *, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self.db = db
        self.base_url = (
            str(getattr(settings, "DEEPSEEK_BASE_URL", "") or "https://api.deepseek.com")
        ).rstrip("/")
        self.api_key = str(getattr(settings, "DEEPSEEK_API_KEY", "") or "")
        self._client = client
        self._semaphore = asyncio.Semaphore(
            max(1, int(getattr(settings, "VOICE_MAX_CONCURRENCY", 1) or 1))
        )

    @property
    def enabled(self) -> bool:
        return bool(
            self.api_key and getattr(self.settings, "VOICE_ENABLED", False)
        )

    # ------------------------------------------------------------- plumbing
    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            timeout = float(getattr(self.settings, "VOICE_TIMEOUT_SECONDS", 30.0) or 30.0)
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(timeout, connect=10.0),
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
        return self._client

    async def close(self) -> None:
        client = self._client
        self._client = None
        if client is not None and not client.is_closed:
            await client.aclose()

    async def _log(
        self,
        ctx: Any | None,
        *,
        kind: str,
        model: str | None,
        est_cost_usd: float = 0.0,
        latency_ms: int = 0,
        error: str | None = None,
    ) -> None:
        db = getattr(ctx, "db", None) or self.db
        if db is None:
            return
        try:
            await repo_usage.log_usage(
                db,
                scope_id=getattr(ctx, "scope_id", None),
                user_id=getattr(ctx, "requester_id", None),
                kind=kind,
                model=model,
                est_cost_usd=est_cost_usd,
                latency_ms=latency_ms,
                error=error,
                request_id=getattr(ctx, "request_id", None),
            )
        except Exception:  # noqa: BLE001 - usage logging must not break voice
            logger.exception("Failed to log speech usage")

    # ----------------------------------------------------------------- ASR
    async def transcribe(
        self,
        audio: bytes,
        *,
        filename: str = "speech.wav",
        content_type: str = "audio/wav",
        ctx: Any | None = None,
    ) -> Transcript:
        """Transcribe one utterance (16-bit PCM WAV or Ogg Opus bytes)."""
        if not audio:
            raise SpeechError("No audio to transcribe")
        if len(audio) > ASR_MAX_BYTES:
            raise SpeechError(
                f"Audio is {len(audio)} bytes; the ASR limit is {ASR_MAX_BYTES}"
            )
        started = time.monotonic()
        client = self._get_client()
        async with self._semaphore:
            try:
                response = await client.post(
                    ASR_PATH,
                    files={"file": (filename, audio, content_type)},
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
            except httpx.HTTPError as exc:
                latency_ms = int((time.monotonic() - started) * 1000)
                await self._log(
                    ctx, kind="voice_asr", model="deepseek-asr",
                    latency_ms=latency_ms, error=str(exc),
                )
                raise SpeechError(f"ASR request failed: {exc}") from exc

        latency_ms = int((time.monotonic() - started) * 1000)
        if response.status_code != 200:
            body = (response.text or "")[:200]
            await self._log(
                ctx, kind="voice_asr", model="deepseek-asr",
                latency_ms=latency_ms, error=f"HTTP {response.status_code}",
            )
            raise SpeechError(f"ASR returned HTTP {response.status_code}: {body}")

        try:
            payload = response.json()
        except ValueError as exc:
            await self._log(
                ctx, kind="voice_asr", model="deepseek-asr",
                latency_ms=latency_ms, error="invalid JSON",
            )
            raise SpeechError("ASR returned invalid JSON") from exc

        text = str(payload.get("text") or "").strip()
        try:
            duration_ms = int(payload.get("duration_ms") or 0)
        except (TypeError, ValueError):
            duration_ms = 0
        cost = self.settings.estimate_asr_cost_usd(duration_ms / 1000.0)
        await self._log(
            ctx, kind="voice_asr", model="deepseek-asr",
            est_cost_usd=cost, latency_ms=latency_ms,
        )
        return Transcript(text=text, duration_ms=duration_ms)

    # ----------------------------------------------------------------- TTS
    async def synthesize(
        self,
        text: str,
        *,
        voice_id: str | None = None,
        fmt: str | None = None,
        ctx: Any | None = None,
    ) -> bytes:
        """Synthesize speech; returns raw PCM (24 kHz mono s16le) by default."""
        cleaned = (text or "").strip()
        if not cleaned:
            raise SpeechError("No text to synthesize")
        if len(cleaned.encode("utf-8")) > TTS_MAX_BYTES:
            raise SpeechError("Text is too large for one TTS request")
        voice = voice_id or str(getattr(self.settings, "VOICE_TTS_VOICE", "stella") or "stella")
        audio_format = fmt or str(getattr(self.settings, "VOICE_TTS_FORMAT", "pcm") or "pcm")
        if len(cleaned) > TTS_MAX_CHARS:
            cleaned = cleaned[:TTS_MAX_CHARS]

        payload = {
            "text": cleaned,
            "voice_id": voice,
            "format": audio_format,
            "filter_markdown": True,
        }
        started = time.monotonic()
        client = self._get_client()
        async with self._semaphore:
            try:
                response = await client.post(
                    TTS_PATH,
                    json=payload,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
            except httpx.HTTPError as exc:
                latency_ms = int((time.monotonic() - started) * 1000)
                await self._log(
                    ctx, kind="voice_tts", model=f"deepseek-tts:{voice}",
                    latency_ms=latency_ms, error=str(exc),
                )
                raise SpeechError(f"TTS request failed: {exc}") from exc

        latency_ms = int((time.monotonic() - started) * 1000)
        if response.status_code != 200:
            body = (response.text or "")[:200]
            await self._log(
                ctx, kind="voice_tts", model=f"deepseek-tts:{voice}",
                latency_ms=latency_ms, error=f"HTTP {response.status_code}",
            )
            raise SpeechError(f"TTS returned HTTP {response.status_code}: {body}")

        audio = response.content or b""
        cost = self.settings.estimate_tts_cost_usd(cleaned)
        await self._log(
            ctx, kind="voice_tts", model=f"deepseek-tts:{voice}",
            est_cost_usd=cost, latency_ms=latency_ms,
        )
        return audio
