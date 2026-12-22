"""Gemini Nano Banana image generation and editing (text + image references).

Uses the Gemini Interactions API with the configurable image model (default
``gemini-nano-banana-3``). Generated images are returned as inline bytes and
never written to disk or the database. Image-generation thinking level is
configured independently from the vision/reading thinking level and defaults to
the fastest/minimum level.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import GEMINI_IMAGE_THINKING_LEVELS
from .db import repo_images, repo_messages, repo_settings, repo_usage
from .link_refresh import (
    MAX_TOTAL_IMAGE_BYTES,
    cached_fresh_url,
    fetch_image_bytes,
    is_external_attachment_id,
)
from .vision import image_mime_type

logger = logging.getLogger(__name__)

GEMINI_API_REVISION = "2026-05-20"
MAX_PROMPT_CHARS = 4000
MAX_IMAGES_PER_OUTPUT = 3


class ImageGenError(RuntimeError):
    """Raised when Gemini image generation cannot produce an image."""


def normalize_image_thinking_level(value: str | None) -> str:
    """Return a valid image-generation thinking level (default: minimal)."""
    level = str(value or "").strip().lower()
    return level if level in GEMINI_IMAGE_THINKING_LEVELS else "minimal"


@dataclass(slots=True)
class ImageGenResult:
    images: list[tuple[bytes, str]]
    text: str
    model: str
    thinking_level: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    cost_usd: float


def _response_error(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return (response.text or "").strip()[:200] or "unknown error"
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error)[:200]
        if error:
            return str(error)[:200]
        if data.get("message"):
            return str(data["message"])[:200]
    return str(data)[:200]


def _int_from(mapping: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str) and value.strip().isdigit():
            return int(value.strip())
    return 0


def _extract_image_block(block: Any) -> tuple[str, str] | None:
    """Pull (base64_data, mime_type) out of an Interactions/generateContent block."""
    if not isinstance(block, dict):
        return None
    block_type = str(block.get("type") or "").lower()
    if block_type and block_type not in {"image", "image_content"}:
        return None
    raw: dict[str, Any] = block
    nested = block.get("image")
    if isinstance(nested, dict):
        raw = nested
    data = raw.get("data")
    mime = raw.get("mime_type") or raw.get("mimeType")
    for inline_key in ("inlineData", "inline_data"):
        inline = raw.get(inline_key)
        if isinstance(inline, dict):
            data = data or inline.get("data")
            mime = mime or inline.get("mimeType") or inline.get("mime_type")
    if not isinstance(data, str) or not data:
        return None
    return data, str(mime or "image/png")


def _collect_response_parts(
    data: dict[str, Any],
) -> tuple[list[tuple[str, str]], str]:
    images: list[tuple[str, str]] = []
    texts: list[str] = []

    output_image = data.get("output_image")
    if isinstance(output_image, dict):
        item = _extract_image_block(output_image)
        if item is not None:
            images.append(item)

    for step in data.get("steps") or []:
        if not isinstance(step, dict):
            continue
        content = step.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and str(block.get("type") or "").lower() == "text":
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    texts.append(text.strip())
                continue
            item = _extract_image_block(block)
            if item is not None:
                images.append(item)

    for candidate in data.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        content = candidate.get("content")
        if not isinstance(content, dict):
            continue
        for part in content.get("parts") or []:
            if not isinstance(part, dict) or part.get("thought"):
                continue
            if isinstance(part.get("text"), str) and part["text"].strip():
                texts.append(part["text"].strip())
                continue
            item = _extract_image_block(part)
            if item is not None:
                images.append(item)

    for block in data.get("images") or []:
        item = _extract_image_block(block)
        if item is not None:
            images.append(item)

    output_text = data.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        texts.insert(0, output_text.strip())

    unique: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw, mime in images:
        key = f"{len(raw)}:{raw[:80]}"
        if key in seen:
            continue
        seen.add(key)
        unique.append((raw, mime))
    return unique, "\n".join(texts).strip()


def _extract_usage(data: dict[str, Any]) -> tuple[int, int]:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = data.get("usageMetadata")
    if not isinstance(usage, dict):
        return 0, 0
    prompt_tokens = _int_from(
        usage,
        "total_input_tokens",
        "totalInputTokens",
        "promptTokenCount",
        "prompt_token_count",
        "input_tokens",
    )
    output_tokens = _int_from(
        usage,
        "total_output_tokens",
        "totalOutputTokens",
        "candidatesTokenCount",
        "candidates_token_count",
        "output_tokens",
    )
    thought_tokens = _int_from(
        usage,
        "total_thought_tokens",
        "totalThoughtTokens",
        "thoughtsTokenCount",
        "thoughts_token_count",
    )
    return prompt_tokens, output_tokens + thought_tokens


class ImageGenClient:
    """Thin async client for the Gemini Interactions image-generation API."""

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self._client: httpx.AsyncClient | None = None
        self._semaphore = asyncio.Semaphore(
            max(1, int(getattr(settings, "IMAGE_GEN_MAX_CONCURRENCY", 1) or 1))
        )

    @property
    def enabled(self) -> bool:
        return bool(
            getattr(self.settings, "IMAGE_GEN_ENABLED", True)
            and (getattr(self.settings, "GEMINI_API_KEY", "") or "").strip()
        )

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=float(
                    getattr(self.settings, "GEMINI_IMAGE_TIMEOUT_SECONDS", 120.0)
                    or 120.0
                )
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def generate_images(
        self,
        images: list[tuple[bytes, str]] | None = None,
        *,
        prompt: str | None = None,
        thinking_level: str | None = None,
    ) -> ImageGenResult:
        """Generate/edit an image from text and optional reference images."""
        if not self.enabled:
            raise ImageGenError(
                "Image generation is not configured. Set GEMINI_API_KEY to enable it."
            )
        prompt_text = " ".join((prompt or "").split())[:MAX_PROMPT_CHARS]
        image_inputs = list(images or [])[:14]
        if not prompt_text and not image_inputs:
            raise ImageGenError("A prompt or reference image is required.")

        parts: list[dict[str, Any]] = []
        for data, mime in image_inputs:
            parts.append(
                {
                    "type": "image",
                    "mime_type": image_mime_type(mime),
                    "data": base64.b64encode(data).decode("ascii"),
                }
            )
        if prompt_text:
            parts.append({"type": "text", "text": prompt_text})

        model = str(
            getattr(self.settings, "GEMINI_IMAGE_MODEL", "gemini-nano-banana-3")
            or "gemini-nano-banana-3"
        )
        level = normalize_image_thinking_level(
            thinking_level
            if thinking_level is not None
            else getattr(self.settings, "GEMINI_IMAGE_THINKING_LEVEL", "minimal")
        )
        payload: dict[str, Any] = {
            "model": model,
            "input": parts,
            "response_format": {"type": "image"},
        }
        if level != "default":
            payload["generation_config"] = {"thinking_level": level}

        base = str(self.settings.GEMINI_BASE_URL).rstrip("/")
        url = f"{base}/v1beta/interactions"
        headers = {
            "x-goog-api-key": str(self.settings.GEMINI_API_KEY),
            "content-type": "application/json",
            "Api-Revision": GEMINI_API_REVISION,
        }
        timeout = float(
            getattr(self.settings, "GEMINI_IMAGE_TIMEOUT_SECONDS", 120.0) or 120.0
        )

        last_error: str | None = None
        async with self._semaphore:
            for attempt in range(2):
                started = time.monotonic()
                try:
                    response = await asyncio.wait_for(
                        self.client.post(url, json=payload, headers=headers),
                        timeout=timeout,
                    )
                except TimeoutError:
                    last_error = f"timed out after {timeout:.0f}s"
                except httpx.HTTPError as exc:
                    last_error = str(exc)
                else:
                    if response.status_code == 429 or response.status_code >= 500:
                        last_error = (
                            f"HTTP {response.status_code}: {_response_error(response)}"
                        )
                    elif response.status_code >= 400:
                        raise ImageGenError(
                            f"Gemini image API error {response.status_code}: "
                            f"{_response_error(response)}"
                        )
                    else:
                        return self._parse(response, started, model, level)
                if attempt == 0:
                    await asyncio.sleep(1.0)

        raise ImageGenError(f"Gemini image generation unavailable after retries: {last_error}")

    def _parse(
        self,
        response: httpx.Response,
        started: float,
        model: str,
        thinking_level: str,
    ) -> ImageGenResult:
        try:
            data = response.json()
        except ValueError as exc:
            raise ImageGenError("Gemini returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise ImageGenError("Gemini returned an unexpected response.")
        code = data.get("code")
        if isinstance(code, int) and code >= 400:
            message = str(data.get("message") or data.get("error") or "unknown error")
            raise ImageGenError(f"Gemini image API error {code}: {message[:200]}")

        raw_images, text = _collect_response_parts(data)
        if not raw_images:
            blocked = (data.get("promptFeedback") or {}).get("blockReason") if isinstance(
                data.get("promptFeedback"), dict
            ) else None
            suffix = f" (blocked: {blocked})" if blocked else ""
            raise ImageGenError(f"Gemini returned no image{suffix}.")

        decoded: list[tuple[bytes, str]] = []
        for raw, mime in raw_images:
            try:
                image_bytes = base64.b64decode(raw)
            except Exception:  # noqa: BLE001 - skip malformed image block
                continue
            if image_bytes:
                decoded.append((image_bytes, image_mime_type(mime)))
        if not decoded:
            raise ImageGenError("Gemini returned malformed image data.")

        prompt_tokens, completion_tokens = _extract_usage(data)
        cost = 0.0
        estimator = getattr(self.settings, "estimate_image_cost_usd", None)
        if callable(estimator):
            cost = float(estimator(prompt_tokens, completion_tokens))
        return ImageGenResult(
            images=decoded[:MAX_IMAGES_PER_OUTPUT],
            text=text[:1200],
            model=str(data.get("model") or data.get("modelVersion") or model),
            thinking_level=thinking_level,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=int((time.monotonic() - started) * 1000),
            cost_usd=cost,
        )


class ImageGenerationService:
    """High-level image generation with runtime thinking settings and usage logs."""

    def __init__(self, settings: Any, db: Any, client: Any = None) -> None:
        self.settings = settings
        self.db = db
        self.client = client if client is not None else ImageGenClient(settings)

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.client, "enabled", False))

    async def close(self) -> None:
        closer = getattr(self.client, "close", None)
        if closer is not None:
            await closer()

    # ------------------------------------------------------------- thinking
    async def current_thinking_level(self) -> str:
        """Effective image-generation level: runtime override, then config."""
        stored = await repo_settings.get_gemini_image_thinking_level(self.db)
        if stored:
            return normalize_image_thinking_level(stored)
        return normalize_image_thinking_level(
            getattr(self.settings, "GEMINI_IMAGE_THINKING_LEVEL", "minimal")
        )

    async def thinking_level_info(self) -> dict[str, Any]:
        stored = await repo_settings.get_gemini_image_thinking_level(self.db)
        configured = normalize_image_thinking_level(
            getattr(self.settings, "GEMINI_IMAGE_THINKING_LEVEL", "minimal")
        )
        if stored:
            return {
                "level": normalize_image_thinking_level(stored),
                "source": "runtime",
                "override": normalize_image_thinking_level(stored),
                "config_default": configured,
            }
        return {
            "level": configured,
            "source": "config",
            "override": None,
            "config_default": configured,
        }

    async def generate(
        self,
        images: list[tuple[bytes, str]] | None = None,
        prompt: str | None = None,
        *,
        thinking_level: str | None = None,
        scope_id: str,
        user_id: int | None,
        request_id: str | None = None,
    ) -> ImageGenResult:
        if not self.enabled:
            raise ImageGenError(
                "Image generation is not configured. Set GEMINI_API_KEY to enable it."
            )
        level = (
            normalize_image_thinking_level(thinking_level)
            if thinking_level is not None
            else await self.current_thinking_level()
        )
        try:
            result = await self.client.generate_images(
                images or [], prompt=prompt, thinking_level=level
            )
        except ImageGenError as exc:
            await self._log_usage(
                scope_id=scope_id,
                user_id=user_id,
                request_id=request_id,
                error=str(exc),
            )
            raise
        except Exception as exc:  # noqa: BLE001 - tools must not crash callers
            logger.exception("Image generation crashed")
            await self._log_usage(
                scope_id=scope_id,
                user_id=user_id,
                request_id=request_id,
                error=str(exc),
            )
            raise ImageGenError(f"Image generation failed: {exc}") from exc

        await self._log_usage(
            scope_id=scope_id,
            user_id=user_id,
            request_id=request_id,
            model=result.model,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            cost_usd=result.cost_usd,
            latency_ms=result.latency_ms,
        )
        return result

    async def _log_usage(
        self,
        *,
        scope_id: str,
        user_id: int | None,
        model: str | None = None,
        request_id: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        latency_ms: int = 0,
        error: str | None = None,
    ) -> None:
        try:
            await repo_usage.log_usage(
                self.db,
                scope_id=scope_id,
                user_id=user_id,
                kind="image_gen",
                model=model
                or str(getattr(self.settings, "GEMINI_IMAGE_MODEL", "gemini-nano-banana-3")),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                est_cost_usd=cost_usd,
                latency_ms=latency_ms,
                error=error,
                request_id=request_id,
            )
        except Exception:  # noqa: BLE001 - usage logging must not break requests
            logger.exception("Failed to write image generation usage log")


# --------------------------------------------------------- reference images
def _row_value(row: Any, key: str, default: Any = None) -> Any:
    try:
        value = row[key]
    except (KeyError, IndexError, TypeError):
        return default
    return default if value is None else value


async def _fallback_channel(ctx: Any) -> Any:
    channel_id = getattr(ctx, "channel_id", None)
    bot = getattr(ctx, "bot", None)
    if not channel_id or bot is None:
        return None
    getter = getattr(bot, "get_channel", None)
    channel = getter(channel_id) if callable(getter) else None
    if channel is not None:
        return channel
    fetcher = getattr(bot, "fetch_channel", None)
    if not callable(fetcher):
        return None
    try:
        return await fetcher(channel_id)
    except Exception:  # noqa: BLE001 - helper channel is optional
        return None


async def _resolve_row_url(ctx: Any, row: Any) -> str | None:
    cached = cached_fresh_url(
        _row_value(row, "fresh_url"), _row_value(row, "refreshed_at")
    )
    if cached:
        return cached
    resolver = getattr(getattr(ctx, "bot", None), "link_refresher", None)
    if resolver is not None:
        channel = await _fallback_channel(ctx)
        try:
            resolved, _error = await resolver.resolve_url(row, channel)
        except Exception:  # noqa: BLE001 - fall back to the canonical URL
            resolved = None
        if resolved:
            return resolved
    url = _row_value(row, "url")
    return str(url) if url else None


async def load_reference_images(
    ctx: Any,
    *,
    message_ids: list[int] | None = None,
    optional_message_ids: list[int] | None = None,
    attachment_ids: list[int] | None = None,
    max_images: int | None = None,
) -> tuple[
    list[tuple[bytes, str]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Load scope-locked reference images for generation.

    Returns ``(images, sources, failures)`` where each image is ``(bytes, mime)``.
    Explicit references record failures; ``optional_message_ids`` (such as the
    current message and reply target) are used silently when they have images.
    """
    settings = ctx.settings
    limit = int(getattr(settings, "IMAGE_GEN_MAX_REFERENCE_IMAGES", 4) or 4)
    if max_images is not None:
        limit = min(limit, int(max_images))
    limit = max(1, min(limit, 14))

    rows: list[Any] = []
    failures: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    def add_row(row: Any) -> None:
        if len(rows) >= limit:
            return
        attachment_id = int(_row_value(row, "id", 0) or 0)
        if not attachment_id or attachment_id in seen_ids:
            return
        seen_ids.add(attachment_id)
        rows.append(row)

    for attachment_id in attachment_ids or []:
        row = await repo_images.attachment_by_id(ctx.db, ctx.scope_id, int(attachment_id))
        if row is None:
            failures.append(
                {"attachment_id": int(attachment_id), "reason": "No such image in this scope."}
            )
            continue
        add_row(row)

    for message_id in message_ids or []:
        found = await repo_messages.attachments_for_message(
            ctx.db, ctx.scope_id, int(message_id), images_only=True
        )
        if not found:
            failures.append(
                {"message_id": int(message_id), "reason": "That message has no image in this scope."}
            )
            continue
        for row in found:
            add_row(row)

    for message_id in optional_message_ids or []:
        found = await repo_messages.attachments_for_message(
            ctx.db, ctx.scope_id, int(message_id), images_only=True
        )
        for row in found:
            add_row(row)

    images: list[tuple[bytes, str]] = []
    sources: list[dict[str, Any]] = []
    total_bytes = 0
    for row in rows:
        attachment_id = int(_row_value(row, "id", 0) or 0)
        url = await _resolve_row_url(ctx, row)
        if not url:
            failures.append({"attachment_id": attachment_id, "reason": "No usable URL."})
            continue
        try:
            data, fetched_type = await fetch_image_bytes(
                url,
                expected_content_type=_row_value(row, "content_type"),
                filename=_row_value(row, "filename"),
                allow_external=is_external_attachment_id(attachment_id),
            )
        except Exception as exc:  # noqa: BLE001 - report which reference failed
            failures.append({"attachment_id": attachment_id, "reason": str(exc)})
            continue
        if total_bytes + len(data) > MAX_TOTAL_IMAGE_BYTES:
            failures.append(
                {"attachment_id": attachment_id, "reason": "Total reference image size cap reached."}
            )
            continue
        total_bytes += len(data)
        mime = image_mime_type(
            fetched_type or _row_value(row, "content_type"),
            _row_value(row, "filename"),
        )
        images.append((data, mime))
        source: dict[str, Any] = {
            "attachment_id": attachment_id,
            "filename": _row_value(row, "filename"),
        }
        message_id = _row_value(row, "message_id")
        if message_id is not None:
            source["message_id"] = int(message_id)
        sources.append(source)

    return images, sources, failures
