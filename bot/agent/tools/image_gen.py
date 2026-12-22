"""Generate or edit images with Gemini Nano Banana (text + reference images)."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from ...config import GEMINI_IMAGE_THINKING_LEVELS
from ...gate import Gate
from ...gemini_alerts import check_gemini_spend_for_ctx
from ...image_gen import ImageGenError, load_reference_images
from ...link_refresh import safe_image_filename
from .registry import Tool, ToolRegistry, object_schema, string, string_array

logger = logging.getLogger(__name__)

MAX_GENERATED_IMAGES_PER_REPLY = 3
PROMPT_MAX_CHARS = 4000
# Serialize limit/cap checks with generation and staging so concurrent tool
# calls cannot race past the daily limit or per-reply image cap.
_IMAGE_GEN_LOCKS: dict[Any, asyncio.Lock] = {}


def _generation_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _IMAGE_GEN_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _IMAGE_GEN_LOCKS[loop] = lock
    return lock
_DEEP_THINKING_RE = re.compile(
    r"\b(?:think (?:really |very )?hard|think deeply|really think|"
    r"take your time|high effort|maximum effort|max(?:imum)? thinking)\b",
    re.I,
)


def register(registry: ToolRegistry) -> None:
    registry.register(
        Tool(
            name="generate_image",
            description=(
                "Generate or edit an image with Gemini Nano Banana 3 from a text prompt, "
                "optional reference images, or both. Use this whenever the user asks to "
                "generate, draw, make, create, or edit an image/picture/art, including "
                "'generate an image based on this image' or 'turn this into ...'. "
                "Reference images are taken automatically from the current message and "
                "its reply target; pass reference_message_ids or reference_attachment_ids "
                "to use other images in this scope. The generated image(s) are attached "
                "to your reply. Thinking defaults to the admin-configured fast setting "
                "(usually minimal); set thinking_level='high' only when the requester "
                "explicitly asks you to think really hard or take your time. After a "
                "successful call write no text unless the user also asked a separate "
                "question; never print raw media URLs."
            ),
            parameters=object_schema(
                {
                    "prompt": string(
                        "What to generate or how to edit the reference image(s). Required "
                        "unless a reference image is supplied without specific instructions."
                    ),
                    "reference_message_ids": string_array(
                        "Message ids in this scope whose images to use as references "
                        "(current message and reply target are included automatically).",
                        "integer",
                    ),
                    "reference_attachment_ids": string_array(
                        "Exact stored image attachment ids to use as references.",
                        "integer",
                    ),
                    "thinking_level": string(
                        "Optional image-generation thinking override. Omit to use the "
                        "admin-configured default (usually minimal/fastest). Use 'high' "
                        "only if the requester explicitly asks you to think really hard.",
                        enum=list(GEMINI_IMAGE_THINKING_LEVELS),
                    ),
                }
            ),
            handler=generate_image,
            timeout_seconds=150.0,
        )
    )


async def generate_image(
    ctx: Any,
    prompt: str | None = None,
    reference_message_ids: list[int] | None = None,
    reference_attachment_ids: list[int] | None = None,
    thinking_level: str | None = None,
) -> dict[str, Any]:
    """LLM tool entry point (serialized so daily/image caps cannot race)."""
    async with _generation_lock():
        return await _generate_image_inner(
            ctx,
            prompt=prompt,
            reference_message_ids=reference_message_ids,
            reference_attachment_ids=reference_attachment_ids,
            thinking_level=thinking_level,
        )


async def _generate_image_inner(
    ctx: Any,
    *,
    prompt: str | None = None,
    reference_message_ids: list[int] | None = None,
    reference_attachment_ids: list[int] | None = None,
    thinking_level: str | None = None,
) -> dict[str, Any]:
    """Gemini image generation/editing implementation."""
    service = getattr(getattr(ctx, "bot", None), "image_gen", None)
    if service is None or not getattr(service, "enabled", False):
        return {
            "error": (
                "Image generation is not configured. Set GEMINI_API_KEY to enable it."
            )
        }

    gate = Gate(ctx.db, ctx.settings)
    decision = await gate.check_image_generation(user_id=ctx.requester_id)
    if not decision.allowed:
        return {"error": decision.message, "reason": decision.reason}

    if len(ctx.pending_files) >= MAX_GENERATED_IMAGES_PER_REPLY:
        return {
            "ok": True,
            "images": [],
            "note": (
                "The maximum number of images is already attached to this reply. "
                "Do not call generate_image again."
            ),
        }

    explicit_message_ids = _ints(reference_message_ids)
    explicit_attachment_ids = _ints(reference_attachment_ids)
    auto_message_ids: list[int] = []
    for value in (getattr(ctx, "message_id", None), getattr(ctx, "reply_to_message_id", None)):
        if value is None:
            continue
        try:
            auto_message_ids.append(int(value))
        except (TypeError, ValueError):
            continue

    images: list[tuple[bytes, str]] = []
    sources: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    if explicit_message_ids or explicit_attachment_ids or auto_message_ids:
        images, sources, failures = await load_reference_images(
            ctx,
            message_ids=explicit_message_ids,
            optional_message_ids=_dedupe_ints(auto_message_ids),
            attachment_ids=explicit_attachment_ids,
        )
        if not images and (explicit_message_ids or explicit_attachment_ids):
            return {
                "error": "Could not load the requested reference image(s).",
                "failures": failures[:3],
            }

    prompt_text = " ".join((prompt or "").split())[:PROMPT_MAX_CHARS]
    if not prompt_text and not images:
        return {
            "error": "Describe the image you want to generate.",
            "note": "Pass a prompt, or include a reference image with instructions.",
        }
    if not prompt_text:
        prompt_text = "Create a new image based on the provided reference image(s)."

    explicit_level: str | None = None
    if thinking_level is not None and str(thinking_level).strip():
        cleaned = str(thinking_level).strip().lower()
        if cleaned not in GEMINI_IMAGE_THINKING_LEVELS:
            return {
                "error": (
                    f"thinking_level must be one of "
                    f"{', '.join(GEMINI_IMAGE_THINKING_LEVELS)}."
                )
            }
        explicit_level = cleaned
    else:
        request_text = str(getattr(ctx, "request_text", "") or "")
        if _DEEP_THINKING_RE.search(prompt_text) or _DEEP_THINKING_RE.search(request_text):
            explicit_level = "high"

    result = None
    error: str | None = None
    try:
        result = await service.generate(
            images,
            prompt_text,
            thinking_level=explicit_level,
            scope_id=ctx.scope_id,
            user_id=ctx.requester_id,
            request_id=getattr(ctx, "request_id", None),
        )
    except ImageGenError as exc:
        error = str(exc)
    except Exception as exc:  # noqa: BLE001 - tools must never crash the loop
        logger.exception("Image generation tool failed")
        error = f"Image generation failed: {exc}"
    await check_gemini_spend_for_ctx(ctx)
    if error is not None or result is None:
        return {"error": error or "Image generation failed."}

    slots = max(0, MAX_GENERATED_IMAGES_PER_REPLY - len(ctx.pending_files))
    staged: list[dict[str, Any]] = []
    next_index = len(ctx.pending_files) + 1
    for data, mime in result.images[:slots]:
        filename = safe_image_filename(f"generated_{next_index}", mime)
        next_index += 1
        ctx.pending_files.append((filename, data))
        staged.append(
            {
                "filename": filename,
                "content_type": mime or "image/png",
                "size_bytes": len(data),
            }
        )
    if not staged:
        return {"error": "Gemini returned an image but it could not be attached."}

    out: dict[str, Any] = {
        "ok": True,
        "images": staged,
        "count": len(staged),
        "model": result.model,
        "thinking_level": result.thinking_level,
        "reference_images": sources,
        "note": (
            "Generated image(s) attached to this reply. Write no text unless the user "
            "also asked a separate question; never print raw media URLs."
        ),
    }
    if result.text:
        out["model_text"] = result.text[:500]
    if failures:
        out["reference_warnings"] = failures[:3]
    return out


def _ints(values: Any) -> list[int]:
    if not values:
        return []
    out: list[int] = []
    for value in values:
        try:
            out.append(int(value))
        except (TypeError, ValueError):
            continue
    return out


def _dedupe_ints(values: list[int]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out
