"""Recover tool calls leaked as DeepSeek DSML markup inside message content.

DeepSeek normally returns tool calls in the structured ``tool_calls`` field, but
in some situations (notably a final tool-less pass) it can emit the DSML
invocation syntax as plain text. Left alone, that markup reaches Discord, so we
parse it back into tool calls and strip it from reply text.
"""

from __future__ import annotations

import html
import json
import re
import uuid
from dataclasses import dataclass
from typing import Any

# DSML tags appear with fullwidth or ASCII pipes and optional spacing:
#   <｜DSML｜ invoke name="..."> ... </｜DSML｜ invoke>
#   <｜｜DSML｜｜ calls> ... </｜｜DSML｜｜ calls>
_DSML_MARK = r"[|｜]+\s*DSML\s*[|｜]+\s*"
_DSML_OPEN = r"<" + _DSML_MARK
_DSML_CLOSE = r"</" + _DSML_MARK
_DSML_TAG_RE = re.compile(r"</?" + _DSML_MARK + r"[^>]*>", re.IGNORECASE)
_DSML_CALLS_BLOCK_RE = re.compile(
    _DSML_OPEN
    + r"(?:calls|function_calls)\b[^>]*>.*?"
    + _DSML_CLOSE
    + r"(?:calls|function_calls)>",
    re.DOTALL | re.IGNORECASE,
)
_INVOKE_RE = re.compile(
    _DSML_OPEN + r"invoke\b([^>]*)>(.*?)" + _DSML_CLOSE + r"invoke>",
    re.DOTALL | re.IGNORECASE,
)
_PARAM_RE = re.compile(
    _DSML_OPEN + r"parameter\b([^>]*)>(.*?)" + _DSML_CLOSE + r"parameter>",
    re.DOTALL | re.IGNORECASE,
)
_ATTR_RE_CACHE: dict[str, re.Pattern[str]] = {}


@dataclass(slots=True)
class DSMLFunction:
    name: str
    arguments: str


@dataclass(slots=True)
class DSMLToolCall:
    id: str
    function: DSMLFunction
    type: str = "function"

    def model_dump(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments,
            },
        }


def extract_dsml_tool_calls(text: str | None) -> tuple[list[DSMLToolCall], str]:
    """Return (parsed tool calls, text with DSML markup removed)."""
    raw = text or ""
    if "dsml" not in raw.lower():
        return [], raw

    calls: list[DSMLToolCall] = []
    for invoke_match in _INVOKE_RE.finditer(raw):
        attrs, body = invoke_match.group(1), invoke_match.group(2)
        name = _attr(attrs, "name")
        if not name:
            continue
        arguments: dict[str, Any] = {}
        for param_match in _PARAM_RE.finditer(body):
            param_attrs, value_raw = param_match.group(1), param_match.group(2)
            param_name = _attr(param_attrs, "name")
            if not param_name:
                continue
            arguments[param_name] = _coerce_value(
                value_raw, _attr(param_attrs, "string")
            )
        calls.append(
            DSMLToolCall(
                id=f"call_{uuid.uuid4().hex}",
                function=DSMLFunction(
                    name=name,
                    arguments=json.dumps(arguments, ensure_ascii=False),
                ),
            )
        )
    return calls, strip_dsml_markup(raw)


def strip_dsml_markup(text: str | None) -> str:
    """Remove leaked DSML tool-call blocks and tags from reply text."""
    raw = text or ""
    if "dsml" not in raw.lower():
        return raw
    cleaned = _DSML_CALLS_BLOCK_RE.sub("", raw)
    cleaned = _INVOKE_RE.sub("", cleaned)
    cleaned = _DSML_TAG_RE.sub("", cleaned)
    # An unclosed leaked block: drop from the first stray DSML tag onward.
    leftover = re.search(r"<" + _DSML_MARK, cleaned, re.IGNORECASE)
    if leftover:
        cleaned = cleaned[: leftover.start()]
    return cleaned.strip()


def _attr(attrs: str, name: str) -> str | None:
    pattern = _ATTR_RE_CACHE.get(name)
    if pattern is None:
        pattern = re.compile(
            rf'(?:^|\s){re.escape(name)}\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s>]+))'
        )
        _ATTR_RE_CACHE[name] = pattern
    match = pattern.search(attrs)
    if match is None:
        return None
    return next(group for group in match.groups() if group is not None)


def _coerce_value(raw: str, string_flag: str | None) -> Any:
    value = html.unescape(raw)
    if string_flag is not None and string_flag.strip().lower() == "true":
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError, ValueError):
        return value
