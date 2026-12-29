"""Wake-word detection on ASR transcripts.

Voice channels have no mentions, so the wake word is matched against the speech
transcript instead. Speech recognition misspells names, so matching is
deliberately forgiving:

* punctuation, case, hyphens and underscores are ignored,
* ``dennou-sama`` / ``dennou sama`` / ``dennousama`` all match ``dennou``,
* a single-character edit is tolerated for phrases of 5+ characters.

The matched tokens are removed and the rest is returned as the request text.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

# Honorific suffixes that may be glued to a wake word ("dennousama").
_NAME_SUFFIXES = ("sama", "samaa", "samma", "chan", "san", "tan")
_NON_WORD_RE = re.compile(r"[^\w]", re.UNICODE)


def normalize_text(text: str) -> str:
    """Lowercase, NFKC-normalize and strip punctuation from a transcript."""
    value = unicodedata.normalize("NFKC", text or "").lower()
    value = value.replace("'", "").replace("\u2019", "")
    value = value.replace("-", " ").replace("_", " ")
    value = _NON_WORD_RE.sub(" ", value)
    return " ".join(value.split())


def _clean_token(token: str) -> str:
    """Normalize one whitespace-delimited token for comparison."""
    value = unicodedata.normalize("NFKC", token or "").lower()
    value = value.replace("-", "").replace("_", "")
    return _NON_WORD_RE.sub("", value)


def _edit_distance(left: str, right: str) -> int:
    """Levenshtein distance (small inputs only)."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, lch in enumerate(left, 1):
        current = [i]
        for j, rch in enumerate(right, 1):
            cost = 0 if lch == rch else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def _token_matches(phrase: str, token: str) -> bool:
    """Does one spoken token match one wake-word token?"""
    if not phrase or not token:
        return False
    if token == phrase:
        return True
    # "dennousama" / "dennnouchan" -> "dennou" + honorific
    if len(phrase) >= 4 and token.startswith(phrase):
        suffix = token[len(phrase) :]
        if suffix in _NAME_SUFFIXES:
            return True
    # Speech recognition tolerance: one character off for longer names.
    if len(phrase) >= 5 and abs(len(token) - len(phrase)) <= 1:
        if _edit_distance(phrase, token) <= 1:
            return True
    return False


def _wake_phrases(wake_words: Iterable[str]) -> list[list[str]]:
    """Each wake word as a list of cleaned tokens, longest phrases first."""
    phrases: list[list[str]] = []
    for word in wake_words or ():
        tokens = [_clean_token(part) for part in str(word).split()]
        tokens = [token for token in tokens if token]
        if tokens:
            phrases.append(tokens)
    phrases.sort(key=len, reverse=True)
    return phrases


def detect_wake_word(text: str, wake_words: Iterable[str]) -> tuple[str | None, str]:
    """Return ``(matched_phrase, remaining_text)``.

    ``matched_phrase`` is ``None`` when no wake word is present; the remaining
    text is then the original input unchanged. When matched, the wake tokens
    are removed from the original token list so the phrasing and punctuation of
    the rest survive.
    """
    raw = text or ""
    raw_tokens = raw.split()
    if not raw_tokens:
        return None, raw
    cleaned = [_clean_token(token) for token in raw_tokens]
    phrases = _wake_phrases(wake_words)
    for phrase in phrases:
        width = len(phrase)
        for start in range(len(cleaned) - width + 1):
            window = cleaned[start : start + width]
            if all(_token_matches(p, t) for p, t in zip(phrase, window, strict=True)):
                remainder_tokens = raw_tokens[:start] + raw_tokens[start + width :]
                # Drop tokens that were only punctuation and trim leftover commas.
                remainder_tokens = [
                    token for token in remainder_tokens if _clean_token(token)
                ]
                remainder = " ".join(remainder_tokens).strip(" ,;:-\u2014\u2013")
                return " ".join(phrase), remainder
    return None, raw
