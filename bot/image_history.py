"""Short-lived memory of recently recalled images, to avoid immediate repeats."""

from __future__ import annotations

import time
from collections import defaultdict


class RecentImageHistory:
    """Per (scope, requester) set of recently posted attachment ids.

    In-memory only: this is a conversation/session nicety, not persistence. Entries
    expire after ``ttl_seconds`` so a user can eventually see an image again.
    """

    def __init__(self, ttl_seconds: int = 3600, max_per_key: int = 200) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_per_key = max_per_key
        self._items: dict[tuple[str, int], list[tuple[int, float]]] = defaultdict(list)

    def _key(self, scope_id: str, user_id: int) -> tuple[str, int]:
        return (scope_id, int(user_id))

    def _prune(self, key: tuple[str, int], now: float) -> None:
        cutoff = now - self.ttl_seconds
        kept = [(aid, ts) for aid, ts in self._items[key] if ts >= cutoff]
        self._items[key] = kept[-self.max_per_key:]

    def recent(self, scope_id: str, user_id: int) -> set[int]:
        now = time.monotonic()
        key = self._key(scope_id, user_id)
        self._prune(key, now)
        return {attachment_id for attachment_id, _ in self._items[key]}

    def mark(self, scope_id: str, user_id: int, attachment_ids: list[int]) -> None:
        if not attachment_ids:
            return
        now = time.monotonic()
        key = self._key(scope_id, user_id)
        self._prune(key, now)
        self._items[key].extend((int(aid), now) for aid in attachment_ids)
        self._prune(key, now)

    def clear(self, scope_id: str, user_id: int) -> None:
        self._items.pop(self._key(scope_id, user_id), None)
