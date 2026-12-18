"""Usage accounting: per-call logging, today's requests/budget, reports, burn rate."""

from __future__ import annotations

from typing import Any, Protocol

from ..timeutil import now_iso


class Executor(Protocol):
    async def execute(self, sql: str, params: Any = ...) -> Any: ...
    async def fetchall(self, sql: str, params: Any = ...) -> list[Any]: ...
    async def fetchone(self, sql: str, params: Any = ...) -> Any | None: ...
    async def scalar(self, sql: str, params: Any = ...) -> Any: ...


async def log_usage(
    ex: Executor,
    *,
    scope_id: str | None,
    user_id: int | None,
    kind: str,
    model: str | None = None,
    prompt_tokens: int = 0,
    cached_tokens: int = 0,
    completion_tokens: int = 0,
    est_cost_usd: float = 0.0,
    tool_calls: int = 0,
    latency_ms: int = 0,
    error: str | None = None,
    request_id: str | None = None,
) -> None:
    await ex.execute(
        """INSERT INTO usage_log
             (ts, scope_id, user_id, kind, model, prompt_tokens, cached_tokens,
              completion_tokens, est_cost_usd, tool_calls, latency_ms, error, request_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            now_iso(), scope_id, user_id, kind, model, int(prompt_tokens),
            int(cached_tokens), int(completion_tokens), float(est_cost_usd),
            int(tool_calls), int(latency_ms), error, request_id,
        ),
    )


async def count_requests_between(
    ex: Executor, user_id: int, start_iso: str, end_iso: str
) -> int:
    """Distinct chat requests (calls within one request share a request_id)."""
    value = await ex.scalar(
        """SELECT COUNT(DISTINCT COALESCE(request_id, 'row:' || id))
           FROM usage_log
           WHERE user_id = ? AND kind = 'chat' AND ts >= ? AND ts < ?""",
        (user_id, start_iso, end_iso),
    )
    return int(value or 0)


async def sum_cost_between(
    ex: Executor, start_iso: str, end_iso: str, exclude_user_id: int | None = None
) -> float:
    if exclude_user_id is None:
        value = await ex.scalar(
            "SELECT COALESCE(SUM(est_cost_usd), 0) FROM usage_log WHERE ts >= ? AND ts < ?",
            (start_iso, end_iso),
        )
    else:
        value = await ex.scalar(
            """SELECT COALESCE(SUM(est_cost_usd), 0) FROM usage_log
               WHERE ts >= ? AND ts < ? AND (user_id IS NULL OR user_id != ?)""",
            (start_iso, end_iso, exclude_user_id),
        )
    return float(value or 0.0)


async def usage_by_user(ex: Executor, start_iso: str, end_iso: str) -> list[Any]:
    return await ex.fetchall(
        """SELECT u.user_id, us.username, us.global_name,
                  COUNT(DISTINCT COALESCE(u.request_id, 'row:' || u.id)) AS requests,
                  COALESCE(SUM(u.prompt_tokens), 0) AS prompt_tokens,
                  COALESCE(SUM(u.cached_tokens), 0) AS cached_tokens,
                  COALESCE(SUM(u.completion_tokens), 0) AS completion_tokens,
                  COALESCE(SUM(u.est_cost_usd), 0) AS cost_usd,
                  COALESCE(SUM(u.tool_calls), 0) AS tool_calls
           FROM usage_log u LEFT JOIN users us ON us.id = u.user_id
           WHERE u.ts >= ? AND u.ts < ?
           GROUP BY u.user_id
           ORDER BY cost_usd DESC""",
        (start_iso, end_iso),
    )


async def kind_usage_between(
    ex: Executor, start_iso: str, end_iso: str, *, kind: str
) -> dict[str, Any]:
    """Totals for one usage kind (e.g. ``vision``) in a time window."""
    row = await ex.fetchone(
        """SELECT COUNT(*) AS calls,
                  SUM(CASE WHEN error IS NOT NULL AND error != '' THEN 1 ELSE 0 END)
                      AS errors,
                  COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                  COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                  COALESCE(SUM(est_cost_usd), 0) AS cost_usd
           FROM usage_log WHERE ts >= ? AND ts < ? AND kind = ?""",
        (start_iso, end_iso, kind),
    )
    if row is None:
        return {"calls": 0, "errors": 0, "prompt_tokens": 0,
                "completion_tokens": 0, "cost_usd": 0.0}
    return {
        "calls": int(row["calls"] or 0),
        "errors": int(row["errors"] or 0),
        "prompt_tokens": int(row["prompt_tokens"] or 0),
        "completion_tokens": int(row["completion_tokens"] or 0),
        "cost_usd": float(row["cost_usd"] or 0.0),
    }


async def usage_by_model_between(
    ex: Executor, start_iso: str, end_iso: str, *, kind: str
) -> list[Any]:
    """Per-model breakdown for one usage kind in a time window."""
    return await ex.fetchall(
        """SELECT model,
                  COUNT(*) AS calls,
                  SUM(CASE WHEN error IS NOT NULL AND error != '' THEN 1 ELSE 0 END)
                      AS errors,
                  COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                  COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                  COALESCE(SUM(est_cost_usd), 0) AS cost_usd
           FROM usage_log
           WHERE ts >= ? AND ts < ? AND kind = ?
           GROUP BY model
           ORDER BY cost_usd DESC, model ASC""",
        (start_iso, end_iso, kind),
    )


async def gemini_usage_between(
    ex: Executor, start_iso: str, end_iso: str
) -> dict[str, Any]:
    """Totals for every Gemini call (vision, chat, digests) in a time window."""
    row = await ex.fetchone(
        """SELECT COUNT(*) AS calls,
                  SUM(CASE WHEN error IS NOT NULL AND error != '' THEN 1 ELSE 0 END)
                      AS errors,
                  COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                  COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                  COALESCE(SUM(est_cost_usd), 0) AS cost_usd
           FROM usage_log
           WHERE ts >= ? AND ts < ?
             AND LOWER(COALESCE(model, '')) LIKE 'gemini%'""",
        (start_iso, end_iso),
    )
    if row is None:
        return {"calls": 0, "errors": 0, "prompt_tokens": 0,
                "completion_tokens": 0, "cost_usd": 0.0}
    return {
        "calls": int(row["calls"] or 0),
        "errors": int(row["errors"] or 0),
        "prompt_tokens": int(row["prompt_tokens"] or 0),
        "completion_tokens": int(row["completion_tokens"] or 0),
        "cost_usd": float(row["cost_usd"] or 0.0),
    }


async def gemini_usage_by_model_between(
    ex: Executor, start_iso: str, end_iso: str
) -> list[Any]:
    """Per-model breakdown for every Gemini call in a time window."""
    return await ex.fetchall(
        """SELECT model,
                  COUNT(*) AS calls,
                  SUM(CASE WHEN error IS NOT NULL AND error != '' THEN 1 ELSE 0 END)
                      AS errors,
                  COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                  COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                  COALESCE(SUM(est_cost_usd), 0) AS cost_usd
           FROM usage_log
           WHERE ts >= ? AND ts < ?
             AND LOWER(COALESCE(model, '')) LIKE 'gemini%'
           GROUP BY model
           ORDER BY cost_usd DESC, model ASC""",
        (start_iso, end_iso),
    )


async def totals_between(ex: Executor, start_iso: str, end_iso: str) -> dict[str, float]:
    row = await ex.fetchone(
        """SELECT COUNT(DISTINCT COALESCE(request_id, 'row:' || id)) AS requests,
                  COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                  COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                  COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                  COALESCE(SUM(est_cost_usd), 0) AS cost_usd
           FROM usage_log WHERE ts >= ? AND ts < ?""",
        (start_iso, end_iso),
    )
    if row is None:
        return {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0,
                "completion_tokens": 0, "cost_usd": 0.0}
    return {
        "requests": int(row["requests"] or 0),
        "prompt_tokens": int(row["prompt_tokens"] or 0),
        "cached_tokens": int(row["cached_tokens"] or 0),
        "completion_tokens": int(row["completion_tokens"] or 0),
        "cost_usd": float(row["cost_usd"] or 0.0),
    }
