"""Parameterized batch insert repository for usage_logs."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

import asyncpg


class UsageRepo:
    """Writes batches of UsageRecord dicts to PostgreSQL using parameterized SQL."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def insert_batch(self, records: Sequence[dict[str, Any]]) -> None:
        if not records:
            return
        rows = [
            (
                r["request_id"],
                r["api_key_hash"],
                r["requested_model"],
                r.get("served_model"),
                r.get("provider"),
                r.get("route_strategy"),
                r.get("route_reason"),
                r.get("route_tier"),
                r["cache_status"],
                r.get("similarity"),
                bool(r.get("fallback_used", False)),
                int(r["status_code"]),
                int(r.get("prompt_tokens", 0)),
                int(r.get("completion_tokens", 0)),
                int(r.get("embedding_tokens", 0)),
                bool(r.get("tokens_estimated", False)),
                float(r.get("cost_usd", 0.0)),
                int(r["latency_ms"]),
                r.get("ttft_ms"),
                int(r.get("attempts", 1)),
                r.get("error_type"),
                datetime.fromisoformat(r["timestamp"]),
            )
            for r in records
        ]
        async with self._pool.acquire(timeout=5.0) as conn:
            await conn.executemany(
                """
                INSERT INTO usage_logs (
                    request_id, api_key_hash, requested_model, served_model, provider,
                    route_strategy, route_reason, route_tier, cache_status, similarity,
                    fallback_used, status_code, prompt_tokens, completion_tokens,
                    embedding_tokens, tokens_estimated, cost_usd, latency_ms, ttft_ms,
                    attempts, error_type, created_at
                )
                VALUES (
                    $1, $2, $3, $4, $5,
                    $6, $7, $8, $9, $10,
                    $11, $12, $13, $14,
                    $15, $16, $17, $18, $19,
                    $20, $21, $22
                )
                """,
                rows,
                timeout=5.0,
            )
