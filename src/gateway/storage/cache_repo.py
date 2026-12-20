"""Parameterized pgvector repository for semantic_cache (Neon PgBouncer safe)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import asyncpg
from pgvector.asyncpg import register_vector

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SemanticCandidate:
    id: str
    prompt_text: str
    response_json: dict[str, Any]
    served_model: str
    similarity: float


async def init_pgvector_connection(conn: asyncpg.Connection) -> None:
    """Register pgvector codec per connection (required with statement_cache_size=0)."""
    await register_vector(conn)


class SemanticCacheRepo:
    """Parameterized asyncpg data access for semantic_cache with HNSW iterative scan."""

    def __init__(self, pool: asyncpg.Pool | None, *, ef_search: int = 100) -> None:
        self._pool = pool
        self._ef_search = max(10, min(1000, int(ef_search)))

    async def find_candidates(
        self,
        *,
        namespace_hash: str,
        embedding: list[float],
        min_similarity: float,
        limit: int = 3,
        timeout_seconds: float = 0.4,
    ) -> list[SemanticCandidate]:
        """Search cosine HNSW index inside a transaction using SET LOCAL settings."""
        if self._pool is None:
            return []

        max_distance = max(0.0, 1.0 - min_similarity)
        async with self._pool.acquire(timeout=timeout_seconds) as conn:
            async with conn.transaction():
                # Safe integer interpolation (SET LOCAL does not accept bind parameters in PG).
                await conn.execute(f"SET LOCAL hnsw.ef_search = {self._ef_search}")
                await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                rows = await conn.fetch(
                    """
                    SELECT
                        id::text AS id,
                        prompt_text,
                        response_json,
                        served_model,
                        1.0 - (embedding <=> $1) AS similarity
                    FROM semantic_cache
                    WHERE namespace_hash = $2
                      AND expires_at > now()
                      AND (embedding <=> $1) <= $3
                    ORDER BY embedding <=> $1
                    LIMIT $4
                    """,
                    embedding,
                    namespace_hash,
                    max_distance,
                    limit,
                    timeout=timeout_seconds,
                )

        candidates: list[SemanticCandidate] = []
        for row in rows:
            resp = row["response_json"]
            if isinstance(resp, str):
                resp = json.loads(resp)
            candidates.append(
                SemanticCandidate(
                    id=row["id"],
                    prompt_text=row["prompt_text"],
                    response_json=dict(resp),
                    served_model=row["served_model"],
                    similarity=float(row["similarity"]),
                )
            )
        return candidates

    async def record_hit(self, entry_id: str) -> None:
        if self._pool is None:
            return
        try:
            async with self._pool.acquire(timeout=1.0) as conn:
                await conn.execute(
                    """
                    UPDATE semantic_cache
                    SET hit_count = hit_count + 1,
                        last_accessed_at = now()
                    WHERE id = $1::uuid
                    """,
                    entry_id,
                    timeout=1.0,
                )
        except Exception:
            logger.warning("semantic_cache_hit_update_failed", exc_info=True)

    async def upsert_entry(
        self,
        *,
        namespace_hash: str,
        api_key_hash: str,
        prompt_hash: str,
        prompt_text: str,
        response_json: dict[str, Any],
        embedding: list[float],
        embedding_model_version: str,
        requested_model: str,
        served_model: str,
        token_count_prompt: int,
        token_count_completion: int,
        ttl_seconds: int,
    ) -> None:
        if self._pool is None:
            return
        async with self._pool.acquire(timeout=2.0) as conn:
            await conn.execute(
                """
                INSERT INTO semantic_cache (
                    namespace_hash,
                    api_key_hash,
                    prompt_hash,
                    prompt_text,
                    response_json,
                    embedding,
                    embedding_model_version,
                    requested_model,
                    served_model,
                    token_count_prompt,
                    token_count_completion,
                    expires_at
                )
                VALUES (
                    $1, $2, $3, $4, $5::jsonb, $6, $7, $8, $9, $10, $11,
                    now() + make_interval(secs => $12)
                )
                ON CONFLICT (namespace_hash, prompt_hash)
                DO UPDATE SET
                    prompt_text = EXCLUDED.prompt_text,
                    response_json = EXCLUDED.response_json,
                    embedding = EXCLUDED.embedding,
                    embedding_model_version = EXCLUDED.embedding_model_version,
                    served_model = EXCLUDED.served_model,
                    token_count_prompt = EXCLUDED.token_count_prompt,
                    token_count_completion = EXCLUDED.token_count_completion,
                    last_accessed_at = now(),
                    expires_at = EXCLUDED.expires_at
                """,
                namespace_hash,
                api_key_hash,
                prompt_hash,
                prompt_text,
                json.dumps(response_json, ensure_ascii=False),
                embedding,
                embedding_model_version,
                requested_model,
                served_model,
                token_count_prompt,
                token_count_completion,
                int(ttl_seconds),
                timeout=2.0,
            )

    async def delete_expired(self) -> int:
        if self._pool is None:
            return 0
        async with self._pool.acquire(timeout=5.0) as conn:
            result = await conn.execute("DELETE FROM semantic_cache WHERE expires_at <= now()")
            return int(result.split()[-1])

    async def prune_to_max_rows(self, max_rows: int) -> int:
        """LRU-style eviction keeping only the most recently accessed max_rows entries."""
        if self._pool is None:
            return 0
        async with self._pool.acquire(timeout=5.0) as conn:
            result = await conn.execute(
                """
                DELETE FROM semantic_cache
                WHERE id IN (
                    SELECT id FROM semantic_cache
                    ORDER BY last_accessed_at DESC
                    OFFSET $1
                )
                """,
                int(max_rows),
            )
            return int(result.split()[-1])

    async def invalidate_by_api_key(self, api_key_hash: str) -> int:
        if self._pool is None:
            return 0
        async with self._pool.acquire(timeout=5.0) as conn:
            result = await conn.execute(
                "DELETE FROM semantic_cache WHERE api_key_hash = $1",
                api_key_hash,
            )
            return int(result.split()[-1])
