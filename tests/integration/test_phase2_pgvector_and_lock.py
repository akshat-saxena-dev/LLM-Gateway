"""Integration tests for Phase 2 against REAL Redis and LOCAL pgvector Docker container.

NEVER connects to Neon. Uses docker-compose `pgvector` service on localhost:5433.
"""

from __future__ import annotations

import asyncio
import math
import os
import uuid

import pytest
import redis.asyncio as aioredis

from gateway.cache.base import CacheLookupKey
from gateway.cache.redis_exact import RedisExactCache
from gateway.storage.cache_repo import SemanticCacheRepo, init_pgvector_connection
from gateway.storage.db import create_db_pool

pytestmark = pytest.mark.integration

LOCAL_PGVECTOR_URL = os.getenv(
    "LOCAL_PGVECTOR_URL",
    "postgresql://gwtest:gwtest_local_only@localhost:5433/gwtest",
)


def _unit_vec(idx: int, dims: int = 768, noise: float = 0.0) -> list[float]:
    v = [0.0] * dims
    v[idx % dims] = 1.0
    if noise:
        v[(idx + 1) % dims] = noise
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


@pytest.mark.asyncio
async def test_real_redis_single_flight_lock_and_owner_release() -> None:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    client = aioredis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.5)
    try:
        await client.ping()
    except Exception as exc:
        await client.aclose()
        pytest.fail(f"Real Redis not reachable at {redis_url}: {exc}")

    cache = RedisExactCache(client, ttl_seconds=60, lock_ttl_ms=5000)
    suffix = uuid.uuid4().hex[:8]
    key = CacheLookupKey(
        namespace_hash=f"ns-{suffix}",
        prompt_hash=f"ph-{suffix}",
        prompt_text="test",
        api_key_hash="k",
        requested_model="gemini-3.1-flash-lite",
        embedding_model_version="gemini-embedding-001:768",
    )
    try:
        # 10 concurrent lock attempts -> exactly 1 acquires
        tokens = await asyncio.gather(*[cache.acquire_lock(key) for _ in range(10)])
        winners = [t for t in tokens if t is not None]
        assert len(winners) == 1
        winner = winners[0]

        # Wrong token MUST NOT release the lock
        await cache.release_lock(key, "wrong-owner-token")
        assert await cache.acquire_lock(key) is None

        # Correct owner releases the lock cleanly
        await cache.release_lock(key, winner)
        reacquired = await cache.acquire_lock(key)
        assert reacquired is not None
        await cache.release_lock(key, reacquired)
    finally:
        await client.delete(cache.lock_key(key), cache.exact_key(key))
        await client.aclose()


@pytest.mark.asyncio
async def test_local_pgvector_hnsw_iterative_scan_small_namespace_in_large_table() -> None:
    """Create schema ONLY inside local pgvector container, never Neon.

    Populates 200 vectors in a decoy namespace and 2 vectors in a tiny target namespace,
    then verifies hnsw.iterative_scan=relaxed_order + hnsw.ef_search returns the target rows.
    """
    try:
        # Ensure pgvector extension exists in LOCAL test container before registering codec
        import asyncpg

        bootstrap = await asyncpg.connect(LOCAL_PGVECTOR_URL)
        try:
            await bootstrap.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
            await bootstrap.execute("CREATE EXTENSION IF NOT EXISTS vector")
        finally:
            await bootstrap.close()

        pool = await create_db_pool(
            LOCAL_PGVECTOR_URL,
            min_size=1,
            max_size=4,
            init_conn=init_pgvector_connection,
        )
    except Exception as exc:
        pytest.fail(
            f"Local pgvector container not reachable at {LOCAL_PGVECTOR_URL} ({exc}). "
            "Start it with: docker compose up -d pgvector"
        )

    suffix = uuid.uuid4().hex[:8]
    decoy_ns = f"decoy-{suffix}"
    target_ns = f"target-{suffix}"
    repo = SemanticCacheRepo(pool, ef_search=100)

    try:
        async with pool.acquire() as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    namespace_hash TEXT NOT NULL,
                    api_key_hash TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    prompt_text TEXT NOT NULL,
                    response_json JSONB NOT NULL,
                    embedding vector(768) NOT NULL,
                    embedding_model_version TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    served_model TEXT NOT NULL,
                    token_count_prompt INTEGER NOT NULL DEFAULT 0,
                    token_count_completion INTEGER NOT NULL DEFAULT 0,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    last_accessed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    expires_at TIMESTAMPTZ NOT NULL
                )
                """
            )
            await conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS uq_semantic_cache_ns_prompt
                ON semantic_cache (namespace_hash, prompt_hash)
                """
            )
            await conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_semantic_cache_embedding_hnsw
                ON semantic_cache USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64)
                """
            )

        # Insert 200 rows in decoy namespace all very close to axis 0
        for i in range(200):
            await repo.upsert_entry(
                namespace_hash=decoy_ns,
                api_key_hash=f"decoy-key-{suffix}",
                prompt_hash=f"p-{i}",
                prompt_text=f"decoy prompt {i}",
                response_json={"id": f"d-{i}", "choices": []},
                embedding=_unit_vec(0, noise=0.001 * (i + 1)),
                embedding_model_version="gemini-embedding-001:768",
                requested_model="gemini-3.1-flash-lite",
                served_model="gemini-3.1-flash-lite",
                token_count_prompt=5,
                token_count_completion=5,
                ttl_seconds=3600,
            )

        # Insert 2 rows in tiny target namespace near axis 0
        target_vec = _unit_vec(0, noise=0.02)
        await repo.upsert_entry(
            namespace_hash=target_ns,
            api_key_hash=f"target-key-{suffix}",
            prompt_hash="t-0",
            prompt_text="What is the capital of France?",
            response_json={"id": "target-0", "choices": []},
            embedding=target_vec,
            embedding_model_version="gemini-embedding-001:768",
            requested_model="gemini-3.1-flash-lite",
            served_model="gemini-3.1-flash-lite",
            token_count_prompt=6,
            token_count_completion=2,
            ttl_seconds=3600,
        )

        # Query ONLY target namespace — iterative_scan MUST find it despite 200 closer decoys!
        found = await repo.find_candidates(
            namespace_hash=target_ns,
            embedding=target_vec,
            min_similarity=0.90,
            limit=3,
            timeout_seconds=2.0,
        )
        assert len(found) == 1
        assert found[0].prompt_text == "What is the capital of France?"
        assert found[0].similarity > 0.99

        # Invalidation test
        deleted = await repo.invalidate_by_api_key(f"target-key-{suffix}")
        assert deleted == 1
    finally:
        async with pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM semantic_cache WHERE namespace_hash = ANY($1::text[])",
                [decoy_ns, target_ns],
            )
        await pool.close()
