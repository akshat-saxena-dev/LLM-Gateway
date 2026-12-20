"""Real-Redis single-flight stampede test: 20 concurrent identical requests."""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest
import redis.asyncio as aioredis

from gateway.cache.base import CacheLookupKey
from gateway.cache.redis_exact import RedisExactCache

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_b11_real_redis_20_concurrent_single_flight_and_lock_expiry() -> None:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    client = aioredis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.5)
    try:
        await client.ping()
    except Exception as exc:
        await client.aclose()
        pytest.fail(f"Real Redis not reachable at {redis_url}: {exc}")

    suffix = uuid.uuid4().hex[:8]
    cache = RedisExactCache(client, ttl_seconds=60, lock_ttl_ms=300)
    key = CacheLookupKey(
        namespace_hash=f"sf20-{suffix}",
        prompt_hash=f"ph-{suffix}",
        prompt_text="What is the capital of Japan?",
        api_key_hash="k",
        requested_model="gemini-3.1-flash-lite",
        embedding_model_version="gemini-embedding-001:768",
    )
    upstream_calls = 0

    async def worker() -> str:
        nonlocal upstream_calls
        hit = await cache.get(key)
        if hit is not None:
            return "hit"
        tok = await cache.acquire_lock(key)
        if tok is not None:
            try:
                upstream_calls += 1
                await asyncio.sleep(0.1)
                await cache.set(key, {"id": "resp-sf", "choices": []})
                return "leader"
            finally:
                await cache.release_lock(key, tok)
        # Waiters poll briefly until leader populates exact cache
        for _ in range(10):
            await asyncio.sleep(0.03)
            hit2 = await cache.get(key)
            if hit2 is not None:
                return "coalesced_hit"
        return "miss"

    try:
        outcomes = await asyncio.gather(*[worker() for _ in range(20)])
        assert upstream_calls == 1
        assert outcomes.count("leader") == 1
        assert outcomes.count("coalesced_hit") == 19

        # Confirm lock expiry releases a dead owner's lock
        dead_tok = await cache.acquire_lock(key)
        assert dead_tok is not None
        assert await cache.acquire_lock(key) is None
        await asyncio.sleep(0.4)  # > lock_ttl_ms=300ms
        new_tok = await cache.acquire_lock(key)
        assert new_tok is not None
        await cache.release_lock(key, new_tok)
    finally:
        await client.delete(cache.lock_key(key), cache.exact_key(key))
        await client.aclose()
