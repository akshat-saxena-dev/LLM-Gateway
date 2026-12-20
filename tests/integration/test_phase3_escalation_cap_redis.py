"""Real-Redis atomic shared escalation cap test (30 concurrent reserves, cap 10)."""

from __future__ import annotations

import asyncio
import os
import time

import pytest
import redis.asyncio as aioredis

from gateway.services.model_quota import ModelQuotaLimiter

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_real_redis_escalation_cap_30_concurrent_allows_exact_10() -> None:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    client = aioredis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.5)
    try:
        await client.ping()
    except Exception as exc:
        await client.aclose()
        pytest.fail(f"Real Redis not reachable at {redis_url}: {exc}")

    day = ModelQuotaLimiter._day_bucket(time.time())
    key = ModelQuotaLimiter.escalation_cap_key(day)
    prev = await client.get(key)
    await client.delete(key)
    limiter = ModelQuotaLimiter(client)

    try:
        results = await asyncio.gather(
            *[limiter.reserve_escalation_slot(10) for _ in range(30)]
        )
        assert results.count(True) == 10
        assert results.count(False) == 20
    finally:
        await client.delete(key)
        if prev is not None:
            await client.set(key, prev, ex=48 * 3600)
        await client.aclose()
