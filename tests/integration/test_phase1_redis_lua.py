"""Integration tests executing Redis Lua scripts against REAL Redis (docker-compose)."""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest
import redis.asyncio as aioredis

from gateway.core.errors import RateLimitError
from gateway.services.limits_service import LimitsService

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_real_redis_atomic_spend_cap_per_key_and_global() -> None:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    client = aioredis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.5)
    try:
        await client.ping()
    except Exception:
        await client.aclose()
        pytest.skip("Real Redis is not reachable; start docker-compose redis service to run.")

    suffix = uuid.uuid4().hex[:8]
    key_a = f"test-key-a-{suffix}"
    key_b = f"test-key-b-{suffix}"
    limits = LimitsService(
        redis_client=client,
        daily_spend_cap_per_key_micro_usd=100,
        daily_spend_cap_global_micro_usd=150,
    )

    try:
        # Fire 10 concurrent reservations of 40 micro-USD against key_a (cap 100)
        # Only 2 should succeed (80 <= 100); 3rd would be 120 > 100.
        results = await asyncio.gather(
            *[limits.reserve_spend(key_a, 40) for _ in range(10)],
            return_exceptions=True,
        )
        ok_a = [r for r in results if not isinstance(r, BaseException)]
        err_a = [r for r in results if isinstance(r, RateLimitError)]
        assert len(ok_a) == 2
        assert len(err_a) == 8
        assert all(e.code == "daily_spend_cap_exceeded" for e in err_a)

        # Now global spend is 80 / 150. Firing concurrent 40 micro-USD on key_b
        # should allow exactly 1 (global=120), rejecting the rest with global_spend_cap_exceeded.
        results_b = await asyncio.gather(
            *[limits.reserve_spend(key_b, 40) for _ in range(5)],
            return_exceptions=True,
        )
        ok_b = [r for r in results_b if not isinstance(r, BaseException)]
        err_b = [r for r in results_b if isinstance(r, RateLimitError)]
        assert len(ok_b) == 1
        assert len(err_b) == 4
        assert all(e.code == "global_spend_cap_exceeded" for e in err_b)
    finally:
        day = LimitsService._today_bucket()
        await client.delete(
            f"gw:spend:{key_a}:{day}",
            f"gw:spend:{key_b}:{day}",
            f"gw:spend:global:{day}",
        )
        await client.aclose()
