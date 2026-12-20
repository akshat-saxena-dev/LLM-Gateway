"""Integration tests executing Redis Lua scripts against REAL Redis (docker-compose)."""

from __future__ import annotations

import asyncio
import os
import time
import uuid

import pytest
import redis.asyncio as aioredis

from gateway.core.config import ModelLimits
from gateway.core.errors import RateLimitError
from gateway.services.limits_service import LimitsService
from gateway.services.model_quota import ModelQuotaLimiter, model_quota_keys

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_real_redis_atomic_spend_cap_per_key_and_global() -> None:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    client = aioredis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.5)
    try:
        await client.ping()
    except Exception as exc:
        await client.aclose()
        pytest.fail(
            f"Real Redis is not reachable at {redis_url} ({exc}). "
            "Start it with: docker compose up -d redis"
        )

    suffix = uuid.uuid4().hex[:8]
    key_a = f"test-key-a-{suffix}"
    key_b = f"test-key-b-{suffix}"
    day = LimitsService._today_bucket()
    global_key = f"gw:spend:global:{day}"
    prev_global = await client.get(global_key)
    await client.delete(global_key)

    limits = LimitsService(
        redis_client=client,
        daily_spend_cap_per_key_micro_usd=100,
        daily_spend_cap_global_micro_usd=150,
    )

    try:
        results = await asyncio.gather(
            *[limits.reserve_spend(key_a, 40) for _ in range(10)],
            return_exceptions=True,
        )
        ok_a = [r for r in results if not isinstance(r, BaseException)]
        err_a = [r for r in results if isinstance(r, RateLimitError)]
        assert len(ok_a) == 2
        assert len(err_a) == 8
        assert all(e.code == "daily_spend_cap_exceeded" for e in err_a)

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
        await client.delete(f"gw:spend:{key_a}:{day}", f"gw:spend:{key_b}:{day}", global_key)
        if prev_global is not None:
            await client.set(global_key, prev_global, ex=48 * 3600)
        await client.aclose()


@pytest.mark.asyncio
async def test_real_redis_atomic_model_quota_rpm_and_tpm() -> None:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    client = aioredis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.5)
    try:
        await client.ping()
    except Exception as exc:
        await client.aclose()
        pytest.fail(
            f"Real Redis is not reachable at {redis_url} ({exc}). "
            "Start it with: docker compose up -d redis"
        )

    model_id = f"test/model-{uuid.uuid4().hex[:8]}"
    limiter = ModelQuotaLimiter(client)
    limits = ModelLimits(tier="free", rpm=3, rpd=10, tpm=100, tpd=500)
    now = time.time()
    minute_bucket = int(now // 60)
    day_bucket = ModelQuotaLimiter._day_bucket(now)

    try:
        # 10 concurrent reservations of 40 tokens each:
        # TPM=100 allows at most 2 (80 <= 100), RPM=3 would allow 3, so TPM caps at 2.
        decisions = await asyncio.gather(
            *[
                limiter.reserve_model_quota(
                    model_id=model_id,
                    limits=limits,
                    estimated_tokens=40,
                )
                for _ in range(10)
            ]
        )
        allowed = [d for d in decisions if d.allowed]
        denied = [d for d in decisions if not d.allowed]
        assert len(allowed) == 2
        assert len(denied) == 8
        assert all(d.reason == "tpm_exhausted" for d in denied)
    finally:
        await client.delete(*model_quota_keys(model_id, minute_bucket, day_bucket))
        await client.aclose()
