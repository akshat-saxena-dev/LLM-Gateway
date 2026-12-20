"""Unit tests for concurrency limits, rate limits, and per-key + global spend caps."""

from __future__ import annotations

import pytest

from gateway.core.errors import RateLimitError, ServiceUnavailableError
from gateway.services.limits_service import LimitsService


async def test_spend_cap_per_key_and_global(fake_redis) -> None:
    limits = LimitsService(
        redis_client=fake_redis,
        daily_spend_cap_per_key_micro_usd=100,
        daily_spend_cap_global_micro_usd=150,
    )

    res1 = await limits.reserve_spend("key1", 80)
    await limits.reconcile_spend(res1, 60)  # global=60, key1=60

    with pytest.raises(RateLimitError) as exc_key:
        await limits.reserve_spend("key1", 50)
    assert exc_key.value.code == "daily_spend_cap_exceeded"

    res2 = await limits.reserve_spend("key2", 80)  # global=140, key2=80
    assert res2.reserved_micro_usd == 80

    with pytest.raises(RateLimitError) as exc_global:
        await limits.reserve_spend("key3", 20)
    assert exc_global.value.code == "global_spend_cap_exceeded"


async def test_limits_fail_closed_when_redis_unavailable(fake_redis) -> None:
    fake_redis.fail_on_eval = True
    limits = LimitsService(redis_client=fake_redis)

    with pytest.raises(ServiceUnavailableError):
        await limits.check_rate_limit("key1")

    with pytest.raises(ServiceUnavailableError):
        await limits.reserve_spend("key1", 10)


async def test_concurrency_slot_enforces_per_key_limit(fake_redis) -> None:
    limits = LimitsService(
        redis_client=fake_redis,
        max_concurrency_global=4,
        max_concurrency_per_key=1,
    )

    async with limits.concurrency_slot("key1"):
        with pytest.raises(RateLimitError) as exc:
            async with limits.concurrency_slot("key1"):
                pass
        assert exc.value.code == "concurrency_limit_exceeded"
        # Different key is still allowed
        async with limits.concurrency_slot("key2"):
            pass
