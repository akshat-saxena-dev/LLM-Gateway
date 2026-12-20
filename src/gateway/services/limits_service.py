"""Concurrency limits, Redis RPM rate limiting, and atomic daily spend caps.

Enforces daily spend caps BOTH per gateway API key AND globally using an atomic
Redis Lua reserve-then-reconcile script in integer micro-USD.
All Redis-backed limit checks are FAIL-CLOSED: if Redis is unavailable, requests
are rejected with 503 Service Unavailable.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

import redis.asyncio as aioredis

from gateway.core.errors import RateLimitError, ServiceUnavailableError

logger = logging.getLogger(__name__)

# Atomic per-key + global daily spend reservation script.
# KEYS[1] = per-key spend key (gw:spend:{key_hash}:{YYYY-MM-DD})
# KEYS[2] = global spend key  (gw:spend:global:{YYYY-MM-DD})
# ARGV[1] = amount_micro_usd to reserve (integer >= 0)
# ARGV[2] = per_key_cap_micro_usd (integer >= 0)
# ARGV[3] = global_cap_micro_usd (integer >= 0)
# ARGV[4] = ttl_seconds
# Returns: 1 (allowed), 0 (per-key cap exceeded), -1 (global cap exceeded)
RESERVE_SPEND_LUA = """
local key_spend = tonumber(redis.call('GET', KEYS[1]) or '0')
local global_spend = tonumber(redis.call('GET', KEYS[2]) or '0')
local amount = tonumber(ARGV[1])
local key_cap = tonumber(ARGV[2])
local global_cap = tonumber(ARGV[3])
local ttl = tonumber(ARGV[4])

if (key_spend + amount) > key_cap then
    return 0
end
if (global_spend + amount) > global_cap then
    return -1
end

local new_key = redis.call('INCRBY', KEYS[1], amount)
local new_global = redis.call('INCRBY', KEYS[2], amount)
if redis.call('TTL', KEYS[1]) < 0 then
    redis.call('EXPIRE', KEYS[1], ttl)
end
if redis.call('TTL', KEYS[2]) < 0 then
    redis.call('EXPIRE', KEYS[2], ttl)
end
return 1
"""

# Atomic delta reconciliation script (adjusts reserved amount to actual cost).
# KEYS[1] = per-key spend key
# KEYS[2] = global spend key
# ARGV[1] = delta_micro_usd (actual - reserved; can be negative)
# ARGV[2] = ttl_seconds
RECONCILE_SPEND_LUA = """
local delta = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
if delta == 0 then
    return 1
end

local k_val = tonumber(redis.call('GET', KEYS[1]) or '0') + delta
if k_val < 0 then k_val = 0 end
redis.call('SET', KEYS[1], tostring(k_val), 'EX', ttl)

local g_val = tonumber(redis.call('GET', KEYS[2]) or '0') + delta
if g_val < 0 then g_val = 0 end
redis.call('SET', KEYS[2], tostring(g_val), 'EX', ttl)
return 1
"""

# Atomic per-key RPM rate-limit script.
# KEYS[1] = gw:rl:{key_hash}:{minute_bucket}
# ARGV[1] = limit_rpm
# ARGV[2] = ttl_seconds
RATE_LIMIT_LUA = """
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
local limit = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
if current >= limit then
    return 0
end
local next_val = redis.call('INCR', KEYS[1])
if next_val == 1 then
    redis.call('EXPIRE', KEYS[1], ttl)
end
return 1
"""

_SPEND_TTL_SECONDS = 48 * 3600
_RATE_LIMIT_TTL_SECONDS = 120


@dataclass(slots=True)
class SpendReservation:
    api_key_hash: str
    day_bucket: str
    reserved_micro_usd: int
    reconciled: bool = False


class LimitsService:
    """Enforces concurrency, per-key RPM rate limits, and atomic spend caps."""

    def __init__(
        self,
        *,
        redis_client: aioredis.Redis | None,
        max_concurrency_global: int = 32,
        max_concurrency_per_key: int = 8,
        rate_limit_rpm_per_key: int = 60,
        daily_spend_cap_per_key_micro_usd: int = 1_000_000,
        daily_spend_cap_global_micro_usd: int = 5_000_000,
    ) -> None:
        self._redis = redis_client
        self._max_concurrency_global = max_concurrency_global
        self._max_concurrency_per_key = max_concurrency_per_key
        self._rate_limit_rpm_per_key = rate_limit_rpm_per_key
        self._daily_spend_cap_per_key_micro_usd = daily_spend_cap_per_key_micro_usd
        self._daily_spend_cap_global_micro_usd = daily_spend_cap_global_micro_usd

        self._global_in_flight = 0
        self._per_key_in_flight: dict[str, int] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _today_bucket() -> str:
        return datetime.now(tz=UTC).strftime("%Y-%m-%d")

    @staticmethod
    def spend_keys(api_key_hash: str, day_bucket: str) -> tuple[str, str]:
        return (
            f"gw:spend:{api_key_hash}:{day_bucket}",
            f"gw:spend:global:{day_bucket}",
        )

    @asynccontextmanager
    async def concurrency_slot(self, api_key_hash: str) -> AsyncIterator[None]:
        async with self._lock:
            if self._global_in_flight >= self._max_concurrency_global:
                raise RateLimitError(
                    "Global concurrency limit reached.",
                    code="concurrency_limit_exceeded",
                    retry_after=1,
                )
            key_current = self._per_key_in_flight.get(api_key_hash, 0)
            if key_current >= self._max_concurrency_per_key:
                raise RateLimitError(
                    "Per-key concurrency limit reached.",
                    code="concurrency_limit_exceeded",
                    retry_after=1,
                )
            self._global_in_flight += 1
            self._per_key_in_flight[api_key_hash] = key_current + 1

        try:
            yield
        finally:
            async with self._lock:
                self._global_in_flight = max(0, self._global_in_flight - 1)
                remaining = self._per_key_in_flight.get(api_key_hash, 1) - 1
                if remaining <= 0:
                    self._per_key_in_flight.pop(api_key_hash, None)
                else:
                    self._per_key_in_flight[api_key_hash] = remaining

    def _require_redis(self) -> aioredis.Redis:
        if self._redis is None:
            raise ServiceUnavailableError(
                "Rate and spend limit backend is unavailable.",
                code="limits_backend_unavailable",
            )
        return self._redis

    async def check_rate_limit(self, api_key_hash: str) -> None:
        redis_client = self._require_redis()
        minute_bucket = int(time.time() // 60)
        rl_key = f"gw:rl:{api_key_hash}:{minute_bucket}"
        try:
            allowed = await redis_client.eval(
                RATE_LIMIT_LUA,
                1,
                rl_key,
                str(self._rate_limit_rpm_per_key),
                str(_RATE_LIMIT_TTL_SECONDS),
            )
        except Exception as exc:
            logger.error("rate_limit_check_failed", exc_info=True)
            raise ServiceUnavailableError(
                "Unable to verify rate limit.",
                code="limits_backend_unavailable",
            ) from exc

        if int(allowed) != 1:
            retry_after = max(1, 60 - int(time.time() % 60))
            raise RateLimitError(
                "Per-key request rate limit exceeded.",
                code="rate_limit_exceeded",
                retry_after=retry_after,
            )

    async def reserve_spend(
        self,
        api_key_hash: str,
        estimated_micro_usd: int,
    ) -> SpendReservation:
        redis_client = self._require_redis()
        day_bucket = self._today_bucket()
        key_spend, global_spend = self.spend_keys(api_key_hash, day_bucket)
        amount = max(0, int(estimated_micro_usd))
        try:
            status = await redis_client.eval(
                RESERVE_SPEND_LUA,
                2,
                key_spend,
                global_spend,
                str(amount),
                str(self._daily_spend_cap_per_key_micro_usd),
                str(self._daily_spend_cap_global_micro_usd),
                str(_SPEND_TTL_SECONDS),
            )
        except Exception as exc:
            logger.error("spend_reservation_failed", exc_info=True)
            raise ServiceUnavailableError(
                "Unable to verify daily spend cap.",
                code="limits_backend_unavailable",
            ) from exc

        result = int(status)
        if result == 0:
            raise RateLimitError(
                "Per-key daily spend cap exceeded.",
                code="daily_spend_cap_exceeded",
            )
        if result == -1:
            raise RateLimitError(
                "Global daily spend cap exceeded.",
                code="global_spend_cap_exceeded",
            )

        return SpendReservation(
            api_key_hash=api_key_hash,
            day_bucket=day_bucket,
            reserved_micro_usd=amount,
        )

    async def reconcile_spend(
        self,
        reservation: SpendReservation,
        actual_micro_usd: int,
    ) -> None:
        if reservation.reconciled or self._redis is None:
            return
        delta = max(0, int(actual_micro_usd)) - reservation.reserved_micro_usd
        key_spend, global_spend = self.spend_keys(reservation.api_key_hash, reservation.day_bucket)
        reservation.reconciled = True
        try:
            await self._redis.eval(
                RECONCILE_SPEND_LUA,
                2,
                key_spend,
                global_spend,
                str(delta),
                str(_SPEND_TTL_SECONDS),
            )
        except Exception:
            logger.warning("spend_reconciliation_failed", exc_info=True)
