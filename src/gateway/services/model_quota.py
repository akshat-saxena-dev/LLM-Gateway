"""Atomic per-model Redis quota limiter for RPM, RPD, TPM, and TPD.

Tracks request counts and estimated tokens (prompt + max_tokens) per model ID.
- For chat models: hitting a local quota is normal flow (returns allowed=False
  with reason and retry_after so the gateway skips to the next fallback model).
  If all candidates in the fallback chain are exhausted, the gateway returns
  a clean OpenAI-format 429 with Retry-After.
- For embedding calls: hitting a local quota or Redis error FAILS OPEN
  (semantic cache miss) without delaying the user.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime

import redis.asyncio as aioredis

from gateway.core.config import ModelLimits

logger = logging.getLogger(__name__)

# Atomic per-model quota reservation Lua script.
# KEYS[1] = gw:mquota:{model}:rpm:{minute_bucket}
# KEYS[2] = gw:mquota:{model}:rpd:{day_bucket}
# KEYS[3] = gw:mquota:{model}:tpm:{minute_bucket}
# KEYS[4] = gw:mquota:{model}:tpd:{day_bucket}
# ARGV[1] = estimated_tokens (int >= 0)
# ARGV[2] = rpm_limit (0 means unlimited)
# ARGV[3] = rpd_limit (0 means unlimited)
# ARGV[4] = tpm_limit (0 means unlimited)
# ARGV[5] = tpd_limit (0 means unlimited)
# ARGV[6] = minute_ttl_seconds
# ARGV[7] = day_ttl_seconds
# Returns: 1 (allowed), -1 (rpm), -2 (rpd), -3 (tpm), -4 (tpd)
RESERVE_MODEL_QUOTA_LUA = """
local est_tokens = tonumber(ARGV[1])
local rpm_lim = tonumber(ARGV[2])
local rpd_lim = tonumber(ARGV[3])
local tpm_lim = tonumber(ARGV[4])
local tpd_lim = tonumber(ARGV[5])
local min_ttl = tonumber(ARGV[6])
local day_ttl = tonumber(ARGV[7])

local cur_rpm = tonumber(redis.call('GET', KEYS[1]) or '0')
local cur_rpd = tonumber(redis.call('GET', KEYS[2]) or '0')
local cur_tpm = tonumber(redis.call('GET', KEYS[3]) or '0')
local cur_tpd = tonumber(redis.call('GET', KEYS[4]) or '0')

if rpm_lim > 0 and (cur_rpm + 1) > rpm_lim then
    return -1
end
if rpd_lim > 0 and (cur_rpd + 1) > rpd_lim then
    return -2
end
if tpm_lim > 0 and (cur_tpm + est_tokens) > tpm_lim then
    return -3
end
if tpd_lim > 0 and (cur_tpd + est_tokens) > tpd_lim then
    return -4
end

redis.call('INCRBY', KEYS[1], 1)
if redis.call('TTL', KEYS[1]) < 0 then
    redis.call('EXPIRE', KEYS[1], min_ttl)
end
redis.call('INCRBY', KEYS[2], 1)
if redis.call('TTL', KEYS[2]) < 0 then
    redis.call('EXPIRE', KEYS[2], day_ttl)
end
if est_tokens > 0 then
    redis.call('INCRBY', KEYS[3], est_tokens)
    if redis.call('TTL', KEYS[3]) < 0 then
        redis.call('EXPIRE', KEYS[3], min_ttl)
    end
    redis.call('INCRBY', KEYS[4], est_tokens)
    if redis.call('TTL', KEYS[4]) < 0 then
        redis.call('EXPIRE', KEYS[4], day_ttl)
    end
end
return 1
"""

# Reconcile estimated tokens with actual tokens used after completion.
# KEYS[1] = tpm key, KEYS[2] = tpd key
# ARGV[1] = token_delta (actual - reserved; can be negative)
# ARGV[2] = min_ttl, ARGV[3] = day_ttl
RECONCILE_MODEL_TOKENS_LUA = """
local delta = tonumber(ARGV[1])
local min_ttl = tonumber(ARGV[2])
local day_ttl = tonumber(ARGV[3])
if delta == 0 then
    return 1
end

local tpm_val = tonumber(redis.call('GET', KEYS[1]) or '0') + delta
if tpm_val < 0 then tpm_val = 0 end
redis.call('SET', KEYS[1], tostring(tpm_val), 'EX', min_ttl)

local tpd_val = tonumber(redis.call('GET', KEYS[2]) or '0') + delta
if tpd_val < 0 then tpd_val = 0 end
redis.call('SET', KEYS[2], tostring(tpd_val), 'EX', day_ttl)
return 1
"""

_MINUTE_TTL_SECONDS = 120
_DAY_TTL_SECONDS = 48 * 3600

# Atomic shared daily Gemini 3.x Flash escalation cap Lua script.
# KEYS[1] = gw:escalation:gemini_flash:{YYYY-MM-DD}
# ARGV[1] = daily_cap (int >= 0)
# ARGV[2] = ttl_seconds
# Returns: 1 (reserved), 0 (cap reached)
RESERVE_ESCALATION_CAP_LUA = """
local cap = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
if cap <= 0 then
    return 0
end
local cur = tonumber(redis.call('GET', KEYS[1]) or '0')
if cur >= cap then
    return 0
end
local next_val = redis.call('INCR', KEYS[1])
if next_val == 1 then
    redis.call('EXPIRE', KEYS[1], ttl)
end
return 1
"""

_CODE_TO_REASON = {
    -1: "rpm_exhausted",
    -2: "rpd_exhausted",
    -3: "tpm_exhausted",
    -4: "tpd_exhausted",
}


@dataclass(slots=True)
class ModelQuotaReservation:
    model_id: str
    minute_bucket: int
    day_bucket: str
    reserved_tokens: int
    reconciled: bool = False


@dataclass(slots=True)
class QuotaDecision:
    allowed: bool
    reservation: ModelQuotaReservation | None = None
    reason: str | None = None
    retry_after_seconds: int = 1


def _seconds_until_next_minute(now: float) -> int:
    return max(1, 60 - int(now % 60))


def _seconds_until_next_day(now: float) -> int:
    return max(1, 86400 - int(now % 86400))


def model_quota_keys(
    model_id: str,
    minute_bucket: int,
    day_bucket: str,
) -> tuple[str, str, str, str]:
    safe_model = model_id.replace("/", ":")
    return (
        f"gw:mquota:{safe_model}:rpm:{minute_bucket}",
        f"gw:mquota:{safe_model}:rpd:{day_bucket}",
        f"gw:mquota:{safe_model}:tpm:{minute_bucket}",
        f"gw:mquota:{safe_model}:tpd:{day_bucket}",
    )


class ModelQuotaLimiter:
    """Enforces atomic per-model RPM, RPD, TPM, and TPD quotas in Redis."""

    def __init__(self, redis_client: aioredis.Redis | None) -> None:
        self._redis = redis_client

    @staticmethod
    def _day_bucket(now: float) -> str:
        return datetime.fromtimestamp(now, tz=UTC).strftime("%Y-%m-%d")

    async def reserve_model_quota(
        self,
        *,
        model_id: str,
        limits: ModelLimits,
        estimated_tokens: int,
    ) -> QuotaDecision:
        """Attempt to reserve 1 request and estimated_tokens for model_id.

        Returns QuotaDecision(allowed=False, ...) on exhaustion without raising.
        """
        if self._redis is None:
            return QuotaDecision(allowed=True, reason="no_redis_configured")

        now = time.time()
        minute_bucket = int(now // 60)
        day_bucket = self._day_bucket(now)
        k_rpm, k_rpd, k_tpm, k_tpd = model_quota_keys(model_id, minute_bucket, day_bucket)
        est = max(0, int(estimated_tokens))

        try:
            code = int(
                await self._redis.eval(
                    RESERVE_MODEL_QUOTA_LUA,
                    4,
                    k_rpm,
                    k_rpd,
                    k_tpm,
                    k_tpd,
                    str(est),
                    str(limits.rpm or 0),
                    str(limits.rpd or 0),
                    str(limits.tpm or 0),
                    str(limits.tpd or 0),
                    str(_MINUTE_TTL_SECONDS),
                    str(_DAY_TTL_SECONDS),
                )
            )
        except Exception:
            logger.warning(
                "model_quota_redis_error",
                extra={"model": model_id},
                exc_info=True,
            )
            # Fail open on tracker error so upstream and spend cap remain authoritative.
            return QuotaDecision(allowed=True, reason="quota_backend_error")

        if code == 1:
            return QuotaDecision(
                allowed=True,
                reservation=ModelQuotaReservation(
                    model_id=model_id,
                    minute_bucket=minute_bucket,
                    day_bucket=day_bucket,
                    reserved_tokens=est,
                ),
            )

        reason = _CODE_TO_REASON.get(code, "quota_exhausted")
        retry_after = (
            _seconds_until_next_day(now)
            if code in (-2, -4)
            else _seconds_until_next_minute(now)
        )
        return QuotaDecision(
            allowed=False,
            reason=reason,
            retry_after_seconds=retry_after,
        )

    async def reconcile_tokens(
        self,
        reservation: ModelQuotaReservation | None,
        actual_tokens: int,
    ) -> None:
        if reservation is None or reservation.reconciled or self._redis is None:
            return
        delta = max(0, int(actual_tokens)) - reservation.reserved_tokens
        reservation.reconciled = True
        if delta == 0:
            return
        _, _, k_tpm, k_tpd = model_quota_keys(
            reservation.model_id,
            reservation.minute_bucket,
            reservation.day_bucket,
        )
        try:
            await self._redis.eval(
                RECONCILE_MODEL_TOKENS_LUA,
                2,
                k_tpm,
                k_tpd,
                str(delta),
                str(_MINUTE_TTL_SECONDS),
                str(_DAY_TTL_SECONDS),
            )
        except Exception:
            logger.warning(
                "model_quota_reconcile_failed",
                extra={"model": reservation.model_id},
                exc_info=True,
            )

    async def try_reserve_embedding_quota(
        self,
        *,
        embedding_model: str,
        limits: ModelLimits,
        estimated_tokens: int,
    ) -> ModelQuotaReservation | None:
        """Reserve Gemini embedding RPM/RPD/TPM quota.

        FAIL-OPEN contract: returns None (treat as semantic cache miss) when
        the limit is exhausted or Redis errors, never raising or delaying.
        """
        decision = await self.reserve_model_quota(
            model_id=f"embed:{embedding_model}",
            limits=limits,
            estimated_tokens=estimated_tokens,
        )
        if not decision.allowed:
            logger.info(
                "embedding_quota_exhausted_fail_open",
                extra={
                    "model": embedding_model,
                    "reason": decision.reason,
                    "retry_after_seconds": decision.retry_after_seconds,
                },
            )
            return None
        return decision.reservation

    @staticmethod
    def cooldown_key(model_id: str) -> str:
        return f"gw:mcooldown:{model_id.replace('/', ':')}"

    async def set_cooldown(self, model_id: str, retry_after_seconds: float | None) -> int:
        """Record a per-model 429 cooldown in Redis (capped at 60s). Returns applied TTL."""
        ttl = 5 if retry_after_seconds is None else max(1, min(60, int(retry_after_seconds)))
        if self._redis is None:
            return ttl
        try:
            await self._redis.set(self.cooldown_key(model_id), "1", ex=ttl)
        except Exception:
            logger.warning("model_cooldown_set_failed", extra={"model": model_id}, exc_info=True)
        return ttl

    async def get_cooldown_ttl(self, model_id: str) -> int:
        """Return remaining cooldown seconds for model_id, or 0 if not in cooldown."""
        if self._redis is None:
            return 0
        try:
            ttl = int(await self._redis.ttl(self.cooldown_key(model_id)))
            return max(0, ttl)
        except Exception:
            logger.warning("model_cooldown_get_failed", extra={"model": model_id}, exc_info=True)
            return 0

    @staticmethod
    def escalation_cap_key(day_bucket: str) -> str:
        """Shared daily escalation cap key across gemini-3.6-flash and gemini-3.8-flash."""
        return f"gw:escalation:gemini_flash:{day_bucket}"

    async def reserve_escalation_slot(self, daily_cap: int) -> bool:
        """Atomically reserve one slot from the shared daily Gemini 3.x Flash escalation cap.

        Uses the same UTC day boundary as Phase 1 RPD limits.
        """
        if daily_cap <= 0:
            return False
        if self._redis is None:
            return True
        key = self.escalation_cap_key(self._day_bucket(time.time()))
        try:
            allowed = int(
                await self._redis.eval(
                    RESERVE_ESCALATION_CAP_LUA,
                    1,
                    key,
                    str(int(daily_cap)),
                    str(_DAY_TTL_SECONDS),
                )
            )
            return allowed == 1
        except Exception:
            logger.warning("escalation_cap_redis_error", exc_info=True)
            return False

    async def read_headroom_snapshot(
        self,
        model_ids: list[str],
    ) -> dict[str, dict[str, int]]:
        """Read-only pipelined Redis snapshot for routing filters (ONE round trip).

        Never mutates or reserves any quota counter. Returns empty dict on Redis error
        so routing fails open (the real atomic limiter still enforces at attempt time).
        """
        if self._redis is None or not model_ids:
            return {}
        now = time.time()
        minute_bucket = int(now // 60)
        day_bucket = self._day_bucket(now)
        try:
            pipe = self._redis.pipeline(transaction=False)
            for m_id in model_ids:
                k_rpm, k_rpd, k_tpm, k_tpd = model_quota_keys(m_id, minute_bucket, day_bucket)
                pipe.mget(k_rpm, k_rpd, k_tpm, k_tpd)
                pipe.ttl(self.cooldown_key(m_id))
            results = await pipe.execute()
        except Exception:
            logger.warning("routing_headroom_redis_error_fail_open", exc_info=True)
            return {}

        snapshot: dict[str, dict[str, int]] = {}
        for i, m_id in enumerate(model_ids):
            counts = results[i * 2] or [None, None, None, None]
            cd_ttl = int(results[i * 2 + 1] or -2)
            snapshot[m_id] = {
                "rpm": int(counts[0] or 0),
                "rpd": int(counts[1] or 0),
                "tpm": int(counts[2] or 0),
                "tpd": int(counts[3] or 0),
                "cooldown_ttl": max(0, cd_ttl),
            }
        return snapshot
