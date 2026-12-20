"""Redis exact-match cache with single-flight lock (SET NX PX + Lua owner release)."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

import redis.asyncio as aioredis

from gateway.cache.base import CacheLookupKey, ExactCacheBackend

logger = logging.getLogger(__name__)

# Atomic owner-checked lock release Lua script.
RELEASE_LOCK_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
else
    return 0
end
"""


class RedisExactCache(ExactCacheBackend):
    """Fail-open Redis exact response cache with stampede protection."""

    def __init__(
        self,
        redis_client: aioredis.Redis | None,
        *,
        ttl_seconds: int = 3600,
        lock_ttl_ms: int = 15000,
        max_response_bytes: int = 131_072,
    ) -> None:
        self._redis = redis_client
        self._ttl_seconds = ttl_seconds
        self._lock_ttl_ms = lock_ttl_ms
        self._max_response_bytes = max_response_bytes

    @staticmethod
    def exact_key(key: CacheLookupKey) -> str:
        return f"gw:exact:{key.namespace_hash}:{key.prompt_hash}"

    @staticmethod
    def lock_key(key: CacheLookupKey) -> str:
        return f"gw:lock:{key.namespace_hash}:{key.prompt_hash}"

    async def get(self, key: CacheLookupKey) -> dict[str, Any] | None:
        if self._redis is None:
            return None
        try:
            raw = await self._redis.get(self.exact_key(key))
            if not raw:
                return None
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except Exception:
            logger.warning("exact_cache_get_failed", exc_info=True)
            return None

    async def set(self, key: CacheLookupKey, response_json: dict[str, Any]) -> None:
        if self._redis is None:
            return
        try:
            serialized = json.dumps(response_json, ensure_ascii=False)
            if len(serialized.encode("utf-8")) > self._max_response_bytes:
                return
            await self._redis.set(self.exact_key(key), serialized, ex=self._ttl_seconds)
        except Exception:
            logger.warning("exact_cache_set_failed", exc_info=True)

    async def acquire_lock(self, key: CacheLookupKey) -> str | None:
        if self._redis is None:
            return None
        token = uuid.uuid4().hex
        try:
            acquired = await self._redis.set(
                self.lock_key(key),
                token,
                nx=True,
                px=self._lock_ttl_ms,
            )
            return token if acquired else None
        except Exception:
            logger.warning("single_flight_lock_acquire_failed", exc_info=True)
            return None

    async def release_lock(self, key: CacheLookupKey, token: str) -> None:
        if self._redis is None or not token:
            return
        try:
            await self._redis.eval(RELEASE_LOCK_LUA, 1, self.lock_key(key), token)
        except Exception:
            logger.warning("single_flight_lock_release_failed", exc_info=True)
