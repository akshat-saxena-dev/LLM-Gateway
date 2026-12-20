"""Async Redis client factory and health check."""

from __future__ import annotations

import logging

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)


def create_redis_client(
    redis_url: str,
    *,
    socket_connect_timeout: float = 2.0,
    socket_timeout: float = 2.0,
    max_connections: int = 50,
) -> aioredis.Redis:
    return aioredis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=socket_connect_timeout,
        socket_timeout=socket_timeout,
        max_connections=max_connections,
    )


async def check_redis_health(client: aioredis.Redis | None) -> bool:
    if client is None:
        return False
    try:
        return bool(await client.ping())
    except Exception:
        logger.warning("redis_health_check_failed", exc_info=True)
        return False
