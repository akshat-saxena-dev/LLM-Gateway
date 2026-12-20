"""asyncpg connection pool configured for Neon PgBouncer transaction mode."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

import asyncpg

logger = logging.getLogger(__name__)


async def create_db_pool(
    database_url: str,
    *,
    min_size: int = 1,
    max_size: int = 10,
    command_timeout: float = 10.0,
    init_conn: Callable[[asyncpg.Connection], Awaitable[Any]] | None = None,
) -> asyncpg.Pool:
    """Create a pooled asyncpg client compatible with Neon PgBouncer transaction mode.

    statement_cache_size=0 is mandatory when connecting through PgBouncer in
    transaction pooling mode to prevent prepared-statement collisions.
    """
    return await asyncpg.create_pool(
        dsn=database_url,
        min_size=min_size,
        max_size=max_size,
        command_timeout=command_timeout,
        statement_cache_size=0,
        init=init_conn,
    )


async def check_db_health(pool: asyncpg.Pool | None, timeout: float = 2.0) -> bool:
    if pool is None:
        return False
    try:
        async with pool.acquire(timeout=timeout) as conn:
            result = await conn.fetchval("SELECT 1", timeout=timeout)
            return result == 1
    except Exception:
        logger.warning("db_health_check_failed", exc_info=True)
        return False
