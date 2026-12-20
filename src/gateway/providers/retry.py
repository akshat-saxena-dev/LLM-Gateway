"""Retry policy with exponential backoff, jitter, and Retry-After handling."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable

from gateway.core.errors import ProviderError

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


def is_retryable_status(status_code: int) -> bool:
    return status_code in RETRYABLE_STATUS_CODES


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse numeric Retry-After seconds header, capped to a safe bound."""
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
    except ValueError:
        return None
    if seconds < 0:
        return None
    return min(seconds, 30.0)


def compute_backoff_seconds(
    attempt: int,
    *,
    base_delay: float = 0.25,
    max_delay: float = 4.0,
    retry_after: float | None = None,
) -> float:
    if retry_after is not None:
        return min(retry_after, max_delay)
    exp_delay = min(max_delay, base_delay * (2**attempt))
    return random.uniform(exp_delay * 0.5, exp_delay)


async def execute_with_retry[T](
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    base_delay: float = 0.25,
    max_delay: float = 4.0,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[T, int]:
    """Run an async operation, retrying only retryable ProviderError instances.

    Returns (result, total_attempts).
    """
    attempts = 0
    while True:
        attempts += 1
        try:
            return await operation(), attempts
        except ProviderError as exc:
            if not exc.retryable or attempts > max_retries:
                raise
            delay = compute_backoff_seconds(
                attempts - 1,
                base_delay=base_delay,
                max_delay=max_delay,
                retry_after=exc.retry_after,
            )
            await sleep_fn(delay)
