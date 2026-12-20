"""Per-provider circuit breaker state machine."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class _ProviderBreaker:
    state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    opened_at: float = 0.0
    half_open_probe_in_flight: bool = False


class CircuitBreakerRegistry:
    """Tracks independent closed/open/half-open state for each provider."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        reset_timeout_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._reset_timeout_seconds = reset_timeout_seconds
        self._clock = clock
        self._breakers: dict[str, _ProviderBreaker] = {}

    def _get(self, provider: str) -> _ProviderBreaker:
        breaker = self._breakers.get(provider)
        if breaker is None:
            breaker = _ProviderBreaker()
            self._breakers[provider] = breaker
        return breaker

    def state(self, provider: str) -> CircuitState:
        breaker = self._get(provider)
        if (
            breaker.state == CircuitState.OPEN
            and (self._clock() - breaker.opened_at) >= self._reset_timeout_seconds
        ):
            breaker.state = CircuitState.HALF_OPEN
            breaker.half_open_probe_in_flight = False
        return breaker.state

    def allow_request(self, provider: str) -> bool:
        current = self.state(provider)
        breaker = self._get(provider)
        if current == CircuitState.CLOSED:
            return True
        if current == CircuitState.OPEN:
            return False
        # HALF_OPEN: permit exactly one probe request at a time
        if not breaker.half_open_probe_in_flight:
            breaker.half_open_probe_in_flight = True
            return True
        return False

    def record_success(self, provider: str) -> None:
        breaker = self._get(provider)
        breaker.state = CircuitState.CLOSED
        breaker.consecutive_failures = 0
        breaker.opened_at = 0.0
        breaker.half_open_probe_in_flight = False

    def record_failure(self, provider: str) -> None:
        breaker = self._get(provider)
        if breaker.state == CircuitState.HALF_OPEN:
            breaker.state = CircuitState.OPEN
            breaker.opened_at = self._clock()
            breaker.half_open_probe_in_flight = False
            return
        breaker.consecutive_failures += 1
        if breaker.consecutive_failures >= self._failure_threshold:
            breaker.state = CircuitState.OPEN
            breaker.opened_at = self._clock()
            breaker.half_open_probe_in_flight = False
