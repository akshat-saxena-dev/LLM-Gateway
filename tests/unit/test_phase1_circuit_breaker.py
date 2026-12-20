"""Unit tests for the per-provider circuit breaker."""

from __future__ import annotations

from gateway.services.circuit_breaker import CircuitBreakerRegistry, CircuitState


def test_circuit_breaker_transitions() -> None:
    now = 100.0

    def clock() -> float:
        return now

    registry = CircuitBreakerRegistry(
        failure_threshold=2,
        reset_timeout_seconds=10.0,
        clock=clock,
    )

    assert registry.state("gemini") == CircuitState.CLOSED
    assert registry.allow_request("gemini") is True

    registry.record_failure("gemini")
    assert registry.state("gemini") == CircuitState.CLOSED

    registry.record_failure("gemini")
    assert registry.state("gemini") == CircuitState.OPEN
    assert registry.allow_request("gemini") is False
    # Other providers remain unaffected
    assert registry.allow_request("groq") is True

    # After reset timeout, one half-open probe is permitted
    now = 111.0
    assert registry.state("gemini") == CircuitState.HALF_OPEN
    assert registry.allow_request("gemini") is True
    assert registry.allow_request("gemini") is False

    # Probe success closes the breaker again
    registry.record_success("gemini")
    assert registry.state("gemini") == CircuitState.CLOSED
    assert registry.allow_request("gemini") is True
