"""Deterministic RuleRouter implementing the Router interface."""

from __future__ import annotations

import time

from gateway.core.config import ModelsRegistry
from gateway.router.base import (
    ComplexityTier,
    RouteDecision,
    Router,
    RouteReason,
    RouteRequest,
    RouteStrategy,
)
from gateway.router.escalation import build_candidate_chain
from gateway.router.filter import filter_auto_candidates
from gateway.services.circuit_breaker import CircuitBreakerRegistry


def classify_rules(request: RouteRequest) -> tuple[ComplexityTier, RouteReason]:
    """Deterministic complexity classification using derived features only."""
    if request.estimated_prompt_tokens >= 2000:
        return ComplexityTier.HARD, RouteReason.HARD_LONG_CONTEXT
    if request.has_code and request.has_math:
        return ComplexityTier.HARD, RouteReason.HARD_CODE_AND_MATH
    if request.has_multistep_cue and (
        request.has_code or request.has_math or request.estimated_prompt_tokens >= 40
    ):
        return ComplexityTier.HARD, RouteReason.HARD_MULTISTEP
    if request.requires_tools or request.requires_json:
        return ComplexityTier.HARD, RouteReason.HARD_TOOLS_OR_JSON

    if request.has_code or request.has_math:
        return ComplexityTier.MEDIUM, RouteReason.MEDIUM_CODE_OR_MATH
    if request.turn_count >= 3 or request.estimated_prompt_tokens >= 80:
        return ComplexityTier.MEDIUM, RouteReason.MEDIUM_GENERAL

    if request.estimated_prompt_tokens <= 30 and request.turn_count <= 2:
        return ComplexityTier.SIMPLE, RouteReason.SIMPLE_FACTUAL
    return ComplexityTier.SIMPLE, RouteReason.SHORT_GENERAL


class RuleRouter(Router):
    """Deterministic rule-based router with hard filtering and bounded escalation."""

    def __init__(
        self,
        registry: ModelsRegistry,
        *,
        circuit_breakers: CircuitBreakerRegistry | None = None,
        max_attempts: int = 3,
    ) -> None:
        self._registry = registry
        self._circuit_breakers = circuit_breakers
        self._max_attempts = max_attempts

    def route(
        self,
        request: RouteRequest,
        *,
        text: str | None = None,
        headroom: dict[str, dict[str, int]] | None = None,
    ) -> RouteDecision:
        t0 = time.perf_counter_ns()
        if request.explicit_model != "auto":
            chain = self._registry.get_fallback_chain(
                request.explicit_model,
                exclude_bulk_eval=(
                    (cfg := self._registry.get_model(request.explicit_model)) is not None
                    and cfg.role != "bulk_eval"
                ),
                needs_tools=request.requires_tools,
                needs_vision=request.requires_vision,
                needs_structured_output=request.requires_json,
                needs_streaming=request.streaming,
            )
            return RouteDecision(
                strategy=RouteStrategy.EXPLICIT,
                reason=RouteReason.EXPLICIT_MODEL,
                tier=None,
                chosen_model=chain[0] if chain else request.explicit_model,
                candidate_chain=chain[: self._max_attempts],
                filtered_out=[],
                escalation_plan=[],
                routing_time_us=(time.perf_counter_ns() - t0) // 1000,
            )

        tier, reason = classify_rules(request)
        survivors, filtered = filter_auto_candidates(
            request,
            self._registry,
            circuit_breakers=self._circuit_breakers,
            headroom=headroom,
        )
        chain, escalation_plan = build_candidate_chain(
            tier,
            survivors,
            self._registry,
            max_attempts=self._max_attempts,
        )
        chosen = chain[0] if chain else ""
        return RouteDecision(
            strategy=RouteStrategy.RULES,
            reason=reason,
            tier=tier,
            chosen_model=chosen,
            candidate_chain=chain,
            filtered_out=filtered,
            escalation_plan=escalation_plan,
            routing_time_us=(time.perf_counter_ns() - t0) // 1000,
        )
