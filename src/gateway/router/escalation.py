"""Tier-to-model ladder builder (single mechanism feeding Phase 1 fallback)."""

from __future__ import annotations

from gateway.core.config import ModelsRegistry
from gateway.router.base import ComplexityTier

# Reconciled tier ladders:
#   simple -> Flash Lite -> gpt-oss-20b -> gpt-oss-120b (fallback: 3.5-flash-lite)
#   medium -> gpt-oss-120b -> Flash Lite -> qwen3.8-27b
#   hard   -> gpt-oss-120b -> qwen3.8-27b -> Flash Lite (long-context/TPM safe fallback)
# Escalation-only Gemini 3.x Flash models are ONLY appended as last resort when
# openai/gpt-oss-120b is not available as a survivor (or at attempt time after 120b fails).
_TIER_PREFERENCE: dict[ComplexityTier, tuple[str, ...]] = {
    ComplexityTier.SIMPLE: (
        "gemini-3.1-flash-lite",
        "openai/gpt-oss-20b",
        "gemini-3.5-flash-lite",
        "openai/gpt-oss-120b",
    ),
    ComplexityTier.MEDIUM: (
        "openai/gpt-oss-120b",
        "gemini-3.1-flash-lite",
        "qwen/qwen3.8-27b",
        "gemini-3.5-flash-lite",
    ),
    ComplexityTier.HARD: (
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
    ),
}

_ESCALATION_TAIL: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
)


def build_candidate_chain(
    tier: ComplexityTier,
    survivors: list[str],
    registry: ModelsRegistry,
    *,
    max_attempts: int = 3,
) -> tuple[list[str], list[str]]:
    """Build ordered (candidate_chain, escalation_plan) from surviving models.

    Guarantees:
    - An escalation_only model is NEVER chosen as the primary model if any
      non-escalation model survives.
    - Returns at most `max_attempts` normal candidates plus eligible escalation tail.
    """
    survivor_set = set(survivors)
    non_escalation_chain: list[str] = []

    for model_id in _TIER_PREFERENCE[tier]:
        if model_id in survivor_set and not registry.models[model_id].escalation_only:
            non_escalation_chain.append(model_id)

    # Include any remaining non-escalation survivor so valid models aren't dropped
    for model_id in survivors:
        if (
            model_id not in non_escalation_chain
            and not registry.models[model_id].escalation_only
        ):
            non_escalation_chain.append(model_id)

    escalation_plan = [
        m
        for m in _ESCALATION_TAIL
        if m in survivor_set and registry.models[m].escalation_only
    ]

    if non_escalation_chain:
        # Keep escalation tail appended after non-escalation candidates; runtime
        # enforces max_total_attempts and the atomic Gemini Flash daily cap.
        chain = [*non_escalation_chain[:max_attempts]]
        if len(chain) < max_attempts and escalation_plan:
            for esc in escalation_plan:
                if esc not in chain and len(chain) < max_attempts:
                    chain.append(esc)
        return chain, escalation_plan

    # No non-escalation models survived — return empty primary chain if escalation_only
    # must never be picked as primary by auto routing.
    return [], escalation_plan
