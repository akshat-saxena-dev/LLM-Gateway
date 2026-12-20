"""Hard pre-scoring filter for model: 'auto' routing (read-only headroom checks)."""

from __future__ import annotations

from gateway.core.config import ModelsRegistry
from gateway.router.base import FilteredModel, FilterReason, RouteRequest
from gateway.services.circuit_breaker import CircuitBreakerRegistry


def filter_auto_candidates(
    request: RouteRequest,
    registry: ModelsRegistry,
    *,
    circuit_breakers: CircuitBreakerRegistry | None = None,
    headroom: dict[str, dict[str, int]] | None = None,
) -> tuple[list[str], list[FilteredModel]]:
    """Return (surviving_model_ids, filtered_out_with_codes).

    Strictly read-only: never consumes or reserves quota.
    Order: auto_eligible -> capabilities -> context_window -> circuit/cooldown/quota.
    """
    survivors: list[str] = []
    filtered: list[FilteredModel] = []
    est_total = request.estimated_prompt_tokens + request.max_tokens
    headroom_map = headroom or {}

    for model_id, cfg in registry.enabled_models().items():
        if not cfg.auto_eligible or cfg.role == "bulk_eval":
            filtered.append(FilteredModel(model_id, FilterReason.NOT_AUTO_ELIGIBLE))
            continue

        caps = cfg.capabilities
        if request.requires_tools and not caps.tools:
            filtered.append(FilteredModel(model_id, FilterReason.MISSING_TOOLS))
            continue
        if request.requires_vision and not caps.vision:
            filtered.append(FilteredModel(model_id, FilterReason.MISSING_VISION))
            continue
        if request.requires_json and not caps.structured_output:
            filtered.append(FilteredModel(model_id, FilterReason.MISSING_JSON_MODE))
            continue
        if request.streaming and not caps.streaming:
            filtered.append(FilteredModel(model_id, FilterReason.MISSING_STREAMING))
            continue

        if est_total > cfg.context_window:
            filtered.append(FilteredModel(model_id, FilterReason.CONTEXT_EXCEEDED))
            continue

        # Permanent per-request TPM/TPD check even without Redis headroom snapshot
        if cfg.limits.tpm is not None and est_total > cfg.limits.tpm:
            filtered.append(FilteredModel(model_id, FilterReason.QUOTA_TPM))
            continue
        if cfg.limits.tpd is not None and est_total > cfg.limits.tpd:
            filtered.append(FilteredModel(model_id, FilterReason.QUOTA_TPD))
            continue

        if circuit_breakers is not None and not circuit_breakers.allow_request(cfg.provider):
            filtered.append(FilteredModel(model_id, FilterReason.CIRCUIT_OPEN))
            continue

        snap = headroom_map.get(model_id)
        if snap is not None:
            if snap.get("cooldown_ttl", 0) > 0:
                filtered.append(FilteredModel(model_id, FilterReason.COOLDOWN_ACTIVE))
                continue
            if cfg.limits.rpm is not None and (snap.get("rpm", 0) + 1) > cfg.limits.rpm:
                filtered.append(FilteredModel(model_id, FilterReason.QUOTA_RPM))
                continue
            if cfg.limits.rpd is not None and (snap.get("rpd", 0) + 1) > cfg.limits.rpd:
                filtered.append(FilteredModel(model_id, FilterReason.QUOTA_RPD))
                continue
            if cfg.limits.tpm is not None and (snap.get("tpm", 0) + est_total) > cfg.limits.tpm:
                filtered.append(FilteredModel(model_id, FilterReason.QUOTA_TPM))
                continue
            if cfg.limits.tpd is not None and (snap.get("tpd", 0) + est_total) > cfg.limits.tpd:
                filtered.append(FilteredModel(model_id, FilterReason.QUOTA_TPD))
                continue

        survivors.append(model_id)

    return survivors, filtered
