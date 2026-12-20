"""Lightweight scikit-learn ClassifierRouter behind the Router interface.

Loads a trusted local joblib artifact once at startup (see README pickle-trust note).
On missing/corrupt/version-mismatched artifact, low confidence, or prediction error,
falls back cleanly to RuleRouter with strategy = rules_fallback.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn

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
from gateway.router.rule_router import RuleRouter
from gateway.services.circuit_breaker import CircuitBreakerRegistry

logger = logging.getLogger(__name__)


def numeric_feature_vector(request: RouteRequest) -> list[float]:
    return [
        float(request.estimated_prompt_tokens),
        float(request.turn_count),
        1.0 if request.has_system_prompt else 0.0,
        1.0 if request.has_code else 0.0,
        1.0 if request.has_math else 0.0,
        1.0 if request.requires_json else 0.0,
        1.0 if request.requires_tools else 0.0,
        1.0 if request.requires_vision else 0.0,
        1.0 if request.has_multistep_cue else 0.0,
    ]


class ClassifierRouter(Router):
    """TF-IDF + LogisticRegression + numeric feature router with automatic rule fallback."""

    def __init__(
        self,
        registry: ModelsRegistry,
        *,
        artifact_path: str | Path,
        confidence_threshold: float = 0.60,
        circuit_breakers: CircuitBreakerRegistry | None = None,
        max_attempts: int = 3,
    ) -> None:
        self._registry = registry
        self._circuit_breakers = circuit_breakers
        self._max_attempts = max_attempts
        self._confidence_threshold = confidence_threshold
        self._rule_router = RuleRouter(
            registry,
            circuit_breakers=circuit_breakers,
            max_attempts=max_attempts,
        )
        self._artifact_path = Path(artifact_path)
        self._model: dict[str, Any] | None = None
        self._labels: list[str] = []
        self._load_error_reason: RouteReason | None = None
        self._load_artifact()

    def _load_artifact(self) -> None:
        if not self._artifact_path.exists():
            self._load_error_reason = RouteReason.CLASSIFIER_MISSING_ARTIFACT
            return
        meta_path = self._artifact_path.with_suffix(".meta.json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("sklearn_version") != sklearn.__version__:
                    self._load_error_reason = RouteReason.CLASSIFIER_VERSION_MISMATCH
                    return
                self._labels = list(meta.get("labels") or [])
            except Exception:
                self._load_error_reason = RouteReason.CLASSIFIER_CORRUPT_ARTIFACT
                return
        try:
            bundle = joblib.load(self._artifact_path)
            if not isinstance(bundle, dict) or "vectorizer" not in bundle or "clf" not in bundle:
                self._load_error_reason = RouteReason.CLASSIFIER_CORRUPT_ARTIFACT
                return
            bundle_ver = bundle.get("sklearn_version")
            if bundle_ver is not None and bundle_ver != sklearn.__version__:
                self._load_error_reason = RouteReason.CLASSIFIER_VERSION_MISMATCH
                return
            self._model = bundle
            if not self._labels:
                self._labels = list(bundle.get("labels") or [])
        except Exception as exc:
            logger.warning(
                "classifier_artifact_load_failed",
                extra={"error_class": type(exc).__name__},
            )
            self._load_error_reason = RouteReason.CLASSIFIER_CORRUPT_ARTIFACT

    def _fallback_to_rules(
        self,
        request: RouteRequest,
        reason: RouteReason,
        *,
        headroom: dict[str, dict[str, int]] | None,
        t0_ns: int,
    ) -> RouteDecision:
        decision = self._rule_router.route(request, headroom=headroom)
        decision.strategy = RouteStrategy.RULES_FALLBACK
        decision.reason = reason
        decision.routing_time_us = (time.perf_counter_ns() - t0_ns) // 1000
        return decision

    def route(
        self,
        request: RouteRequest,
        *,
        text: str | None = None,
        headroom: dict[str, dict[str, int]] | None = None,
    ) -> RouteDecision:
        t0 = time.perf_counter_ns()
        if request.explicit_model != "auto":
            return self._rule_router.route(request, headroom=headroom)

        if self._model is None or self._load_error_reason is not None:
            return self._fallback_to_rules(
                request,
                self._load_error_reason or RouteReason.CLASSIFIER_MISSING_ARTIFACT,
                headroom=headroom,
                t0_ns=t0,
            )

        try:
            vec = self._model["vectorizer"].transform([text or ""])
            num = np.asarray([numeric_feature_vector(request)], dtype=float)
            from scipy.sparse import csr_matrix, hstack

            features = hstack([vec, csr_matrix(num)])
            probs = self._model["clf"].predict_proba(features)[0]
            best_idx = int(np.argmax(probs))
            best_prob = float(probs[best_idx])
            if best_prob < self._confidence_threshold:
                return self._fallback_to_rules(
                    request,
                    RouteReason.CLASSIFIER_LOW_CONFIDENCE,
                    headroom=headroom,
                    t0_ns=t0,
                )
            label = str(self._model["clf"].classes_[best_idx])
            tier = ComplexityTier(label)
        except Exception as exc:
            logger.warning(
                "classifier_prediction_failed",
                extra={"error_class": type(exc).__name__},
            )
            return self._fallback_to_rules(
                request,
                RouteReason.CLASSIFIER_ERROR,
                headroom=headroom,
                t0_ns=t0,
            )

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
        return RouteDecision(
            strategy=RouteStrategy.CLASSIFIER,
            reason=RouteReason.CLASSIFIER_PREDICTED,
            tier=tier,
            chosen_model=chain[0] if chain else "",
            candidate_chain=chain,
            filtered_out=filtered,
            escalation_plan=escalation_plan,
            routing_time_us=(time.perf_counter_ns() - t0) // 1000,
        )
