"""Evaluate RuleRouter vs ClassifierRouter on the frozen held-out set.

Reports accuracy, Wilson 95% confidence intervals, per-tier confusion matrices,
and pure in-memory routing latency (no Redis I/O).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

from gateway.core.config import load_models_registry
from gateway.router.classifier_router import ClassifierRouter
from gateway.router.features import extract_route_features
from gateway.router.rule_router import RuleRouter

TIERS = ("simple", "medium", "hard")


def wilson_95_ci(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total == 0:
        return 0.0, 0.0
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def build_route_request(case: dict):
    """Build RouteRequest for a held-out case including declared expected_capabilities."""
    caps = set(case.get("expected_capabilities") or [])
    payload: dict = {
        "messages": [{"role": "user", "content": case["prompt"]}],
    }
    if "structured_output" in caps:
        payload["response_format"] = {"type": "json_object"}
    if "tools" in caps:
        payload["tools"] = [{"type": "function", "function": {"name": "lookup"}}]
    if "vision" in caps:
        payload["messages"] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": case["prompt"]},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                ],
            }
        ]
    return extract_route_features(payload, requested_model="auto")


def evaluate_router(router, cases: list[dict]) -> dict:
    correct = 0
    total = len(cases)
    cm = {t: {p: 0 for p in TIERS} for t in TIERS}
    latencies_us: list[int] = []
    fallbacks = 0

    for case in cases:
        req = build_route_request(case)
        dec = router.route(req, text=case["prompt"])
        latencies_us.append(dec.routing_time_us)
        if dec.strategy.value == "rules_fallback":
            fallbacks += 1
        pred = dec.tier.value if dec.tier is not None else "none"
        gold = case["expected_tier"]
        if pred == gold:
            correct += 1
        if gold in cm and pred in cm[gold]:
            cm[gold][pred] += 1

    lo, hi = wilson_95_ci(correct, total)
    s_lat = sorted(latencies_us)
    p50 = s_lat[len(s_lat) // 2] if s_lat else 0
    p95 = s_lat[min(len(s_lat) - 1, math.ceil(0.95 * len(s_lat)) - 1)] if s_lat else 0
    return {
        "correct": correct,
        "total": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "wilson_95_ci": [round(lo, 4), round(hi, 4)],
        "fallbacks": fallbacks,
        "p50_us": p50,
        "p95_us": p95,
        "confusion_matrix": cm,
    }


def main() -> None:
    registry = load_models_registry("config/models.yaml")
    data = yaml.safe_load(Path("evals/datasets/routing_heldout.yaml").read_text(encoding="utf-8"))
    cases = data["cases"]

    rule_res = evaluate_router(RuleRouter(registry), cases)
    clf_res = evaluate_router(
        ClassifierRouter(
            registry,
            artifact_path="artifacts/router_classifier.joblib",
            confidence_threshold=0.60,
        ),
        cases,
    )
    print(json.dumps({"rules": rule_res, "classifier": clf_res}, indent=2))


if __name__ == "__main__":
    main()
