"""Offline evaluation of RuleRouter and ClassifierRouter across three label sets:
1. agent labels (expected_tier)
2. user blind labels (blind_label)
3. user final labels (reviewed_by_user_label)

Also reports accuracy separately on:
(a) the 7 cases where blind_label disagreed with expected_tier
(b) the 3 cases revised by the user after seeing agent labels (h08, h14, h17)

NO live calls, NO changes to src/, routing rules, tier mapping, or classifier artifact.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from eval_router import build_route_request
from gateway.core.config import load_models_registry
from gateway.router.classifier_router import ClassifierRouter
from gateway.router.rule_router import RuleRouter

TIERS = ("simple", "medium", "hard")
REVISED_IDS = ("h08", "h14", "h17")


def _wilson_95_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _score(preds: dict[str, str], cases: list[dict[str, Any]], label_field: str) -> dict[str, Any]:
    n = len(cases)
    correct = 0
    cm: dict[str, dict[str, int]] = {t: {p: 0 for p in TIERS} for t in TIERS}
    for c in cases:
        gold = str(c[label_field])
        pred = preds[c["id"]]
        cm[gold][pred] += 1
        if pred == gold:
            correct += 1
    lo, hi = _wilson_95_ci(correct, n)
    return {
        "correct": correct,
        "total": n,
        "accuracy": correct / n if n else 0.0,
        "ci_95": (lo, hi),
        "cm": cm,
    }


def _print_cm(cm: dict[str, dict[str, int]]) -> None:
    print("    gold \\ pred   simple  medium    hard")
    for g in TIERS:
        row = cm[g]
        print(f"    {g:12s}  {row['simple']:6d}  {row['medium']:6d}  {row['hard']:6d}")


def main() -> int:
    data = yaml.safe_load(Path("evals/datasets/routing_heldout.yaml").read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = data["cases"]
    registry = load_models_registry("config/models.yaml")

    rule_router = RuleRouter(registry)
    clf_router = ClassifierRouter(
        registry=registry,
        artifact_path="artifacts/router_classifier.joblib",
        confidence_threshold=0.60,
    )

    preds: dict[str, dict[str, str]] = {"RuleRouter": {}, "ClassifierRouter": {}}
    for c in cases:
        req = build_route_request(c)
        rd = rule_router.route(req, text=c["prompt"])
        cd = clf_router.route(req, text=c["prompt"])
        preds["RuleRouter"][c["id"]] = rd.tier.value if rd.tier else "simple"
        preds["ClassifierRouter"][c["id"]] = cd.tier.value if cd.tier else "simple"

    print("=== Agreement between label sets ===")
    blind_agree = sum(1 for c in cases if c["blind_label"] == c["expected_tier"])
    final_agree = sum(1 for c in cases if c["reviewed_by_user_label"] == c["expected_tier"])
    print(f"  blind_label vs expected_tier: {blind_agree}/{len(cases)}")
    print(f"  reviewed_by_user_label vs expected_tier: {final_agree}/{len(cases)}")

    label_sets = [
        ("Agent labels (expected_tier)", "expected_tier"),
        ("User blind labels (blind_label)", "blind_label"),
        ("User final labels (reviewed_by_user_label)", "reviewed_by_user_label"),
    ]
    for title, field in label_sets:
        print(f"\n=== {title} ===")
        for rname in ("RuleRouter", "ClassifierRouter"):
            s = _score(preds[rname], cases, field)
            lo, hi = s["ci_95"]
            print(
                f"  {rname}: {s['correct']}/{s['total']} ({s['accuracy']*100:.2f}%), "
                f"Wilson 95% CI [{lo*100:.2f}%, {hi*100:.2f}%]"
            )
            _print_cm(s["cm"])

    disagree_cases = [c for c in cases if c["blind_label"] != c["expected_tier"]]
    print(f"\n=== (a) 7 cases where blind_label != expected_tier (n={len(disagree_cases)}) ===")
    for c in disagree_cases:
        cid = c["id"]
        print(
            f"  {cid}: expected={c['expected_tier']} blind={c['blind_label']} "
            f"final={c['reviewed_by_user_label']} | rule={preds['RuleRouter'][cid]} "
            f"clf={preds['ClassifierRouter'][cid]}"
        )
    for field in ("expected_tier", "blind_label", "reviewed_by_user_label"):
        rr = sum(1 for c in disagree_cases if preds["RuleRouter"][c["id"]] == c[field])
        cr = sum(1 for c in disagree_cases if preds["ClassifierRouter"][c["id"]] == c[field])
        print(f"  vs {field:22s}: RuleRouter {rr}/{len(disagree_cases)}, "
              f"ClassifierRouter {cr}/{len(disagree_cases)}")

    revised_cases = [c for c in cases if c["id"] in REVISED_IDS]
    print(f"\n=== (b) 3 cases revised after seeing agent labels (n={len(revised_cases)}) ===")
    for c in revised_cases:
        cid = c["id"]
        print(
            f"  {cid}: expected={c['expected_tier']} blind={c['blind_label']} "
            f"final={c['reviewed_by_user_label']} | rule={preds['RuleRouter'][cid]} "
            f"clf={preds['ClassifierRouter'][cid]}"
        )
    for field in ("expected_tier", "blind_label", "reviewed_by_user_label"):
        rr = sum(1 for c in revised_cases if preds["RuleRouter"][c["id"]] == c[field])
        cr = sum(1 for c in revised_cases if preds["ClassifierRouter"][c["id"]] == c[field])
        print(f"  vs {field:22s}: RuleRouter {rr}/{len(revised_cases)}, "
              f"ClassifierRouter {cr}/{len(revised_cases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
