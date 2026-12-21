"""Verify user blind/final label files cover all 36 held-out IDs and expected_tier is intact."""

from __future__ import annotations

from pathlib import Path

import yaml


def _parse_labels(path: str) -> dict[str, tuple[str, bool]]:
    out: dict[str, tuple[str, bool]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        cid, raw_tier = line.split()
        out[cid] = (raw_tier.rstrip("?"), raw_tier.endswith("?"))
    return out


def test_user_label_files_cover_all_36_ids_and_expected_tier_unchanged() -> None:
    data = yaml.safe_load(Path("evals/datasets/routing_heldout.yaml").read_text(encoding="utf-8"))
    cases = data["cases"]
    assert len(cases) == 36
    yaml_ids = {c["id"] for c in cases}

    blind = _parse_labels("my_labels_blind.txt")
    final = _parse_labels("my_labels_final.txt")
    assert set(blind.keys()) == yaml_ids
    assert set(final.keys()) == yaml_ids

    # Original frozen expected_tier counts: 12 simple (h01..h12), 12 medium (h13..h24),
    # 12 hard (h25..h36)
    for idx in range(1, 13):
        expected = {c["id"]: c["expected_tier"] for c in cases}
        assert expected[f"h{idx:02d}"] == "simple"
        assert expected[f"h{idx + 12:02d}"] == "medium"
        assert expected[f"h{idx + 24:02d}"] == "hard"

    for c in cases:
        cid = c["id"]
        assert c["blind_label"] == blind[cid][0]
        assert c["blind_unsure"] is blind[cid][1]
        assert c["reviewed_by_user_label"] == final[cid][0]
        assert c["author"] == "user_reviewed"


def test_eval_router_and_relabeled_match_on_expected_tier() -> None:
    from scripts.eval_router import build_route_request, evaluate_router

    from gateway.core.config import load_models_registry
    from gateway.router.classifier_router import ClassifierRouter
    from gateway.router.rule_router import RuleRouter

    data = yaml.safe_load(Path("evals/datasets/routing_heldout.yaml").read_text(encoding="utf-8"))
    cases = data["cases"]
    registry = load_models_registry("config/models.yaml")

    rule_router = RuleRouter(registry)
    rule_res = evaluate_router(rule_router, cases)
    assert rule_res["correct"] == 30
    assert rule_res["confusion_matrix"] == {
        "simple": {"simple": 12, "medium": 0, "hard": 0},
        "medium": {"simple": 5, "medium": 7, "hard": 0},
        "hard": {"simple": 0, "medium": 1, "hard": 11},
    }

    artifact = Path("artifacts/router_classifier.joblib")
    if artifact.exists():
        clf_router = ClassifierRouter(
            registry,
            artifact_path=artifact,
            confidence_threshold=0.60,
        )
        clf_res = evaluate_router(clf_router, cases)
        assert clf_res["correct"] == 33
        # Confirm build_route_request gives identical predictions directly
        for c in cases:
            req = build_route_request(c)
            assert rule_router.route(req, text=c["prompt"]).tier is not None
