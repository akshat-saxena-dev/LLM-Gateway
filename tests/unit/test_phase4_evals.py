"""Offline unit tests for evals CLI, threshold sweep, pair loader, and Wilson CI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from evals.cli import (
    EvalRunState,
    compute_worst_case_projection,
    evaluate_objective_check,
    wilson_95_ci,
)
from scripts.eval_cache_threshold import load_cache_pairs, sweep_thresholds

from gateway.core.config import load_models_registry


def test_pair_loader_validates_labels_counts_and_provenance(tmp_path: Path) -> None:
    pairs = load_cache_pairs("evals/datasets/cache_pairs.yaml", min_pairs=150)
    assert len(pairs) >= 150

    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text(
        yaml.safe_dump(
            {
                "pairs": [
                    {
                        "id": "1",
                        "text_a": "a",
                        "text_b": "b",
                        "label": "bad",
                        "source": "author",
                        "rationale": "x",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_cache_pairs(bad_file, min_pairs=1)


def test_wilson_95_ci_known_values() -> None:
    lo, hi = wilson_95_ci(0, 104)
    assert lo == 0.0
    # Zero false hits out of 104 negatives still has Wilson upper bound ~0.035 (3.5%)
    assert 0.032 < hi < 0.039


def test_threshold_sweep_synthetic_known_answers() -> None:
    pairs = [
        {
            "id": "1",
            "text_a": "What is the capital of Japan?",
            "text_b": "Which city is the capital of Japan?",
            "label": "paraphrase",
            "source": "author",
            "rationale": "ok",
        },
        {
            "id": "2",
            "text_a": "How do I enable 2FA?",
            "text_b": "How do I disable 2FA?",
            "label": "opposite",
            "source": "author",
            "rationale": "antonym",
        },
    ]
    vectors = {
        "What is the capital of Japan?": [1.0, 0.0],
        "Which city is the capital of Japan?": [0.9, 0.4359],  # cos = 0.90
        "How do I enable 2FA?": [1.0, 0.0],
        "How do I disable 2FA?": [0.85, 0.5268],  # cos = 0.85
    }
    res = sweep_thresholds(pairs, vectors, thresholds=[0.80, 0.88])
    t80 = res["all"][0]
    assert t80["verifier_off"]["fp"] == 1
    assert t80["verifier_on"]["fp"] == 0  # antonym verifier blocked enable/disable!
    assert t80["verifier_on"]["tp"] == 1


def test_eval_resumable_and_objective_checks(tmp_path: Path) -> None:
    cp = tmp_path / "run.jsonl"
    state = EvalRunState.load(cp)
    state.append({"run_id": "r1", "config": "strong_only", "item_id": "q01", "repeat": 0})
    reloaded = EvalRunState.load(cp)
    assert ("r1", "strong_only", "q01", 0) in reloaded.completed_keys
    assert ("r1", "strong_only", "q02", 0) not in reloaded.completed_keys

    assert evaluate_objective_check(
        "Ottawa is the capital.", {"type": "contains_ci", "value": "ottawa"}
    )
    assert evaluate_objective_check(
        '```json\n{"city":"Paris","country":"France"}\n```',
        {"type": "valid_json_keys", "value": ["city", "country"]},
    )
    assert not evaluate_objective_check(
        "not json", {"type": "valid_json_keys", "value": ["city"]}
    )


def test_eval_budget_cap_projection_worst_case_and_refusal() -> None:
    registry = load_models_registry("config/models.yaml")
    raw_prompts = Path("evals/datasets/eval_prompts.yaml").read_text(encoding="utf-8")
    prompts = yaml.safe_load(raw_prompts)["prompts"]
    proj_all = compute_worst_case_projection(
        prompts,
        ["strong_only", "cache_only", "router_only", "cache_router"],
        registry,
        max_attempts=3,
    )
    assert proj_all["max_attempts_per_request"] == 3
    # With 3 worst-case attempts/request across 4 configs, 120b exceeds 80% RPD cap -> refused!
    assert proj_all["over_budget"] is True
    assert json.dumps(proj_all)


def test_eval_dry_run_makes_zero_provider_calls(monkeypatch, capsys) -> None:
    import sys

    from evals import cli as eval_cli

    async def _forbidden_live(**kwargs):
        raise AssertionError("live runner must never be called in --dry-run mode")

    monkeypatch.setattr(eval_cli, "_run_live", _forbidden_live)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evals.cli", "--configs", "strong_only,cache_only", "--dry-run"],
    )
    rc = eval_cli.main()
    out = capsys.readouterr().out
    assert rc == 0
    parsed = json.loads(out)
    assert parsed["max_attempts_per_request"] == 3
    assert "models" in parsed
    assert "embedding" in parsed
    assert "over_budget" in parsed
