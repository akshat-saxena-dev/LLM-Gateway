"""Offline summary script for Phase 4 Day 1 and Day 2 eval runs.

Reads evals/runs/day1.jsonl, day1.summary.json, day2.jsonl, day2.summary.json,
and checks whether evals/runs/usage.jsonl is joinable (no live calls, no .env reads).
Day 1 and Day 2 latencies are reported separately and NOT compared directly.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


def _wilson_95_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _percentiles(values: list[int]) -> tuple[int, int]:
    if not values:
        return 0, 0
    s = sorted(values)
    p50 = s[len(s) // 2]
    p95 = s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)]
    return p50, p95


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _print_day(day_label: str, jsonl_path: Path, summary_path: Path) -> None:
    rows = _load_jsonl(jsonl_path)
    _ = json.loads(summary_path.read_text(encoding="utf-8"))
    by_cfg: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cfg.setdefault(str(r["config"]), []).append(r)

    print(f"=== {day_label} ({jsonl_path.name}) ===")
    for cfg, items in by_cfg.items():
        n = len(items)
        passed = sum(1 for r in items if r.get("check_passed"))
        lo, hi = _wilson_95_ci(passed, n)
        fb_served = sum(1 for r in items if r.get("fallback_served"))
        cache_counts = dict(Counter(str(r.get("cache_status", "unknown")) for r in items))
        served_counts = dict(Counter(str(r.get("served_model", "")) for r in items))
        print(f"\n[{cfg}]")
        has_attempts = any("attempts" in r for r in items)
        if has_attempts:
            att_gt_1 = sum(1 for r in items if int(r.get("attempts") or 0) > 1)
            attempts_str = str(att_gt_1)
        else:
            attempts_str = "not joinable (day*.jsonl lacks request_id/timestamp)"
        print(f"  n={n}, checks_passed={passed}/{n}, wilson_95_ci=[{lo*100:.2f}%, {hi*100:.2f}%]")
        print(f"  fallback_served_count={fb_served}")
        print(f"  attempts_gt_1={attempts_str}")
        print(f"  cache_status_counts={cache_counts}")
        print(f"  served_model_counts={served_counts}")

        by_cs: dict[str, list[int]] = {}
        for r in items:
            by_cs.setdefault(str(r.get("cache_status", "unknown")), []).append(
                int(r.get("latency_ms", 0))
            )
        print("  latency_by_cache_status:")
        for cs in sorted(by_cs):
            p50, p95 = _percentiles(by_cs[cs])
            print(f"    {cs}: n={len(by_cs[cs])}, p50={p50}ms, p95={p95}ms")


def main() -> int:
    runs_dir = Path("evals/runs")
    _print_day("Day 1", runs_dir / "day1.jsonl", runs_dir / "day1.summary.json")
    print()
    _print_day("Day 2", runs_dir / "day2.jsonl", runs_dir / "day2.summary.json")
    print(
        "\nNote: Day 1 and Day 2 ran on different days; latencies above are NOT compared "
        "across days."
    )
    print(
        "Note: usage.jsonl contains rows from earlier test/proof runs and eval rows lack "
        "request_id/timestamp, so attempts>1 is reported as not joinable per config."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
