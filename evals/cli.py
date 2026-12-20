"""Resumable eval CLI comparing strong_only, cache_only, router_only, and cache_router.

Supports:
- --dry-run: zero provider calls; prints worst-case (3 attempts/req) projection vs 80% RPD cap.
- --reserve-existing-rpd: subtract already-used RPD per model before checking budget.
- Append-only JSONL checkpoint keyed by (run_id, config, item_id, repeat).
- Paired quality checks across the 20 unique prompts (separating finish_reason='length').
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml

from gateway.core.config import ModelsRegistry, Settings, load_models_registry
from gateway.router.features import extract_route_features
from gateway.router.rule_router import RuleRouter

CONFIG_SPECS: dict[str, dict[str, str | None]] = {
    "strong_only": {"model": "openai/gpt-oss-120b", "x_cache": "bypass"},
    "cache_only": {"model": "openai/gpt-oss-120b", "x_cache": None},
    "router_only": {"model": "auto", "x_cache": "bypass"},
    "cache_router": {"model": "auto", "x_cache": None},
}


def wilson_95_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def evaluate_objective_check(text: str, check: dict[str, Any]) -> bool:
    ctype = check["type"]
    val = check["value"]
    if ctype == "contains_ci":
        return str(val).lower() in text.lower()
    if ctype == "regex":
        return bool(re.search(str(val), text))
    if ctype == "valid_json_keys":
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
        try:
            obj = json.loads(cleaned)
        except ValueError:
            return False
        if not isinstance(obj, dict):
            return False
        return all(k in obj for k in val)
    return False


def compute_worst_case_projection(
    prompts: list[dict[str, Any]],
    configs: list[str],
    registry: ModelsRegistry,
    *,
    max_attempts: int = 3,
    reserve_existing_rpd: int = 0,
    reserve_fraction: float = 0.20,
) -> dict[str, Any]:
    """Project worst-case attempts (3 per request) per model against 80% RPD safe cap."""
    router = RuleRouter(registry, max_attempts=max_attempts)
    per_model_calls: dict[str, int] = {}
    embed_calls = 0

    for cfg_name in configs:
        spec = CONFIG_SPECS[cfg_name]
        is_cached = spec["x_cache"] != "bypass"
        for item in prompts:
            if is_cached:
                embed_calls += 2  # worst case: 1 lookup + 1 store
            if spec["model"] == "auto":
                req = extract_route_features(
                    {"messages": [{"role": "user", "content": item["prompt"]}]},
                    requested_model="auto",
                )
                dec = router.route(req)
                targets = dec.candidate_chain[:max_attempts]
            else:
                targets = registry.get_fallback_chain(str(spec["model"]))[:max_attempts]
            for m_id in targets:
                per_model_calls[m_id] = per_model_calls.get(m_id, 0) + 1

    checks: dict[str, dict[str, Any]] = {}
    over_budget = False
    for m_id, projected in per_model_calls.items():
        rpd = registry.models[m_id].limits.rpd or 0
        safe_cap = max(0, int(rpd * (1.0 - reserve_fraction)) - reserve_existing_rpd)
        exceeded = rpd > 0 and projected > safe_cap
        if exceeded:
            over_budget = True
        checks[m_id] = {
            "projected_worst_case_calls": projected,
            "rpd_limit": rpd,
            "safe_cap_80pct": safe_cap,
            "exceeds_cap": exceeded,
        }

    emb_rpd = registry.embedding.limits.rpd or 0
    emb_cap = max(0, int(emb_rpd * (1.0 - reserve_fraction)) - reserve_existing_rpd)
    if embed_calls > emb_cap:
        over_budget = True

    return {
        "configs": configs,
        "prompt_count": len(prompts),
        "max_attempts_per_request": max_attempts,
        "models": checks,
        "embedding": {
            "projected_worst_case_calls": embed_calls,
            "rpd_limit": emb_rpd,
            "safe_cap_80pct": emb_cap,
            "exceeds_cap": embed_calls > emb_cap,
        },
        "over_budget": over_budget,
    }


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True)
        return out.strip()
    except Exception:
        return "unknown"


@dataclass(slots=True)
class EvalRunState:
    completed_keys: set[tuple[str, str, str, int]]
    checkpoint_path: Path

    @classmethod
    def load(cls, path: Path) -> EvalRunState:
        completed: set[tuple[str, str, str, int]] = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                completed.add(
                    (rec["run_id"], rec["config"], rec["item_id"], int(rec["repeat"]))
                )
        return cls(completed_keys=completed, checkpoint_path=path)

    def append(self, record: dict[str, Any]) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with self.checkpoint_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.completed_keys.add(
            (record["run_id"], record["config"], record["item_id"], int(record["repeat"]))
        )


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_cfg: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_cfg.setdefault(r["config"], []).append(r)

    summary: dict[str, Any] = {}
    for cfg, items in by_cfg.items():
        n = len(items)
        ok = sum(1 for r in items if r["status_code"] == 200)
        passed = sum(1 for r in items if r.get("check_passed"))
        length_fails = sum(1 for r in items if r.get("finish_reason") == "length")
        wrong_answers = sum(
            1
            for r in items
            if r["status_code"] == 200
            and not r.get("check_passed")
            and r.get("finish_reason") != "length"
        )
        lat = sorted(r["latency_ms"] for r in items)
        p50 = lat[len(lat) // 2] if lat else 0
        p95 = lat[min(len(lat) - 1, math.ceil(0.95 * len(lat)) - 1)] if lat else 0
        cache_counts: dict[str, int] = {}
        for r in items:
            cs = r.get("cache_status", "unknown")
            cache_counts[cs] = cache_counts.get(cs, 0) + 1
        ci_lo, ci_hi = wilson_95_ci(passed, n)
        summary[cfg] = {
            "n": n,
            "success_rate": round(ok / n, 4) if n else 0.0,
            "check_pass_rate": round(passed / n, 4) if n else 0.0,
            "check_pass_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "length_truncated": length_fails,
            "wrong_answers": wrong_answers,
            "cache_counts": cache_counts,
            "p50_ms": p50,
            "p95_ms": p95,
            "total_notional_list_cost_usd": round(
                sum(float(r.get("cost_usd", 0.0)) for r in items), 6
            ),
        }
    return summary


async def _run_live(
    *,
    base_url: str,
    api_key: str,
    run_id: str,
    configs: list[str],
    prompts: list[dict[str, Any]],
    state: EvalRunState,
    max_total_chat_calls: int,
    pace_seconds: float = 6.5,
) -> int:
    # Originals first, then wait > store timeout before repeats/paraphrases
    originals = [p for p in prompts if p["kind"] == "original"]
    followups = [p for p in prompts if p["kind"] != "original"]
    calls_made = 0
    hdrs_base = {"Authorization": f"Bearer {api_key}"}

    async with httpx.AsyncClient(base_url=base_url, timeout=45.0) as client:
        for cfg_name in configs:
            spec = CONFIG_SPECS[cfg_name]
            sys_msg = f"Answer concisely. eval_run_id={run_id}:{cfg_name}"
            for phase_idx, group in enumerate((originals, followups)):
                if phase_idx == 1 and spec["x_cache"] != "bypass" and followups:
                    await asyncio.sleep(7.0)  # > SEMANTIC_STORE_TIMEOUT_MS (6s)
                for item in group:
                    key = (run_id, cfg_name, item["id"], 0)
                    if key in state.completed_keys:
                        continue
                    if calls_made >= max_total_chat_calls:
                        return calls_made
                    hdrs = dict(hdrs_base)
                    if spec["x_cache"]:
                        hdrs["x-cache"] = str(spec["x_cache"])
                    t0 = time.monotonic()
                    r = await client.post(
                        "/v1/chat/completions",
                        headers=hdrs,
                        json={
                            "model": spec["model"],
                            "max_tokens": 256,
                            "temperature": 0,
                            "messages": [
                                {"role": "system", "content": sys_msg},
                                {"role": "user", "content": item["prompt"]},
                            ],
                        },
                    )
                    ms = int((time.monotonic() - t0) * 1000)
                    calls_made += 1
                    content = ""
                    finish_reason = None
                    if r.status_code == 200:
                        choices = r.json().get("choices") or []
                        if choices:
                            finish_reason = choices[0].get("finish_reason")
                            content = str((choices[0].get("message") or {}).get("content") or "")
                    rec = {
                        "run_id": run_id,
                        "config": cfg_name,
                        "item_id": item["id"],
                        "repeat": 0,
                        "status_code": r.status_code,
                        "cache_status": r.headers.get("x-cache-status", "unknown"),
                        "route_strategy": r.headers.get("x-route-strategy", "unknown"),
                        "served_model": r.headers.get("x-model-served", ""),
                        "fallback_used": r.headers.get("x-fallback-used") == "true",
                        "finish_reason": finish_reason,
                        "check_passed": (
                            evaluate_objective_check(content, item["check"])
                            if r.status_code == 200
                            else False
                        ),
                        "latency_ms": ms,
                    }
                    state.append(rec)
                    if r.status_code == 429:
                        await asyncio.sleep(pace_seconds * 2)
                    else:
                        await asyncio.sleep(pace_seconds)
    return calls_made


def main() -> int:
    parser = argparse.ArgumentParser(description="Resumable LLM Gateway eval CLI")
    parser.add_argument("--prompts", default="evals/datasets/eval_prompts.yaml")
    parser.add_argument("--configs", default="strong_only,cache_only,router_only,cache_router")
    parser.add_argument("--run-id", default="default-eval")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--out-dir", default="evals/runs")
    parser.add_argument("--max-chat-calls", type=int, default=120)
    parser.add_argument("--reserve-existing-rpd", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = Path(args.prompts).read_bytes()
    dataset_hash = hashlib.sha256(raw).hexdigest()
    prompts = yaml.safe_load(raw.decode("utf-8"))["prompts"]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    registry = load_models_registry("config/models.yaml")

    projection = compute_worst_case_projection(
        prompts,
        configs,
        registry,
        reserve_existing_rpd=args.reserve_existing_rpd,
    )
    print(json.dumps(projection, indent=2))

    if args.dry_run:
        return 0
    if projection["over_budget"]:
        print("REFUSED: Worst-case projection exceeds 80% RPD safe cap.")
        return 2

    settings = Settings()
    keys = settings.parsed_gateway_keys()
    if not keys:
        print("ERROR: No gateway keys configured.")
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": args.run_id,
        "dataset_sha256": dataset_hash,
        "git_commit": _git_commit_sha(),
        "configs": configs,
        "semantic_cache_threshold": settings.semantic_cache_threshold,
        "router_strategy": settings.router_strategy,
    }
    (out_dir / f"{args.run_id}.manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    state = EvalRunState.load(out_dir / f"{args.run_id}.jsonl")
    asyncio.run(
        _run_live(
            base_url=args.base_url.rstrip("/"),
            api_key=keys[0],
            run_id=args.run_id,
            configs=configs,
            prompts=prompts,
            state=state,
            max_total_chat_calls=args.max_chat_calls,
        )
    )
    records = [
        json.loads(line)
        for line in state.checkpoint_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = _summarize_records(records)
    (out_dir / f"{args.run_id}.summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
