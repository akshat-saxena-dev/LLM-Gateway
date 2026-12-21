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
import os
import re
import subprocess
import time
from collections import deque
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
    escalation_cap: int = 3,
    reserve_existing_rpd: int = 0,
    reserve_fraction: float = 0.20,
) -> dict[str, Any]:
    """Project worst-case attempts (3 per request) per model against 80% RPD safe cap.

    Escalation-only models (shared across gemini-3.6-flash and gemini-3.8-flash) are
    capped at `escalation_cap` because the gateway's atomic Redis escalation cap prevents
    them from consuming more than that per day.
    """
    router = RuleRouter(registry, max_attempts=max_attempts)
    per_model_calls: dict[str, int] = {}
    embed_calls = 0
    estimated_spend_usd = 0.0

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
                m_cfg = registry.models[m_id]
                estimated_spend_usd += (
                    (200.0 / 1_000_000.0) * m_cfg.price_input_per_1m_usd
                    + (256.0 / 1_000_000.0) * m_cfg.price_output_per_1m_usd
                )

    # Cap escalation-only models at the shared daily escalation cap
    esc_models = [m for m in per_model_calls if registry.models[m].escalation_only]
    for m_id in esc_models:
        per_model_calls[m_id] = min(per_model_calls[m_id], escalation_cap)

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
            "escalation_capped": registry.models[m_id].escalation_only,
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
        "escalation_cap": escalation_cap,
        "estimated_notional_spend_usd": round(estimated_spend_usd, 6),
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


class ModelPacer:
    """Client-side sliding 60s RPM and TPM pacer (counts reasoning tokens if present)."""

    def __init__(self, *, rpm_limit: int = 10, tpm_limit: int = 8000) -> None:
        self._rpm_limit = rpm_limit
        self._tpm_limit = tpm_limit
        self._events: deque[tuple[float, int]] = deque()

    def _prune(self, now: float) -> None:
        while self._events and (now - self._events[0][0]) >= 60.0:
            self._events.popleft()

    def wait_seconds(self, *, estimated_tokens: int, now: float | None = None) -> float:
        cur = time.monotonic() if now is None else now
        self._prune(cur)
        used_tokens = sum(t for _, t in self._events)
        if (
            len(self._events) < self._rpm_limit
            and (used_tokens + estimated_tokens) <= self._tpm_limit
        ):
            return 0.0
        if not self._events:
            return 0.0
        return max(0.0, 60.0 - (cur - self._events[0][0]))

    def record(
        self, *, total_tokens: int, reasoning_tokens: int = 0, now: float | None = None
    ) -> None:
        cur = time.monotonic() if now is None else now
        self._prune(cur)
        # Ensure reasoning tokens are counted even if provider omits them from total_tokens
        counted = max(total_tokens, reasoning_tokens)
        self._events.append((cur, counted))


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_cfg: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_cfg.setdefault(r["config"], []).append(r)

    summary: dict[str, Any] = {}
    for cfg, items in by_cfg.items():
        n = len(items)
        ok = sum(1 for r in items if r["status_code"] == 200)
        passed = sum(1 for r in items if r.get("check_passed"))
        pure_items = [r for r in items if not r.get("fallback_served")]
        pure_n = len(pure_items)
        pure_passed = sum(1 for r in pure_items if r.get("check_passed"))
        fb_served_count = sum(1 for r in items if r.get("fallback_served"))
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
        pure_lo, pure_hi = wilson_95_ci(pure_passed, pure_n)
        summary[cfg] = {
            "n": n,
            "success_rate": round(ok / n, 4) if n else 0.0,
            "check_pass_rate": round(passed / n, 4) if n else 0.0,
            "check_pass_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "fallback_served_count": fb_served_count,
            "check_pass_rate_pure": round(pure_passed / pure_n, 4) if pure_n else 0.0,
            "check_pass_pure_ci_95": [round(pure_lo, 4), round(pure_hi, 4)],
            "length_truncated": length_fails,
            "wrong_answers": wrong_answers,
            "cache_counts": cache_counts,
            "p50_ms": p50,
            "p95_ms": p95,
            "total_notional_list_cost_usd": round(
                sum(float(r.get("cost_usd", 0.0)) for r in items), 6
            ),
        }

    # Paired analysis on the 20 unique original prompts across configs
    paired: dict[str, dict[str, bool]] = {}
    for r in records:
        if r.get("item_kind", "original") == "original":
            paired.setdefault(r["item_id"], {})[r["config"]] = bool(r.get("check_passed"))
    summary["paired_unique_originals"] = paired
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
    store_wait_seconds: float,
    pace_seconds: float = 6.5,
) -> int:
    # Originals first, then wait derived from SEMANTIC_STORE_TIMEOUT_MS + margin
    originals = [p for p in prompts if p["kind"] == "original"]
    followups = [p for p in prompts if p["kind"] != "original"]
    calls_made = 0
    hdrs_base = {"Authorization": f"Bearer {api_key}"}
    pacer = ModelPacer(rpm_limit=10, tpm_limit=8000)

    async with httpx.AsyncClient(base_url=base_url, timeout=45.0) as client:
        for cfg_name in configs:
            spec = CONFIG_SPECS[cfg_name]
            sys_msg = f"Answer concisely. eval_run_id={run_id}:{cfg_name}"
            for phase_idx, group in enumerate((originals, followups)):
                if phase_idx == 1 and spec["x_cache"] != "bypass" and followups:
                    await asyncio.sleep(store_wait_seconds)
                for item in group:
                    key = (run_id, cfg_name, item["id"], 0)
                    if key in state.completed_keys:
                        continue
                    if calls_made >= max_total_chat_calls:
                        return calls_made
                    wait_tpm = pacer.wait_seconds(estimated_tokens=500)
                    if wait_tpm > 0:
                        await asyncio.sleep(wait_tpm)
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
                    total_tokens = 0
                    reasoning_tokens = 0
                    if r.status_code == 200:
                        body = r.json()
                        usage = body.get("usage") or {}
                        total_tokens = int(usage.get("total_tokens") or 0)
                        details = usage.get("completion_tokens_details") or {}
                        reasoning_tokens = int(details.get("reasoning_tokens") or 0)
                        choices = body.get("choices") or []
                        if choices:
                            finish_reason = choices[0].get("finish_reason")
                            content = str((choices[0].get("message") or {}).get("content") or "")
                    pacer.record(total_tokens=total_tokens, reasoning_tokens=reasoning_tokens)
                    served_model = r.headers.get("x-model-served", "")
                    requested_model = str(spec["model"])
                    fallback_served = (
                        requested_model != "auto"
                        and bool(served_model)
                        and served_model != requested_model
                    )
                    rec = {
                        "run_id": run_id,
                        "config": cfg_name,
                        "item_id": item["id"],
                        "item_kind": item.get("kind", "original"),
                        "repeat": 0,
                        "request_id": r.headers.get("x-request-id", ""),
                        "attempts": int(r.headers.get("x-attempts", "0") or 0),
                        "status_code": r.status_code,
                        "cache_status": r.headers.get("x-cache-status", "unknown"),
                        "route_strategy": r.headers.get("x-route-strategy", "unknown"),
                        "requested_model": requested_model,
                        "served_model": served_model,
                        "fallback_used": r.headers.get("x-fallback-used") == "true",
                        "fallback_served": fallback_served,
                        "finish_reason": finish_reason,
                        "total_tokens": total_tokens,
                        "reasoning_tokens": reasoning_tokens,
                        "check_passed": (
                            evaluate_objective_check(content, item["check"])
                            if r.status_code == 200
                            else False
                        ),
                        "latency_ms": ms,
                    }
                    state.append(rec)
                    if r.status_code == 429:
                        ra = int(r.headers.get("retry-after", "0") or 0)
                        await asyncio.sleep(max(pace_seconds * 2, float(ra)))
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
    parser.add_argument("--max-model-calls", type=int, default=80)
    parser.add_argument("--max-embedding-calls", type=int, default=200)
    parser.add_argument("--max-estimated-spend-usd", type=float, default=0.50)
    parser.add_argument("--escalation-cap", type=int, default=3)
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
        escalation_cap=args.escalation_cap,
        reserve_existing_rpd=args.reserve_existing_rpd,
    )
    print(json.dumps(projection, indent=2))

    if args.dry_run:
        return 0

    cap_failures: list[str] = []
    if projection["over_budget"]:
        cap_failures.append("80% RPD safe cap")
    total_chat_planned = len(prompts) * len(configs)
    if total_chat_planned > args.max_chat_calls:
        cap_failures.append(f"max_chat_calls ({total_chat_planned} > {args.max_chat_calls})")
    for m_id, info in projection["models"].items():
        if info["projected_worst_case_calls"] > args.max_model_calls:
            cap_failures.append(
                f"max_model_calls {m_id} ({info['projected_worst_case_calls']} > "
                f"{args.max_model_calls})"
            )
    emb_proj = projection["embedding"]["projected_worst_case_calls"]
    if emb_proj > args.max_embedding_calls:
        cap_failures.append(f"max_embedding_calls ({emb_proj} > {args.max_embedding_calls})")
    if projection["estimated_notional_spend_usd"] > args.max_estimated_spend_usd:
        cap_failures.append(
            f"max_estimated_spend_usd ({projection['estimated_notional_spend_usd']} > "
            f"{args.max_estimated_spend_usd})"
        )
    if cap_failures:
        print("REFUSED: " + "; ".join(cap_failures))
        return 2

    # Ensure this eval process never spends more than --escalation-cap of reserve quota
    os.environ["ESCALATION_FLASH_DAILY_CAP"] = str(args.escalation_cap)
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
        "escalation_cap": args.escalation_cap,
        "semantic_cache_threshold": settings.semantic_cache_threshold,
        "semantic_store_timeout_ms": settings.semantic_store_timeout_ms,
        "router_strategy": settings.router_strategy,
    }
    (out_dir / f"{args.run_id}.manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    store_wait_seconds = (settings.semantic_store_timeout_ms / 1000.0) + 1.0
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
            store_wait_seconds=store_wait_seconds,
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
