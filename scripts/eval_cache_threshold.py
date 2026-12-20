r"""Sweep semantic cache thresholds with verifier ON vs OFF using cached embeddings.

Caches deduplicated 768-dim embeddings on disk (evals/runs/embed_cache.json, gitignored)
so repeated sweeps make zero extra API calls.
Prints embedding call count against free-tier 1K RPD / 100 RPM before calling Gemini.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from typing import Any

import yaml

from gateway.cache.verifier import verify_semantic_candidate
from gateway.core.config import Settings, load_models_registry
from gateway.providers.embedding import GeminiEmbeddingProvider

VALID_LABELS = frozenset({"paraphrase", "near_miss", "opposite"})
VALID_SOURCES = frozenset({"author", "third_party"})


def wilson_95_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def load_cache_pairs(path: str | Path, *, min_pairs: int = 150) -> list[dict[str, Any]]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    pairs = list(data.get("pairs") or [])
    if len(pairs) < min_pairs:
        raise ValueError(f"Expected >= {min_pairs} pairs, found {len(pairs)}")
    for p in pairs:
        if p.get("label") not in VALID_LABELS:
            raise ValueError(f"Invalid label on pair {p.get('id')}: {p.get('label')!r}")
        if p.get("source") not in VALID_SOURCES:
            raise ValueError(f"Invalid source on pair {p.get('id')}: {p.get('source')!r}")
        if not p.get("text_a") or not p.get("text_b") or not p.get("rationale"):
            raise ValueError(f"Missing required field on pair {p.get('id')}")
    return pairs


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _dist_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "median": 0.0, "max": 0.0}
    s = sorted(values)
    mid = s[len(s) // 2]
    return {"min": round(s[0], 4), "median": round(mid, 4), "max": round(s[-1], 4)}


def sweep_thresholds(
    pairs: list[dict[str, Any]],
    vectors: dict[str, list[float]],
    *,
    thresholds: list[float] | None = None,
    strict_similarity: float = 0.95,
) -> dict[str, Any]:
    """Compute precision, paraphrase recall, and false-hit rate with verifier ON/OFF."""
    grid = thresholds or [round(0.70 + 0.02 * i, 2) for i in range(15)]

    scored = []
    label_cosines: dict[str, list[float]] = {"paraphrase": [], "near_miss": [], "opposite": []}
    pos_total = 0
    pos_verifier_ok = 0

    for p in pairs:
        sim = _cosine(vectors[p["text_a"]], vectors[p["text_b"]])
        label = p["label"]
        label_cosines[label].append(sim)
        verdict = verify_semantic_candidate(
            p["text_a"],
            p["text_b"],
            similarity=sim,
            strict_similarity=strict_similarity,
        )
        if label == "paraphrase":
            pos_total += 1
            if verdict.accepted:
                pos_verifier_ok += 1
        scored.append((label, p["source"], sim, verdict.accepted))

    def _run_slice(subset: list[tuple[str, str, float, bool]]) -> list[dict[str, Any]]:
        rows = []
        for thr in grid:
            entry: dict[str, Any] = {"threshold": thr}
            for mode in ("verifier_off", "verifier_on"):
                tp = fp = fn = tn = 0
                for label, _src, sim, v_ok in subset:
                    pred_hit = sim >= thr and (v_ok if mode == "verifier_on" else True)
                    is_pos = label == "paraphrase"
                    if pred_hit and is_pos:
                        tp += 1
                    elif pred_hit and not is_pos:
                        fp += 1
                    elif not pred_hit and is_pos:
                        fn += 1
                    else:
                        tn += 1
                pos = tp + fn
                neg = fp + tn
                prec = tp / (tp + fp) if (tp + fp) else 0.0
                rec = tp / pos if pos else 0.0
                fhr = fp / neg if neg else 0.0
                rec_ci = wilson_95_ci(tp, pos)
                fhr_ci = wilson_95_ci(fp, neg)
                entry[mode] = {
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "recall_ci": [round(rec_ci[0], 4), round(rec_ci[1], 4)],
                    "false_hit_rate": round(fhr, 4),
                    "false_hit_rate_ci": [round(fhr_ci[0], 4), round(fhr_ci[1], 4)],
                }
            rows.append(entry)
        return rows

    author_sub = [x for x in scored if x[1] == "author"]
    third_sub = [x for x in scored if x[1] == "third_party"]

    return {
        "n_total": len(scored),
        "n_author": len(author_sub),
        "n_third_party": len(third_sub),
        "cosine_distributions": {k: _dist_stats(v) for k, v in label_cosines.items()},
        "verifier_paraphrase_acceptance": (
            round(pos_verifier_ok / pos_total, 4) if pos_total else 0.0
        ),
        "all": _run_slice(scored),
        "author": _run_slice(author_sub),
        "third_party": _run_slice(third_sub) if third_sub else [],
    }


async def _embed_missing(
    texts: list[str],
    cache_path: Path,
    *,
    dry_run: bool,
) -> dict[str, list[float]]:
    vectors: dict[str, list[float]] = {}
    if cache_path.exists():
        vectors = json.loads(cache_path.read_text(encoding="utf-8"))
    missing = [t for t in texts if t not in vectors]
    print(
        f"Unique texts: {len(texts)}, cached: {len(texts) - len(missing)}, "
        f"to_embed: {len(missing)}"
    )
    print("Embedding free-tier limits: 1000 RPD / 100 RPM (80% safe cap: 800 RPD)")
    if dry_run or not missing:
        return vectors

    settings = Settings()
    registry = load_models_registry(settings.models_config_path)
    embedder = GeminiEmbeddingProvider(
        api_key=settings.gemini_api_key,
        base_url=registry.providers["gemini"].base_url,
        config=registry.embedding,
        connect_timeout=5.0,
    )
    try:
        for i, text in enumerate(missing):
            res = await embedder.embed(text, timeout_seconds=10.0)
            if res is None:
                raise RuntimeError(f"Embedding failed at index {i}")
            vectors[text] = res.vector
            if (i + 1) % 20 == 0:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(vectors), encoding="utf-8")
            await asyncio.sleep(0.7)  # ~85 RPM max, safely below 100 RPM
    finally:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(vectors), encoding="utf-8")
        await embedder.aclose()
    return vectors


def main() -> int:
    parser = argparse.ArgumentParser(description="Semantic cache threshold sweep")
    parser.add_argument("--pairs", default="evals/datasets/cache_pairs.yaml")
    parser.add_argument("--embed-cache", default="evals/runs/embed_cache.json")
    parser.add_argument("--output", default="evals/runs/threshold_sweep.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    pairs = load_cache_pairs(args.pairs)
    unique_texts = sorted({t for p in pairs for t in (p["text_a"], p["text_b"])})
    vectors = asyncio.run(
        _embed_missing(unique_texts, Path(args.embed_cache), dry_run=args.dry_run)
    )
    if args.dry_run:
        return 0
    result = sweep_thresholds(pairs, vectors)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote sweep report to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
