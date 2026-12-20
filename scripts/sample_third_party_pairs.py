r"""Fetch and deterministically sample third-party paraphrase / near-miss pairs from PAWS.

Uses the official Hugging Face Datasets Server API for `google-research-datasets/paws`
(`labeled_final`, split `test`) so no extra `datasets` dependency is required.

Usage:
    .\.venv\Scripts\python.exe scripts/sample_third_party_pairs.py --count 40 --seed 42
    .\.venv\Scripts\python.exe scripts/sample_third_party_pairs.py \
        --merge evals/datasets/cache_pairs.yaml
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path
from typing import Any

import httpx
import yaml

DATASET_ID = "google-research-datasets/paws"
CONFIG_NAME = "labeled_final"
SPLIT_NAME = "test"
DATASET_CARD_URL = f"https://huggingface.co/datasets/{DATASET_ID}/raw/main/README.md"
ROWS_API_URL = "https://datasets-server.huggingface.co/rows"


def _extract_license_excerpt(card_text: str) -> str:
    match = re.search(
        r"(###\s*Licensing Information.*?)(?=\n###|\n##|\Z)",
        card_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        return " ".join(match.group(1).strip().split())[:400]
    match_yaml = re.search(r"license:\s*([^\n]+)", card_text, flags=re.IGNORECASE)
    if match_yaml:
        return f"YAML frontmatter license: {match_yaml.group(1).strip()}"
    return "License section not found in README.md"


def fetch_paws_rows(pool_size: int = 400) -> tuple[list[dict[str, Any]], str]:
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        card_resp = client.get(DATASET_CARD_URL)
        card_resp.raise_for_status()
        license_excerpt = _extract_license_excerpt(card_resp.text)

        rows: list[dict[str, Any]] = []
        offset = 0
        while offset < pool_size:
            length = min(100, pool_size - offset)
            resp = client.get(
                ROWS_API_URL,
                params={
                    "dataset": DATASET_ID,
                    "config": CONFIG_NAME,
                    "split": SPLIT_NAME,
                    "offset": offset,
                    "length": length,
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            batch = payload.get("rows") or []
            if not batch:
                break
            rows.extend(batch)
            offset += len(batch)
    return rows, license_excerpt


def sample_stratified(
    rows: list[dict[str, Any]],
    *,
    count: int = 40,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Sample equal numbers of label==1 (paraphrase) and label==0 (near_miss).

    No filtering by verifier outcome is performed. PAWS is binary (0/1), so non-paraphrases
    are adversarial word-swap/reorder pairs labeled `near_miss`, never `opposite`.
    """
    pos: list[dict[str, Any]] = []
    neg: list[dict[str, Any]] = []
    for item in rows:
        row = item.get("row") or {}
        if row.get("label") == 1:
            pos.append(item)
        elif row.get("label") == 0:
            neg.append(item)

    rng = random.Random(seed)
    half = count // 2
    if len(pos) < half or len(neg) < half:
        raise RuntimeError(
            f"Not enough rows in pool (pos={len(pos)}, neg={len(neg)}, need {half} each)"
        )
    chosen_pos = rng.sample(pos, half)
    chosen_neg = rng.sample(neg, count - half)

    pairs: list[dict[str, Any]] = []
    row_indices: list[int] = []
    for idx_num, item in enumerate(chosen_pos, start=1):
        row_idx = int(item["row_idx"])
        row = item["row"]
        row_indices.append(row_idx)
        pairs.append(
            {
                "id": f"paws_p{idx_num:02d}",
                "text_a": str(row["sentence1"]),
                "text_b": str(row["sentence2"]),
                "label": "paraphrase",
                "source": "third_party",
                "rationale": f"PAWS {CONFIG_NAME}/{SPLIT_NAME} row_idx={row_idx} label=1",
            }
        )
    for idx_num, item in enumerate(chosen_neg, start=1):
        row_idx = int(item["row_idx"])
        row = item["row"]
        row_indices.append(row_idx)
        pairs.append(
            {
                "id": f"paws_n{idx_num:02d}",
                "text_a": str(row["sentence1"]),
                "text_b": str(row["sentence2"]),
                "label": "near_miss",
                "source": "third_party",
                "rationale": f"PAWS {CONFIG_NAME}/{SPLIT_NAME} row_idx={row_idx} label=0",
            }
        )
    return pairs, sorted(row_indices)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample PAWS third-party pairs for cache eval")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool-size", type=int, default=400)
    parser.add_argument("--merge", default="evals/datasets/cache_pairs.yaml")
    args = parser.parse_args()

    rows, license_excerpt = fetch_paws_rows(pool_size=args.pool_size)
    sampled, row_indices = sample_stratified(rows, count=args.count, seed=args.seed)

    merge_path = Path(args.merge)
    existing = yaml.safe_load(merge_path.read_text(encoding="utf-8")) if merge_path.exists() else {}
    author_pairs = [
        p for p in (existing.get("pairs") or []) if str(p.get("source")) != "third_party"
    ]
    out_data = {
        "third_party_provenance": {
            "dataset": DATASET_ID,
            "config": CONFIG_NAME,
            "split": SPLIT_NAME,
            "seed": args.seed,
            "pool_size": len(rows),
            "sampled_count": len(sampled),
            "sampled_row_indices": row_indices,
            "dataset_card_url": DATASET_CARD_URL,
            "license_excerpt": license_excerpt,
            "distribution_note": (
                "PAWS contains longer Wikipedia sentences with adversarial word swaps; "
                "binary label=0 pairs are labeled near_miss (never opposite)."
            ),
        },
        "pairs": author_pairs + sampled,
    }
    merge_path.write_text(
        yaml.safe_dump(out_data, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )
    print(f"Sampled {len(sampled)} PAWS pairs (seed={args.seed}) into {merge_path}")
    print(f"Row indices: {row_indices}")
    print(f"License excerpt: {license_excerpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
