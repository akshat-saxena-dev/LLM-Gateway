"""Offline diagnostic for semantic cache pairs using existing cached embeddings only.

NO live embeddings, NO chat calls, NO .env reads, NO edits to verifier.py or config.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import yaml

from gateway.cache.verifier import verify_semantic_candidate

_PUNCT_WS_RE = re.compile(r"[^a-z0-9]+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _norm_plain(text: str) -> str:
    return _PUNCT_WS_RE.sub("", text.lower())


def main() -> int:
    pairs_data = yaml.safe_load(Path("evals/datasets/cache_pairs.yaml").read_text(encoding="utf-8"))
    pairs = pairs_data["pairs"]
    vectors: dict[str, list[float]] = json.loads(
        Path("evals/runs/embed_cache.json").read_text(encoding="utf-8")
    )

    print("=== 1. near_miss pairs with cosine >= 0.99 ===")
    nm_high = []
    for p in pairs:
        if p["label"] != "near_miss":
            continue
        cos = _cosine(vectors[p["text_a"]], vectors[p["text_b"]])
        if cos >= 0.99:
            same = _norm_plain(p["text_a"]) == _norm_plain(p["text_b"])
            nm_high.append((cos, p, same))
    nm_high.sort(key=lambda x: -x[0])
    if not nm_high:
        print("(none)")
    for cos, p, same in nm_high:
        print(
            f"- id={p['id']} source={p['source']} cos={cos:.6f} "
            f"identical_norm={same}\n  A: {p['text_a']}\n  B: {p['text_b']}"
        )

    print("\n=== 2. Up to 10 AUTHOR paraphrase pairs REJECTED by verifier ===")
    author_rej_shown = 0
    rej_counts: dict[str, Counter[str]] = {"author": Counter(), "third_party": Counter()}
    for p in pairs:
        if p["label"] != "paraphrase":
            continue
        cos = _cosine(vectors[p["text_a"]], vectors[p["text_b"]])
        vr = verify_semantic_candidate(p["text_a"], p["text_b"], similarity=cos)
        if not vr.accepted:
            src = str(p["source"])
            rej_counts.setdefault(src, Counter())[vr.reason] += 1
            if src == "author" and author_rej_shown < 10:
                author_rej_shown += 1
                print(
                    f"- id={p['id']} cos={cos:.4f} reason={vr.reason}\n"
                    f"  A: {p['text_a']}\n  B: {p['text_b']}"
                )
    print("\nRejection counts across ALL paraphrase pairs:")
    for src in ("author", "third_party"):
        print(f"  {src}: {dict(rej_counts[src])}")

    print("\n=== 3. Up to 5 third_party (PAWS) near_miss pairs ACCEPTED by verifier ===")
    shown_fp = 0
    for p in pairs:
        if p["source"] != "third_party" or p["label"] != "near_miss":
            continue
        cos = _cosine(vectors[p["text_a"]], vectors[p["text_b"]])
        vr = verify_semantic_candidate(p["text_a"], p["text_b"], similarity=cos)
        if vr.accepted and shown_fp < 5:
            shown_fp += 1
            ca = Counter(t.lower() for t in _TOKEN_RE.findall(p["text_a"]))
            cb = Counter(t.lower() for t in _TOKEN_RE.findall(p["text_b"]))
            diff_a = dict(ca - cb)
            diff_b = dict(cb - ca)
            same_bag = (ca == cb)
            print(
                f"- id={p['id']} cos={cos:.4f} identical_token_multiset={same_bag} "
                f"only_in_A={diff_a} only_in_B={diff_b}\n"
                f"  A: {p['text_a']}\n  B: {p['text_b']}"
            )

    print("\n=== 4. Sanity check: third_party verifier-accepted pairs & cosines ===")
    accepted_tp = []
    for p in pairs:
        if p["source"] != "third_party":
            continue
        cos = _cosine(vectors[p["text_a"]], vectors[p["text_b"]])
        vr = verify_semantic_candidate(p["text_a"], p["text_b"], similarity=cos)
        if vr.accepted:
            accepted_tp.append((cos, p["id"], p["label"], vr.reason))
    accepted_tp.sort(key=lambda x: x[0])
    in_band = [x for x in accepted_tp if 0.70 <= x[0] <= 0.94]
    print(
        f"Reason constant across 0.70..0.94: {len(in_band)} of {len(accepted_tp)} "
        f"verifier-accepted third_party pairs have cosine in [0.70, 0.94] "
        f"(all others are > 0.94 or < 0.70)."
    )
    print(f"Total verifier-accepted third_party pairs: {len(accepted_tp)}")
    for cos, pid, lbl, reason in accepted_tp:
        print(f"  {pid:10s} label={lbl:10s} cos={cos:.6f} reason={reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
