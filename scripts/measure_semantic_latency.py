r"""Measure Gemini embedding latency, Neon pgvector query latency, and combined lookup latency.

Uses at most 11 embedding calls total (well within free-tier 1000 RPD limit).
Loads settings via Settings() and never prints keys, auth headers, or .env contents.
"""

from __future__ import annotations

import asyncio
import math
import time

from gateway.core.config import Settings, load_models_registry
from gateway.providers.embedding import GeminiEmbeddingProvider
from gateway.storage.cache_repo import SemanticCacheRepo, init_pgvector_connection
from gateway.storage.db import create_db_pool


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
    return ordered[idx]


async def main() -> None:
    settings = Settings()
    registry = load_models_registry(settings.models_config_path)

    embedder = GeminiEmbeddingProvider(
        api_key=settings.gemini_api_key,
        base_url=registry.providers["gemini"].base_url,
        config=registry.embedding,
        connect_timeout=5.0,
    )
    pool = await create_db_pool(
        settings.database_url,
        min_size=1,
        max_size=4,
        init_conn=init_pgvector_connection,
    )
    repo = SemanticCacheRepo(pool, ef_search=settings.semantic_cache_ef_search)

    embed_ms: list[float] = []
    db_ms: list[float] = []
    combined_ms: list[float] = []
    vectors: list[list[float]] = []

    try:
        # (a) 10 Gemini embedding calls
        for i in range(10):
            t0 = time.monotonic()
            res = await embedder.embed(
                f"What is the capital of France? sample {i}",
                timeout_seconds=5.0,
            )
            dt = (time.monotonic() - t0) * 1000.0
            embed_ms.append(dt)
            if res is not None:
                vectors.append(res.vector)

        if not vectors:
            raise RuntimeError("No embeddings returned; cannot measure DB query.")

        # (b) 10 Neon similarity queries via app's SemanticCacheRepo (first run = cold/connect)
        for i in range(10):
            vec = vectors[i % len(vectors)]
            t0 = time.monotonic()
            await repo.find_candidates(
                namespace_hash="latency-measure-ns",
                embedding=vec,
                min_similarity=settings.semantic_cache_threshold,
                limit=3,
                timeout_seconds=5.0,
            )
            db_ms.append((time.monotonic() - t0) * 1000.0)

        # (c) 1 real combined end-to-end run + pairwise sums for all 10 runs (stays <=11 embed calls)
        t0 = time.monotonic()
        res_c = await embedder.embed("Which city is France's capital?", timeout_seconds=5.0)
        if res_c is not None:
            await repo.find_candidates(
                namespace_hash="latency-measure-ns",
                embedding=res_c.vector,
                min_similarity=settings.semantic_cache_threshold,
                limit=3,
                timeout_seconds=5.0,
            )
        real_combined_ms = (time.monotonic() - t0) * 1000.0
        combined_ms = [e + d for e, d in zip(embed_ms, db_ms, strict=False)]

        print("\n=== SEMANTIC LATENCY MEASUREMENT (11 embed calls total) ===")
        print(
            f"(a) Gemini embed (10 runs) : "
            f"first={embed_ms[0]:.1f}ms  warm_avg={sum(embed_ms[1:]) / 9:.1f}ms  "
            f"p50={_percentile(embed_ms, 50):.1f}ms  p95={_percentile(embed_ms, 95):.1f}ms"
        )
        print(
            f"(b) Neon query   (10 runs) : "
            f"first={db_ms[0]:.1f}ms  warm_avg={sum(db_ms[1:]) / 9:.1f}ms  "
            f"p50={_percentile(db_ms, 50):.1f}ms  p95={_percentile(db_ms, 95):.1f}ms"
        )
        print(
            f"(c) Combined (a+b, 10x)    : "
            f"p50={_percentile(combined_ms, 50):.1f}ms  p95={_percentile(combined_ms, 95):.1f}ms  "
            f"live_e2e_1x={real_combined_ms:.1f}ms"
        )
        print("===========================================================\n")
    finally:
        await embedder.aclose()
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
