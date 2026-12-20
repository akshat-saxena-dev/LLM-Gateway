r"""Diagnose real Gemini 768-dim cosine similarities and verifier verdicts on 5 pairs.

Deduplicates identical sentences so it makes only 8 embedding calls (cap: 10).
No Neon DB calls. Loads settings via Settings() and never prints keys or .env.
"""

from __future__ import annotations

import asyncio

from gateway.cache.verifier import verify_semantic_candidate
from gateway.core.config import Settings, load_models_registry
from gateway.providers.embedding import GeminiEmbeddingProvider

PAIRS: list[tuple[str, str, str]] = [
    (
        "What is the capital of Japan?",
        "Which city is the capital of Japan?",
        "paraphrase",
    ),
    (
        "How do I enable 2FA?",
        "How can I turn on two-factor authentication?",
        "paraphrase",
    ),
    (
        "How do I enable 2FA?",
        "How do I disable 2FA?",
        "must_not_hit",
    ),
    (
        "What is the capital of Japan?",
        "What is the capital of Italy?",
        "must_not_hit",
    ),
    (
        "Explain photosynthesis briefly",
        "Briefly explain how photosynthesis works",
        "paraphrase",
    ),
]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


async def main() -> None:
    settings = Settings()
    registry = load_models_registry(settings.models_config_path)
    embedder = GeminiEmbeddingProvider(
        api_key=settings.gemini_api_key,
        base_url=registry.providers["gemini"].base_url,
        config=registry.embedding,
        connect_timeout=5.0,
    )

    unique_texts: list[str] = []
    for a, b, _ in PAIRS:
        if a not in unique_texts:
            unique_texts.append(a)
        if b not in unique_texts:
            unique_texts.append(b)

    assert len(unique_texts) <= 10, f"Too many texts: {len(unique_texts)}"
    vectors: dict[str, list[float]] = {}
    try:
        for text in unique_texts:
            res = await embedder.embed(text, timeout_seconds=10.0)
            if res is None:
                raise RuntimeError(f"Embedding failed for: {text!r}")
            vectors[text] = res.vector
    finally:
        await embedder.aclose()

    print(f"\nUnique embedding calls made: {len(vectors)}")
    print(f"Current SEMANTIC_CACHE_THRESHOLD (unchanged): {settings.semantic_cache_threshold}\n")
    print(
        f"{'TYPE':<14} {'COSINE':<8} {'VERIFIER':<10} {'REASON':<22} PAIR"
    )
    print("-" * 118)
    for a, b, kind in PAIRS:
        sim = _cosine(vectors[a], vectors[b])
        verdict = verify_semantic_candidate(a, b)
        v_str = "ACCEPT" if verdict.accepted else "REJECT"
        print(f"{kind:<14} {sim:<8.4f} {v_str:<10} {verdict.reason:<22} {a!r} vs {b!r}")
    print("-" * 118 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
