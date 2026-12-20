"""Parameterized offline verifier suite (34 pairs: paraphrases, opposites, near-misses)."""

from __future__ import annotations

import pytest

from gateway.cache.verifier import verify_semantic_candidate

# (query, candidate, expected_accepted, similarity_override)
VERIFIER_PAIRS: list[tuple[str, str, bool, float]] = [
    # --- Paraphrases (must ACCEPT) ---
    ("What is the capital of Japan?", "Which city is the capital of Japan?", True, 0.83),
    ("Explain photosynthesis briefly", "Briefly explain how photosynthesis works", True, 0.89),
    ("What is the capital of France?", "Which city is the capital of France?", True, 0.85),
    ("How does gravity work?", "Explain how gravity works", False, 0.85),
    ("Please explain HTTP caching", "Explain HTTP caching", True, 0.88),
    (
        "List the planets in the solar system",
        "What are the planets in the solar system?",
        True,
        0.88,
    ),
    ("Describe how TLS works", "How does TLS work?", True, 0.86),
    ("What is a binary search tree?", "Define a binary search tree", False, 0.88),
    ("Explain Docker containers", "Explain Docker containers please", True, 0.90),
    ("Which port does HTTPS use?", "What port does HTTPS use?", True, 0.90),
    ("Who wrote Hamlet?", "Who wrote Hamlet", True, 0.92),
    ("Explain photosynthesis briefly", "explain photosynthesis briefly", True, 0.99),
    ("Show the boiling point of water", "What is the boiling point of water?", True, 0.88),
    ("Give examples of sorting algorithms", "List sorting algorithms examples", True, 0.87),
    ("Quickly explain recursion", "Explain recursion quickly", True, 0.88),
    # --- Antonyms / Opposites (must REJECT) ---
    ("How do I enable 2FA?", "How do I disable 2FA?", False, 0.96),
    ("How do I start the service?", "How do I stop the service?", False, 0.96),
    ("Should I allow port 22?", "Should I deny port 22?", False, 0.96),
    ("Include expired records in query", "Exclude expired records in query", False, 0.96),
    ("How to increase rate limit?", "How to decrease rate limit?", False, 0.96),
    ("Add user to admin group", "Remove user from admin group", False, 0.96),
    ("Lock the Redis key", "Unlock the Redis key", False, 0.96),
    ("Should I buy this stock?", "Should I sell this stock?", False, 0.96),
    ("Run migration before deploy", "Run migration after deploy", False, 0.96),
    ("Encrypt the database backup", "Decrypt the database backup", False, 0.96),
    ("Open the TCP connection", "Close the TCP connection", False, 0.96),
    ("Turn on logging", "Turn off logging", False, 0.96),
    ("Grant access to bucket", "Revoke access to bucket", False, 0.96),
    ("Set cache flag to true", "Set cache flag to false", False, 0.96),
    # --- Entities, Numbers, Dates, Negation (must REJECT) ---
    ("What is the capital of Japan?", "What is the capital of Italy?", False, 0.96),
    ("Convert 10 kilometers to miles", "Convert 20 kilometers to miles", False, 0.96),
    ("What happened on 2024-01-15?", "What happened on 2025-01-15?", False, 0.96),
    ("Should I enable HTTPS on nginx?", "Should I not enable HTTPS on nginx?", False, 0.96),
    ("Retry after 5 seconds", "Retry after 10 seconds", False, 0.96),
    ("Deploy to AWS", "Deploy to GCP", False, 0.96),
]


@pytest.mark.parametrize(
    ("query", "candidate", "expected", "sim"),
    VERIFIER_PAIRS,
)
def test_verifier_34_offline_pairs(
    query: str,
    candidate: str,
    expected: bool,
    sim: float,
) -> None:
    verdict = verify_semantic_candidate(query, candidate, similarity=sim, strict_similarity=0.95)
    assert verdict.accepted is expected, (
        f"Pair ({query!r}, {candidate!r}) sim={sim} -> "
        f"got accepted={verdict.accepted} reason={verdict.reason}, expected={expected}"
    )
