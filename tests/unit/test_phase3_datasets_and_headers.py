"""Dataset overlap checks (exact + token Jaccard), routing headers, and race/wait with auto."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import yaml

from conftest import MockDBPool, MockProvider
from gateway.main import create_app

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _norm(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def _jaccard(a: str, b: str) -> float:
    sa = set(_TOKEN_RE.findall(a.lower()))
    sb = set(_TOKEN_RE.findall(b.lower()))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def test_train_and_heldout_datasets_have_zero_exact_or_near_duplicate_overlap() -> None:
    heldout = yaml.safe_load(
        Path("evals/datasets/routing_heldout.yaml").read_text(encoding="utf-8")
    )["cases"]
    train = [
        json.loads(line)
        for line in Path("evals/datasets/routing_train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(heldout) >= 30
    assert len(train) >= 120

    # Threshold: normalized token Jaccard >= 0.65 considered near-duplicate
    threshold = 0.65
    for h in heldout:
        hn = _norm(h["prompt"])
        for t in train:
            tn = _norm(t["text"])
            assert hn != tn, f"Exact duplicate between heldout {h['id']} and train: {t['text']!r}"
            sim = _jaccard(h["prompt"], t["text"])
            assert sim < threshold, (
                f"Near-duplicate (Jaccard={sim:.2f}) between {h['id']} and {t['text']!r}"
            )


async def test_headers_present_for_auto_explicit_and_streaming(
    test_settings, test_registry, fake_redis
) -> None:
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # auto non-stream
            r_auto = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert r_auto.status_code == 200
            assert r_auto.headers["x-route-strategy"] == "rules"
            assert r_auto.headers["x-route-reason"] == "simple_factual"
            assert r_auto.headers["x-model-requested"] == "auto"
            assert r_auto.headers["x-model-served"]

            # explicit non-stream
            r_exp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            assert r_exp.status_code == 200
            assert r_exp.headers["x-route-strategy"] == "explicit"
            assert r_exp.headers["x-route-reason"] == "explicit_model"

            # auto streaming
            r_str = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "auto",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            assert r_str.status_code == 200
            assert r_str.headers["x-route-strategy"] == "rules"
            assert r_str.headers["x-cache-status"] == "bypass"
