"""Named unit tests proving Phase 2 semantic lookup outcomes, off-path writes,
and finish_reason caching contract.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

from conftest import MockDBPool, MockProvider
from gateway.cache.base import CacheLookupKey, SemanticCacheBackend
from gateway.cache.pgvector_semantic import PgvectorSemanticCache
from gateway.cache.redis_exact import RedisExactCache
from gateway.main import create_app
from gateway.providers.base import ChatResult, NormalizedUsage
from gateway.providers.embedding import EmbeddingProvider, EmbeddingResult, normalize_l2
from gateway.storage.cache_repo import SemanticCandidate


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


def _sample_key(prompt: str = "What is the capital of France?") -> CacheLookupKey:
    return CacheLookupKey(
        namespace_hash="ns-test",
        prompt_hash="ph-test",
        prompt_text=prompt,
        api_key_hash="k-test",
        requested_model="gemini-3.1-flash-lite",
        embedding_model_version="gemini-embedding-001:768",
    )


class _StubEmbedder(EmbeddingProvider):
    def __init__(self, *, delay_s: float = 0.0, fail: bool = False) -> None:
        self._delay_s = delay_s
        self._fail = fail

    async def embed(self, text: str, *, timeout_seconds: float | None = None):
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if self._fail:
            return None
        return EmbeddingResult(
            vector=normalize_l2([1.0] + [0.0] * 767),
            tokens=8,
            model_version="gemini-embedding-001:768",
        )

    async def aclose(self) -> None:
        return None


class _StubRepo:
    def __init__(self, candidates: list[SemanticCandidate] | None = None, raise_err: bool = False):
        self._candidates = candidates or []
        self._raise_err = raise_err

    async def find_candidates(self, **kwargs):
        if self._raise_err:
            raise RuntimeError("db boom")
        return self._candidates

    async def record_hit(self, entry_id: str) -> None:
        return None


async def test_semantic_lookup_distinguishes_all_outcomes_in_logs_and_metrics(caplog) -> None:
    caplog.set_level(logging.INFO, logger="gateway.cache.pgvector_semantic")

    # 1. timeout
    c_timeout = PgvectorSemanticCache(
        embedder=_StubEmbedder(delay_s=0.4),
        repo=_StubRepo(),
        timeout_ms=100,
    )
    await c_timeout.lookup(_sample_key())
    assert c_timeout.metrics["timeout"] == 1
    assert any(r.message == "semantic_lookup_timeout" for r in caplog.records)

    # 2. embedding_failure
    c_emb = PgvectorSemanticCache(
        embedder=_StubEmbedder(fail=True),
        repo=_StubRepo(),
        timeout_ms=300,
    )
    await c_emb.lookup(_sample_key())
    assert c_emb.metrics["embedding_failure"] == 1
    assert any(r.message == "semantic_lookup_embedding_failed" for r in caplog.records)

    # 3. no_candidate
    c_none = PgvectorSemanticCache(
        embedder=_StubEmbedder(),
        repo=_StubRepo(candidates=[]),
        timeout_ms=300,
    )
    await c_none.lookup(_sample_key())
    assert c_none.metrics["no_candidate"] == 1
    assert any(r.message == "semantic_lookup_no_candidate" for r in caplog.records)

    # 4. verifier_rejected (entity changed: France -> Germany)
    c_rej = PgvectorSemanticCache(
        embedder=_StubEmbedder(),
        repo=_StubRepo(
            candidates=[
                SemanticCandidate(
                    id="c1",
                    prompt_text="What is the capital of Germany?",
                    response_json={"id": "x", "choices": []},
                    served_model="gemini-3.1-flash-lite",
                    similarity=0.95,
                )
            ]
        ),
        timeout_ms=300,
    )
    hit_rej, _ = await c_rej.lookup(_sample_key("What is the capital of France?"))
    assert hit_rej is None
    assert c_rej.metrics["verifier_rejected"] == 1
    assert any(r.message == "semantic_lookup_verifier_rejected" for r in caplog.records)

    # 5. verified_hit
    c_hit = PgvectorSemanticCache(
        embedder=_StubEmbedder(),
        repo=_StubRepo(
            candidates=[
                SemanticCandidate(
                    id="c2",
                    prompt_text="Which city is France's capital?",
                    response_json={"id": "y", "choices": []},
                    served_model="gemini-3.1-flash-lite",
                    similarity=0.96,
                )
            ]
        ),
        timeout_ms=300,
    )
    hit_ok, _ = await c_hit.lookup(_sample_key("What is the capital of France?"))
    assert hit_ok is not None
    assert c_hit.metrics["verified_hit"] == 1
    assert any(r.message == "semantic_lookup_verified_hit" for r in caplog.records)


class _SlowExactCache(RedisExactCache):
    def __init__(self, delay_s: float = 3.0) -> None:
        super().__init__(None)
        self.delay_s = delay_s
        self.written = 0

    async def get(self, key: CacheLookupKey) -> dict[str, Any] | None:
        return None

    async def set(self, key: CacheLookupKey, response_json: dict[str, Any]) -> None:
        await asyncio.sleep(self.delay_s)
        self.written += 1

    async def acquire_lock(self, key: CacheLookupKey) -> str | None:
        return "tok"

    async def release_lock(self, key: CacheLookupKey, token: str) -> None:
        return None


class _SlowSemanticCache(SemanticCacheBackend):
    def __init__(self, delay_s: float = 3.0) -> None:
        self.delay_s = delay_s
        self.written = 0

    async def lookup(self, key: CacheLookupKey):
        return None, 0

    async def store(self, key, response_json, *, served_model, prompt_tokens, completion_tokens):
        await asyncio.sleep(self.delay_s)
        self.written += 1


async def test_slow_3s_cache_write_does_not_delay_response(
    test_settings, test_registry, fake_redis
) -> None:
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=_SlowExactCache(delay_s=3.0),
        semantic_cache=_SlowSemanticCache(delay_s=3.0),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            t0 = time.monotonic()
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "max_tokens": 100,
                    "messages": [{"role": "user", "content": "What is the capital of France?"}],
                },
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            assert resp.status_code == 200
            assert resp.headers["x-cache-status"] == "miss"
            assert elapsed_ms < 500


class _RecordingExactCache(RedisExactCache):
    def __init__(self) -> None:
        super().__init__(None)
        self.stored: dict[str, dict[str, Any]] = {}

    async def get(self, key: CacheLookupKey) -> dict[str, Any] | None:
        return self.stored.get(self.exact_key(key))

    async def set(self, key: CacheLookupKey, response_json: dict[str, Any]) -> None:
        self.stored[self.exact_key(key)] = response_json

    async def acquire_lock(self, key: CacheLookupKey) -> str | None:
        return "tok"

    async def release_lock(self, key: CacheLookupKey, token: str) -> None:
        return None


async def test_finish_reason_stop_is_cached(test_settings, test_registry, fake_redis) -> None:
    exact = _RecordingExactCache()
    gemini = MockProvider("gemini")

    async def stop_resp(_payload, model):
        return ChatResult(
            response_id="chatcmpl-stop",
            model=model,
            created=1,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Paris."},
                    "finish_reason": "stop",
                }
            ],
            usage=NormalizedUsage(prompt_tokens=8, completion_tokens=2, total_tokens=10),
        )

    gemini.chat_handler = stop_resp
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": gemini, "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=exact,
        semantic_cache=_SlowSemanticCache(delay_s=0.0),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "What is the capital of France?"}],
                },
            )
            assert r.status_code == 200
            await asyncio.sleep(0.05)
            assert len(exact.stored) == 1


async def test_finish_reason_length_is_not_cached(
    test_settings, test_registry, fake_redis
) -> None:
    exact = _RecordingExactCache()
    gemini = MockProvider("gemini")

    async def length_resp(_payload, model):
        return ChatResult(
            response_id="chatcmpl-len",
            model=model,
            created=1,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Paris is the"},
                    "finish_reason": "length",
                }
            ],
            usage=NormalizedUsage(prompt_tokens=8, completion_tokens=40, total_tokens=48),
        )

    gemini.chat_handler = length_resp
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": gemini, "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=exact,
        semantic_cache=_SlowSemanticCache(delay_s=0.0),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "What is the capital of France?"}],
                },
            )
            assert r.status_code == 200
            await asyncio.sleep(0.05)
            assert len(exact.stored) == 0


async def test_store_path_completes_with_3s_slow_embed(caplog) -> None:
    caplog.set_level(logging.INFO, logger="gateway.cache.pgvector_semantic")

    class _UpsertRepo(_StubRepo):
        def __init__(self) -> None:
            super().__init__()
            self.upserted = 0

        async def upsert_entry(self, **kwargs) -> None:
            self.upserted += 1

    repo = _UpsertRepo()
    cache = PgvectorSemanticCache(
        embedder=_StubEmbedder(delay_s=3.0),
        repo=repo,
        timeout_ms=2200,
        store_timeout_ms=6000,
    )
    await cache.store(
        _sample_key(),
        {"id": "resp-1", "choices": []},
        served_model="gemini-3.1-flash-lite",
        prompt_tokens=8,
        completion_tokens=4,
    )
    assert repo.upserted == 1
    assert cache.store_metrics["stored"] == 1
    assert any(r.message == "semantic_store_stored" for r in caplog.records)
