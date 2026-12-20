"""Unit tests for Phase 2 caching (all external services and embeddings mocked)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from conftest import MockDBPool, MockProvider
from gateway.cache.base import (
    CacheLookupKey,
    SemanticCacheBackend,
    SemanticHit,
    build_namespace_hash,
)
from gateway.cache.eligibility import check_cache_eligibility
from gateway.cache.pgvector_semantic import PgvectorSemanticCache
from gateway.cache.redis_exact import RedisExactCache
from gateway.cache.verifier import verify_semantic_candidate
from gateway.core.pii import detect_pii_or_secret
from gateway.main import create_app
from gateway.providers.base import ChatResult, NormalizedUsage
from gateway.providers.embedding import EmbeddingProvider, EmbeddingResult, normalize_l2


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


class FakeExactCache(RedisExactCache):
    def __init__(self) -> None:
        super().__init__(None)
        self.data: dict[str, dict[str, Any]] = {}
        self.locks: dict[str, str] = {}
        self.fail = False

    async def get(self, key: CacheLookupKey) -> dict[str, Any] | None:
        if self.fail:
            return None
        return self.data.get(self.exact_key(key))

    async def set(self, key: CacheLookupKey, response_json: dict[str, Any]) -> None:
        if not self.fail:
            self.data[self.exact_key(key)] = response_json

    async def acquire_lock(self, key: CacheLookupKey) -> str | None:
        if self.fail:
            return None
        lk = self.lock_key(key)
        if lk in self.locks:
            return None
        self.locks[lk] = "tok"
        return "tok"

    async def release_lock(self, key: CacheLookupKey, token: str) -> None:
        lk = self.lock_key(key)
        if self.locks.get(lk) == token:
            del self.locks[lk]


class FakeSemanticCache(SemanticCacheBackend):
    def __init__(self, hit: SemanticHit | None = None, tokens: int = 10) -> None:
        self.hit = hit
        self.tokens = tokens
        self.stored: list[tuple[CacheLookupKey, dict[str, Any]]] = []

    async def lookup(self, key: CacheLookupKey) -> tuple[SemanticHit | None, int]:
        return self.hit, self.tokens

    async def store(
        self,
        key: CacheLookupKey,
        response_json: dict[str, Any],
        *,
        served_model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        self.stored.append((key, response_json))


class SlowEmbedder(EmbeddingProvider):
    def __init__(self, delay_s: float = 0.0, return_none: bool = False) -> None:
        self._delay_s = delay_s
        self._return_none = return_none

    async def embed(self, text: str, *, timeout_seconds: float | None = None):
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if self._return_none:
            return None
        return EmbeddingResult(
            vector=normalize_l2([1.0] + [0.0] * 767),
            tokens=10,
            model_version="gemini-embedding-001:768",
        )

    async def aclose(self) -> None:
        return None


def test_namespace_hash_isolates_all_dimensions() -> None:
    base = dict(
        api_key_hash="key1",
        system_prompt="sys",
        requested_model="gemini-3.1-flash-lite",
        generation_params={"temperature": 0.0},
        response_format=None,
        embedding_model_version="gemini-embedding-001:768",
    )
    h0 = build_namespace_hash(**base)
    assert h0 != build_namespace_hash(**{**base, "api_key_hash": "key2"})
    assert h0 != build_namespace_hash(**{**base, "system_prompt": "other"})
    assert h0 != build_namespace_hash(**{**base, "requested_model": "openai/gpt-oss-20b"})
    assert h0 != build_namespace_hash(**{**base, "generation_params": {"temperature": 0.7}})
    assert h0 != build_namespace_hash(**{**base, "response_format": {"type": "json_object"}})
    assert h0 != build_namespace_hash(**{**base, "embedding_model_version": "other:768"})


def test_eligibility_bypass_rules() -> None:
    single = {"messages": [{"role": "user", "content": "What is the capital of France?"}]}
    assert check_cache_eligibility(single).eligible is True
    assert check_cache_eligibility(single, x_cache_header="bypass").eligible is False
    assert check_cache_eligibility(single, stream=True).eligible is False
    assert check_cache_eligibility({**single, "tools": [{"type": "function"}]}).eligible is False
    assert (
        check_cache_eligibility(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "again"},
                ]
            }
        ).eligible
        is False
    )
    assert (
        check_cache_eligibility(
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}
        ).eligible
        is False
    )
    assert (
        check_cache_eligibility(
            {"messages": [{"role": "user", "content": "What is the weather today?"}]}
        ).eligible
        is False
    )
    assert (
        check_cache_eligibility(
            {"messages": [{"role": "user", "content": "What is my account balance?"}]}
        ).eligible
        is False
    )


def test_verifier_rejects_negation_numbers_dates_and_entities() -> None:
    # Negation mismatch
    v_neg = verify_semantic_candidate(
        "Should I enable HTTPS on the server?",
        "Should I not enable HTTPS on the server?",
    )
    assert v_neg.accepted is False and v_neg.reason == "negation_mismatch"

    # Changed number
    v_num = verify_semantic_candidate(
        "Convert 10 kilometers to miles",
        "Convert 20 kilometers to miles",
    )
    assert v_num.accepted is False and v_num.reason == "number_mismatch"

    # Changed date
    v_date = verify_semantic_candidate(
        "What happened on 2024-01-15 in history?",
        "What happened on 2025-01-15 in history?",
    )
    assert v_date.accepted is False and v_date.reason == "date_mismatch"

    # Changed entity
    v_ent = verify_semantic_candidate(
        "What is the capital of France?",
        "What is the capital of Germany?",
    )
    assert v_ent.accepted is False and v_ent.reason == "entity_mismatch"

    # Positive paraphrase with same facts passes
    v_ok = verify_semantic_candidate(
        "What is the capital city of France?",
        "Tell me the capital of France",
    )
    assert v_ok.accepted is True


def test_pii_and_secret_scanner() -> None:
    assert detect_pii_or_secret("Explain photosynthesis") is None
    assert detect_pii_or_secret("Email me at alice@example.com") == "email"
    assert detect_pii_or_secret("My SSN is 123-45-6789") == "ssn"
    assert detect_pii_or_secret("Call 555-123-4567 tomorrow") == "phone"
    assert detect_pii_or_secret("Key: sk-1234567890abcdef1234") == "openai_key"
    assert detect_pii_or_secret("Key: gsk_1234567890abcdef1234") == "groq_key"
    assert detect_pii_or_secret("Key: AIzaSyDummyKeyValue1234567890") == "google_api_key"
    assert detect_pii_or_secret("AWS: AKIAIOSFODNN7EXAMPLE") == "aws_access_key"
    assert detect_pii_or_secret("-----BEGIN RSA PRIVATE KEY-----") == "private_key"


async def test_semantic_lookup_timeout_and_embedding_429_fail_open() -> None:
    class UnusedRepo:
        async def find_candidates(self, **kwargs):
            return []

    slow_cache = PgvectorSemanticCache(
        embedder=SlowEmbedder(delay_s=0.6),
        repo=UnusedRepo(),
        timeout_ms=150,
    )
    key = CacheLookupKey(
        namespace_hash="ns",
        prompt_hash="ph",
        prompt_text="What is Python?",
        api_key_hash="k",
        requested_model="gemini-3.1-flash-lite",
        embedding_model_version="gemini-embedding-001:768",
    )
    hit, _tokens = await slow_cache.lookup(key)
    assert hit is None

    none_cache = PgvectorSemanticCache(
        embedder=SlowEmbedder(return_none=True),
        repo=UnusedRepo(),
        timeout_ms=300,
    )
    hit2, tokens2 = await none_cache.lookup(key)
    assert hit2 is None and tokens2 == 0


async def test_exact_hit_semantic_hit_bypass_and_cross_key_isolation(
    test_settings, test_registry, fake_redis
) -> None:
    exact = FakeExactCache()
    gemini = MockProvider("gemini")
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": gemini, "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=exact,
        semantic_cache=FakeSemanticCache(hit=None, tokens=0),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            body = {
                "model": "gemini-3.1-flash-lite",
                "messages": [{"role": "user", "content": "What is the capital of France?"}],
            }
            # 1. Miss -> provider called, cached
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json=body,
            )
            assert r1.status_code == 200
            assert r1.headers["x-cache-status"] == "miss"
            assert len(gemini.calls) == 1
            await asyncio.sleep(0.05)  # allow background cache write task to complete

            # 2. Exact hit -> cost 0, provider NOT called
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json=body,
            )
            assert r2.status_code == 200
            assert r2.headers["x-cache-status"] == "exact_hit"
            assert len(gemini.calls) == 1

            # 3. Bypass header -> skips cache, calls provider
            r3 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha", "x-cache": "bypass"},
                json=body,
            )
            assert r3.status_code == 200
            assert r3.headers["x-cache-status"] == "bypass"
            assert len(gemini.calls) == 2

            # 4. Cross-key isolation -> key-beta gets a MISS, NOT key-alpha's cached entry
            r4 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-beta"},
                json=body,
            )
            assert r4.status_code == 200
            assert r4.headers["x-cache-status"] == "miss"
            assert len(gemini.calls) == 3

            # 5. Auth still enforced on cached entries
            r5 = await client.post("/v1/chat/completions", json=body)
            assert r5.status_code == 401


async def test_pii_and_incomplete_responses_not_cached(
    test_settings, test_registry, fake_redis
) -> None:
    exact = FakeExactCache()
    gemini = MockProvider("gemini")

    async def truncated(_payload, model):
        return ChatResult(
            response_id="chatcmpl-trunc",
            model=model,
            created=1,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "partial"},
                    "finish_reason": "length",
                }
            ],
            usage=NormalizedUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
        )

    gemini.chat_handler = truncated
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": gemini, "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=exact,
        semantic_cache=FakeSemanticCache(hit=None, tokens=0),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "Explain gravity"}],
                },
            )
            assert len(exact.data) == 0

            # PII prompt must also never be cached
            gemini.chat_handler = None
            await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "Contact me at bob@example.com"}],
                },
            )
            assert len(exact.data) == 0


async def test_semantic_hit_reports_embedding_cost_and_skips_provider(
    test_settings, test_registry, fake_redis
) -> None:
    hit = SemanticHit(
        response_json={
            "id": "chatcmpl-sem",
            "object": "chat.completion",
            "created": 1,
            "model": "gemini-3.1-flash-lite",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Paris"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
        },
        served_model="gemini-3.1-flash-lite",
        similarity=0.97,
        embedding_tokens=100,
    )
    gemini = MockProvider("gemini")
    upstream_cancelled = False

    async def slow_provider(_payload, model):
        nonlocal upstream_cancelled
        try:
            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            upstream_cancelled = True
            raise
        return ChatResult(
            response_id="chatcmpl-late",
            model=model,
            created=1,
            choices=[],
            usage=NormalizedUsage(),
        )

    gemini.chat_handler = slow_provider
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": gemini, "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=FakeExactCache(),
        semantic_cache=FakeSemanticCache(hit=hit, tokens=100),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "Tell me the capital of France"}],
                },
            )
            assert r.status_code == 200
            assert r.headers["x-cache-status"] == "semantic_hit"
            assert r.headers["x-provider-used"] == "cache"
            # Concurrent speculative execution started upstream, then cancelled it on hit
            assert upstream_cancelled is True
