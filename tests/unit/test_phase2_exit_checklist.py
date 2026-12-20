"""Phase 2 exit checklist tests covering B4, B6, B8, B9, B10, and B12."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from conftest import MockDBPool, MockProvider
from gateway.cache.base import CacheLookupKey, SemanticCacheBackend, SemanticHit
from gateway.cache.pgvector_semantic import PgvectorSemanticCache
from gateway.cache.redis_exact import RedisExactCache
from gateway.main import create_app
from gateway.providers.embedding import EmbeddingProvider, EmbeddingResult, normalize_l2


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


class _NamespacedExactCache(RedisExactCache):
    def __init__(self) -> None:
        super().__init__(None)
        self.data: dict[str, dict[str, Any]] = {}

    async def get(self, key: CacheLookupKey):
        return self.data.get(self.exact_key(key))

    async def set(self, key: CacheLookupKey, response_json: dict[str, Any]) -> None:
        self.data[self.exact_key(key)] = response_json

    async def acquire_lock(self, key: CacheLookupKey) -> str | None:
        return "tok"

    async def release_lock(self, key: CacheLookupKey, token: str) -> None:
        return None


class _NamespacedSemanticCache(SemanticCacheBackend):
    def __init__(self) -> None:
        self.entries: dict[str, SemanticHit] = {}

    async def lookup(self, key: CacheLookupKey):
        hit = self.entries.get(key.namespace_hash)
        return (hit, 10) if hit is not None else (None, 10)

    async def store(
        self,
        key: CacheLookupKey,
        response_json: dict[str, Any],
        *,
        served_model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        self.entries[key.namespace_hash] = SemanticHit(
            response_json=response_json,
            served_model=served_model,
            similarity=0.98,
            embedding_tokens=10,
        )


async def test_b4_cross_key_isolation_semantic_and_exact(
    test_settings, test_registry, fake_redis
) -> None:
    test_settings.semantic_lookup_mode = "wait"
    exact = _NamespacedExactCache()
    sem = _NamespacedSemanticCache()
    gemini = MockProvider("gemini")

    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": gemini, "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=exact,
        semantic_cache=sem,
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            body_a = {
                "model": "gemini-3.1-flash-lite",
                "messages": [{"role": "user", "content": "What is the capital of Japan?"}],
            }
            body_b = {
                "model": "gemini-3.1-flash-lite",
                "messages": [{"role": "user", "content": "Which city is the capital of Japan?"}],
            }
            # Key alpha populates exact + semantic
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json=body_a,
            )
            assert r1.headers["x-cache-status"] == "miss"
            await asyncio.sleep(0.05)

            # Key alpha hits exact and semantic
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json=body_a,
            )
            assert r2.headers["x-cache-status"] == "exact_hit"

            r3 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json=body_b,
            )
            assert r3.headers["x-cache-status"] == "semantic_hit"

            # Key beta MUST miss semantic (body_b) and have NO exact entry (body_a)
            r4 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-beta"},
                json=body_b,
            )
            assert r4.headers["x-cache-status"] == "miss"

            # Verify exact cache keys are completely separate per API key
            assert len(exact.data) == 2
            keys_list = list(exact.data.keys())
            assert keys_list[0] != keys_list[1]


async def test_b6_spend_cap_and_rate_limit_enforced_on_cache_hit(
    test_settings, test_registry, fake_redis
) -> None:
    exact = _NamespacedExactCache()
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=exact,
        semantic_cache=_NamespacedSemanticCache(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            body = {
                "model": "gemini-3.1-flash-lite",
                "messages": [{"role": "user", "content": "What is the capital of Japan?"}],
            }
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json=body,
            )
            assert r1.status_code == 200
            await asyncio.sleep(0.05)

            # Confirm exact_hit works normally
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json=body,
            )
            assert r2.headers["x-cache-status"] == "exact_hit"

            # Exhaust spend cap -> exact hit MUST be rejected with 429
            app.state.limits._daily_spend_cap_per_key_micro_usd = 0
            r_spend = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json=body,
            )
            assert r_spend.status_code == 429
            assert r_spend.json()["error"]["code"] == "daily_spend_cap_exceeded"

            # Restore spend cap, exhaust rate limit -> exact hit MUST be rejected with 429
            app.state.limits._daily_spend_cap_per_key_micro_usd = 1_000_000
            app.state.limits._rate_limit_rpm_per_key = 0
            r_rl = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json=body,
            )
            assert r_rl.status_code == 429
            assert r_rl.json()["error"]["code"] == "rate_limit_exceeded"


async def test_b8_fail_open_redis_pgvector_embed429_embed_timeout(
    test_settings, test_registry, fake_redis
) -> None:
    test_settings.semantic_lookup_mode = "wait"

    class _DownRedisExact(RedisExactCache):
        def __init__(self):
            super().__init__(None)

        async def get(self, key):
            return None

        async def set(self, key, response_json):
            return None

        async def acquire_lock(self, key):
            return None

        async def release_lock(self, key, token):
            return None

    class _DownRepo:
        async def find_candidates(self, **kwargs):
            raise ConnectionError("pgvector down")

    class _Embed429(EmbeddingProvider):
        async def embed(self, text, *, timeout_seconds=None):
            return None

        async def aclose(self):
            return None

    class _EmbedSlow(EmbeddingProvider):
        async def embed(self, text, *, timeout_seconds=None):
            await asyncio.sleep(0.5)
            return EmbeddingResult(
                vector=normalize_l2([1.0] + [0.0] * 767),
                tokens=5,
                model_version="v1",
            )

        async def aclose(self):
            return None

    class _OkEmbed(EmbeddingProvider):
        async def embed(self, text, *, timeout_seconds=None):
            return EmbeddingResult(
                vector=normalize_l2([1.0] + [0.0] * 767),
                tokens=5,
                model_version="v1",
            )

        async def aclose(self):
            return None

    cases = [
        ("pgvector_down", PgvectorSemanticCache(embedder=_OkEmbed(), repo=_DownRepo())),
        ("embed_429", PgvectorSemanticCache(embedder=_Embed429(), repo=_DownRepo())),
        (
            "embed_timeout",
            PgvectorSemanticCache(embedder=_EmbedSlow(), repo=_DownRepo(), timeout_ms=50),
        ),
    ]
    for _label, sem_cache in cases:
        app = create_app(
            settings=test_settings,
            registry=test_registry,
            providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
            redis_client=fake_redis,
            db_pool=MockDBPool(),
            exact_cache=_DownRedisExact(),
            semantic_cache=sem_cache,
            manage_external_resources=False,
        )
        async with app.router.lifespan_context(app):
            async with _make_client(app) as client:
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer key-alpha"},
                    json={
                        "model": "gemini-3.1-flash-lite",
                        "messages": [{"role": "user", "content": "What is Python?"}],
                    },
                )
                assert r.status_code == 200
                assert r.headers["x-cache-status"] == "miss"


async def test_b9_streaming_bypasses_cache_with_header(
    test_settings, test_registry, fake_redis
) -> None:
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=_NamespacedExactCache(),
        semantic_cache=_NamespacedSemanticCache(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
            assert r.status_code == 200
            assert r.headers["x-cache-status"] == "bypass"


async def test_b10_pii_email_phone_sk_key_never_stored(
    test_settings, test_registry, fake_redis
) -> None:
    exact = _NamespacedExactCache()
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=exact,
        semantic_cache=_NamespacedSemanticCache(),
        manage_external_resources=False,
    )
    pii_prompts = [
        "Email me at user@example.com about billing",
        "Call me at 555-234-5678 tomorrow",
        "My secret key is sk-abcdef1234567890abcdef",
    ]
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            for p in pii_prompts:
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer key-alpha"},
                    json={
                        "model": "gemini-3.1-flash-lite",
                        "messages": [{"role": "user", "content": p}],
                    },
                )
                assert r.status_code == 200
            await asyncio.sleep(0.05)
            assert len(exact.data) == 0


async def test_b12_lifespan_drains_background_tasks(
    test_settings, test_registry, fake_redis
) -> None:
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=_NamespacedExactCache(),
        semantic_cache=_NamespacedSemanticCache(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "What is the capital of France?"}],
                },
            )
    assert len(app.state.gateway_service._background_tasks) == 0
