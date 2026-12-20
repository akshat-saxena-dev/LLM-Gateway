"""Tests closing Phase 3 loose ends: auto+race/wait, failed-attempt reconciliation,
routing fail-open on Redis down, and embedding client attempted/completed/cancelled counters.
"""

from __future__ import annotations

import asyncio

import httpx

from conftest import MockDBPool, MockProvider
from gateway.cache.base import CacheLookupKey, SemanticCacheBackend, SemanticHit
from gateway.cache.redis_exact import RedisExactCache
from gateway.core.config import EmbeddingConfig, ModelLimits, load_models_registry
from gateway.core.errors import ProviderError
from gateway.main import create_app
from gateway.providers.embedding import GeminiEmbeddingProvider


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


class _DummyExact(RedisExactCache):
    def __init__(self) -> None:
        super().__init__(None)

    async def get(self, key: CacheLookupKey):
        return None

    async def set(self, key: CacheLookupKey, response_json):
        return None

    async def acquire_lock(self, key: CacheLookupKey) -> str | None:
        return "tok"

    async def release_lock(self, key: CacheLookupKey, token: str) -> None:
        return None


class _HitSemantic(SemanticCacheBackend):
    def __init__(self, delay_s: float = 0.02) -> None:
        self._delay_s = delay_s

    async def lookup(self, key: CacheLookupKey):
        await asyncio.sleep(self._delay_s)
        return (
            SemanticHit(
                response_json={
                    "id": "sem-auto",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gemini-3.1-flash-lite",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Ottawa."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                },
                served_model="gemini-3.1-flash-lite",
                similarity=0.96,
                embedding_tokens=10,
            ),
            10,
        )

    async def store(self, *args, **kwargs):
        return None


async def test_race_and_wait_modes_with_model_auto(
    test_settings, fake_redis
) -> None:
    registry = load_models_registry("config/models.yaml")
    for mode in ("wait", "race"):
        test_settings.semantic_lookup_mode = mode
        gemini = MockProvider("gemini")

        async def slow(_payload, model):
            await asyncio.sleep(0.5)
            raise ProviderError("cancelled", provider="gemini", status_code=503, retryable=True)

        gemini.chat_handler = slow
        app = create_app(
            settings=test_settings,
            registry=registry,
            providers={"gemini": gemini, "groq": MockProvider("groq")},
            redis_client=fake_redis,
            db_pool=MockDBPool(),
            exact_cache=_DummyExact(),
            semantic_cache=_HitSemantic(delay_s=0.02),
            manage_external_resources=False,
        )
        async with app.router.lifespan_context(app):
            async with _make_client(app) as client:
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer key-alpha"},
                    json={"model": "auto", "messages": [{"role": "user", "content": "Canada?"}]},
                )
                assert r.status_code == 200
                assert r.headers["x-cache-status"] == "semantic_hit"
                assert r.headers["x-route-strategy"] == "rules"


async def test_failed_attempt_reconciles_quota_and_spend_under_auto(
    test_settings, fake_redis
) -> None:
    registry = load_models_registry("config/models.yaml")
    gemini = MockProvider("gemini")
    groq = MockProvider("groq")

    async def fail_gemini(_payload, _model):
        raise ProviderError("boom", provider="gemini", status_code=503, retryable=True)

    gemini.chat_handler = fail_gemini
    app = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": gemini, "groq": groq},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}]},
            )
            assert r.status_code == 200
            assert r.headers["x-provider-used"] == "groq"
            # Spend reservation reconciled down to small actual cost (< 1000 micro-USD)
            global_keys = [k for k in fake_redis.store if k.startswith("gw:spend:global:")]
            assert len(global_keys) == 1
            assert fake_redis.store[global_keys[0]] < 1000


async def test_routing_with_redis_down_fails_open(
    test_settings, fake_redis
) -> None:
    registry = load_models_registry("config/models.yaml")

    class _NoPipeRedis(type(fake_redis)):
        def pipeline(self, transaction=False):
            raise ConnectionError("redis down")

    down_redis = _NoPipeRedis()
    app = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=down_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app):
            # Headroom read fails open cleanly inside route_request
            dec = await app.state.gateway_service.route_request(
                payload={"messages": [{"role": "user", "content": "Hi"}]},
                requested_model="auto",
                api_key_hash="abc",
                request_id="req-1",
            )
            assert dec.chosen_model == "gemini-3.1-flash-lite"


async def test_embedding_client_metrics_attempted_completed_cancelled() -> None:
    cfg = EmbeddingConfig(
        provider="gemini",
        model="gemini-embedding-001",
        dimensions=768,
        version="gemini-embedding-001:768",
        price_input_per_1m_usd=0.15,
        limits=ModelLimits(tier="free", rpm=100, rpd=1000, tpm=30000),
    )

    def ok_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": [1.0] + [0.0] * 767}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))
    emb = GeminiEmbeddingProvider(
        api_key="test",
        base_url="https://example.com",
        config=cfg,
        client=client,
    )
    res = await emb.embed("hello")
    assert res is not None
    assert emb.metrics == {"attempted": 1, "completed": 1, "cancelled": 0}
    await client.aclose()

    async def slow_handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5.0)
        return httpx.Response(200, json={"data": [{"embedding": [1.0] + [0.0] * 767}]})

    slow_client = httpx.AsyncClient(transport=httpx.MockTransport(slow_handler))
    emb_slow = GeminiEmbeddingProvider(
        api_key="test",
        base_url="https://example.com",
        config=cfg,
        client=slow_client,
    )
    task = asyncio.create_task(emb_slow.embed("slow"))
    await asyncio.sleep(0.05)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    assert emb_slow.metrics["attempted"] == 1
    assert emb_slow.metrics["cancelled"] == 1
    assert emb_slow.metrics["completed"] == 0
    await slow_client.aclose()
