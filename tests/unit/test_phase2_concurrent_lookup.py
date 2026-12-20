"""Unit tests for concurrent speculative semantic lookup vs upstream call."""

from __future__ import annotations

import asyncio
import time

import httpx

from conftest import MockDBPool, MockProvider
from gateway.cache.base import CacheLookupKey, SemanticCacheBackend, SemanticHit
from gateway.cache.redis_exact import RedisExactCache
from gateway.main import create_app
from gateway.providers.base import ChatResult, NormalizedUsage


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


class _MemExactCache(RedisExactCache):
    def __init__(self) -> None:
        super().__init__(None)
        self.released = 0

    async def get(self, key: CacheLookupKey):
        return None

    async def set(self, key: CacheLookupKey, response_json):
        return None

    async def acquire_lock(self, key: CacheLookupKey) -> str | None:
        return "lock-owner"

    async def release_lock(self, key: CacheLookupKey, token: str) -> None:
        self.released += 1


class _DelayedSemanticCache(SemanticCacheBackend):
    def __init__(self, delay_s: float, hit: SemanticHit | None, tokens: int = 20) -> None:
        self.delay_s = delay_s
        self.hit = hit
        self.tokens = tokens
        self.cancelled = False

    async def lookup(self, key: CacheLookupKey):
        try:
            await asyncio.sleep(self.delay_s)
            return self.hit, self.tokens
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    async def store(self, *args, **kwargs):
        return None


def _sample_hit() -> SemanticHit:
    return SemanticHit(
        response_json={
            "id": "chatcmpl-sem",
            "object": "chat.completion",
            "created": 1,
            "model": "gemini-3.1-flash-lite",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Paris."},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
        },
        served_model="gemini-3.1-flash-lite",
        similarity=0.96,
        embedding_tokens=20,
    )


async def test_semantic_hit_wins_cancels_upstream_and_reconciles_quota_and_spend(
    test_settings, test_registry, fake_redis
) -> None:
    exact = _MemExactCache()
    gemini = MockProvider("gemini")
    upstream_cancelled = False

    async def slow_upstream(_payload, model):
        nonlocal upstream_cancelled
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            upstream_cancelled = True
            raise
        return ChatResult(
            response_id="up",
            model=model,
            created=1,
            choices=[],
            usage=NormalizedUsage(),
        )

    gemini.chat_handler = slow_upstream
    sem = _DelayedSemanticCache(delay_s=0.05, hit=_sample_hit(), tokens=20)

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
            t0 = time.monotonic()
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "Which city is France's capital?"}],
                },
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            assert r.status_code == 200
            assert r.headers["x-cache-status"] == "semantic_hit"
            assert r.headers["x-cache-similarity"] == "0.9600"
            assert elapsed_ms < 500
            assert upstream_cancelled is True
            assert exact.released == 1

            # Quota TPM counter must have been reconciled back to 0 on cancellation
            tpm_keys = [k for k in fake_redis.store if ":tpm:" in k]
            assert len(tpm_keys) == 1
            assert fake_redis.store[tpm_keys[0]] == 0


async def test_upstream_wins_cancels_semantic_lookup_with_zero_wait(
    test_settings, test_registry, fake_redis
) -> None:
    exact = _MemExactCache()
    sem = _DelayedSemanticCache(delay_s=5.0, hit=_sample_hit(), tokens=20)

    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=exact,
        semantic_cache=sem,
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            t0 = time.monotonic()
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "Which city is France's capital?"}],
                },
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            assert r.status_code == 200
            assert r.headers["x-cache-status"] == "miss"
            assert elapsed_ms < 500
            assert sem.cancelled is True
            assert exact.released == 1


async def test_semantic_lookup_timeout_allows_upstream_to_complete(
    test_settings, test_registry, fake_redis
) -> None:
    exact = _MemExactCache()
    sem = _DelayedSemanticCache(delay_s=0.05, hit=None, tokens=0)
    gemini = MockProvider("gemini")

    async def slightly_slower(_payload, model):
        await asyncio.sleep(0.15)
        return ChatResult(
            response_id="up-ok",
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

    gemini.chat_handler = slightly_slower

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
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "Which city is France's capital?"}],
                },
            )
            assert r.status_code == 200
            assert r.headers["x-cache-status"] == "miss"
            assert exact.released == 1


async def test_wait_mode_awaits_semantic_lookup_and_never_calls_upstream_on_hit(
    test_settings, test_registry, fake_redis, capsys
) -> None:
    test_settings.semantic_lookup_mode = "wait"
    exact = _MemExactCache()
    gemini = MockProvider("gemini")
    sem = _DelayedSemanticCache(delay_s=0.1, hit=_sample_hit(), tokens=20)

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
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "Which city is France's capital?"}],
                },
            )
            assert r.status_code == 200
            assert r.headers["x-cache-status"] == "semantic_hit"
            assert len(gemini.calls) == 0  # wait mode did NOT call upstream!
            from gateway.core.logging import stop_logging

            stop_logging()
            out = capsys.readouterr().out
            assert '"semantic_lookup_mode": "wait"' in out
