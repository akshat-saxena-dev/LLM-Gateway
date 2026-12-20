"""Unit tests for smoke-test fixes: 429 cooldown/failover, per-attempt timeout,
explicit fallback headers, and gpt-oss default reasoning_effort.
"""

from __future__ import annotations

import asyncio
import time

import httpx

from conftest import MockDBPool, MockProvider
from gateway.core.errors import ProviderError
from gateway.main import create_app
from gateway.providers.base import ChatResult, NormalizedUsage
from gateway.services.model_quota import ModelQuotaLimiter


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


async def test_429_with_large_retry_after_fails_over_immediately_and_sets_cooldown(
    test_settings, test_registry, fake_redis
) -> None:
    gemini = MockProvider("gemini")
    groq = MockProvider("groq")

    async def rate_limited(_payload, _model):
        raise ProviderError(
            "rate limited",
            provider="gemini",
            status_code=429,
            retryable=True,
            retry_after=120.0,
        )

    gemini.chat_handler = rate_limited

    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": gemini, "groq": groq},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            t0 = time.monotonic()
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            elapsed = time.monotonic() - t0
            assert r1.status_code == 200
            assert elapsed < 2.0  # did NOT sleep on Retry-After: 120
            assert r1.headers["x-model-requested"] == "gemini-3.1-flash-lite"
            assert r1.headers["x-model-served"] == "openai/gpt-oss-20b"
            assert r1.headers["x-fallback-used"] == "true"

            # Cooldown recorded in Redis, capped at 60s
            ckey = ModelQuotaLimiter.cooldown_key("gemini-3.1-flash-lite")
            assert fake_redis.cooldowns[ckey] == 60

            # Second request skips gemini directly due to cooldown
            gemini_calls_before = len(gemini.calls)
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "hi again"}],
                },
            )
            assert r2.status_code == 200
            assert len(gemini.calls) == gemini_calls_before
            assert r2.headers["x-fallback-used"] == "true"


async def test_hanging_provider_times_out_per_attempt_and_falls_over(
    test_settings, test_registry, fake_redis
) -> None:
    test_settings.per_attempt_timeout_seconds = 0.2
    test_settings.total_timeout_seconds = 5.0

    gemini = MockProvider("gemini")
    groq = MockProvider("groq")

    async def hang_forever(_payload, _model):
        await asyncio.sleep(30.0)

    gemini.chat_handler = hang_forever

    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": gemini, "groq": groq},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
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
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            elapsed = time.monotonic() - t0
            assert resp.status_code == 200
            assert elapsed < 15.0
            assert resp.headers["x-provider-used"] == "groq"
            assert resp.headers["x-fallback-used"] == "true"


async def test_gpt_oss_sets_default_reasoning_effort_low_and_respects_override(
    test_settings, test_registry, fake_redis
) -> None:
    groq = MockProvider("groq")

    async def inspect_payload(payload, model):
        return ChatResult(
            response_id="chatcmpl-g",
            model=model,
            created=1,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "OK"},
                    "finish_reason": "stop",
                }
            ],
            usage=NormalizedUsage(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )

    groq.chat_handler = inspect_payload

    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": MockProvider("gemini"), "groq": groq},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            # Default: reasoning_effort injected as "low"
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "openai/gpt-oss-20b",
                    "max_tokens": 50,
                    "messages": [{"role": "user", "content": "Say OK"}],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["x-model-requested"] == "openai/gpt-oss-20b"
            assert r1.headers["x-model-served"] == "openai/gpt-oss-20b"
            assert r1.headers["x-fallback-used"] == "false"
            assert groq.calls[0][1]["reasoning_effort"] == "low"
            choice = r1.json()["choices"][0]
            assert bool(choice["message"]["content"]) or choice["finish_reason"] == "length"

            # Client override preserved
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "openai/gpt-oss-20b",
                    "reasoning_effort": "high",
                    "messages": [{"role": "user", "content": "Say OK"}],
                },
            )
            assert r2.status_code == 200
            assert groq.calls[1][1]["reasoning_effort"] == "high"
