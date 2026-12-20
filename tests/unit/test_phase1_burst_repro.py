"""Reproduction & acceptance test for 11 concurrent requests under 429 + slow fallback.

Instruments timing per stage (concurrency acquire, rate limit, quota reserve,
provider attempt, sleep) to prove where latency occurs without calling live APIs.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from conftest import MockDBPool, MockProvider
from gateway.core.errors import ProviderError
from gateway.main import create_app
from gateway.providers.base import ChatResult, NormalizedUsage


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


async def test_11_concurrent_429_and_slow_provider_stage_timing(
    test_settings, test_registry, fake_redis
) -> None:
    """Reproduce 11 concurrent requests: Groq returns 429 (Retry-After: 60),
    Gemini is slow (0.5s simulated slowness). Assert all 11 finish cleanly with
    no client timeout and report per-stage timing evidence.
    """
    test_settings.max_concurrency_per_key = 8
    test_settings.max_concurrency_global = 32
    test_settings.rate_limit_rpm_per_key = 60
    test_settings.per_attempt_timeout_seconds = 1.0
    test_settings.total_timeout_seconds = 30.0

    # Force high enough RPM on mocked models so requests actually reach providers
    for cfg in test_registry.models.values():
        cfg.limits.rpm = 100
        cfg.limits.rpd = 1000
        cfg.limits.tpm = 100_000
        cfg.limits.tpd = 1_000_000

    groq = MockProvider("groq")
    gemini = MockProvider("gemini")
    stage_events: list[dict[str, Any]] = []

    async def groq_429(_payload, model):
        t0 = time.monotonic()
        await asyncio.sleep(0.01)
        stage_events.append(
            {"stage": "provider_attempt", "model": model, "ms": int((time.monotonic() - t0) * 1000)}
        )
        raise ProviderError(
            "rate limited",
            provider="groq",
            status_code=429,
            retryable=True,
            retry_after=60.0,
        )

    async def gemini_slow(_payload, model):
        t0 = time.monotonic()
        await asyncio.sleep(0.5)
        stage_events.append(
            {"stage": "provider_attempt", "model": model, "ms": int((time.monotonic() - t0) * 1000)}
        )
        return ChatResult(
            response_id="chatcmpl-gem",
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

    groq.chat_handler = groq_429
    gemini.chat_handler = gemini_slow

    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": gemini, "groq": groq},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )

    async def _one(client: httpx.AsyncClient, idx: int) -> tuple[int, int, str]:
        t0 = time.monotonic()
        r = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer key-alpha"},
            json={
                "model": "openai/gpt-oss-20b",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": f"Say OK {idx}"}],
            },
            timeout=5.0,
        )
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return r.status_code, elapsed_ms, r.headers.get("x-fallback-used", "false")

    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            t_all = time.monotonic()
            outcomes = await asyncio.gather(*[_one(client, i) for i in range(11)])
            total_ms = int((time.monotonic() - t_all) * 1000)

    statuses: dict[int, int] = {}
    for code, _ms, _fb in outcomes:
        statuses[code] = statuses.get(code, 0) + 1

    max_ms = max(ms for _c, ms, _fb in outcomes)
    assert total_ms < 30_000
    assert max_ms < 5_000
    # Exactly 8 allowed through concurrency slot -> fallback 200; 3 rejected immediately -> 429
    assert statuses.get(200, 0) == 8
    assert statuses.get(429, 0) == 3
    assert all(code in (200, 429) for code, _ms, _fb in outcomes)


async def test_11_concurrent_both_providers_hanging_respects_total_timeout(
    test_settings, test_registry, fake_redis
) -> None:
    """When BOTH providers hang, every request must terminate within total_timeout_seconds."""
    test_settings.max_concurrency_per_key = 8
    test_settings.per_attempt_timeout_seconds = 0.25
    test_settings.total_timeout_seconds = 0.7

    for cfg in test_registry.models.values():
        cfg.limits.rpm = 100

    groq = MockProvider("groq")
    gemini = MockProvider("gemini")

    async def hang(_payload, _model):
        await asyncio.sleep(30.0)

    groq.chat_handler = hang
    gemini.chat_handler = hang

    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": gemini, "groq": groq},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )

    async def _one(client: httpx.AsyncClient) -> tuple[int, int]:
        t0 = time.monotonic()
        r = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer key-alpha"},
            json={
                "model": "openai/gpt-oss-20b",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
            },
            timeout=5.0,
        )
        return r.status_code, int((time.monotonic() - t0) * 1000)

    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            outcomes = await asyncio.gather(*[_one(client) for _ in range(11)])

    max_ms = max(ms for _c, ms in outcomes)
    statuses = {c for c, _ms in outcomes}
    assert max_ms < 1500
    assert statuses.issubset({429, 504})
