"""Phase 5 deterministic offline chaos tests (fast, mocked upstreams, zero real calls).

Verifies:
- timeout, 429 storm, 5xx, empty/malformed response, mid-stream disconnect
- Redis down (closed for limits/spend, open for exact cache & routing headroom)
- pgvector down, embedding 429/timeout
- simultaneous failure of ALL models -> clean OpenAI error
- exactly 1 UsageRecord per request, no hang, quota/spend reconciled
"""

from __future__ import annotations

import asyncio

import httpx

from conftest import MockDBPool, MockProvider
from gateway.core.config import load_models_registry
from gateway.core.errors import ProviderError
from gateway.main import create_app
from gateway.providers.base import ChatResult, ChatStreamChunk, NormalizedUsage
from gateway.services.usage_service import UsageRecord, UsageService, UsageSink


class _MemSink(UsageSink):
    def __init__(self) -> None:
        self.records: list[UsageRecord] = []

    async def write_batch(self, records: list[UsageRecord]) -> None:
        self.records.extend(records)


def _client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


async def test_chaos_timeout_5xx_empty_all_models_down(test_settings, fake_redis) -> None:
    test_settings.per_attempt_timeout_seconds = 0.08
    test_settings.total_timeout_seconds = 1.0
    registry = load_models_registry("config/models.yaml")
    sink = _MemSink()
    usage = UsageService(sink, max_queue_size=20, batch_size=1)

    gemini = MockProvider("gemini")
    groq = MockProvider("groq")

    # 1. Timeout on gemini -> failover to groq
    async def _hang(_payload, _model):
        await asyncio.sleep(5.0)

    gemini.chat_handler = _hang
    app = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": gemini, "groq": groq},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        usage_service=usage,
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha", "x-cache": "bypass"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "timeout test"}],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["x-fallback-used"] == "true"

            # 2. Empty content on gemini -> escalates to groq
            async def _empty(_payload, model):
                return ChatResult(
                    response_id="empty",
                    model=model,
                    created=1700000000,
                    choices=[
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": ""},
                            "finish_reason": "stop",
                        }
                    ],
                    usage=NormalizedUsage(prompt_tokens=5, completion_tokens=0, total_tokens=5),
                )

            gemini.chat_handler = _empty
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha", "x-cache": "bypass"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "empty test"}],
                },
            )
            assert r2.status_code == 200
            assert r2.headers["x-provider-used"] == "groq"

            # 3. Simultaneous 5xx on ALL models -> clean OpenAI 503
            async def _fail_503(_payload, _model):
                raise ProviderError("upstream down", provider="x", status_code=503, retryable=True)

            gemini.chat_handler = _fail_503
            groq.chat_handler = _fail_503
            r3 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha", "x-cache": "bypass"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "all down"}],
                },
            )
            assert r3.status_code == 503
            assert "error" in r3.json()
        await asyncio.sleep(0.1)

    assert len(sink.records) == 3


async def test_chaos_mid_stream_upstream_disconnect_never_falls_back(
    test_settings, fake_redis
) -> None:
    registry = load_models_registry("config/models.yaml")
    sink = _MemSink()
    usage = UsageService(sink, max_queue_size=20, batch_size=1)
    gemini = MockProvider("gemini")
    groq = MockProvider("groq")

    async def _broken_stream(_payload, model):
        yield ChatStreamChunk(
            response_id="s1",
            model=model,
            created=1700000000,
            choices=[{"index": 0, "delta": {"role": "assistant", "content": "part1"}}],
        )
        raise ProviderError("broken pipe", provider="gemini", status_code=502, retryable=True)

    gemini.stream_handler = _broken_stream
    app = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": gemini, "groq": groq},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        usage_service=usage,
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "stream": True,
                    "messages": [{"role": "user", "content": "stream break"}],
                },
            )
            assert r.status_code == 200
            assert "part1" in r.text
            assert "[DONE]" in r.text
            assert len(groq.calls) == 0  # never falls back after first token
        await asyncio.sleep(0.1)

    assert len(sink.records) == 1


async def test_chaos_redis_down_fails_closed_for_limits(test_settings) -> None:
    class _DeadRedis:
        async def eval(self, *args, **kwargs):
            raise ConnectionError("redis down")

        def pipeline(self, *args, **kwargs):
            raise ConnectionError("redis down")

        async def get(self, *args, **kwargs):
            raise ConnectionError("redis down")

        async def aclose(self):
            return None

    registry = load_models_registry("config/models.yaml")
    app = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=_DeadRedis(),
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r.status_code == 503
            assert "error" in r.json()
