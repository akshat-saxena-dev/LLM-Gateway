"""Unit tests for FastAPI routes, SSE streaming, fallback, and no-retry-after-TTFT."""

from __future__ import annotations

import httpx

from conftest import MockDBPool, MockProvider
from gateway.core.errors import ProviderError
from gateway.main import create_app


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


async def test_health_and_ready_endpoints(test_settings, test_registry, fake_redis) -> None:
    db_pool = MockDBPool(healthy=True)
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=db_pool,
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            r_health = await client.get("/health")
            assert r_health.status_code == 200
            assert r_health.json() == {"status": "ok"}

            r_ready = await client.get("/ready")
            assert r_ready.status_code == 200
            assert r_ready.json()["status"] == "ready"

            db_pool.healthy = False
            r_not_ready = await client.get("/ready")
            assert r_not_ready.status_code == 503


async def test_auth_required_and_models_listed(test_settings, test_registry, fake_redis) -> None:
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            r_unauth = await client.get("/v1/models")
            assert r_unauth.status_code == 401
            assert r_unauth.json()["error"]["code"] == "invalid_api_key"

            r_ok = await client.get("/v1/models", headers={"Authorization": "Bearer key-alpha"})
            assert r_ok.status_code == 200
            ids = {m["id"] for m in r_ok.json()["data"]}
            assert {"auto", "gemini-3.1-flash-lite", "openai/gpt-oss-20b"}.issubset(ids)


async def test_chat_completion_fallback_on_provider_failure(
    test_settings, test_registry, fake_redis
) -> None:
    gemini = MockProvider("gemini")
    groq = MockProvider("groq")

    async def fail_gemini(_payload, _model):
        raise ProviderError("overloaded", provider="gemini", status_code=503, retryable=True)

    gemini.chat_handler = fail_gemini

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
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert resp.status_code == 200
            assert resp.headers["x-provider-used"] == "groq"
            assert resp.headers["x-route-reason"] == "fallback"
            assert "hello from groq" in resp.json()["choices"][0]["message"]["content"]


async def test_stream_never_falls_back_after_first_token(
    test_settings, test_registry, fake_redis
) -> None:
    gemini = MockProvider("gemini")
    groq = MockProvider("groq")

    async def failing_after_first_token(_payload, model):
        from gateway.providers.base import ChatStreamChunk

        yield ChatStreamChunk(
            response_id="chatcmpl-g",
            model=model,
            created=1,
            choices=[{"index": 0, "delta": {"content": "first"}}],
        )
        raise ProviderError("mid-stream boom", provider="gemini", status_code=502, retryable=True)

    gemini.stream_handler = failing_after_first_token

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
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert resp.status_code == 200
            body = resp.text
            assert '"content": "first"' in body
            assert "mid-stream boom" in body
            assert len(groq.calls) == 0


async def test_payload_too_large_rejected_early(test_settings, test_registry, fake_redis) -> None:
    app = create_app(
        settings=test_settings,
        registry=test_registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "x" * 10000}],
                },
            )
            assert resp.status_code == 413
            assert resp.json()["error"]["code"] == "payload_too_large"
