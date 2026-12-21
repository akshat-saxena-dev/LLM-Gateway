"""Phase 5 security tests: auth, error-path sentinel redaction, input limits,
Redis key injection isolation, and error body sanitization.
"""

from __future__ import annotations

import asyncio
import json

import httpx

from conftest import MockDBPool, MockProvider
from gateway.cache.base import CacheLookupKey
from gateway.cache.redis_exact import RedisExactCache
from gateway.core.config import load_models_registry
from gateway.core.errors import ProviderError
from gateway.core.logging import stop_logging
from gateway.main import create_app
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


async def test_security_auth_required_on_v1_and_internal(test_settings, fake_redis) -> None:
    test_settings.admin_api_key = "admin-only-secret"
    registry = load_models_registry("config/models.yaml")
    app = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            assert (await client.get("/v1/models")).status_code == 401
            assert (
                await client.post(
                    "/v1/chat/completions",
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                )
            ).status_code == 401
            assert (await client.get("/internal/metrics")).status_code == 401
            assert (
                await client.get(
                    "/internal/metrics",
                    headers={"Authorization": "Bearer key-alpha"},
                )
            ).status_code == 401
            assert (
                await client.get(
                    "/internal/metrics",
                    headers={"Authorization": "Bearer admin-only-secret"},
                )
            ).status_code == 200


async def test_security_sentinel_never_leaks_on_upstream_error_body(
    test_settings, fake_redis, capsys
) -> None:
    sentinel = "UPSTREAM_LEAK_SENTINEL_445566"
    registry = load_models_registry("config/models.yaml")
    sink = _MemSink()
    usage = UsageService(sink, max_queue_size=10, batch_size=1)

    async def _leak_err(_payload, _model):
        raise ProviderError(
            f"internal host db.internal secret={sentinel}",
            provider="gemini",
            status_code=500,
            retryable=False,
        )

    gemini = MockProvider("gemini")
    gemini.chat_handler = _leak_err
    groq = MockProvider("groq")
    groq.chat_handler = _leak_err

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
                headers={"Authorization": "Bearer key-alpha", "x-cache": "bypass"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": sentinel}],
                },
            )
            assert r.status_code == 500
            for k, v in r.headers.items():
                assert sentinel not in k and sentinel not in v
        await asyncio.sleep(0.1)

    stop_logging()
    logs = capsys.readouterr().out
    assert sentinel not in logs
    assert len(sink.records) == 1
    assert sentinel not in json.dumps(sink.records[0].to_dict())


async def test_security_request_limits_and_malformed_inputs(test_settings, fake_redis) -> None:
    test_settings.max_request_body_bytes = 2048
    registry = load_models_registry("config/models.yaml")
    app = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            hdrs = {"Authorization": "Bearer key-alpha"}
            # Oversized body -> 413
            r_big = await client.post(
                "/v1/chat/completions",
                headers=hdrs,
                content=b"x" * 4096,
            )
            assert r_big.status_code == 413
            # Invalid types -> 400
            r_bad_type = await client.post(
                "/v1/chat/completions",
                headers=hdrs,
                json={"model": 123, "messages": "not-a-list"},
            )
            assert r_bad_type.status_code in (400, 422)
            # Negative max_tokens -> 400
            r_neg = await client.post(
                "/v1/chat/completions",
                headers=hdrs,
                json={
                    "model": "auto",
                    "max_tokens": -5,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r_neg.status_code in (400, 422)


def test_security_redis_key_injection_prevented_by_hashing() -> None:
    from gateway.cache.base import build_namespace_hash, build_prompt_hash

    cache = RedisExactCache(None)
    ns = build_namespace_hash(
        api_key_hash="key\r\nFLUSHALL",
        system_prompt="sys\r\nDEL *",
        requested_model="model\r\nINJECT",
        generation_params={"temperature": 0.0, "max_tokens": 100},
        response_format=None,
        embedding_model_version="v1",
    )
    ph = build_prompt_hash("hello\r\nFLUSHALL")
    k1 = CacheLookupKey(
        api_key_hash="abc",
        namespace_hash=ns,
        prompt_hash=ph,
        prompt_text="hello\r\nFLUSHALL",
        requested_model="model\r\nINJECT",
        embedding_model_version="v1",
    )
    key = cache.exact_key(k1)
    assert "\r" not in key
    assert "\n" not in key
    assert "FLUSHALL" not in key
    assert "INJECT" not in key


async def test_provider_error_sanitizes_upstream_json_message(caplog) -> None:
    """Verifies OpenAICompatibleProvider uses a static client-facing error message
    and logs the upstream detail server-side truncated to 200 chars.
    """
    import logging

    from gateway.providers.openai_compat import GeminiProvider

    sentinel = "UPSTREAM_JSON_BODY_SENTINEL_7788"
    long_detail = f"upstream detail {sentinel} " + ("x" * 260)

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=500,
            json={"error": {"message": long_detail}},
        )

    transport = httpx.MockTransport(_handler)
    client = httpx.AsyncClient(transport=transport)
    provider = GeminiProvider(api_key="fake", client=client)
    try:
        with caplog.at_level(logging.WARNING):
            try:
                await provider.chat_completion(
                    {"messages": [{"role": "user", "content": "hi"}]},
                    model="gemini-3.1-flash-lite",
                )
                raise AssertionError("expected ProviderError")
            except ProviderError as exc:
                assert exc.message == "Upstream provider 'gemini' returned HTTP 500."
                assert sentinel not in exc.message
        matched = [r for r in caplog.records if r.message == "upstream_http_error"]
        assert len(matched) == 1
        logged_detail = getattr(matched[0], "upstream_error", "")
        assert sentinel in logged_detail
        assert len(logged_detail) == 200
    finally:
        await client.aclose()
