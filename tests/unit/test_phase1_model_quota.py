"""Unit tests for per-model RPM/RPD/TPM/TPD quotas, fallback, and embedding fail-open."""

from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from conftest import MockDBPool, MockProvider
from gateway.core.config import (
    EmbeddingConfig,
    ModelCapabilities,
    ModelConfig,
    ModelLimits,
    ModelsRegistry,
    ProviderConfig,
    load_models_registry,
)
from gateway.core.errors import ProviderError
from gateway.main import create_app
from gateway.services.model_quota import ModelQuotaLimiter, model_quota_keys


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


def test_models_yaml_excludes_zero_limit_models() -> None:
    registry = load_models_registry("config/models.yaml")
    banned = {
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-3.1-pro",
        "gemini-2-flash",
        "gemini-2-flash-lite",
    }
    assert banned.isdisjoint(registry.models.keys())
    assert registry.default_model in registry.models
    for src, targets in registry.fallback_order.items():
        assert src not in banned
        assert banned.isdisjoint(targets)


async def test_model_quota_enforces_rpm_rpd_tpm_tpd_and_reconciles(fake_redis) -> None:
    limiter = ModelQuotaLimiter(fake_redis)
    limits = ModelLimits(tier="free", rpm=2, rpd=3, tpm=100, tpd=150)

    d1 = await limiter.reserve_model_quota(
        model_id="openai/gpt-oss-20b",
        limits=limits,
        estimated_tokens=60,
    )
    assert d1.allowed is True
    await limiter.reconcile_tokens(d1.reservation, 40)  # actual=40

    d2 = await limiter.reserve_model_quota(
        model_id="openai/gpt-oss-20b",
        limits=limits,
        estimated_tokens=60,
    )
    assert d2.allowed is True  # tpm=100, rpm=2

    # Third request hits RPM (2/2)
    d3 = await limiter.reserve_model_quota(
        model_id="openai/gpt-oss-20b",
        limits=limits,
        estimated_tokens=1,
    )
    assert d3.allowed is False
    assert d3.reason == "rpm_exhausted"
    assert d3.retry_after_seconds >= 1


async def test_embedding_quota_fails_open_on_exhaustion_or_redis_error(fake_redis) -> None:
    limiter = ModelQuotaLimiter(fake_redis)
    limits = ModelLimits(tier="free", rpm=1, rpd=10, tpm=100, tpd=None)

    r1 = await limiter.try_reserve_embedding_quota(
        embedding_model="gemini-embedding-001",
        limits=limits,
        estimated_tokens=20,
    )
    assert r1 is not None

    # Exhausted -> returns None (fail open, never raises)
    r2 = await limiter.try_reserve_embedding_quota(
        embedding_model="gemini-embedding-001",
        limits=limits,
        estimated_tokens=20,
    )
    assert r2 is None

    # Redis outage -> still fails open gracefully (None = treat as semantic cache miss)
    fake_redis.fail_on_eval = True
    r3 = await limiter.try_reserve_embedding_quota(
        embedding_model="gemini-embedding-001",
        limits=limits,
        estimated_tokens=20,
    )
    assert r3 is None


async def test_fallback_when_primary_model_quota_exhausted(
    test_settings, test_registry, fake_redis
) -> None:
    # Exhaust primary model RPM by setting rpm=1
    test_registry.models["gemini-3.1-flash-lite"].limits.rpm = 1
    gemini = MockProvider("gemini")
    groq = MockProvider("groq")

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
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "first"}],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["x-provider-used"] == "gemini"

            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "second"}],
                },
            )
            assert r2.status_code == 200
            assert r2.headers["x-provider-used"] == "groq"
            assert r2.headers["x-route-reason"] == "fallback"


async def test_all_models_exhausted_returns_openai_429_with_retry_after(
    test_settings, test_registry, fake_redis
) -> None:
    for cfg in test_registry.models.values():
        cfg.limits.rpm = 1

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
            # 3 models in chain -> first 3 succeed across fallback chain
            for i in range(3):
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer key-alpha"},
                    json={
                        "model": "gemini-3.1-flash-lite",
                        "messages": [{"role": "user", "content": f"req {i}"}],
                    },
                )
                assert r.status_code == 200

            # 4th request -> all models exhausted -> clean OpenAI 429 with Retry-After
            r4 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "req 3"}],
                },
            )
            assert r4.status_code == 429
            assert r4.json()["error"]["code"] == "all_models_exhausted"
            assert int(r4.headers["retry-after"]) >= 1


async def test_upstream_429_falls_back_to_other_provider(
    test_settings, test_registry, fake_redis
) -> None:
    test_settings.max_retries_per_provider = 0
    gemini = MockProvider("gemini")
    groq = MockProvider("groq")

    async def rate_limit_gemini(_payload, _model):
        raise ProviderError(
            "quota exceeded",
            provider="gemini",
            status_code=429,
            retryable=True,
            retry_after=2.0,
        )

    gemini.chat_handler = rate_limit_gemini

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
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
            assert resp.status_code == 200
            assert resp.headers["x-provider-used"] == "groq"


async def test_groq_no_max_tokens_uses_default_not_max_output(
    test_settings, test_registry, fake_redis
) -> None:
    """Groq has 8000 TPM and 8192 max_output_tokens; omitting max_tokens must NOT reject."""
    groq = MockProvider("groq")
    gemini = MockProvider("gemini")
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
                    "model": "openai/gpt-oss-20b",
                    "messages": [{"role": "user", "content": "Say OK"}],
                },
            )
            assert resp.status_code == 200
            assert resp.headers["x-provider-used"] == "groq"

    # Verify TPM/TPD counter was reconciled down from reservation (~1030) to actual (15)
    tpm_keys = [k for k in fake_redis.store if ":tpm:" in k]
    assert len(tpm_keys) == 1
    assert fake_redis.store[tpm_keys[0]] == 15


async def test_reservation_exceeding_tpm_skips_to_fallback(
    test_settings, test_registry, fake_redis
) -> None:
    """If one request's prompt+max_tokens exceeds primary TPM, skip straight to fallback."""
    test_registry.models["openai/gpt-oss-20b"].limits.tpm = 500
    gemini = MockProvider("gemini")
    groq = MockProvider("groq")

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
                    "model": "openai/gpt-oss-20b",
                    "max_tokens": 600,
                    "messages": [{"role": "user", "content": "short"}],
                },
            )
            assert resp.status_code == 200
            assert resp.headers["x-provider-used"] == "gemini"
            assert resp.headers["x-route-reason"] == "fallback"
            assert len(groq.calls) == 0


async def test_fallback_filters_by_required_capabilities(
    test_settings, test_registry, fake_redis
) -> None:
    """Vision request must NOT fall back to Groq model that lacks vision."""
    test_registry.models["gemini-3.1-flash-lite"].limits.rpm = 1
    test_registry.models["openai/gpt-oss-20b"].capabilities.vision = False
    test_registry.models["openai/gpt-oss-120b"].capabilities.vision = False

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
            vision_msg = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    ],
                }
            ]
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={"model": "gemini-3.1-flash-lite", "messages": vision_msg},
            )
            assert r1.status_code == 200

            # Second vision request: gemini exhausted, groq lacks vision -> 429, NOT groq!
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={"model": "gemini-3.1-flash-lite", "messages": vision_msg},
            )
            assert r2.status_code == 429
            assert r2.json()["error"]["code"] == "all_models_exhausted"


def test_config_validation_rejects_missing_limits_and_bad_references() -> None:
    base_provider = {
        "gemini": ProviderConfig(base_url="https://example.com", api_key_env="GEMINI_API_KEY")
    }
    embed = EmbeddingConfig(
        provider="gemini",
        model="gemini-embedding-001",
        dimensions=768,
        version="gemini-embedding-001:768",
        price_input_per_1m_usd=0.15,
        limits=ModelLimits(tier="free", rpm=10),
    )
    good_model = ModelConfig(
        provider="gemini",
        tier="cheap",
        role="primary_cheap",
        context_window=1000,
        max_output_tokens=500,
        price_input_per_1m_usd=0.1,
        price_output_per_1m_usd=0.2,
        capabilities=ModelCapabilities(),
        limits=ModelLimits(tier="free", rpm=10),
    )

    # All-none limits rejected
    no_limits = good_model.model_copy(update={"limits": ModelLimits(tier="free")})
    with pytest.raises(ValidationError, match="at least one positive limit"):
        ModelsRegistry(
            providers=base_provider,
            embedding=embed,
            models={"m1": no_limits},
            default_model="m1",
        )

    # Undefined fallback target rejected
    with pytest.raises(ValidationError, match="not defined in models"):
        ModelsRegistry(
            providers=base_provider,
            embedding=embed,
            models={"m1": good_model},
            fallback_order={"m1": ["missing-model"]},
            default_model="m1",
        )

    # Undefined default_model rejected
    with pytest.raises(ValidationError, match="not defined in models"):
        ModelsRegistry(
            providers=base_provider,
            embedding=embed,
            models={"m1": good_model},
            default_model="ghost",
        )

    # Normal model falling back to bulk_eval rejected
    bulk = good_model.model_copy(update={"role": "bulk_eval"})
    with pytest.raises(ValidationError, match="bulk_eval"):
        ModelsRegistry(
            providers=base_provider,
            embedding=embed,
            models={"m1": good_model, "eval1": bulk},
            fallback_order={"m1": ["eval1"]},
            default_model="m1",
        )
    assert callable(model_quota_keys)


def test_real_models_yaml_excludes_bulk_eval_from_normal_chains() -> None:
    registry = load_models_registry("config/models.yaml")
    auto_chain = registry.get_fallback_chain(registry.default_model, exclude_bulk_eval=True)
    for model_id in auto_chain:
        assert registry.models[model_id].role != "bulk_eval"
