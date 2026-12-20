"""Unit tests for Phase 3 Router core: filters, read-only quota, Gemma exclusion,
explicit bypass, no-survivors cache-first, hard_long_context, and sentinel-no-leak.
"""

from __future__ import annotations

import httpx

from conftest import MockDBPool, MockProvider
from gateway.cache.base import CacheLookupKey
from gateway.cache.redis_exact import RedisExactCache
from gateway.core.config import load_models_registry
from gateway.main import create_app
from gateway.router.base import ComplexityTier, FilterReason, RouteReason, RouteStrategy
from gateway.router.features import extract_route_features
from gateway.router.filter import filter_auto_candidates
from gateway.router.rule_router import RuleRouter
from gateway.services.circuit_breaker import CircuitBreakerRegistry
from gateway.services.model_quota import ModelQuotaLimiter


def _make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


def test_explicit_model_never_overridden_even_for_bulk_eval() -> None:
    registry = load_models_registry("config/models.yaml")
    router = RuleRouter(registry)
    req = extract_route_features(
        {"messages": [{"role": "user", "content": "Say hi"}]},
        requested_model="gemma-4-31b-it",
    )
    dec = router.route(req)
    assert dec.strategy == RouteStrategy.EXPLICIT
    assert dec.reason == RouteReason.EXPLICIT_MODEL
    assert dec.chosen_model == "gemma-4-31b-it"


def test_gemma_never_selected_by_auto_under_any_condition() -> None:
    registry = load_models_registry("config/models.yaml")
    router = RuleRouter(registry)
    # Mark every non-gemma model exhausted via headroom
    headroom = {
        m_id: {"rpm": 9999, "rpd": 9999, "tpm": 9999999, "tpd": 9999999, "cooldown_ttl": 0}
        for m_id, cfg in registry.models.items()
        if cfg.role != "bulk_eval"
    }
    req = extract_route_features(
        {"messages": [{"role": "user", "content": "What is 2+2?"}]},
        requested_model="auto",
    )
    dec = router.route(req, headroom=headroom)
    assert "gemma-4-31b-it" not in dec.candidate_chain
    assert "gemma-4-26b-a4b-it" not in dec.candidate_chain
    assert any(
        f.model_id == "gemma-4-31b-it" and f.reason == FilterReason.NOT_AUTO_ELIGIBLE
        for f in dec.filtered_out
    )


def test_escalation_only_never_chosen_as_primary() -> None:
    registry = load_models_registry("config/models.yaml")
    router = RuleRouter(registry)
    for prompt in [
        "What is the capital of Canada?",
        "Write a Python function to sort a list",
        "Prove mathematically and implement in Python a matrix eigenvalue solver step-by-step",
    ]:
        req = extract_route_features(
            {"messages": [{"role": "user", "content": prompt}]},
            requested_model="auto",
        )
        dec = router.route(req)
        assert not registry.models[dec.chosen_model].escalation_only


def test_each_hard_filter_reports_correct_reason_code() -> None:
    registry = load_models_registry("config/models.yaml")
    cb = CircuitBreakerRegistry(failure_threshold=1, reset_timeout_seconds=60.0)
    cb.record_failure("groq")

    vision_req = extract_route_features(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    ],
                }
            ]
        },
        requested_model="auto",
    )
    headroom = {
        "gemini-3.5-flash-lite": {
            "rpm": 0, "rpd": 0, "tpm": 0, "tpd": 0, "cooldown_ttl": 15
        },
    }
    survivors, filtered = filter_auto_candidates(
        vision_req, registry, circuit_breakers=cb, headroom=headroom
    )
    reasons = {f.model_id: f.reason for f in filtered}
    assert reasons["gemma-4-31b-it"] == FilterReason.NOT_AUTO_ELIGIBLE
    assert reasons["openai/gpt-oss-20b"] == FilterReason.MISSING_VISION
    assert reasons["gemini-3.5-flash-lite"] == FilterReason.COOLDOWN_ACTIVE
    assert "gemini-3.1-flash-lite" in survivors

    # Context exceeded
    huge_req = extract_route_features(
        {"messages": [{"role": "user", "content": "a" * 800_000}], "max_tokens": 1000},
        requested_model="auto",
    )
    _, huge_filtered = filter_auto_candidates(huge_req, registry)
    huge_reasons = {f.model_id: f.reason for f in huge_filtered}
    assert huge_reasons["openai/gpt-oss-120b"] == FilterReason.CONTEXT_EXCEEDED


def test_hard_long_context_filters_groq_tpm_and_routes_to_flash_lite() -> None:
    registry = load_models_registry("config/models.yaml")
    router = RuleRouter(registry)
    # ~10,000 tokens exceeds Groq's 8K TPM limit -> must route to gemini-3.1-flash-lite
    long_prompt = "architecture trade-offs step-by-step " * 1200
    req = extract_route_features(
        {"messages": [{"role": "user", "content": long_prompt}], "max_tokens": 512},
        requested_model="auto",
    )
    dec = router.route(req)
    assert dec.tier == ComplexityTier.HARD
    assert dec.reason == RouteReason.HARD_LONG_CONTEXT
    assert dec.chosen_model == "gemini-3.1-flash-lite"
    reasons = {f.model_id: f.reason for f in dec.filtered_out}
    assert reasons["openai/gpt-oss-120b"] == FilterReason.QUOTA_TPM
    assert reasons["openai/gpt-oss-20b"] == FilterReason.QUOTA_TPM


async def test_read_headroom_snapshot_is_read_only_and_fails_open_on_redis_error(
    fake_redis,
) -> None:
    limiter = ModelQuotaLimiter(fake_redis)
    before = dict(fake_redis.store)
    snap = await limiter.read_headroom_snapshot(["gemini-3.1-flash-lite"])
    # InMemoryFakeRedis has no pipeline -> gracefully fails open returning {}
    assert snap == {}
    assert dict(fake_redis.store) == before


async def test_no_survivors_checks_cache_first_then_returns_clean_error(
    test_settings, fake_redis
) -> None:
    registry = load_models_registry("config/models.yaml")
    # Exhaust all models via headroom mock by patching router to return empty chain
    from gateway.router.base import FilteredModel, RouteDecision, Router

    class _NoSurvivorRouter(Router):
        def route(self, request, *, text=None, headroom=None):
            return RouteDecision(
                strategy=RouteStrategy.RULES,
                reason=RouteReason.SIMPLE_FACTUAL,
                tier=ComplexityTier.SIMPLE,
                chosen_model="",
                candidate_chain=[],
                filtered_out=[
                    FilteredModel("gemini-3.1-flash-lite", FilterReason.QUOTA_RPM),
                    FilteredModel("openai/gpt-oss-20b", FilterReason.QUOTA_RPD),
                ],
                escalation_plan=[],
            )

    class _HitExact(RedisExactCache):
        def __init__(self, hit: bool) -> None:
            super().__init__(None)
            self._hit = hit

        async def get(self, key: CacheLookupKey):
            if not self._hit:
                return None
            return {
                "id": "cached-ok",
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
            }

        async def set(self, key, response_json):
            return None

    # 1. Cache HIT serves even with zero surviving models
    app_hit = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=_HitExact(hit=True),
        router=_NoSurvivorRouter(),
        manage_external_resources=False,
    )
    async with app_hit.router.lifespan_context(app_hit):
        async with _make_client(app_hit) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Capital?"}]},
            )
            assert r.status_code == 200
            assert r.headers["x-cache-status"] == "exact_hit"

    # 2. Cache MISS returns clean 429 with codes only (no prompt text)
    app_miss = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=_HitExact(hit=False),
        router=_NoSurvivorRouter(),
        manage_external_resources=False,
    )
    async with app_miss.router.lifespan_context(app_miss):
        async with _make_client(app_miss) as client:
            sentinel = "UNIQUE_SENTINEL_XYZ_9911"
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={"model": "auto", "messages": [{"role": "user", "content": sentinel}]},
            )
            assert r.status_code == 429
            assert sentinel not in r.text
            assert "quota_rpm" in r.text


async def test_sentinel_never_leaks_in_logs_or_headers(
    test_settings, fake_redis, capsys
) -> None:
    registry = load_models_registry("config/models.yaml")
    sentinel = "SECRET_PROMPT_SENTINEL_774422"
    app = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with _make_client(app) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={"model": "auto", "messages": [{"role": "user", "content": sentinel}]},
            )
            assert r.status_code == 200
            for k, v in r.headers.items():
                assert sentinel not in k and sentinel not in v
            from gateway.core.logging import stop_logging

            stop_logging()
            out = capsys.readouterr().out
            assert sentinel not in out
