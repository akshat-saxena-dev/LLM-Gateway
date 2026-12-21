"""Phase 5 Step 0 tests: X-Request-ID sanitization, X-Attempts, base URL overrides,
and summarize_evals joining attempts>1.
"""

from __future__ import annotations

import json
import logging

import httpx
from scripts.summarize_evals import _print_day

from conftest import MockDBPool, MockProvider
from gateway.core.config import Settings, load_models_registry
from gateway.core.logging import stop_logging
from gateway.main import create_app


async def test_x_request_id_sanitizes_crlf_and_overlong_and_never_logs_raw(
    test_settings, fake_redis, capsys
) -> None:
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
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            for bad in ("bad\r\ninjected: 1", "x" * 120):
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer key-alpha", "x-request-id": bad},
                    json={
                        "model": "gemini-3.1-flash-lite",
                        "messages": [{"role": "user", "content": "Hi"}],
                    },
                )
                assert r.status_code == 200
                rid = r.headers["x-request-id"]
                assert rid != bad
                assert "\r" not in rid and "\n" not in rid
                assert len(rid) <= 64
                assert "x-attempts" in r.headers
                assert int(r.headers["x-attempts"]) >= 1
    stop_logging()
    out = capsys.readouterr().out
    assert "injected:" not in out
    assert ("x" * 120) not in out


async def test_x_attempts_omitted_on_stream_responses(test_settings, fake_redis) -> None:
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
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            assert r.status_code == 200
            assert "x-attempts" not in r.headers


def test_base_url_override_warns_and_keeps_registry_unchanged(caplog) -> None:
    reg_before = load_models_registry("config/models.yaml")
    with caplog.at_level(logging.WARNING):
        settings = Settings(
            gemini_base_url_override="http://127.0.0.1:9099",
            _env_file=None,
        )
    assert "provider_base_url_override_active" in caplog.text
    assert settings.gemini_base_url_override == "http://127.0.0.1:9099"
    # Model IDs, pricing, and quota limits come strictly from models.yaml
    reg_after = load_models_registry("config/models.yaml")
    assert reg_before.models.keys() == reg_after.models.keys()
    for mid in reg_before.models:
        assert (
            reg_before.models[mid].price_input_per_1m_usd
            == reg_after.models[mid].price_input_per_1m_usd
        )
        assert reg_before.models[mid].limits == reg_after.models[mid].limits


def test_summarize_evals_joins_attempts_gt_1_when_present(tmp_path, capsys) -> None:
    jl = tmp_path / "run.jsonl"
    sm = tmp_path / "run.summary.json"
    rows = [
        {
            "config": "router_only",
            "check_passed": True,
            "fallback_served": False,
            "cache_status": "bypass",
            "served_model": "openai/gpt-oss-20b",
            "latency_ms": 13000,
            "request_id": "r1",
            "attempts": 2,
        },
        {
            "config": "router_only",
            "check_passed": True,
            "fallback_served": False,
            "cache_status": "bypass",
            "served_model": "gemini-3.1-flash-lite",
            "latency_ms": 500,
            "request_id": "r2",
            "attempts": 1,
        },
    ]
    jl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    sm.write_text("{}", encoding="utf-8")
    _print_day("TestDay", jl, sm)
    out = capsys.readouterr().out
    assert "attempts_gt_1=1" in out
