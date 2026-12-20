"""Unit tests for Phase 4 UsageService, QueueHandler logging, /internal/metrics auth,
mid-stream disconnect usage record, and x-cache: bypass write exclusion.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime

import httpx

from conftest import MockDBPool, MockProvider
from gateway.cache.base import CacheLookupKey
from gateway.cache.redis_exact import RedisExactCache
from gateway.core.config import load_models_registry
from gateway.core.logging import configure_logging, stop_logging
from gateway.main import create_app
from gateway.services.usage_service import JsonlUsageSink, UsageRecord, UsageService, UsageSink


def _make_record(req_id: str) -> UsageRecord:
    return UsageRecord(
        request_id=req_id,
        api_key_hash="deadbeef00112233",
        timestamp=datetime.now(tz=UTC).isoformat(),
        requested_model="auto",
        served_model="gemini-3.1-flash-lite",
        provider="gemini",
        route_strategy="rules",
        route_reason="simple_factual",
        route_tier="simple",
        cache_status="miss",
        similarity=None,
        fallback_used=False,
        attempts=1,
        status_code=200,
        latency_ms=42,
        ttft_ms=None,
        prompt_tokens=10,
        completion_tokens=5,
        embedding_tokens=0,
        tokens_estimated=False,
        cost_usd=0.00001,
        error_type=None,
    )


class _ListSink(UsageSink):
    def __init__(self, fail_times: int = 0) -> None:
        self.batches: list[list[UsageRecord]] = []
        self.records: list[UsageRecord] = []
        self._fail_times = fail_times
        self.calls = 0

    async def write_batch(self, records: list[UsageRecord]) -> None:
        self.calls += 1
        if self.calls <= self._fail_times:
            raise RuntimeError("sink boom")
        self.batches.append(list(records))
        self.records.extend(records)


async def test_usage_queue_full_drops_without_blocking() -> None:
    svc = UsageService(_ListSink(), max_queue_size=2, batch_size=10, flush_interval_seconds=10.0)
    assert svc.enqueue(_make_record("1")) is True
    assert svc.enqueue(_make_record("2")) is True
    assert svc.enqueue(_make_record("3")) is False
    assert svc.dropped == 1


async def test_usage_batch_flush_by_size_and_time() -> None:
    sink = _ListSink()
    svc = UsageService(sink, max_queue_size=50, batch_size=3, flush_interval_seconds=0.15)
    svc.start()
    try:
        for i in range(3):
            svc.enqueue(_make_record(f"s-{i}"))
        await asyncio.sleep(0.08)
        assert svc.written == 3

        # Time-based flush for partial batch
        svc.enqueue(_make_record("t-0"))
        await asyncio.sleep(0.25)
        assert svc.written == 4
    finally:
        await svc.drain_and_stop()


async def test_usage_sink_failure_isolated_and_retried() -> None:
    sink = _ListSink(fail_times=2)
    svc = UsageService(sink, max_queue_size=20, batch_size=1, max_retries=2)
    svc.start()
    try:
        svc.enqueue(_make_record("retry-ok"))
        await asyncio.sleep(0.3)
        assert svc.written == 1
        assert svc.sink_errors == 0
    finally:
        await svc.drain_and_stop()

    perm_fail = _ListSink(fail_times=10)
    svc2 = UsageService(perm_fail, max_queue_size=20, batch_size=1, max_retries=1)
    svc2.start()
    try:
        svc2.enqueue(_make_record("drop-me"))
        await asyncio.sleep(0.25)
        assert svc2.sink_errors == 1
        assert svc2.dropped == 1
    finally:
        await svc2.drain_and_stop()


async def test_usage_shutdown_drains_cleanly_no_leaked_tasks(tmp_path) -> None:
    out_file = tmp_path / "usage.jsonl"
    svc = UsageService(JsonlUsageSink(out_file), max_queue_size=20, batch_size=50)
    svc.start()
    for i in range(5):
        svc.enqueue(_make_record(f"drain-{i}"))
    await svc.drain_and_stop(timeout_seconds=2.0)
    assert svc.written == 5
    assert svc._worker is None
    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5


def test_queue_handler_slow_sink_does_not_block_caller() -> None:
    class _SlowHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            time.sleep(0.3)

    configure_logging("INFO", sink_handler=_SlowHandler())
    try:
        log = logging.getLogger("gateway.slowtest")
        t0 = time.monotonic()
        log.info("fast_enqueue")
        elapsed_ms = (time.monotonic() - t0) * 1000
        assert elapsed_ms < 50.0
    finally:
        stop_logging()


async def test_internal_metrics_requires_admin_key_rejects_client_key(
    test_settings, fake_redis
) -> None:
    test_settings.admin_api_key = "super-admin-only"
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
            assert (await client.get("/internal/metrics")).status_code == 401
            r_client = await client.get(
                "/internal/metrics",
                headers={"Authorization": "Bearer key-alpha"},
            )
            assert r_client.status_code == 401
            r_admin = await client.get(
                "/internal/metrics",
                headers={"Authorization": "Bearer super-admin-only"},
            )
            assert r_admin.status_code == 200
            body = r_admin.json()
            assert "usage_queue" in body
            assert "semantic_cache" in body
            assert "embedding_client" in body


async def test_sentinel_never_leaks_and_x_cache_bypass_never_writes(
    test_settings, fake_redis
) -> None:
    registry = load_models_registry("config/models.yaml")
    sink = _ListSink()
    usage = UsageService(sink, max_queue_size=20, batch_size=1)

    class _SpyExact(RedisExactCache):
        def __init__(self):
            super().__init__(None)
            self.reads = 0
            self.writes = 0

        async def get(self, key: CacheLookupKey):
            self.reads += 1
            return None

        async def set(self, key: CacheLookupKey, response_json):
            self.writes += 1

    exact = _SpyExact()
    sentinel = "ULTRA_SECRET_SENTINEL_998877"
    app = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": MockProvider("gemini"), "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=exact,
        usage_service=usage,
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha", "x-cache": "bypass"},
                json={"model": "auto", "messages": [{"role": "user", "content": sentinel}]},
            )
            assert r.status_code == 200
            assert r.headers["x-cache-status"] == "bypass"
            await asyncio.sleep(0.1)

    assert exact.reads == 0
    assert exact.writes == 0
    assert len(sink.records) == 1
    assert sentinel not in str(sink.records[0].to_dict())


async def test_exactly_one_usage_record_on_mid_stream_disconnect(
    test_settings, fake_redis
) -> None:
    from gateway.providers.base import ChatStreamChunk

    registry = load_models_registry("config/models.yaml")
    sink = _ListSink()
    usage = UsageService(sink, max_queue_size=20, batch_size=1)

    async def _slow_stream(payload, model):
        yield ChatStreamChunk(
            response_id="chatcmpl-disc",
            model=model,
            created=1700000000,
            choices=[{"index": 0, "delta": {"role": "assistant", "content": "chunk1"}}],
        )
        await asyncio.sleep(2.0)
        yield ChatStreamChunk(
            response_id="chatcmpl-disc",
            model=model,
            created=1700000000,
            choices=[{"index": 0, "delta": {"content": "chunk2"}, "finish_reason": "stop"}],
        )

    gemini = MockProvider("gemini")
    gemini.stream_handler = _slow_stream
    groq = MockProvider("groq")
    groq.stream_handler = _slow_stream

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
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "stream": True,
                    "messages": [{"role": "user", "content": "stream test"}],
                },
            ) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        break
        await asyncio.sleep(0.1)

    assert len(sink.records) == 1
    assert sink.records[0].request_id
    assert sink.records[0].cache_status == "bypass"


def test_usage_hmac_secret_ephemeral_when_unset_and_warns_without_leaking(caplog) -> None:
    from gateway.core.config import Settings

    with caplog.at_level(logging.WARNING):
        s1 = Settings(usage_hmac_secret="", api_key_hash_secret="", _env_file=None)
        s2 = Settings(usage_hmac_secret="", api_key_hash_secret="", _env_file=None)
    assert s1.usage_hmac_secret
    assert s2.usage_hmac_secret
    assert s1.usage_hmac_secret != s2.usage_hmac_secret
    assert "usage_hmac_secret_unset_using_ephemeral" in caplog.text
    assert s1.usage_hmac_secret not in caplog.text
    assert s2.usage_hmac_secret not in caplog.text


async def test_exactly_one_usage_record_on_race_cancelled_upstream_and_exception(
    test_settings, fake_redis
) -> None:
    from gateway.cache.base import SemanticHit
    from gateway.core.errors import ProviderError

    registry = load_models_registry("config/models.yaml")
    sink = _ListSink()
    usage = UsageService(sink, max_queue_size=20, batch_size=1)

    class _DummyExact(RedisExactCache):
        def __init__(self):
            super().__init__(None)

        async def get(self, key: CacheLookupKey):
            return None

        async def set(self, key: CacheLookupKey, response_json):
            return None

    class _FastHitSemantic:
        async def lookup(self, key):
            await asyncio.sleep(0.01)
            return SemanticHit(
                response_json={
                    "id": "chatcmpl-sem",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "gemini-3.1-flash-lite",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "cached"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                },
                served_model="gemini-3.1-flash-lite",
                similarity=0.98,
                embedding_tokens=10,
            ), 10

        async def store(self, *args, **kwargs):
            return None

        def schedule_store(self, *args, **kwargs):
            return None

        async def drain_tasks(self, timeout_seconds=2.0):
            return None

    async def _slow_ok(_payload, _model):
        await asyncio.sleep(1.0)
        raise AssertionError("should have been cancelled")

    gemini = MockProvider("gemini")
    gemini.chat_handler = _slow_ok
    test_settings.semantic_lookup_mode = "race"

    app = create_app(
        settings=test_settings,
        registry=registry,
        providers={"gemini": gemini, "groq": MockProvider("groq")},
        redis_client=fake_redis,
        db_pool=MockDBPool(),
        exact_cache=_DummyExact(),
        semantic_cache=_FastHitSemantic(),
        usage_service=usage,
        manage_external_resources=False,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "Q"}],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["x-cache-status"] == "semantic_hit"

            async def _boom(_payload, _model):
                raise ProviderError(
                    "bad request", provider="groq", status_code=400, retryable=False
                )

            app.state.providers["groq"].chat_handler = _boom
            app.state.providers["gemini"].chat_handler = _boom
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer key-alpha", "x-cache": "bypass"},
                json={
                    "model": "openai/gpt-oss-20b",
                    "messages": [{"role": "user", "content": "Q2"}],
                },
            )
            assert r2.status_code == 400
        await asyncio.sleep(0.15)

    assert len(sink.records) == 2
    assert sink.records[0].cache_status == "semantic_hit"
    assert sink.records[1].status_code == 400
    assert sink.records[1].error_type is not None
