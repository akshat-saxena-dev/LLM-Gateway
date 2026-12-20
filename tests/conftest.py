"""Shared pytest fixtures for LLM Gateway tests."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from gateway.core.config import (
    EmbeddingConfig,
    ModelCapabilities,
    ModelConfig,
    ModelLimits,
    ModelsRegistry,
    ProviderConfig,
    Settings,
)
from gateway.providers.base import ChatResult, ChatStreamChunk, LLMProvider, NormalizedUsage


class InMemoryFakeRedis:
    """Minimal async Redis stub for unit tests ONLY (Lua scripts tested against real Redis)."""

    def __init__(self) -> None:
        self.store: dict[str, int] = {}
        self.cooldowns: dict[str, int] = {}
        self.fail_on_eval = False
        self.ping_ok = True

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        if ex is not None:
            self.cooldowns[key] = int(ex)
        self.store[key] = 1
        return True

    async def ttl(self, key: str) -> int:
        return self.cooldowns.get(key, -2)

    async def ping(self) -> bool:
        if not self.ping_ok:
            raise ConnectionError("redis down")
        return True

    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> int:
        if self.fail_on_eval:
            raise ConnectionError("redis unavailable")
        keys = keys_and_args[:numkeys]
        args = keys_and_args[numkeys:]
        if "rpm_lim" in script:
            # RESERVE_MODEL_QUOTA_LUA
            est = int(args[0])
            rpm_lim, rpd_lim, tpm_lim, tpd_lim = (int(a) for a in args[1:5])
            cur_rpm = self.store.get(keys[0], 0)
            cur_rpd = self.store.get(keys[1], 0)
            cur_tpm = self.store.get(keys[2], 0)
            cur_tpd = self.store.get(keys[3], 0)
            if rpm_lim > 0 and (cur_rpm + 1) > rpm_lim:
                return -1
            if rpd_lim > 0 and (cur_rpd + 1) > rpd_lim:
                return -2
            if tpm_lim > 0 and (cur_tpm + est) > tpm_lim:
                return -3
            if tpd_lim > 0 and (cur_tpd + est) > tpd_lim:
                return -4
            self.store[keys[0]] = cur_rpm + 1
            self.store[keys[1]] = cur_rpd + 1
            if est > 0:
                self.store[keys[2]] = cur_tpm + est
                self.store[keys[3]] = cur_tpd + est
            return 1
        if "tpm_val" in script:
            # RECONCILE_MODEL_TOKENS_LUA
            delta = int(args[0])
            self.store[keys[0]] = max(0, self.store.get(keys[0], 0) + delta)
            self.store[keys[1]] = max(0, self.store.get(keys[1], 0) + delta)
            return 1
        if "INCRBY" in script:
            # RESERVE_SPEND_LUA
            k_spend = self.store.get(keys[0], 0)
            g_spend = self.store.get(keys[1], 0)
            amount = int(args[0])
            k_cap = int(args[1])
            g_cap = int(args[2])
            if (k_spend + amount) > k_cap:
                return 0
            if (g_spend + amount) > g_cap:
                return -1
            self.store[keys[0]] = k_spend + amount
            self.store[keys[1]] = g_spend + amount
            return 1
        if "delta" in script:
            # RECONCILE_SPEND_LUA
            delta = int(args[0])
            self.store[keys[0]] = max(0, self.store.get(keys[0], 0) + delta)
            self.store[keys[1]] = max(0, self.store.get(keys[1], 0) + delta)
            return 1
        # RATE_LIMIT_LUA
        current = self.store.get(keys[0], 0)
        limit = int(args[0])
        if current >= limit:
            return 0
        self.store[keys[0]] = current + 1
        return 1

    async def aclose(self) -> None:
        return None


class MockDBPool:
    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy

    class _Acquire:
        def __init__(self, healthy: bool) -> None:
            self._healthy = healthy

        async def __aenter__(self):
            if not self._healthy:
                raise ConnectionError("db down")
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def fetchval(self, query: str, timeout: float | None = None) -> int:
            return 1

    def acquire(self, timeout: float | None = None) -> _Acquire:
        return self._Acquire(self.healthy)

    async def close(self) -> None:
        return None


class MockProvider(LLMProvider):
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.chat_handler = None
        self.stream_handler = None

    async def chat_completion(
        self,
        payload: dict[str, Any],
        *,
        model: str,
        timeout_seconds: float | None = None,
    ) -> ChatResult:
        self.calls.append((model, payload))
        if self.chat_handler is not None:
            return await self.chat_handler(payload, model)
        return ChatResult(
            response_id=f"chatcmpl-{self.name}",
            model=model,
            created=1700000000,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"hello from {self.name}"},
                    "finish_reason": "stop",
                }
            ],
            usage=NormalizedUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    async def stream_chat_completion(
        self,
        payload: dict[str, Any],
        *,
        model: str,
        timeout_seconds: float | None = None,
    ) -> AsyncIterator[ChatStreamChunk]:
        self.calls.append((model, payload))
        if self.stream_handler is not None:
            async for chunk in self.stream_handler(payload, model):
                yield chunk
            return
        yield ChatStreamChunk(
            response_id=f"chatcmpl-{self.name}",
            model=model,
            created=1700000000,
            choices=[{"index": 0, "delta": {"role": "assistant", "content": "hi"}}],
        )
        yield ChatStreamChunk(
            response_id=f"chatcmpl-{self.name}",
            model=model,
            created=1700000000,
            choices=[{"index": 0, "delta": {"content": " there"}, "finish_reason": "stop"}],
            usage=NormalizedUsage(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )

    async def aclose(self) -> None:
        return None


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="test-gemini",
        groq_api_key="test-groq",
        gateway_api_keys="key-alpha,key-beta",
        api_key_hash_secret="test-hash-secret",
        redis_url="redis://localhost:6379/0",
        database_url="",
        max_request_body_bytes=4096,
        max_concurrency_global=4,
        max_concurrency_per_key=2,
        rate_limit_rpm_per_key=10,
        daily_spend_cap_per_key_usd=0.50,
        daily_spend_cap_global_usd=1.00,
        max_retries_per_provider=2,
        circuit_breaker_failure_threshold=2,
        circuit_breaker_reset_seconds=10.0,
    )


@pytest.fixture
def test_registry() -> ModelsRegistry:
    return ModelsRegistry(
        providers={
            "gemini": ProviderConfig(
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key_env="GEMINI_API_KEY",
            ),
            "groq": ProviderConfig(
                base_url="https://api.groq.com/openai/v1",
                api_key_env="GROQ_API_KEY",
            ),
        },
        embedding=EmbeddingConfig(
            provider="gemini",
            model="gemini-embedding-001",
            dimensions=768,
            version="gemini-embedding-001:768",
            price_input_per_1m_usd=0.15,
            limits=ModelLimits(tier="free", rpm=100, rpd=1000, tpm=30000, tpd=None),
        ),
        models={
            "gemini-3.1-flash-lite": ModelConfig(
                provider="gemini",
                tier="cheap",
                role="primary_cheap",
                context_window=1048576,
                max_output_tokens=8192,
                price_input_per_1m_usd=0.25,
                price_output_per_1m_usd=1.50,
                capabilities=ModelCapabilities(
                    streaming=True, tools=True, vision=True, structured_output=True
                ),
                limits=ModelLimits(tier="free", rpm=15, rpd=500, tpm=250000, tpd=None),
            ),
            "openai/gpt-oss-20b": ModelConfig(
                provider="groq",
                tier="cheap",
                role="primary_cheap",
                context_window=131072,
                max_output_tokens=8192,
                price_input_per_1m_usd=0.075,
                price_output_per_1m_usd=0.30,
                capabilities=ModelCapabilities(
                    streaming=True, tools=True, vision=False, structured_output=True
                ),
                limits=ModelLimits(tier="free", rpm=10, rpd=100, tpm=8000, tpd=200000),
            ),
            "openai/gpt-oss-120b": ModelConfig(
                provider="groq",
                tier="strong",
                role="primary_strong",
                context_window=131072,
                max_output_tokens=8192,
                price_input_per_1m_usd=0.15,
                price_output_per_1m_usd=0.60,
                capabilities=ModelCapabilities(
                    streaming=True, tools=True, vision=False, structured_output=True
                ),
                limits=ModelLimits(tier="free", rpm=10, rpd=100, tpm=8000, tpd=200000),
            ),
        },
        fallback_order={
            "gemini-3.1-flash-lite": ["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
            "openai/gpt-oss-20b": ["gemini-3.1-flash-lite", "openai/gpt-oss-120b"],
            "openai/gpt-oss-120b": ["gemini-3.1-flash-lite", "openai/gpt-oss-20b"],
        },
        default_model="gemini-3.1-flash-lite",
    )


@pytest.fixture
def fake_redis() -> InMemoryFakeRedis:
    return InMemoryFakeRedis()
