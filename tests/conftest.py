"""Shared pytest fixtures for LLM Gateway tests."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from gateway.core.config import (
    EmbeddingConfig,
    ModelCapabilities,
    ModelConfig,
    ModelsRegistry,
    ProviderConfig,
    Settings,
)
from gateway.providers.base import ChatResult, ChatStreamChunk, LLMProvider, NormalizedUsage


class InMemoryFakeRedis:
    """Minimal async Redis stub for unit tests ONLY (Lua scripts tested against real Redis)."""

    def __init__(self) -> None:
        self.store: dict[str, int] = {}
        self.fail_on_eval = False
        self.ping_ok = True

    async def ping(self) -> bool:
        if not self.ping_ok:
            raise ConnectionError("redis down")
        return True

    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> int:
        if self.fail_on_eval:
            raise ConnectionError("redis unavailable")
        keys = keys_and_args[:numkeys]
        args = keys_and_args[numkeys:]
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
        ),
        models={
            "gemini-2.5-flash": ModelConfig(
                provider="gemini",
                tier="cheap",
                context_window=1048576,
                max_output_tokens=8192,
                price_input_per_1m_usd=0.30,
                price_output_per_1m_usd=2.50,
                capabilities=ModelCapabilities(
                    streaming=True, tools=True, vision=True, structured_output=True
                ),
            ),
            "openai/gpt-oss-20b": ModelConfig(
                provider="groq",
                tier="cheap",
                context_window=131072,
                max_output_tokens=8192,
                price_input_per_1m_usd=0.075,
                price_output_per_1m_usd=0.30,
                capabilities=ModelCapabilities(
                    streaming=True, tools=True, vision=False, structured_output=True
                ),
            ),
        },
        fallback_order={
            "gemini-2.5-flash": ["openai/gpt-oss-20b"],
            "openai/gpt-oss-20b": ["gemini-2.5-flash"],
        },
        default_model="gemini-2.5-flash",
    )


@pytest.fixture
def fake_redis() -> InMemoryFakeRedis:
    return InMemoryFakeRedis()
