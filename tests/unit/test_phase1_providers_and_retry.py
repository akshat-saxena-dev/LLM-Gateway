"""Unit tests for OpenAI-compatible provider adapters and retry policy."""

from __future__ import annotations

import httpx
import pytest

from gateway.core.errors import ProviderError
from gateway.providers.gemini import GeminiProvider
from gateway.providers.retry import execute_with_retry, parse_retry_after


async def test_gemini_adapter_normalizes_chat_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["authorization"] == "Bearer test-gemini"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "model": "gemini-3.1-flash-lite",
                "created": 1700000001,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Paris"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = GeminiProvider(api_key="test-gemini", client=client)
    result = await provider.chat_completion(
        {"messages": [{"role": "user", "content": "Capital of France?"}]},
        model="gemini-3.1-flash-lite",
    )
    await client.aclose()

    assert result.response_id == "chatcmpl-123"
    assert result.choices[0]["message"]["content"] == "Paris"
    assert result.usage.total_tokens == 9


async def test_retry_only_retryable_errors_and_respects_retry_after() -> None:
    slept: list[float] = []
    calls = 0

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    async def flaky_op() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ProviderError(
                "rate limited",
                provider="gemini",
                status_code=429,
                retryable=True,
                retry_after=0.5,
            )
        return "ok"

    result, attempts = await execute_with_retry(
        flaky_op,
        max_retries=2,
        sleep_fn=fake_sleep,
    )
    assert result == "ok"
    assert attempts == 3
    assert slept == [0.5, 0.5]


async def test_non_retryable_error_fails_immediately() -> None:
    calls = 0

    async def bad_req() -> str:
        nonlocal calls
        calls += 1
        raise ProviderError(
            "bad request",
            provider="groq",
            status_code=400,
            retryable=False,
        )

    with pytest.raises(ProviderError):
        await execute_with_retry(bad_req, max_retries=3)
    assert calls == 1


def test_parse_retry_after() -> None:
    assert parse_retry_after("2") == 2.0
    assert parse_retry_after("999") == 30.0
    assert parse_retry_after("-1") is None
    assert parse_retry_after("invalid") is None
    assert parse_retry_after(None) is None


async def test_stream_adapter_parses_sse_and_detects_malformed_json() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        chunk = (
            '{"id":"1","model":"gemini-3.1-flash-lite","created":1,'
            '"choices":[{"index":0,"delta":{"content":"a"}}]}'
        )
        body = f"data: {chunk}\n\ndata: {{not-json}}\n\n"
        return httpx.Response(200, content=body.encode("utf-8"))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = GeminiProvider(api_key="test-gemini", client=client)

    chunks = []
    with pytest.raises(ProviderError) as exc_info:
        async for chunk in provider.stream_chat_completion(
            {"messages": [{"role": "user", "content": "hi"}]},
            model="gemini-3.1-flash-lite",
        ):
            chunks.append(chunk)
    await client.aclose()

    assert len(chunks) == 1
    assert exc_info.value.code == "gemini_malformed_sse"
