"""Shared OpenAI-compatible HTTP adapter for Gemini and Groq providers."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.core.errors import ProviderError
from gateway.providers.base import ChatResult, ChatStreamChunk, LLMProvider, NormalizedUsage
from gateway.providers.retry import is_retryable_status, parse_retry_after

logger = logging.getLogger(__name__)


def _extract_usage(raw_usage: dict[str, Any] | None) -> NormalizedUsage:
    if not isinstance(raw_usage, dict):
        return NormalizedUsage()
    prompt = int(raw_usage.get("prompt_tokens") or 0)
    completion = int(raw_usage.get("completion_tokens") or 0)
    total = int(raw_usage.get("total_tokens") or (prompt + completion))
    details = raw_usage.get("completion_tokens_details")
    reasoning = int(details.get("reasoning_tokens") or 0) if isinstance(details, dict) else 0
    return NormalizedUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        reasoning_tokens=reasoning,
    )


def _extract_error_message(response: httpx.Response, fallback: str) -> str:
    try:
        body = response.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if body.get("message"):
                return str(body["message"])
    except Exception:
        pass
    return fallback


class OpenAICompatibleProvider(LLMProvider):
    """Base async httpx adapter for providers exposing OpenAI chat completions."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str,
        connect_timeout: float = 5.0,
        read_timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._owns_client = client is None
        timeout = httpx.Timeout(
            timeout=read_timeout,
            connect=connect_timeout,
            read=read_timeout,
            write=connect_timeout,
            pool=connect_timeout,
        )
        self._client = client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _build_body(self, payload: dict[str, Any], *, model: str, stream: bool) -> dict[str, Any]:
        body = dict(payload)
        body["model"] = model
        body["stream"] = stream
        return body

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        retryable = is_retryable_status(response.status_code)
        retry_after = parse_retry_after(response.headers.get("retry-after"))
        static_message = f"Upstream provider '{self.name}' returned HTTP {response.status_code}."
        upstream_detail = _extract_error_message(response, "")
        if upstream_detail:
            logger.warning(
                "upstream_http_error",
                extra={
                    "provider": self.name,
                    "status_code": response.status_code,
                    "upstream_error": upstream_detail[:200],
                },
            )
        raise ProviderError(
            static_message,
            provider=self.name,
            status_code=response.status_code,
            retryable=retryable,
            retry_after=retry_after,
            code=f"{self.name}_http_{response.status_code}",
        )

    async def chat_completion(
        self,
        payload: dict[str, Any],
        *,
        model: str,
        timeout_seconds: float | None = None,
    ) -> ChatResult:
        body = self._build_body(payload, model=model, stream=False)
        try:
            response = await self._client.post(
                f"{self._base_url}/chat/completions",
                headers=self._headers(),
                json=body,
                timeout=timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Upstream provider '{self.name}' timed out.",
                provider=self.name,
                status_code=504,
                retryable=True,
                code=f"{self.name}_timeout",
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                f"Upstream provider '{self.name}' connection error.",
                provider=self.name,
                status_code=502,
                retryable=True,
                code=f"{self.name}_connection_error",
            ) from exc

        self._raise_for_status(response)

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(
                f"Upstream provider '{self.name}' returned invalid JSON.",
                provider=self.name,
                status_code=502,
                retryable=False,
                code=f"{self.name}_invalid_json",
            ) from exc

        if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
            raise ProviderError(
                f"Upstream provider '{self.name}' returned malformed response.",
                provider=self.name,
                status_code=502,
                retryable=False,
                code=f"{self.name}_malformed_response",
            )

        return ChatResult(
            response_id=str(data.get("id") or f"chatcmpl-{uuid.uuid4().hex}"),
            model=str(data.get("model") or model),
            created=int(data.get("created") or time.time()),
            choices=data["choices"],
            usage=_extract_usage(data.get("usage")),
        )

    async def stream_chat_completion(
        self,
        payload: dict[str, Any],
        *,
        model: str,
        timeout_seconds: float | None = None,
    ) -> AsyncIterator[ChatStreamChunk]:
        body = self._build_body(payload, model=model, stream=True)
        try:
            async with self._client.stream(
                "POST",
                f"{self._base_url}/chat/completions",
                headers=self._headers(),
                json=body,
                timeout=timeout_seconds,
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    self._raise_for_status(response)

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(data_str)
                    except ValueError as exc:
                        raise ProviderError(
                            f"Upstream provider '{self.name}' sent malformed SSE JSON.",
                            provider=self.name,
                            status_code=502,
                            retryable=False,
                            code=f"{self.name}_malformed_sse",
                        ) from exc
                    if not isinstance(chunk_data, dict):
                        raise ProviderError(
                            f"Upstream provider '{self.name}' sent malformed SSE chunk.",
                            provider=self.name,
                            status_code=502,
                            retryable=False,
                            code=f"{self.name}_malformed_sse",
                        )
                    raw_usage = chunk_data.get("usage")
                    yield ChatStreamChunk(
                        response_id=str(chunk_data.get("id") or f"chatcmpl-{uuid.uuid4().hex}"),
                        model=str(chunk_data.get("model") or model),
                        created=int(chunk_data.get("created") or time.time()),
                        choices=list(chunk_data.get("choices") or []),
                        usage=_extract_usage(raw_usage) if isinstance(raw_usage, dict) else None,
                    )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Upstream provider '{self.name}' timed out during stream.",
                provider=self.name,
                status_code=504,
                retryable=True,
                code=f"{self.name}_timeout",
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                f"Upstream provider '{self.name}' connection error during stream.",
                provider=self.name,
                status_code=502,
                retryable=True,
                code=f"{self.name}_connection_error",
            ) from exc

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class GeminiProvider(OpenAICompatibleProvider):
    """Gemini OpenAI-compatible chat provider."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai",
        connect_timeout: float = 5.0,
        read_timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            name="gemini",
            base_url=base_url,
            api_key=api_key,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            client=client,
        )


class GroqProvider(OpenAICompatibleProvider):
    """Groq OpenAI-compatible chat provider."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.groq.com/openai/v1",
        connect_timeout: float = 5.0,
        read_timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            name="groq",
            base_url=base_url,
            api_key=api_key,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            client=client,
        )
