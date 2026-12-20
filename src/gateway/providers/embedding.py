"""Embedding provider interface and Gemini OpenAI-compatible 768-dim adapter."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from gateway.core.config import EmbeddingConfig
from gateway.core.tokens import estimate_text_tokens
from gateway.services.model_quota import ModelQuotaLimiter


@dataclass(slots=True)
class EmbeddingResult:
    vector: list[float]
    tokens: int
    model_version: str


def normalize_l2(vector: list[float]) -> list[float]:
    """Normalize a vector to unit L2 length (required for cosine consistency)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


class EmbeddingProvider(ABC):
    """Interface for text embedding backends."""

    @abstractmethod
    async def embed(
        self,
        text: str,
        *,
        timeout_seconds: float | None = None,
    ) -> EmbeddingResult | None:
        """Return normalized embedding or None on quota/429/error (fail-open contract)."""

    @abstractmethod
    async def aclose(self) -> None:
        """Release underlying connection pool resources."""


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Calls Gemini embeddings via the OpenAI-compatible endpoint with dimensions=768.

    FAIL-OPEN contract: never retries in a way that delays user requests; returns None
    on local quota exhaustion, upstream 429, timeout, or any HTTP/parsing error.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        config: EmbeddingConfig,
        model_quota: ModelQuotaLimiter | None = None,
        connect_timeout: float = 2.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._config = config
        self._model_quota = model_quota
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout=connect_timeout, connect=connect_timeout),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        self.metrics: dict[str, int] = {
            "attempted": 0,
            "completed": 0,
            "cancelled": 0,
        }

    async def embed(
        self,
        text: str,
        *,
        timeout_seconds: float | None = None,
    ) -> EmbeddingResult | None:
        import asyncio

        est_tokens = estimate_text_tokens(text)
        reservation = None
        if self._model_quota is not None:
            cooldown = await self._model_quota.get_cooldown_ttl(f"embed:{self._config.model}")
            if cooldown > 0:
                return None
            reservation = await self._model_quota.try_reserve_embedding_quota(
                embedding_model=self._config.model,
                limits=self._config.limits,
                estimated_tokens=est_tokens,
            )
            if reservation is None:
                return None

        self.metrics["attempted"] += 1
        try:
            response = await self._client.post(
                f"{self._base_url}/embeddings",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self._config.model,
                    "input": text,
                    "dimensions": self._config.dimensions,
                },
                timeout=timeout_seconds,
            )
        except asyncio.CancelledError:
            self.metrics["cancelled"] += 1
            raise
        except Exception:
            return None

        if response.status_code == 429:
            if self._model_quota is not None:
                retry_after_raw = response.headers.get("retry-after")
                retry_after = (
                    float(retry_after_raw)
                    if retry_after_raw and retry_after_raw.isdigit()
                    else 10.0
                )
                await self._model_quota.set_cooldown(f"embed:{self._config.model}", retry_after)
            return None
        if response.status_code >= 400:
            return None

        try:
            body = response.json()
            raw_vec = body["data"][0]["embedding"]
            if not isinstance(raw_vec, list) or len(raw_vec) != self._config.dimensions:
                return None
            vec = normalize_l2([float(x) for x in raw_vec])
            usage = body.get("usage") or {}
            tokens = int(usage.get("prompt_tokens") or usage.get("total_tokens") or est_tokens)
        except Exception:
            return None

        if self._model_quota is not None and reservation is not None:
            await self._model_quota.reconcile_tokens(reservation, tokens)

        self.metrics["completed"] += 1
        return EmbeddingResult(
            vector=vec,
            tokens=tokens,
            model_version=self._config.version,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
