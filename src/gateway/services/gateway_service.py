"""Core gateway orchestration for Phase 1 proxy requests."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from gateway.core.config import ModelsRegistry
from gateway.core.errors import (
    BadRequestError,
    ProviderError,
    ServiceUnavailableError,
)
from gateway.core.tokens import (
    calculate_cost_usd,
    estimate_max_cost_micro_usd,
    usd_to_micro_usd,
)
from gateway.providers.base import ChatResult, ChatStreamChunk, LLMProvider, NormalizedUsage
from gateway.providers.retry import execute_with_retry
from gateway.services.circuit_breaker import CircuitBreakerRegistry
from gateway.services.limits_service import LimitsService

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ProxyResponse:
    result: ChatResult
    provider: str
    attempts: int
    cost_usd: float
    latency_ms: int
    route_reason: str


@dataclass(slots=True)
class StreamContext:
    stream: AsyncIterator[ChatStreamChunk]
    model: str
    provider: str
    route_reason: str


class GatewayService:
    """Executes auth-validated chat completion requests with limits, retries, and fallback."""

    def __init__(
        self,
        *,
        registry: ModelsRegistry,
        providers: dict[str, LLMProvider],
        limits: LimitsService,
        circuit_breakers: CircuitBreakerRegistry,
        total_timeout_seconds: float = 60.0,
        max_retries_per_provider: int = 2,
    ) -> None:
        self._registry = registry
        self._providers = providers
        self._limits = limits
        self._circuit_breakers = circuit_breakers
        self._total_timeout_seconds = total_timeout_seconds
        self._max_retries_per_provider = max_retries_per_provider

    def _resolve_candidate_models(self, requested_model: str) -> tuple[list[str], str]:
        if requested_model == "auto":
            # Full rule + classifier routing is added in Phase 3.
            # For Phase 1, default to configured default_model and its fallback chain.
            chain = self._registry.get_fallback_chain(self._registry.default_model)
            return chain, "phase1_default"

        model_cfg = self._registry.get_model(requested_model)
        if model_cfg is None:
            raise BadRequestError(
                f"Model '{requested_model}' is not available.",
                param="model",
                code="model_not_found",
            )
        return self._registry.get_fallback_chain(requested_model), "explicit"

    def _estimate_reservation(
        self,
        candidates: list[str],
        messages: list[dict[str, Any]],
        max_tokens: int | None,
    ) -> int:
        # Reserve against the most expensive candidate in the fallback chain
        # so failover never exceeds the atomic spend cap.
        return max(
            estimate_max_cost_micro_usd(self._registry.models[m], messages, max_tokens)
            for m in candidates
        )

    async def handle_chat_completion(
        self,
        *,
        payload: dict[str, Any],
        requested_model: str,
        api_key_hash: str,
        request_id: str,
    ) -> ProxyResponse:
        start = time.monotonic()
        candidates, route_reason = self._resolve_candidate_models(requested_model)
        messages = list(payload.get("messages") or [])
        max_tokens = payload.get("max_tokens")

        async with self._limits.concurrency_slot(api_key_hash):
            await self._limits.check_rate_limit(api_key_hash)
            estimated_micro = self._estimate_reservation(candidates, messages, max_tokens)
            reservation = await self._limits.reserve_spend(api_key_hash, estimated_micro)

            actual_micro = 0
            try:
                last_error: ProviderError | None = None
                total_attempts = 0

                async with asyncio.timeout(self._total_timeout_seconds):
                    for idx, model_id in enumerate(candidates):
                        model_cfg = self._registry.models[model_id]
                        provider = self._providers.get(model_cfg.provider)
                        if provider is None:
                            continue
                        if not self._circuit_breakers.allow_request(provider.name):
                            logger.info(
                                "provider_skipped_circuit_open",
                                extra={
                                    "request_id": request_id,
                                    "provider": provider.name,
                                    "model": model_id,
                                },
                            )
                            continue

                        try:
                            result, attempts = await execute_with_retry(
                                lambda p=provider, m=model_id: p.chat_completion(
                                    payload,
                                    model=m,
                                    timeout_seconds=self._total_timeout_seconds,
                                ),
                                max_retries=self._max_retries_per_provider,
                            )
                            total_attempts += attempts
                            self._circuit_breakers.record_success(provider.name)
                            cost_usd = calculate_cost_usd(
                                model_cfg,
                                result.usage.prompt_tokens,
                                result.usage.completion_tokens,
                            )
                            actual_micro = usd_to_micro_usd(cost_usd)
                            latency_ms = int((time.monotonic() - start) * 1000)
                            reason = route_reason if idx == 0 else "fallback"
                            logger.info(
                                "chat_completion_succeeded",
                                extra={
                                    "request_id": request_id,
                                    "api_key_hash": api_key_hash[:12],
                                    "requested_model": requested_model,
                                    "served_model": model_id,
                                    "provider": provider.name,
                                    "route_reason": reason,
                                    "cache_status": "bypass",
                                    "prompt_tokens": result.usage.prompt_tokens,
                                    "completion_tokens": result.usage.completion_tokens,
                                    "cost_usd": round(cost_usd, 8),
                                    "latency_ms": latency_ms,
                                    "attempts": total_attempts,
                                },
                            )
                            return ProxyResponse(
                                result=result,
                                provider=provider.name,
                                attempts=total_attempts,
                                cost_usd=cost_usd,
                                latency_ms=latency_ms,
                                route_reason=reason,
                            )
                        except ProviderError as exc:
                            total_attempts += 1
                            last_error = exc
                            if exc.retryable:
                                self._circuit_breakers.record_failure(provider.name)
                            if not exc.retryable and idx == 0 and len(candidates) == 1:
                                raise
                            logger.warning(
                                "provider_attempt_failed",
                                extra={
                                    "request_id": request_id,
                                    "provider": provider.name,
                                    "model": model_id,
                                    "status_code": exc.status_code,
                                    "retryable": exc.retryable,
                                },
                            )
                            continue

                if last_error is not None:
                    raise last_error
                raise ServiceUnavailableError(
                    "All configured upstream providers are currently unavailable.",
                    code="all_providers_unavailable",
                )
            except TimeoutError as exc:
                raise ProviderError(
                    "Gateway total request timeout exceeded.",
                    provider="gateway",
                    status_code=504,
                    retryable=True,
                    code="gateway_timeout",
                ) from exc
            finally:
                await self._limits.reconcile_spend(reservation, actual_micro)

    async def stream_chat_completion(
        self,
        *,
        payload: dict[str, Any],
        requested_model: str,
        api_key_hash: str,
        request_id: str,
        is_disconnected: Any,
    ) -> AsyncIterator[ChatStreamChunk]:
        """Stream SSE chunks with fallback strictly BEFORE the first yielded token."""
        start = time.monotonic()
        candidates, route_reason = self._resolve_candidate_models(requested_model)
        messages = list(payload.get("messages") or [])
        max_tokens = payload.get("max_tokens")

        async with self._limits.concurrency_slot(api_key_hash):
            await self._limits.check_rate_limit(api_key_hash)
            estimated_micro = self._estimate_reservation(candidates, messages, max_tokens)
            reservation = await self._limits.reserve_spend(api_key_hash, estimated_micro)

            actual_micro = 0
            first_token_sent = False
            ttft_ms: int | None = None
            last_usage = NormalizedUsage()
            served_model = ""
            served_provider = ""
            reason = route_reason

            try:
                last_error: ProviderError | None = None
                for idx, model_id in enumerate(candidates):
                    if await is_disconnected():
                        logger.info(
                            "client_disconnected_before_upstream",
                            extra={"request_id": request_id},
                        )
                        return

                    model_cfg = self._registry.models[model_id]
                    provider = self._providers.get(model_cfg.provider)
                    if provider is None:
                        continue
                    if not self._circuit_breakers.allow_request(provider.name):
                        continue

                    try:
                        upstream = provider.stream_chat_completion(
                            payload,
                            model=model_id,
                            timeout_seconds=self._total_timeout_seconds,
                        )
                        served_model = model_id
                        served_provider = provider.name
                        reason = route_reason if idx == 0 else "fallback"

                        async for chunk in upstream:
                            if await is_disconnected():
                                logger.info(
                                    "client_disconnected_mid_stream",
                                    extra={
                                        "request_id": request_id,
                                        "provider": provider.name,
                                        "model": model_id,
                                    },
                                )
                                return
                            if not first_token_sent:
                                first_token_sent = True
                                ttft_ms = int((time.monotonic() - start) * 1000)
                                self._circuit_breakers.record_success(provider.name)
                            if chunk.usage is not None:
                                last_usage = chunk.usage
                            yield chunk

                        cost_usd = calculate_cost_usd(
                            model_cfg,
                            last_usage.prompt_tokens,
                            last_usage.completion_tokens,
                        )
                        actual_micro = usd_to_micro_usd(cost_usd)
                        logger.info(
                            "chat_stream_succeeded",
                            extra={
                                "request_id": request_id,
                                "api_key_hash": api_key_hash[:12],
                                "requested_model": requested_model,
                                "served_model": served_model,
                                "provider": served_provider,
                                "route_reason": reason,
                                "cache_status": "bypass",
                                "prompt_tokens": last_usage.prompt_tokens,
                                "completion_tokens": last_usage.completion_tokens,
                                "cost_usd": round(cost_usd, 8),
                                "latency_ms": int((time.monotonic() - start) * 1000),
                                "ttft_ms": ttft_ms,
                            },
                        )
                        return
                    except ProviderError as exc:
                        last_error = exc
                        if first_token_sent:
                            # CRITICAL: Never retry or fall back once the first token was sent.
                            logger.warning(
                                "stream_failed_after_first_token",
                                extra={
                                    "request_id": request_id,
                                    "provider": provider.name,
                                    "model": model_id,
                                    "status_code": exc.status_code,
                                },
                            )
                            raise
                        if exc.retryable:
                            self._circuit_breakers.record_failure(provider.name)
                        logger.warning(
                            "stream_provider_failed_before_first_token",
                            extra={
                                "request_id": request_id,
                                "provider": provider.name,
                                "model": model_id,
                                "status_code": exc.status_code,
                            },
                        )
                        continue

                if last_error is not None:
                    raise last_error
                raise ServiceUnavailableError(
                    "All configured upstream providers are currently unavailable.",
                    code="all_providers_unavailable",
                )
            finally:
                await self._limits.reconcile_spend(reservation, actual_micro)
