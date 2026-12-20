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
    RateLimitError,
    ServiceUnavailableError,
)
from gateway.core.tokens import (
    calculate_cost_usd,
    estimate_max_cost_micro_usd,
    estimate_prompt_tokens,
    usd_to_micro_usd,
)
from gateway.providers.base import ChatResult, ChatStreamChunk, LLMProvider, NormalizedUsage
from gateway.providers.retry import execute_with_retry
from gateway.services.circuit_breaker import CircuitBreakerRegistry
from gateway.services.limits_service import LimitsService
from gateway.services.model_quota import ModelQuotaLimiter

logger = logging.getLogger(__name__)

_LAST_CANDIDATE_429_SLEEP_CAP_SECONDS = 3.0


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


def _apply_model_defaults(payload: dict[str, Any], model_id: str) -> dict[str, Any]:
    """Apply safe per-model request defaults without overriding explicit client params."""
    if "gpt-oss" in model_id.lower() and "reasoning_effort" not in payload:
        updated = dict(payload)
        updated["reasoning_effort"] = "low"
        return updated
    return payload


class GatewayService:
    """Executes auth-validated chat completion requests with limits, retries, and fallback."""

    def __init__(
        self,
        *,
        registry: ModelsRegistry,
        providers: dict[str, LLMProvider],
        limits: LimitsService,
        circuit_breakers: CircuitBreakerRegistry,
        model_quota: ModelQuotaLimiter | None = None,
        per_attempt_timeout_seconds: float = 12.0,
        total_timeout_seconds: float = 30.0,
        max_retries_per_provider: int = 2,
    ) -> None:
        self._registry = registry
        self._providers = providers
        self._limits = limits
        self._circuit_breakers = circuit_breakers
        self._model_quota = model_quota
        self._per_attempt_timeout_seconds = per_attempt_timeout_seconds
        self._total_timeout_seconds = total_timeout_seconds
        self._max_retries_per_provider = max_retries_per_provider

    @staticmethod
    def _extract_required_capabilities(
        payload: dict[str, Any],
        *,
        streaming: bool = False,
    ) -> dict[str, bool]:
        needs_tools = bool(payload.get("tools"))
        needs_structured = bool(payload.get("response_format"))
        needs_vision = False
        for msg in payload.get("messages") or []:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in ("image_url", "image"):
                        needs_vision = True
                        break
            if needs_vision:
                break
        return {
            "needs_tools": needs_tools,
            "needs_vision": needs_vision,
            "needs_structured_output": needs_structured,
            "needs_streaming": streaming,
        }

    def _resolve_candidate_models(
        self,
        requested_model: str,
        payload: dict[str, Any],
        *,
        streaming: bool = False,
    ) -> tuple[list[str], str]:
        caps = self._extract_required_capabilities(payload, streaming=streaming)
        if requested_model == "auto":
            # Full rule + classifier routing is added in Phase 3.
            # Gemma (bulk_eval) models are strictly excluded from auto routing.
            chain = self._registry.get_fallback_chain(
                self._registry.default_model,
                exclude_bulk_eval=True,
                **caps,
            )
            if not chain:
                raise BadRequestError(
                    "No available model supports the requested capabilities.",
                    param="model",
                    code="no_capable_model",
                )
            return chain, "phase1_default"

        model_cfg = self._registry.get_model(requested_model)
        if model_cfg is None:
            raise BadRequestError(
                f"Model '{requested_model}' is not available.",
                param="model",
                code="model_not_found",
            )
        chain = self._registry.get_fallback_chain(
            requested_model,
            exclude_bulk_eval=(model_cfg.role != "bulk_eval"),
            **caps,
        )
        if not chain:
            raise BadRequestError(
                f"Model '{requested_model}' does not support the requested capabilities.",
                param="model",
                code="unsupported_capabilities",
            )
        return chain, "explicit"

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

    def _estimate_total_tokens(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        max_tokens: int | None,
    ) -> int:
        model_cfg = self._registry.models[model_id]
        prompt_tokens = estimate_prompt_tokens(messages)
        requested_out = max_tokens if max_tokens is not None else model_cfg.default_max_tokens
        out_tokens = min(requested_out, model_cfg.max_output_tokens)
        return prompt_tokens + out_tokens

    async def _attempt_chat_once(
        self,
        *,
        provider: LLMProvider,
        model_id: str,
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> ChatResult:
        try:
            async with asyncio.timeout(timeout_seconds):
                return await provider.chat_completion(
                    payload,
                    model=model_id,
                    timeout_seconds=timeout_seconds,
                )
        except TimeoutError as exc:
            raise ProviderError(
                f"Upstream provider '{provider.name}' exceeded per-attempt timeout "
                f"of {timeout_seconds:.1f}s.",
                provider=provider.name,
                status_code=504,
                retryable=True,
                code=f"{provider.name}_timeout",
            ) from exc

    async def handle_chat_completion(
        self,
        *,
        payload: dict[str, Any],
        requested_model: str,
        api_key_hash: str,
        request_id: str,
    ) -> ProxyResponse:
        start = time.monotonic()
        deadline = start + self._total_timeout_seconds
        candidates, route_reason = self._resolve_candidate_models(
            requested_model,
            payload,
            streaming=False,
        )
        messages = list(payload.get("messages") or [])
        max_tokens = payload.get("max_tokens")

        async with self._limits.concurrency_slot(api_key_hash):
            await self._limits.check_rate_limit(api_key_hash)
            estimated_micro = self._estimate_reservation(candidates, messages, max_tokens)
            reservation = await self._limits.reserve_spend(api_key_hash, estimated_micro)

            actual_micro = 0
            try:
                last_error: ProviderError | None = None
                exhausted_retry_afters: list[int] = []
                total_attempts = 0
                slept_429_budget = 0.0

                for idx, model_id in enumerate(candidates):
                    remaining_budget = deadline - time.monotonic()
                    if remaining_budget <= 0:
                        raise ProviderError(
                            "Gateway total request timeout exceeded.",
                            provider="gateway",
                            status_code=504,
                            retryable=True,
                            code="gateway_timeout",
                        )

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

                    if self._model_quota is not None:
                        cooldown_ttl = await self._model_quota.get_cooldown_ttl(model_id)
                        if cooldown_ttl > 0:
                            exhausted_retry_afters.append(cooldown_ttl)
                            logger.info(
                                "model_skipped_cooldown",
                                extra={
                                    "request_id": request_id,
                                    "provider": provider.name,
                                    "model": model_id,
                                    "retry_after_seconds": cooldown_ttl,
                                },
                            )
                            continue

                    quota_reservation = None
                    if self._model_quota is not None:
                        est_tokens = self._estimate_total_tokens(model_id, messages, max_tokens)
                        quota = await self._model_quota.reserve_model_quota(
                            model_id=model_id,
                            limits=model_cfg.limits,
                            estimated_tokens=est_tokens,
                        )
                        if not quota.allowed:
                            exhausted_retry_afters.append(quota.retry_after_seconds)
                            logger.info(
                                "model_skipped_quota_exhausted",
                                extra={
                                    "request_id": request_id,
                                    "provider": provider.name,
                                    "model": model_id,
                                    "reason": quota.reason,
                                    "retry_after_seconds": quota.retry_after_seconds,
                                },
                            )
                            continue
                        quota_reservation = quota.reservation

                    has_other_candidate = idx < (len(candidates) - 1)
                    attempt_timeout = min(self._per_attempt_timeout_seconds, remaining_budget)
                    attempt_payload = _apply_model_defaults(payload, model_id)

                    try:
                        if has_other_candidate:
                            # Fast failover: never sleep on 429/timeout when a fallback exists.
                            result = await self._attempt_chat_once(
                                provider=provider,
                                model_id=model_id,
                                payload=attempt_payload,
                                timeout_seconds=attempt_timeout,
                            )
                            attempts = 1
                        else:
                            # Last candidate: share a single 3s total sleep budget per request.
                            attempts = 0
                            while True:
                                attempts += 1
                                try:
                                    remaining = deadline - time.monotonic()
                                    if remaining <= 0:
                                        raise ProviderError(
                                            "Gateway total request timeout exceeded.",
                                            provider="gateway",
                                            status_code=504,
                                            retryable=True,
                                            code="gateway_timeout",
                                        )
                                    result = await self._attempt_chat_once(
                                        provider=provider,
                                        model_id=model_id,
                                        payload=attempt_payload,
                                        timeout_seconds=min(
                                            self._per_attempt_timeout_seconds,
                                            remaining,
                                        ),
                                    )
                                    break
                                except ProviderError as retry_exc:
                                    if retry_exc.status_code == 429:
                                        if self._model_quota is not None:
                                            await self._model_quota.set_cooldown(
                                                model_id,
                                                retry_exc.retry_after,
                                            )
                                        remaining_sleep = (
                                            _LAST_CANDIDATE_429_SLEEP_CAP_SECONDS
                                            - slept_429_budget
                                        )
                                        wait_s = min(retry_exc.retry_after or 1.0, remaining_sleep)
                                        if (
                                            attempts > self._max_retries_per_provider
                                            or wait_s <= 0
                                            or slept_429_budget
                                            >= _LAST_CANDIDATE_429_SLEEP_CAP_SECONDS
                                        ):
                                            raise
                                        slept_429_budget += wait_s
                                        await asyncio.sleep(wait_s)
                                        continue
                                    raise

                        total_attempts += attempts
                        self._circuit_breakers.record_success(provider.name)
                        if self._model_quota is not None:
                            await self._model_quota.reconcile_tokens(
                                quota_reservation,
                                result.usage.total_tokens,
                            )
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
                                "served_model": result.model,
                                "provider": provider.name,
                                "route_reason": reason,
                                "cache_status": "bypass",
                                "prompt_tokens": result.usage.prompt_tokens,
                                "completion_tokens": result.usage.completion_tokens,
                                "reasoning_tokens": result.usage.reasoning_tokens,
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
                        if exc.status_code == 429:
                            cooldown_s = 5
                            if self._model_quota is not None:
                                cooldown_s = await self._model_quota.set_cooldown(
                                    model_id,
                                    exc.retry_after,
                                )
                            exhausted_retry_afters.append(cooldown_s)
                        if exc.retryable:
                            self._circuit_breakers.record_failure(provider.name)
                        if not exc.retryable and not has_other_candidate:
                            raise
                        log_fn = logger.info if exc.status_code == 429 else logger.warning
                        log_fn(
                            "provider_rate_limited_fallback"
                            if exc.status_code == 429
                            else "provider_attempt_failed",
                            extra={
                                "request_id": request_id,
                                "provider": provider.name,
                                "model": model_id,
                                "status_code": exc.status_code,
                                "retryable": exc.retryable,
                                "retry_after": exc.retry_after,
                            },
                        )
                        continue

                if exhausted_retry_afters and (
                    last_error is None or last_error.status_code == 429
                ):
                    code = "all_models_exhausted" if last_error is None else "rate_limit_exceeded"
                    raise RateLimitError(
                        "All candidate models have exhausted their rate or token quotas.",
                        code=code,
                        retry_after=min(exhausted_retry_afters),
                    )
                if last_error is not None:
                    raise last_error
                raise ServiceUnavailableError(
                    "All configured upstream providers are currently unavailable.",
                    code="all_providers_unavailable",
                )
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
        deadline = start + self._total_timeout_seconds
        candidates, route_reason = self._resolve_candidate_models(
            requested_model,
            payload,
            streaming=True,
        )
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
                exhausted_retry_afters: list[int] = []
                for idx, model_id in enumerate(candidates):
                    if await is_disconnected():
                        logger.info(
                            "client_disconnected_before_upstream",
                            extra={"request_id": request_id},
                        )
                        return

                    remaining_budget = deadline - time.monotonic()
                    if remaining_budget <= 0:
                        raise ProviderError(
                            "Gateway total request timeout exceeded.",
                            provider="gateway",
                            status_code=504,
                            retryable=True,
                            code="gateway_timeout",
                        )

                    model_cfg = self._registry.models[model_id]
                    provider = self._providers.get(model_cfg.provider)
                    if provider is None:
                        continue
                    if not self._circuit_breakers.allow_request(provider.name):
                        continue

                    if self._model_quota is not None:
                        cooldown_ttl = await self._model_quota.get_cooldown_ttl(model_id)
                        if cooldown_ttl > 0:
                            exhausted_retry_afters.append(cooldown_ttl)
                            continue

                    quota_reservation = None
                    if self._model_quota is not None:
                        est_tokens = self._estimate_total_tokens(model_id, messages, max_tokens)
                        quota = await self._model_quota.reserve_model_quota(
                            model_id=model_id,
                            limits=model_cfg.limits,
                            estimated_tokens=est_tokens,
                        )
                        if not quota.allowed:
                            exhausted_retry_afters.append(quota.retry_after_seconds)
                            logger.info(
                                "model_skipped_quota_exhausted",
                                extra={
                                    "request_id": request_id,
                                    "provider": provider.name,
                                    "model": model_id,
                                    "reason": quota.reason,
                                    "retry_after_seconds": quota.retry_after_seconds,
                                },
                            )
                            continue
                        quota_reservation = quota.reservation

                    attempt_payload = _apply_model_defaults(payload, model_id)
                    attempt_timeout = min(self._per_attempt_timeout_seconds, remaining_budget)

                    try:
                        upstream = provider.stream_chat_completion(
                            attempt_payload,
                            model=model_id,
                            timeout_seconds=attempt_timeout,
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

                        if self._model_quota is not None:
                            await self._model_quota.reconcile_tokens(
                                quota_reservation,
                                last_usage.total_tokens,
                            )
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
                        if exc.status_code == 429 and self._model_quota is not None:
                            cooldown_s = await self._model_quota.set_cooldown(
                                model_id,
                                exc.retry_after,
                            )
                            exhausted_retry_afters.append(cooldown_s)
                        if exc.retryable:
                            self._circuit_breakers.record_failure(provider.name)
                        log_fn = logger.info if exc.status_code == 429 else logger.warning
                        log_fn(
                            "stream_provider_rate_limited_fallback"
                            if exc.status_code == 429
                            else "stream_provider_failed_before_first_token",
                            extra={
                                "request_id": request_id,
                                "provider": provider.name,
                                "model": model_id,
                                "status_code": exc.status_code,
                                "retry_after": exc.retry_after,
                            },
                        )
                        continue

                if exhausted_retry_afters and (
                    last_error is None or last_error.status_code == 429
                ):
                    code = "all_models_exhausted" if last_error is None else "rate_limit_exceeded"
                    raise RateLimitError(
                        "All candidate models have exhausted their rate or token quotas.",
                        code=code,
                        retry_after=min(exhausted_retry_afters),
                    )
                if last_error is not None:
                    raise last_error
                raise ServiceUnavailableError(
                    "All configured upstream providers are currently unavailable.",
                    code="all_providers_unavailable",
                )
            finally:
                await self._limits.reconcile_spend(reservation, actual_micro)


# Re-export for backwards compatibility with any unit tests importing execute_with_retry
__all__ = ["GatewayService", "ProxyResponse", "StreamContext", "execute_with_retry"]
