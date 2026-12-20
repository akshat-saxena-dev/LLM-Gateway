"""Core gateway orchestration with Phase 2 exact + semantic caching."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from gateway.cache.base import (
    CacheLookupKey,
    ExactCacheBackend,
    SemanticCacheBackend,
    build_namespace_hash,
    build_prompt_hash,
)
from gateway.cache.eligibility import check_cache_eligibility
from gateway.core.config import ModelsRegistry
from gateway.core.errors import (
    BadRequestError,
    ProviderError,
    RateLimitError,
    ServiceUnavailableError,
)
from gateway.core.pii import detect_pii_or_secret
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
_CACHE_PARAM_KEYS = ("temperature", "top_p", "max_tokens", "stop", "seed")


@dataclass(slots=True)
class ProxyResponse:
    result: ChatResult
    provider: str
    attempts: int
    cost_usd: float
    latency_ms: int
    route_reason: str
    cache_status: str = "bypass"
    embedding_tokens: int = 0
    cache_similarity: float | None = None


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


def _result_from_cached_dict(data: dict[str, Any]) -> ChatResult:
    raw_usage = data.get("usage") or {}
    details = raw_usage.get("completion_tokens_details") or {}
    return ChatResult(
        response_id=str(data.get("id") or "chatcmpl-cached"),
        model=str(data.get("model") or "cached"),
        created=int(data.get("created") or 0),
        choices=list(data.get("choices") or []),
        usage=NormalizedUsage(
            prompt_tokens=int(raw_usage.get("prompt_tokens") or 0),
            completion_tokens=int(raw_usage.get("completion_tokens") or 0),
            total_tokens=int(raw_usage.get("total_tokens") or 0),
            reasoning_tokens=int(details.get("reasoning_tokens") or 0),
        ),
    )


def _extract_completion_text(result: ChatResult) -> tuple[str, bool]:
    """Return (assistant_text, is_complete) for cache admission gating."""
    if not result.choices:
        return "", False
    choice = result.choices[0]
    finish_reason = choice.get("finish_reason")
    if finish_reason not in ("stop", "end_turn"):
        return "", False
    message = choice.get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        return "", False
    return content, True


class GatewayService:
    """Executes auth-validated chat completion requests with limits, caching, and fallback."""

    def __init__(
        self,
        *,
        registry: ModelsRegistry,
        providers: dict[str, LLMProvider],
        limits: LimitsService,
        circuit_breakers: CircuitBreakerRegistry,
        model_quota: ModelQuotaLimiter | None = None,
        exact_cache: ExactCacheBackend | None = None,
        semantic_cache: SemanticCacheBackend | None = None,
        semantic_lookup_mode: str = "race",
        embedding_price_per_1m_usd: float = 0.15,
        per_attempt_timeout_seconds: float = 12.0,
        total_timeout_seconds: float = 30.0,
        max_retries_per_provider: int = 2,
    ) -> None:
        self._registry = registry
        self._providers = providers
        self._limits = limits
        self._circuit_breakers = circuit_breakers
        self._model_quota = model_quota
        self._exact_cache = exact_cache
        self._semantic_cache = semantic_cache
        self._semantic_lookup_mode = semantic_lookup_mode
        self._embedding_price_per_1m_usd = embedding_price_per_1m_usd
        self._per_attempt_timeout_seconds = per_attempt_timeout_seconds
        self._total_timeout_seconds = total_timeout_seconds
        self._max_retries_per_provider = max_retries_per_provider
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._cache_write_sem = asyncio.Semaphore(8)
        self._max_pending_cache_writes = 64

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

    def _build_cache_key(
        self,
        *,
        api_key_hash: str,
        requested_model: str,
        payload: dict[str, Any],
        system_prompt: str,
        user_prompt: str,
    ) -> CacheLookupKey:
        params = {k: payload[k] for k in _CACHE_PARAM_KEYS if k in payload}
        embed_version = self._registry.embedding.version
        ns = build_namespace_hash(
            api_key_hash=api_key_hash,
            system_prompt=system_prompt,
            requested_model=requested_model,
            generation_params=params,
            response_format=payload.get("response_format"),
            embedding_model_version=embed_version,
        )
        return CacheLookupKey(
            namespace_hash=ns,
            prompt_hash=build_prompt_hash(user_prompt),
            prompt_text=user_prompt,
            api_key_hash=api_key_hash,
            requested_model=requested_model,
            embedding_model_version=embed_version,
        )

    def _embedding_cost_usd(self, tokens: int) -> float:
        return (max(0, tokens) / 1_000_000.0) * self._embedding_price_per_1m_usd

    def _estimate_reservation(
        self,
        candidates: list[str],
        messages: list[dict[str, Any]],
        max_tokens: int | None,
    ) -> int:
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

    async def drain_background_tasks(self, timeout_seconds: float = 2.0) -> None:
        """Await or cancel pending background cache writes on shutdown."""
        if not self._background_tasks:
            return
        tasks = list(self._background_tasks)
        _done, pending = await asyncio.wait(tasks, timeout=timeout_seconds)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _schedule_cache_writes(
        self,
        key: CacheLookupKey,
        response_json: dict[str, Any],
        *,
        served_model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        """Write to Redis exact cache and Neon semantic cache off the response path."""
        if self._exact_cache is None and self._semantic_cache is None:
            return
        if len(self._background_tasks) >= self._max_pending_cache_writes:
            logger.warning("cache_write_queue_full_dropped")
            return

        async def _write_both() -> None:
            async with self._cache_write_sem:
                if self._exact_cache is not None:
                    try:
                        await self._exact_cache.set(key, response_json)
                    except Exception:
                        logger.warning("exact_cache_bg_write_failed", exc_info=True)
                if self._semantic_cache is not None:
                    try:
                        await self._semantic_cache.store(
                            key,
                            response_json,
                            served_model=served_model,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                        )
                    except Exception:
                        logger.warning("semantic_cache_bg_write_failed", exc_info=True)

        task = asyncio.create_task(_write_both())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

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
        x_cache_header: str | None = None,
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

        # Auth (in route dep), concurrency, rate limit, and spend cap ALWAYS run even on cache hit.
        async with self._limits.concurrency_slot(api_key_hash):
            await self._limits.check_rate_limit(api_key_hash)
            estimated_micro = self._estimate_reservation(candidates, messages, max_tokens)
            reservation = await self._limits.reserve_spend(api_key_hash, estimated_micro)

            actual_micro = 0
            lock_token: str | None = None
            cache_key: CacheLookupKey | None = None
            cache_status = "bypass"
            embed_tokens_spent = 0

            try:
                # --- Phase 2: Cache eligibility & lookups (fail-open) ---
                if self._exact_cache is not None or self._semantic_cache is not None:
                    elig = check_cache_eligibility(
                        payload,
                        x_cache_header=x_cache_header,
                        stream=False,
                    )
                    if elig.eligible:
                        cache_key = self._build_cache_key(
                            api_key_hash=api_key_hash,
                            requested_model=requested_model,
                            payload=payload,
                            system_prompt=elig.system_prompt,
                            user_prompt=elig.user_prompt,
                        )
                        cache_status = "miss"

                        if self._exact_cache is not None:
                            cached = await self._exact_cache.get(cache_key)
                            if cached is not None:
                                res = _result_from_cached_dict(cached)
                                latency_ms = int((time.monotonic() - start) * 1000)
                                logger.info(
                                    "chat_cache_exact_hit",
                                    extra={
                                        "request_id": request_id,
                                        "api_key_hash": api_key_hash[:12],
                                        "requested_model": requested_model,
                                        "served_model": res.model,
                                        "cache_status": "exact_hit",
                                        "cost_usd": 0.0,
                                        "latency_ms": latency_ms,
                                    },
                                )
                                return ProxyResponse(
                                    result=res,
                                    provider="cache",
                                    attempts=0,
                                    cost_usd=0.0,
                                    latency_ms=latency_ms,
                                    route_reason="cache",
                                    cache_status="exact_hit",
                                )

                        # Single-flight lock on exact miss to prevent cache stampedes
                        if self._exact_cache is not None:
                            lock_token = await self._exact_cache.acquire_lock(cache_key)
                            if lock_token is None:
                                await asyncio.sleep(random.uniform(0.05, 0.12))
                                retry_cached = await self._exact_cache.get(cache_key)
                                if retry_cached is not None:
                                    res = _result_from_cached_dict(retry_cached)
                                    latency_ms = int((time.monotonic() - start) * 1000)
                                    return ProxyResponse(
                                        result=res,
                                        provider="cache",
                                        attempts=0,
                                        cost_usd=0.0,
                                        latency_ms=latency_ms,
                                        route_reason="cache",
                                        cache_status="exact_hit",
                                    )

                async def _run_upstream_chain() -> tuple[ChatResult, str, int, float, str, Any]:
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
                        succeeded = False

                        try:
                            if has_other_candidate:
                                result = await self._attempt_chat_once(
                                    provider=provider,
                                    model_id=model_id,
                                    payload=attempt_payload,
                                    timeout_seconds=attempt_timeout,
                                )
                                attempts = 1
                            else:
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
                                            wait_s = min(
                                                retry_exc.retry_after or 1.0,
                                                remaining_sleep,
                                            )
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

                            succeeded = True
                            total_attempts += attempts
                            self._circuit_breakers.record_success(provider.name)
                            if self._model_quota is not None:
                                await self._model_quota.reconcile_tokens(
                                    quota_reservation,
                                    result.usage.total_tokens,
                                )
                            llm_cost = calculate_cost_usd(
                                model_cfg,
                                result.usage.prompt_tokens,
                                result.usage.completion_tokens,
                            )
                            reason = route_reason if idx == 0 else "fallback"
                            return result, provider.name, total_attempts, llm_cost, reason, model_id
                        except asyncio.CancelledError:
                            if not succeeded and self._model_quota is not None:
                                await self._model_quota.reconcile_tokens(quota_reservation, 0)
                            raise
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
                        code = (
                            "all_models_exhausted" if last_error is None else "rate_limit_exceeded"
                        )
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

                # --- Semantic lookup: `wait` mode vs `race` (concurrent) mode ---
                if (
                    cache_key is not None
                    and self._semantic_cache is not None
                    and self._semantic_lookup_mode == "wait"
                ):
                    sem_hit, embed_tokens_spent = await self._semantic_cache.lookup(cache_key)
                    if sem_hit is not None:
                        res = _result_from_cached_dict(sem_hit.response_json)
                        embed_cost = self._embedding_cost_usd(embed_tokens_spent)
                        actual_micro = usd_to_micro_usd(embed_cost)
                        latency_ms = int((time.monotonic() - start) * 1000)
                        logger.info(
                            "chat_cache_semantic_hit",
                            extra={
                                "request_id": request_id,
                                "api_key_hash": api_key_hash[:12],
                                "requested_model": requested_model,
                                "served_model": sem_hit.served_model,
                                "cache_status": "semantic_hit",
                                "semantic_lookup_mode": "wait",
                                "similarity": round(sem_hit.similarity, 4),
                                "embedding_tokens": embed_tokens_spent,
                                "cost_usd": round(embed_cost, 8),
                                "latency_ms": latency_ms,
                            },
                        )
                        return ProxyResponse(
                            result=res,
                            provider="cache",
                            attempts=0,
                            cost_usd=embed_cost,
                            latency_ms=latency_ms,
                            route_reason="cache",
                            cache_status="semantic_hit",
                            embedding_tokens=embed_tokens_spent,
                            cache_similarity=sem_hit.similarity,
                        )
                    (
                        result,
                        provider_name,
                        total_attempts,
                        llm_cost,
                        reason,
                        _m_id,
                    ) = await _run_upstream_chain()
                elif cache_key is not None and self._semantic_cache is not None:
                    sem_task = asyncio.create_task(self._semantic_cache.lookup(cache_key))
                    up_task = asyncio.create_task(_run_upstream_chain())
                    done, pending = await asyncio.wait(
                        {sem_task, up_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )

                    if sem_task in done:
                        sem_hit = None
                        try:
                            sem_hit, embed_tokens_spent = sem_task.result()
                        except Exception:
                            sem_hit, embed_tokens_spent = None, 0

                        if sem_hit is not None:
                            # Semantic hit arrived BEFORE upstream finished: cancel upstream!
                            if not up_task.done():
                                up_task.cancel()
                                try:
                                    await up_task
                                except (asyncio.CancelledError, Exception):
                                    pass
                            res = _result_from_cached_dict(sem_hit.response_json)
                            embed_cost = self._embedding_cost_usd(embed_tokens_spent)
                            actual_micro = usd_to_micro_usd(embed_cost)
                            latency_ms = int((time.monotonic() - start) * 1000)
                            logger.info(
                                "chat_cache_semantic_hit",
                                extra={
                                    "request_id": request_id,
                                    "api_key_hash": api_key_hash[:12],
                                    "requested_model": requested_model,
                                    "served_model": sem_hit.served_model,
                                    "cache_status": "semantic_hit",
                                    "semantic_lookup_mode": "race",
                                    "similarity": round(sem_hit.similarity, 4),
                                    "embedding_tokens": embed_tokens_spent,
                                    "cost_usd": round(embed_cost, 8),
                                    "latency_ms": latency_ms,
                                },
                            )
                            return ProxyResponse(
                                result=res,
                                provider="cache",
                                attempts=0,
                                cost_usd=embed_cost,
                                latency_ms=latency_ms,
                                route_reason="cache",
                                cache_status="semantic_hit",
                                embedding_tokens=embed_tokens_spent,
                                cache_similarity=sem_hit.similarity,
                            )

                        # Semantic miss/timeout/rejected -> await upstream completion
                        (
                            result,
                            provider_name,
                            total_attempts,
                            llm_cost,
                            reason,
                            _m_id,
                        ) = await up_task
                    else:
                        # Upstream won -> cancel semantic lookup immediately
                        if not sem_task.done():
                            sem_task.cancel()
                            try:
                                await sem_task
                            except (asyncio.CancelledError, Exception):
                                pass
                        (
                            result,
                            provider_name,
                            total_attempts,
                            llm_cost,
                            reason,
                            _m_id,
                        ) = up_task.result()
                else:
                    (
                        result,
                        provider_name,
                        total_attempts,
                        llm_cost,
                        reason,
                        _m_id,
                    ) = await _run_upstream_chain()

                cost_usd = llm_cost + self._embedding_cost_usd(embed_tokens_spent)
                actual_micro = usd_to_micro_usd(cost_usd)
                latency_ms = int((time.monotonic() - start) * 1000)

                if cache_key is not None:
                    completion_text, is_complete = _extract_completion_text(result)
                    if (
                        is_complete
                        and detect_pii_or_secret(cache_key.prompt_text) is None
                        and detect_pii_or_secret(completion_text) is None
                    ):
                        resp_dict = result.to_openai_dict()
                        self._schedule_cache_writes(
                            cache_key,
                            resp_dict,
                            served_model=result.model,
                            prompt_tokens=result.usage.prompt_tokens,
                            completion_tokens=result.usage.completion_tokens,
                        )

                logger.info(
                    "chat_completion_succeeded",
                    extra={
                        "request_id": request_id,
                        "api_key_hash": api_key_hash[:12],
                        "requested_model": requested_model,
                        "served_model": result.model,
                        "provider": provider_name,
                        "route_reason": reason,
                        "cache_status": cache_status,
                        "semantic_lookup_mode": self._semantic_lookup_mode,
                        "prompt_tokens": result.usage.prompt_tokens,
                        "completion_tokens": result.usage.completion_tokens,
                        "reasoning_tokens": result.usage.reasoning_tokens,
                        "embedding_tokens": embed_tokens_spent,
                        "cost_usd": round(cost_usd, 8),
                        "latency_ms": latency_ms,
                        "attempts": total_attempts,
                    },
                )
                return ProxyResponse(
                    result=result,
                    provider=provider_name,
                    attempts=total_attempts,
                    cost_usd=cost_usd,
                    latency_ms=latency_ms,
                    route_reason=reason,
                    cache_status=cache_status,
                    embedding_tokens=embed_tokens_spent,
                )
            finally:
                if (
                    lock_token is not None
                    and cache_key is not None
                    and self._exact_cache is not None
                ):
                    await self._exact_cache.release_lock(cache_key, lock_token)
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
        # Stream requests bypass the cache and report X-Cache-Status: bypass.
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


__all__ = ["GatewayService", "ProxyResponse", "StreamContext", "execute_with_retry"]
