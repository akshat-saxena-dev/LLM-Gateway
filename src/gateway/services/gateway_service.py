"""Core gateway orchestration with Phase 2 caching and Phase 3 routing."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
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
    GatewayError,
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
from gateway.router.base import FilterReason, RouteDecision, Router, RouteStrategy
from gateway.router.features import extract_route_features, extract_user_text_for_classifier
from gateway.router.rule_router import RuleRouter
from gateway.services.circuit_breaker import CircuitBreakerRegistry
from gateway.services.limits_service import LimitsService
from gateway.services.model_quota import ModelQuotaLimiter
from gateway.services.usage_service import UsageRecord, UsageService

logger = logging.getLogger(__name__)

_LAST_CANDIDATE_429_SLEEP_CAP_SECONDS = 3.0
_CACHE_PARAM_KEYS = ("temperature", "top_p", "max_tokens", "stop", "seed")
_QUOTA_FILTER_REASONS = frozenset(
    {
        FilterReason.QUOTA_RPM,
        FilterReason.QUOTA_RPD,
        FilterReason.QUOTA_TPM,
        FilterReason.QUOTA_TPD,
        FilterReason.COOLDOWN_ACTIVE,
    }
)


@dataclass(slots=True)
class ProxyResponse:
    result: ChatResult
    provider: str
    attempts: int
    cost_usd: float
    latency_ms: int
    route_reason: str
    route_strategy: str = "explicit"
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


def _is_empty_content(result: ChatResult) -> bool:
    """Return True when a provider returned empty content (triggers escalation).

    finish_reason='length' is explicitly NOT treated as an escalation trigger.
    """
    if not result.choices:
        return True
    choice = result.choices[0]
    if choice.get("finish_reason") == "length":
        return False
    message = choice.get("message") or {}
    if message.get("tool_calls"):
        return False
    content = message.get("content")
    return not (isinstance(content, str) and content.strip())


def _no_survivors_error(decision: RouteDecision) -> GatewayError:
    """Build a clean OpenAI-format error containing only model IDs and reason codes."""
    summary = ", ".join(f"{f.model_id}:{f.reason.value}" for f in decision.filtered_out)
    all_quota = bool(decision.filtered_out) and all(
        f.reason in _QUOTA_FILTER_REASONS for f in decision.filtered_out
    )
    if all_quota:
        return RateLimitError(
            f"No models available after quota filtering ({summary}).",
            code="all_models_exhausted",
            retry_after=10,
        )
    return ServiceUnavailableError(
        f"No eligible models survived routing filters ({summary}).",
        code="no_eligible_models",
    )


class GatewayService:
    """Executes auth-validated chat requests with limits, caching, routing, and fallback."""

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
        router: Router | None = None,
        usage_service: UsageService | None = None,
        escalation_flash_daily_cap: int = 10,
        max_total_attempts: int = 3,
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
        self._router: Router = router or RuleRouter(
            registry,
            circuit_breakers=circuit_breakers,
            max_attempts=max_total_attempts,
        )
        self._usage_service = usage_service
        self._escalation_flash_daily_cap = escalation_flash_daily_cap
        self._max_total_attempts = max_total_attempts
        self._per_attempt_timeout_seconds = per_attempt_timeout_seconds
        self._total_timeout_seconds = total_timeout_seconds
        self._max_retries_per_provider = max_retries_per_provider
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._cache_write_sem = asyncio.Semaphore(8)
        self._max_pending_cache_writes = 64

    def _emit_usage(
        self,
        *,
        request_id: str,
        api_key_hash: str,
        requested_model: str,
        served_model: str | None,
        provider: str | None,
        route_strategy: str | None,
        route_reason: str | None,
        route_tier: str | None,
        cache_status: str,
        similarity: float | None,
        fallback_used: bool,
        attempts: int,
        status_code: int,
        latency_ms: int,
        ttft_ms: int | None,
        prompt_tokens: int,
        completion_tokens: int,
        embedding_tokens: int,
        tokens_estimated: bool,
        cost_usd: float,
        error_type: str | None,
    ) -> None:
        if self._usage_service is None:
            return
        self._usage_service.enqueue(
            UsageRecord(
                request_id=request_id,
                api_key_hash=api_key_hash[:16],
                timestamp=datetime.now(tz=UTC).isoformat(),
                requested_model=requested_model,
                served_model=served_model,
                provider=provider,
                route_strategy=route_strategy,
                route_reason=route_reason,
                route_tier=route_tier,
                cache_status=cache_status,
                similarity=similarity,
                fallback_used=fallback_used,
                attempts=attempts,
                status_code=status_code,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                embedding_tokens=embedding_tokens,
                tokens_estimated=tokens_estimated,
                cost_usd=cost_usd,
                error_type=error_type,
            )
        )

    async def route_request(
        self,
        *,
        payload: dict[str, Any],
        requested_model: str,
        api_key_hash: str,
        request_id: str,
        streaming: bool = False,
    ) -> RouteDecision:
        """Compute RouteDecision with one pipelined Redis headroom read for auto."""
        if requested_model != "auto" and self._registry.get_model(requested_model) is None:
            raise BadRequestError(
                f"Model '{requested_model}' is not available.",
                param="model",
                code="model_not_found",
            )

        route_req = extract_route_features(
            {**payload, "stream": streaming},
            requested_model=requested_model,
        )
        headroom: dict[str, dict[str, int]] | None = None
        redis_io_us = 0
        user_text: str | None = None

        if requested_model == "auto":
            user_text = extract_user_text_for_classifier(payload)
            if self._model_quota is not None:
                t_io = time.perf_counter_ns()
                headroom = await self._model_quota.read_headroom_snapshot(
                    list(self._registry.enabled_models().keys())
                )
                redis_io_us = (time.perf_counter_ns() - t_io) // 1000

        decision = self._router.route(route_req, text=user_text, headroom=headroom)
        decision.redis_io_time_us = redis_io_us

        if requested_model != "auto" and not decision.candidate_chain:
            raise BadRequestError(
                f"Model '{requested_model}' does not support the requested capabilities.",
                param="model",
                code="unsupported_capabilities",
            )

        logger.info(
            "route_decision",
            extra={
                "request_id": request_id,
                "api_key_hash": api_key_hash[:12],
                "strategy": decision.strategy.value,
                "reason": decision.reason.value,
                "tier": decision.tier.value if decision.tier else None,
                "estimated_prompt_tokens": route_req.estimated_prompt_tokens,
                "turn_count": route_req.turn_count,
                "has_system_prompt": route_req.has_system_prompt,
                "has_code": route_req.has_code,
                "has_math": route_req.has_math,
                "requires_json": route_req.requires_json,
                "requires_tools": route_req.requires_tools,
                "requires_vision": route_req.requires_vision,
                "candidates": decision.candidate_chain,
                "filtered_out": [
                    {"model": f.model_id, "reason": f.reason.value}
                    for f in decision.filtered_out
                ],
                "chosen_model": decision.chosen_model,
                "routing_time_us": decision.routing_time_us,
                "redis_io_time_us": decision.redis_io_time_us,
            },
        )
        return decision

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
        if not candidates:
            return 0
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
        decision = await self.route_request(
            payload=payload,
            requested_model=requested_model,
            api_key_hash=api_key_hash,
            request_id=request_id,
            streaming=False,
        )
        candidates = list(decision.candidate_chain)
        messages = list(payload.get("messages") or [])
        max_tokens = payload.get("max_tokens")
        strat_str = decision.strategy.value
        reason_str = decision.reason.value

        # Auth (route dep), concurrency, rate limit, and spend cap ALWAYS run even on cache hit.
        usage_emitted = False
        usage_ctx: dict[str, Any] = {
            "served_model": None,
            "provider": None,
            "cache_status": "error",
            "similarity": None,
            "fallback_used": False,
            "attempts": 0,
            "status_code": 500,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "embedding_tokens": 0,
            "tokens_estimated": False,
            "cost_usd": 0.0,
            "error_type": None,
        }
        try:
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
                    # --- Cache check runs BEFORE returning no-survivors error ---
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
                                            "route_strategy": strat_str,
                                            "route_reason": reason_str,
                                            "cache_status": "exact_hit",
                                            "cost_usd": 0.0,
                                            "latency_ms": latency_ms,
                                        },
                                    )
                                    usage_ctx.update(
                                        served_model=res.model,
                                        provider="cache",
                                        cache_status="exact_hit",
                                        attempts=0,
                                        status_code=200,
                                        cost_usd=0.0,
                                    )
                                    return ProxyResponse(
                                        result=res,
                                        provider="cache",
                                        attempts=0,
                                        cost_usd=0.0,
                                        latency_ms=latency_ms,
                                        route_reason=reason_str,
                                        route_strategy=strat_str,
                                        cache_status="exact_hit",
                                    )

                            if not candidates and self._semantic_cache is not None:
                                # No survivors: check semantic cache before returning 503/429
                                sem_hit, embed_tokens_spent = await self._semantic_cache.lookup(
                                    cache_key
                                )
                                if sem_hit is not None:
                                    res = _result_from_cached_dict(sem_hit.response_json)
                                    embed_cost = self._embedding_cost_usd(embed_tokens_spent)
                                    actual_micro = usd_to_micro_usd(embed_cost)
                                    latency_ms = int((time.monotonic() - start) * 1000)
                                    usage_ctx.update(
                                        served_model=sem_hit.served_model,
                                        provider="cache",
                                        cache_status="semantic_hit",
                                        similarity=sem_hit.similarity,
                                        attempts=0,
                                        status_code=200,
                                        embedding_tokens=embed_tokens_spent,
                                        cost_usd=embed_cost,
                                    )
                                    return ProxyResponse(
                                        result=res,
                                        provider="cache",
                                        attempts=0,
                                        cost_usd=embed_cost,
                                        latency_ms=latency_ms,
                                        route_reason=reason_str,
                                        route_strategy=strat_str,
                                        cache_status="semantic_hit",
                                        embedding_tokens=embed_tokens_spent,
                                        cache_similarity=sem_hit.similarity,
                                    )

                            if candidates and self._exact_cache is not None:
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
                                            route_reason=reason_str,
                                            route_strategy=strat_str,
                                            cache_status="exact_hit",
                                        )

                    if not candidates:
                        raise _no_survivors_error(decision)

                    async def _run_upstream_chain() -> tuple[ChatResult, str, int, float, bool]:
                        last_error: ProviderError | None = None
                        exhausted_retry_afters: list[int] = []
                        total_attempts = 0
                        slept_429_budget = 0.0

                        # Build effective queue: candidate_chain, plus escalation tail if absent
                        queue = list(candidates)
                        if decision.strategy != RouteStrategy.EXPLICIT:
                            for esc in decision.escalation_plan:
                                if esc not in queue:
                                    queue.append(esc)

                        for idx, model_id in enumerate(queue):
                            if total_attempts >= self._max_total_attempts:
                                break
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

                            # Amendment 1 & 2: Atomic shared daily cap for Gemini 3.x Flash
                            # escalation (applies to auto AND explicit-model fallback, idx > 0).
                            # If denied, skip without counting an attempt!
                            if (
                                model_cfg.escalation_only
                                and (decision.strategy != RouteStrategy.EXPLICIT or idx > 0)
                                and self._model_quota is not None
                            ):
                                esc_ok = await self._model_quota.reserve_escalation_slot(
                                    self._escalation_flash_daily_cap
                                )
                                if not esc_ok:
                                    logger.info(
                                        "escalation_cap_denied_skip",
                                        extra={"request_id": request_id, "model": model_id},
                                    )
                                    continue

                            quota_reservation = None
                            if self._model_quota is not None:
                                est_tokens = self._estimate_total_tokens(
                                    model_id, messages, max_tokens
                                )
                                quota = await self._model_quota.reserve_model_quota(
                                    model_id=model_id,
                                    limits=model_cfg.limits,
                                    estimated_tokens=est_tokens,
                                )
                                if not quota.allowed:
                                    exhausted_retry_afters.append(quota.retry_after_seconds)
                                    continue
                                quota_reservation = quota.reservation

                            has_other_candidate = idx < (len(queue) - 1) and (
                                total_attempts + 1 < self._max_total_attempts
                            )
                            attempt_timeout = min(
                                self._per_attempt_timeout_seconds, remaining_budget
                            )
                            attempt_payload = _apply_model_defaults(payload, model_id)
                            succeeded = False
                            fallback_used = idx > 0

                            try:
                                if has_other_candidate:
                                    total_attempts += 1
                                    result = await self._attempt_chat_once(
                                        provider=provider,
                                        model_id=model_id,
                                        payload=attempt_payload,
                                        timeout_seconds=attempt_timeout,
                                    )
                                else:
                                    while True:
                                        if total_attempts >= self._max_total_attempts:
                                            if last_error is not None:
                                                raise last_error
                                            break
                                        total_attempts += 1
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
                                            last_error = retry_exc
                                            if retry_exc.status_code == 429:
                                                if self._model_quota is not None:
                                                    await self._model_quota.set_cooldown(
                                                        model_id,
                                                        retry_exc.retry_after,
                                                    )
                                                rem_sleep = (
                                                    _LAST_CANDIDATE_429_SLEEP_CAP_SECONDS
                                                    - slept_429_budget
                                                )
                                                wait_s = min(
                                                    retry_exc.retry_after or 1.0,
                                                    rem_sleep,
                                                )
                                                if (
                                                    total_attempts >= self._max_total_attempts
                                                    or wait_s <= 0
                                                    or slept_429_budget
                                                    >= _LAST_CANDIDATE_429_SLEEP_CAP_SECONDS
                                                ):
                                                    raise
                                                slept_429_budget += wait_s
                                                await asyncio.sleep(wait_s)
                                                continue
                                            raise

                                if _is_empty_content(result) and has_other_candidate:
                                    # Escalate on empty content (never on finish_reason='length')
                                    if self._model_quota is not None:
                                        await self._model_quota.reconcile_tokens(
                                            quota_reservation,
                                            result.usage.total_tokens,
                                        )
                                    logger.info(
                                        "empty_content_escalate",
                                        extra={"request_id": request_id, "model": model_id},
                                    )
                                    continue

                                succeeded = True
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
                                return (
                                    result,
                                    provider.name,
                                    total_attempts,
                                    llm_cost,
                                    fallback_used,
                                )
                            except asyncio.CancelledError:
                                if not succeeded and self._model_quota is not None:
                                    await self._model_quota.reconcile_tokens(quota_reservation, 0)
                                raise
                            except ProviderError as exc:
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
                                continue

                        if exhausted_retry_afters and (
                            last_error is None or last_error.status_code == 429
                        ):
                            code = (
                                "all_models_exhausted"
                                if last_error is None
                                else "rate_limit_exceeded"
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

                    # --- Semantic lookup: `wait` vs `race` mode ---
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
                                    "route_strategy": strat_str,
                                    "route_reason": reason_str,
                                    "cache_status": "semantic_hit",
                                    "semantic_lookup_mode": "wait",
                                    "similarity": round(sem_hit.similarity, 4),
                                    "embedding_tokens": embed_tokens_spent,
                                    "cost_usd": round(embed_cost, 8),
                                    "latency_ms": latency_ms,
                                },
                            )
                            usage_ctx.update(
                                served_model=sem_hit.served_model,
                                provider="cache",
                                cache_status="semantic_hit",
                                similarity=sem_hit.similarity,
                                embedding_tokens=embed_tokens_spent,
                                cost_usd=embed_cost,
                                status_code=200,
                            )
                            return ProxyResponse(
                                result=res,
                                provider="cache",
                                attempts=0,
                                cost_usd=embed_cost,
                                latency_ms=latency_ms,
                                route_reason=reason_str,
                                route_strategy=strat_str,
                                cache_status="semantic_hit",
                                embedding_tokens=embed_tokens_spent,
                                cache_similarity=sem_hit.similarity,
                            )
                        result, provider_name, total_attempts, llm_cost, fb_used = (
                            await _run_upstream_chain()
                        )
                    elif cache_key is not None and self._semantic_cache is not None:
                        sem_task = asyncio.create_task(self._semantic_cache.lookup(cache_key))
                        up_task = asyncio.create_task(_run_upstream_chain())
                        done, _pending = await asyncio.wait(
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
                                        "route_strategy": strat_str,
                                        "route_reason": reason_str,
                                        "cache_status": "semantic_hit",
                                        "semantic_lookup_mode": "race",
                                        "similarity": round(sem_hit.similarity, 4),
                                        "embedding_tokens": embed_tokens_spent,
                                        "cost_usd": round(embed_cost, 8),
                                        "latency_ms": latency_ms,
                                    },
                                )
                                usage_ctx.update(
                                    served_model=sem_hit.served_model,
                                    provider="cache",
                                    cache_status="semantic_hit",
                                    similarity=sem_hit.similarity,
                                    embedding_tokens=embed_tokens_spent,
                                    cost_usd=embed_cost,
                                    status_code=200,
                                )
                                return ProxyResponse(
                                    result=res,
                                    provider="cache",
                                    attempts=0,
                                    cost_usd=embed_cost,
                                    latency_ms=latency_ms,
                                    route_reason=reason_str,
                                    route_strategy=strat_str,
                                    cache_status="semantic_hit",
                                    embedding_tokens=embed_tokens_spent,
                                    cache_similarity=sem_hit.similarity,
                                )
                            result, provider_name, total_attempts, llm_cost, fb_used = await up_task
                        else:
                            if not sem_task.done():
                                sem_task.cancel()
                                try:
                                    await sem_task
                                except (asyncio.CancelledError, Exception):
                                    pass
                            result, provider_name, total_attempts, llm_cost, fb_used = (
                                up_task.result()
                            )
                    else:
                        result, provider_name, total_attempts, llm_cost, fb_used = (
                            await _run_upstream_chain()
                        )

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

                    resp_reason = (
                        "fallback"
                        if fb_used and decision.strategy == RouteStrategy.EXPLICIT
                        else reason_str
                    )
                    logger.info(
                        "chat_completion_succeeded",
                        extra={
                            "request_id": request_id,
                            "api_key_hash": api_key_hash[:12],
                            "requested_model": requested_model,
                            "served_model": result.model,
                            "provider": provider_name,
                            "route_strategy": strat_str,
                            "route_reason": resp_reason,
                            "fallback_used": fb_used,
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
                    usage_ctx.update(
                        served_model=result.model,
                        provider=provider_name,
                        cache_status=cache_status,
                        fallback_used=fb_used,
                        attempts=total_attempts,
                        status_code=200,
                        prompt_tokens=result.usage.prompt_tokens,
                        completion_tokens=result.usage.completion_tokens,
                        embedding_tokens=embed_tokens_spent,
                        cost_usd=cost_usd,
                    )
                    return ProxyResponse(
                        result=result,
                        provider=provider_name,
                        attempts=total_attempts,
                        cost_usd=cost_usd,
                        latency_ms=latency_ms,
                        route_reason=resp_reason,
                        route_strategy=strat_str,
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

        except GatewayError as exc:
            usage_ctx["status_code"] = exc.status_code
            usage_ctx["error_type"] = type(exc).__name__
            raise
        except Exception as exc:
            usage_ctx["status_code"] = 500
            usage_ctx["error_type"] = type(exc).__name__
            raise
        finally:
            if not usage_emitted:
                usage_emitted = True
                self._emit_usage(
                    request_id=request_id,
                    api_key_hash=api_key_hash,
                    requested_model=requested_model,
                    served_model=usage_ctx["served_model"],
                    provider=usage_ctx["provider"],
                    route_strategy=strat_str,
                    route_reason=reason_str,
                    route_tier=decision.tier.value if decision.tier else None,
                    cache_status=usage_ctx["cache_status"],
                    similarity=usage_ctx["similarity"],
                    fallback_used=usage_ctx["fallback_used"],
                    attempts=usage_ctx["attempts"],
                    status_code=usage_ctx["status_code"],
                    latency_ms=int((time.monotonic() - start) * 1000),
                    ttft_ms=None,
                    prompt_tokens=usage_ctx["prompt_tokens"],
                    completion_tokens=usage_ctx["completion_tokens"],
                    embedding_tokens=usage_ctx["embedding_tokens"],
                    tokens_estimated=usage_ctx["tokens_estimated"],
                    cost_usd=usage_ctx["cost_usd"],
                    error_type=usage_ctx["error_type"],
                )

    async def stream_chat_completion(
        self,
        *,
        payload: dict[str, Any],
        requested_model: str,
        api_key_hash: str,
        request_id: str,
        is_disconnected: Any,
        decision: RouteDecision | None = None,
    ) -> AsyncIterator[ChatStreamChunk]:
        """Stream SSE chunks with fallback strictly BEFORE the first yielded token."""
        start = time.monotonic()
        deadline = start + self._total_timeout_seconds
        route_dec = decision or await self.route_request(
            payload=payload,
            requested_model=requested_model,
            api_key_hash=api_key_hash,
            request_id=request_id,
            streaming=True,
        )
        candidates = list(route_dec.candidate_chain)
        if not candidates:
            raise _no_survivors_error(route_dec)

        messages = list(payload.get("messages") or [])
        max_tokens = payload.get("max_tokens")

        async with self._limits.concurrency_slot(api_key_hash):
            await self._limits.check_rate_limit(api_key_hash)
            estimated_micro = self._estimate_reservation(candidates, messages, max_tokens)
            reservation = await self._limits.reserve_spend(api_key_hash, estimated_micro)

            actual_micro = 0
            first_token_sent = False
            last_usage = NormalizedUsage()
            served_model = ""
            served_provider = ""
            attempts = 0
            stream_status_code = 500
            stream_error_type: str | None = None

            try:
                last_error: ProviderError | None = None
                exhausted_retry_afters: list[int] = []
                for model_id in candidates:
                    if attempts >= self._max_total_attempts:
                        break
                    if await is_disconnected():
                        stream_status_code = 499
                        stream_error_type = "ClientDisconnect"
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
                    if provider is None or not self._circuit_breakers.allow_request(provider.name):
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
                            continue
                        quota_reservation = quota.reservation

                    attempts += 1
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

                        async for chunk in upstream:
                            if await is_disconnected():
                                stream_status_code = 499
                                stream_error_type = "ClientDisconnect"
                                return
                            if not first_token_sent:
                                first_token_sent = True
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
                                "route_strategy": route_dec.strategy.value,
                                "route_reason": route_dec.reason.value,
                                "cache_status": "bypass",
                                "cost_usd": round(cost_usd, 8),
                                "latency_ms": int((time.monotonic() - start) * 1000),
                            },
                        )
                        stream_status_code = 200
                        stream_error_type = None
                        return
                    except ProviderError as exc:
                        last_error = exc
                        if first_token_sent:
                            raise
                        if exc.status_code == 429 and self._model_quota is not None:
                            cooldown_s = await self._model_quota.set_cooldown(
                                model_id,
                                exc.retry_after,
                            )
                            exhausted_retry_afters.append(cooldown_s)
                        if exc.retryable:
                            self._circuit_breakers.record_failure(provider.name)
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
            except (GeneratorExit, asyncio.CancelledError):
                if stream_status_code != 200:
                    stream_status_code = 499
                    stream_error_type = "ClientDisconnect"
                raise
            except GatewayError as exc:
                stream_status_code = exc.status_code
                stream_error_type = type(exc).__name__
                raise
            except Exception as exc:
                stream_status_code = 500
                stream_error_type = type(exc).__name__
                raise
            finally:
                self._emit_usage(
                    request_id=request_id,
                    api_key_hash=api_key_hash,
                    requested_model=requested_model,
                    served_model=served_model or None,
                    provider=served_provider or None,
                    route_strategy=route_dec.strategy.value,
                    route_reason=route_dec.reason.value,
                    route_tier=route_dec.tier.value if route_dec.tier else None,
                    cache_status="bypass",
                    similarity=None,
                    fallback_used=attempts > 1,
                    attempts=attempts,
                    status_code=stream_status_code,
                    latency_ms=int((time.monotonic() - start) * 1000),
                    ttft_ms=None,
                    prompt_tokens=last_usage.prompt_tokens,
                    completion_tokens=last_usage.completion_tokens,
                    embedding_tokens=0,
                    tokens_estimated=False,
                    cost_usd=actual_micro / 1_000_000.0,
                    error_type=stream_error_type,
                )
                await self._limits.reconcile_spend(reservation, actual_micro)


__all__ = ["GatewayService", "ProxyResponse", "StreamContext", "execute_with_retry"]
