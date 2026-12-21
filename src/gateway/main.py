"""FastAPI application factory with pooled lifespan resources."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from gateway.api.middleware import RequestContextMiddleware
from gateway.api.routes_chat import router as chat_router
from gateway.api.routes_health import router as health_router
from gateway.api.routes_metrics import router as metrics_router
from gateway.api.routes_models import router as models_router
from gateway.cache.pgvector_semantic import PgvectorSemanticCache
from gateway.cache.redis_exact import RedisExactCache
from gateway.core.config import ModelsRegistry, Settings, load_models_registry
from gateway.core.errors import BadRequestError, GatewayError
from gateway.core.logging import configure_logging, stop_logging
from gateway.core.tokens import usd_to_micro_usd
from gateway.providers.base import LLMProvider
from gateway.providers.embedding import GeminiEmbeddingProvider
from gateway.providers.gemini import GeminiProvider
from gateway.providers.groq import GroqProvider
from gateway.router.classifier_router import ClassifierRouter
from gateway.router.rule_router import RuleRouter
from gateway.services.circuit_breaker import CircuitBreakerRegistry
from gateway.services.gateway_service import GatewayService
from gateway.services.limits_service import LimitsService
from gateway.services.model_quota import ModelQuotaLimiter
from gateway.services.usage_service import JsonlUsageSink, PostgresUsageSink, UsageService
from gateway.storage.cache_repo import SemanticCacheRepo, init_pgvector_connection
from gateway.storage.db import create_db_pool
from gateway.storage.redis_client import create_redis_client
from gateway.storage.usage_repo import UsageRepo

logger = logging.getLogger(__name__)


def _build_providers(settings: Settings, registry: ModelsRegistry) -> dict[str, LLMProvider]:
    providers: dict[str, LLMProvider] = {}
    gemini_cfg = registry.providers.get("gemini")
    if gemini_cfg and settings.gemini_api_key:
        providers["gemini"] = GeminiProvider(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_base_url_override or gemini_cfg.base_url,
            connect_timeout=settings.connect_timeout_seconds,
            read_timeout=settings.read_timeout_seconds,
        )
    groq_cfg = registry.providers.get("groq")
    if groq_cfg and settings.groq_api_key:
        providers["groq"] = GroqProvider(
            api_key=settings.groq_api_key,
            base_url=settings.groq_base_url_override or groq_cfg.base_url,
            connect_timeout=settings.connect_timeout_seconds,
            read_timeout=settings.read_timeout_seconds,
        )
    return providers


def create_app(
    *,
    settings: Settings | None = None,
    registry: ModelsRegistry | None = None,
    providers: dict[str, LLMProvider] | None = None,
    redis_client=None,
    db_pool=None,
    exact_cache=None,
    semantic_cache=None,
    embedder=None,
    router=None,
    usage_service=None,
    manage_external_resources: bool = True,
) -> FastAPI:
    app_settings = settings or Settings()
    configure_logging(app_settings.log_level)
    app_registry = registry or load_models_registry(app_settings.models_config_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = app_settings
        app.state.registry = app_registry
        app.state.redis = redis_client
        app.state.db_pool = db_pool

        created_providers = providers if providers is not None else _build_providers(
            app_settings, app_registry
        )
        app.state.providers = created_providers

        if manage_external_resources and app.state.redis is None and app_settings.redis_url:
            app.state.redis = create_redis_client(app_settings.redis_url)

        if manage_external_resources and app.state.db_pool is None and app_settings.database_url:
            try:
                app.state.db_pool = await create_db_pool(
                    app_settings.database_url,
                    init_conn=init_pgvector_connection,
                )
            except Exception:
                logger.warning("db_pool_startup_failed", exc_info=True)
                app.state.db_pool = None

        app.state.circuit_breakers = CircuitBreakerRegistry(
            failure_threshold=app_settings.circuit_breaker_failure_threshold,
            reset_timeout_seconds=app_settings.circuit_breaker_reset_seconds,
        )
        app.state.limits = LimitsService(
            redis_client=app.state.redis,
            max_concurrency_global=app_settings.max_concurrency_global,
            max_concurrency_per_key=app_settings.max_concurrency_per_key,
            rate_limit_rpm_per_key=app_settings.rate_limit_rpm_per_key,
            daily_spend_cap_per_key_micro_usd=usd_to_micro_usd(
                app_settings.daily_spend_cap_per_key_usd
            ),
            daily_spend_cap_global_micro_usd=usd_to_micro_usd(
                app_settings.daily_spend_cap_global_usd
            ),
        )
        app.state.model_quota = ModelQuotaLimiter(redis_client=app.state.redis)
        created_embedder = embedder
        if (
            created_embedder is None
            and manage_external_resources
            and app_settings.gemini_api_key
            and "gemini" in app_registry.providers
        ):
            created_embedder = GeminiEmbeddingProvider(
                api_key=app_settings.gemini_api_key,
                base_url=app_registry.providers["gemini"].base_url,
                config=app_registry.embedding,
                model_quota=app.state.model_quota,
                connect_timeout=max(0.5, app_settings.semantic_cache_timeout_ms / 1000.0),
            )
        app.state.embedder = created_embedder

        app_exact_cache = exact_cache or RedisExactCache(
            app.state.redis,
            ttl_seconds=app_settings.exact_cache_ttl_seconds,
            lock_ttl_ms=app_settings.single_flight_lock_ms,
            max_response_bytes=app_settings.max_cache_response_bytes,
        )
        app_semantic_cache = semantic_cache
        if app_semantic_cache is None and (
            created_embedder is not None and app.state.db_pool is not None
        ):
            cache_repo = SemanticCacheRepo(
                app.state.db_pool,
                ef_search=app_settings.semantic_cache_ef_search,
            )
            app_semantic_cache = PgvectorSemanticCache(
                embedder=created_embedder,
                repo=cache_repo,
                similarity_threshold=app_settings.semantic_cache_threshold,
                strict_similarity=app_settings.semantic_strict_similarity,
                timeout_ms=app_settings.semantic_cache_timeout_ms,
                store_timeout_ms=app_settings.semantic_store_timeout_ms,
                ttl_seconds=app_settings.semantic_cache_ttl_seconds,
                max_response_bytes=app_settings.max_cache_response_bytes,
            )

        app_router = router
        if app_router is None:
            if app_settings.router_strategy == "classifier":
                app_router = ClassifierRouter(
                    app_registry,
                    artifact_path=app_settings.router_artifact_path,
                    confidence_threshold=app_settings.router_confidence_threshold,
                    circuit_breakers=app.state.circuit_breakers,
                    max_attempts=app_settings.max_total_attempts,
                )
            else:
                app_router = RuleRouter(
                    app_registry,
                    circuit_breakers=app.state.circuit_breakers,
                    max_attempts=app_settings.max_total_attempts,
                )
        app.state.router = app_router

        app.state.semantic_cache = app_semantic_cache

        app_usage_service = usage_service
        if app_usage_service is None:
            if app_settings.usage_sink == "postgres" and app.state.db_pool is not None:
                sink = PostgresUsageSink(UsageRepo(app.state.db_pool))
            else:
                sink = JsonlUsageSink(app_settings.usage_jsonl_path)
            app_usage_service = UsageService(
                sink,
                max_queue_size=app_settings.usage_queue_max_size,
                batch_size=app_settings.usage_batch_size,
                flush_interval_seconds=app_settings.usage_flush_interval_seconds,
            )
        app_usage_service.start()
        app.state.usage_service = app_usage_service

        app.state.gateway_service = GatewayService(
            registry=app_registry,
            providers=created_providers,
            limits=app.state.limits,
            circuit_breakers=app.state.circuit_breakers,
            model_quota=app.state.model_quota,
            exact_cache=app_exact_cache,
            semantic_cache=app_semantic_cache,
            semantic_lookup_mode=app_settings.semantic_lookup_mode,
            embedding_price_per_1m_usd=app_registry.embedding.price_input_per_1m_usd,
            router=app_router,
            usage_service=app_usage_service,
            escalation_flash_daily_cap=app_settings.escalation_flash_daily_cap,
            max_total_attempts=app_settings.max_total_attempts,
            per_attempt_timeout_seconds=app_settings.per_attempt_timeout_seconds,
            total_timeout_seconds=app_settings.total_timeout_seconds,
            max_retries_per_provider=app_settings.max_retries_per_provider,
        )

        yield

        await app.state.gateway_service.drain_background_tasks()
        if isinstance(app_semantic_cache, PgvectorSemanticCache):
            await app_semantic_cache.drain_tasks()
        await app_usage_service.drain_and_stop()
        for provider in created_providers.values():
            await provider.aclose()
        if created_embedder is not None and embedder is None:
            await created_embedder.aclose()
        if manage_external_resources and app.state.redis is not None:
            await app.state.redis.aclose()
        if manage_external_resources and app.state.db_pool is not None:
            await app.state.db_pool.close()
        stop_logging()

    app = FastAPI(title="LLM Gateway", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        RequestContextMiddleware,
        max_body_bytes=app_settings.max_request_body_bytes,
    )

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(_request: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_openai_payload(),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first.get("loc", ()))
        msg = first.get("msg", "Invalid request body.")
        err = BadRequestError(f"Invalid request: {msg}", param=loc or None)
        return JSONResponse(status_code=err.status_code, content=err.to_openai_payload())

    app.include_router(health_router)
    app.include_router(metrics_router)
    app.include_router(models_router)
    app.include_router(chat_router)
    return app


app = create_app()
