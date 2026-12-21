"""Environment settings and YAML model registry loader."""

from __future__ import annotations

import logging
import secrets
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class ProviderConfig(BaseModel):
    base_url: str
    api_key_env: str


class ModelCapabilities(BaseModel):
    streaming: bool = True
    tools: bool = False
    vision: bool = False
    structured_output: bool = False
    system_prompt: bool = True


class ModelLimits(BaseModel):
    tier: Literal["free", "paid"] = "free"
    rpm: int | None = Field(default=None, gt=0)
    rpd: int | None = Field(default=None, gt=0)
    tpm: int | None = Field(default=None, gt=0)
    tpd: int | None = Field(default=None, gt=0)

    def has_any_limit(self) -> bool:
        return any(v is not None and v > 0 for v in (self.rpm, self.rpd, self.tpm, self.tpd))


class ModelConfig(BaseModel):
    provider: str
    tier: Literal["cheap", "strong"]
    role: str = "general"
    auto_eligible: bool = True
    escalation_only: bool = False
    tier_affinity: list[Literal["simple", "medium", "hard"]] = Field(default_factory=list)
    context_window: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    default_max_tokens: int = Field(default=1024, gt=0)
    price_input_per_1m_usd: float = Field(ge=0.0)
    price_output_per_1m_usd: float = Field(ge=0.0)
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    limits: ModelLimits = Field(default_factory=ModelLimits)
    enabled: bool = True


class EmbeddingConfig(BaseModel):
    provider: str
    model: str
    dimensions: int = Field(gt=0)
    version: str
    price_input_per_1m_usd: float = Field(ge=0.0)
    limits: ModelLimits = Field(default_factory=ModelLimits)


class EvalDefaults(BaseModel):
    bulk_eval_model: str = "gemma-4-31b-it"
    max_output_tokens_cap: int = Field(default=256, gt=0)
    max_prompt_chars: int = Field(default=1200, gt=0)
    daily_chat_call_budget: int = Field(default=200, gt=0)
    daily_embedding_call_budget: int = Field(default=500, gt=0)
    hard_cost_budget_usd: float = Field(default=0.50, ge=0.0)


class ModelsRegistry(BaseModel):
    providers: dict[str, ProviderConfig]
    embedding: EmbeddingConfig
    models: dict[str, ModelConfig]
    fallback_order: dict[str, list[str]] = Field(default_factory=dict)
    default_model: str
    eval_defaults: EvalDefaults = Field(default_factory=EvalDefaults)

    @model_validator(mode="after")
    def _validate_registry(self) -> ModelsRegistry:
        if self.default_model not in self.models:
            raise ValueError(f"default_model '{self.default_model}' is not defined in models.")
        if self.models[self.default_model].role == "bulk_eval":
            raise ValueError(
                f"default_model '{self.default_model}' cannot have role 'bulk_eval'."
            )
        for model_id, cfg in self.models.items():
            if not cfg.limits.has_any_limit():
                raise ValueError(
                    f"Model '{model_id}' must define at least one positive limit (rpm/rpd/tpm/tpd)."
                )
            if cfg.role == "bulk_eval" and cfg.auto_eligible:
                raise ValueError(
                    f"bulk_eval model '{model_id}' must set auto_eligible=false."
                )
        for src, targets in self.fallback_order.items():
            if src not in self.models:
                raise ValueError(f"fallback_order key '{src}' is not defined in models.")
            src_is_bulk = self.models[src].role == "bulk_eval"
            for target in targets:
                if target not in self.models:
                    raise ValueError(
                        f"fallback_order target '{target}' for '{src}' is not defined in models."
                    )
                if not src_is_bulk and self.models[target].role == "bulk_eval":
                    raise ValueError(
                        f"Normal model '{src}' must not fall back to bulk_eval model '{target}'."
                    )
        return self

    def enabled_models(self) -> dict[str, ModelConfig]:
        return {model_id: cfg for model_id, cfg in self.models.items() if cfg.enabled}

    def get_model(self, model_id: str) -> ModelConfig | None:
        cfg = self.models.get(model_id)
        if cfg is None or not cfg.enabled:
            return None
        return cfg

    def get_fallback_chain(
        self,
        primary_model: str,
        *,
        exclude_bulk_eval: bool = False,
        needs_tools: bool = False,
        needs_vision: bool = False,
        needs_structured_output: bool = False,
        needs_streaming: bool = False,
    ) -> list[str]:
        """Return [primary_model, ...enabled compatible fallbacks] without duplicates."""
        candidates = [primary_model, *self.fallback_order.get(primary_model, [])]
        chain: list[str] = []
        for candidate in candidates:
            if candidate in chain:
                continue
            cfg = self.get_model(candidate)
            if cfg is None:
                continue
            if exclude_bulk_eval and cfg.role == "bulk_eval":
                continue
            caps = cfg.capabilities
            if needs_tools and not caps.tools:
                continue
            if needs_vision and not caps.vision:
                continue
            if needs_structured_output and not caps.structured_output:
                continue
            if needs_streaming and not caps.streaming:
                continue
            chain.append(candidate)
        return chain


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    gemini_api_key: str = Field(default="", repr=False)
    groq_api_key: str = Field(default="", repr=False)
    # Operator-only local testing overrides (never client-controlled)
    gemini_base_url_override: str = Field(default="")
    groq_base_url_override: str = Field(default="")
    gateway_api_keys: str = Field(default="", repr=False)
    api_key_hash_secret: str = Field(default="", repr=False)
    usage_hmac_secret: str = Field(default="", repr=False)
    database_url: str = Field(default="", repr=False)
    redis_url: str = Field(default="redis://localhost:6379/0")

    log_level: str = Field(default="INFO")
    models_config_path: str = Field(default="config/models.yaml")

    max_request_body_bytes: int = Field(default=262_144, gt=0)
    max_concurrency_global: int = Field(default=32, gt=0)
    max_concurrency_per_key: int = Field(default=8, gt=0)
    rate_limit_rpm_per_key: int = Field(default=60, gt=0)
    daily_spend_cap_per_key_usd: float = Field(default=1.00, ge=0.0)
    daily_spend_cap_global_usd: float = Field(default=5.00, ge=0.0)

    connect_timeout_seconds: float = Field(default=5.0, gt=0.0)
    per_attempt_timeout_seconds: float = Field(default=12.0, gt=0.0)
    read_timeout_seconds: float = Field(default=30.0, gt=0.0)
    total_timeout_seconds: float = Field(default=30.0, gt=0.0)
    max_retries_per_provider: int = Field(default=2, ge=0)
    circuit_breaker_failure_threshold: int = Field(default=5, gt=0)
    circuit_breaker_reset_seconds: float = Field(default=30.0, gt=0.0)

    exact_cache_ttl_seconds: int = Field(default=3600, gt=0)
    semantic_cache_ttl_seconds: int = Field(default=86400, gt=0)
    semantic_cache_threshold: float = Field(default=0.92, gt=0.0, le=1.0)
    semantic_strict_similarity: float = Field(default=0.95, gt=0.0, le=1.0)
    # Defaulted just above measured combined p95 (2072ms); keep configurable.
    semantic_cache_timeout_ms: int = Field(default=2200, ge=50, le=5000)
    semantic_store_timeout_ms: int = Field(default=6000, ge=500, le=30000)
    semantic_lookup_mode: Literal["race", "wait"] = Field(default="race")

    # Phase 3 routing settings
    router_strategy: Literal["rules", "classifier"] = Field(default="rules")
    router_confidence_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    router_artifact_path: str = Field(default="artifacts/router_classifier.joblib")
    escalation_flash_daily_cap: int = Field(default=10, ge=0, le=20)
    max_total_attempts: int = Field(default=3, ge=1, le=5)

    # Phase 4 observability settings
    usage_queue_max_size: int = Field(default=1000, gt=0)
    usage_batch_size: int = Field(default=50, gt=0)
    usage_flush_interval_seconds: float = Field(default=2.0, gt=0.0)
    usage_sink: Literal["jsonl", "postgres"] = Field(default="jsonl")
    usage_jsonl_path: str = Field(default="evals/runs/usage.jsonl")
    admin_api_key: str = Field(default="", repr=False)
    semantic_cache_ef_search: int = Field(default=100, ge=10, le=1000)
    single_flight_lock_ms: int = Field(default=15000, ge=1000, le=60000)
    max_cache_response_bytes: int = Field(default=131_072, gt=0)

    @field_validator("log_level")
    @classmethod
    def _uppercase_log_level(cls, value: str) -> str:
        return value.upper()

    @model_validator(mode="after")
    def _init_ephemeral_hmac_secrets(self) -> Settings:
        if not self.usage_hmac_secret:
            self.usage_hmac_secret = secrets.token_hex(32)
            logger.warning(
                "usage_hmac_secret_unset_using_ephemeral",
                extra={"env_var": "USAGE_HMAC_SECRET"},
            )
        if not self.api_key_hash_secret:
            self.api_key_hash_secret = secrets.token_hex(32)
            logger.warning(
                "api_key_hash_secret_unset_using_ephemeral",
                extra={"env_var": "API_KEY_HASH_SECRET"},
            )
        if self.gemini_base_url_override:
            logger.warning(
                "provider_base_url_override_active",
                extra={"provider": "gemini", "env_var": "GEMINI_BASE_URL_OVERRIDE"},
            )
        if self.groq_base_url_override:
            logger.warning(
                "provider_base_url_override_active",
                extra={"provider": "groq", "env_var": "GROQ_BASE_URL_OVERRIDE"},
            )
        return self

    def parsed_gateway_keys(self) -> tuple[str, ...]:
        """Parse comma-separated gateway API keys into a tuple of non-empty tokens."""
        return tuple(k.strip() for k in self.gateway_api_keys.split(",") if k.strip())

    def provider_api_key(self, provider_name: str) -> str:
        if provider_name == "gemini":
            return self.gemini_api_key
        if provider_name == "groq":
            return self.groq_api_key
        return ""


def load_models_registry(path: str | Path) -> ModelsRegistry:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid models config at {path}: expected a YAML mapping")
    return ModelsRegistry.model_validate(raw)
