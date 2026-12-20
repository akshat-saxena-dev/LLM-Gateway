"""Environment settings and YAML model registry loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderConfig(BaseModel):
    base_url: str
    api_key_env: str


class ModelCapabilities(BaseModel):
    streaming: bool = True
    tools: bool = False
    vision: bool = False
    structured_output: bool = False


class ModelConfig(BaseModel):
    provider: str
    tier: Literal["cheap", "strong"]
    context_window: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    price_input_per_1m_usd: float = Field(ge=0.0)
    price_output_per_1m_usd: float = Field(ge=0.0)
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    enabled: bool = True


class EmbeddingConfig(BaseModel):
    provider: str
    model: str
    dimensions: int = Field(gt=0)
    version: str
    price_input_per_1m_usd: float = Field(ge=0.0)


class ModelsRegistry(BaseModel):
    providers: dict[str, ProviderConfig]
    embedding: EmbeddingConfig
    models: dict[str, ModelConfig]
    fallback_order: dict[str, list[str]] = Field(default_factory=dict)
    default_model: str

    def enabled_models(self) -> dict[str, ModelConfig]:
        return {model_id: cfg for model_id, cfg in self.models.items() if cfg.enabled}

    def get_model(self, model_id: str) -> ModelConfig | None:
        cfg = self.models.get(model_id)
        if cfg is None or not cfg.enabled:
            return None
        return cfg

    def get_fallback_chain(self, primary_model: str) -> list[str]:
        """Return [primary_model, ...enabled fallbacks] without duplicates."""
        chain = [primary_model]
        for candidate in self.fallback_order.get(primary_model, []):
            if candidate not in chain and self.get_model(candidate) is not None:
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
    gateway_api_keys: str = Field(default="", repr=False)
    api_key_hash_secret: str = Field(default="dev-insecure-change-me", repr=False)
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
    read_timeout_seconds: float = Field(default=30.0, gt=0.0)
    total_timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_retries_per_provider: int = Field(default=2, ge=0)
    circuit_breaker_failure_threshold: int = Field(default=5, gt=0)
    circuit_breaker_reset_seconds: float = Field(default=30.0, gt=0.0)

    @field_validator("log_level")
    @classmethod
    def _uppercase_log_level(cls, value: str) -> str:
        return value.upper()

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
