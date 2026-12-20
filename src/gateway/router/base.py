"""Router interface, enums, and zero-prompt-text request/decision schemas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum


class RouteStrategy(StrEnum):
    EXPLICIT = "explicit"
    RULES = "rules"
    CLASSIFIER = "classifier"
    RULES_FALLBACK = "rules_fallback"


class ComplexityTier(StrEnum):
    SIMPLE = "simple"
    MEDIUM = "medium"
    HARD = "hard"


class FilterReason(StrEnum):
    NOT_AUTO_ELIGIBLE = "not_auto_eligible"
    MISSING_TOOLS = "missing_tools"
    MISSING_VISION = "missing_vision"
    MISSING_JSON_MODE = "missing_json_mode"
    MISSING_STREAMING = "missing_streaming"
    CONTEXT_EXCEEDED = "context_exceeded"
    QUOTA_RPM = "quota_rpm"
    QUOTA_RPD = "quota_rpd"
    QUOTA_TPM = "quota_tpm"
    QUOTA_TPD = "quota_tpd"
    COOLDOWN_ACTIVE = "cooldown_active"
    CIRCUIT_OPEN = "circuit_open"


class RouteReason(StrEnum):
    EXPLICIT_MODEL = "explicit_model"
    SIMPLE_FACTUAL = "simple_factual"
    SHORT_GENERAL = "short_general"
    MEDIUM_GENERAL = "medium_general"
    MEDIUM_CODE_OR_MATH = "medium_code_or_math"
    HARD_CODE_AND_MATH = "hard_code_and_math"
    HARD_LONG_CONTEXT = "hard_long_context"
    HARD_MULTISTEP = "hard_multistep"
    HARD_TOOLS_OR_JSON = "hard_tools_or_json"
    CLASSIFIER_PREDICTED = "classifier_predicted"
    CLASSIFIER_LOW_CONFIDENCE = "classifier_low_confidence"
    CLASSIFIER_MISSING_ARTIFACT = "classifier_missing_artifact"
    CLASSIFIER_CORRUPT_ARTIFACT = "classifier_corrupt_artifact"
    CLASSIFIER_VERSION_MISMATCH = "classifier_version_mismatch"
    CLASSIFIER_ERROR = "classifier_error"


@dataclass(slots=True)
class RouteRequest:
    """Derived features only — contains NO raw prompt text."""

    explicit_model: str
    estimated_prompt_tokens: int
    turn_count: int
    has_system_prompt: bool
    has_code: bool
    has_math: bool
    requires_json: bool
    requires_tools: bool
    requires_vision: bool
    max_tokens: int
    streaming: bool
    has_multistep_cue: bool = False


@dataclass(slots=True)
class FilteredModel:
    model_id: str
    reason: FilterReason


@dataclass(slots=True)
class RouteDecision:
    """Routing decision containing codes and metadata only (NO prompt text)."""

    strategy: RouteStrategy
    reason: RouteReason
    tier: ComplexityTier | None
    chosen_model: str
    candidate_chain: list[str]
    filtered_out: list[FilteredModel] = field(default_factory=list)
    escalation_plan: list[str] = field(default_factory=list)
    routing_time_us: int = 0
    redis_io_time_us: int = 0


class Router(ABC):
    """Unified interface for RuleRouter and ClassifierRouter."""

    @abstractmethod
    def route(
        self,
        request: RouteRequest,
        *,
        text: str | None = None,
        headroom: dict[str, dict[str, int]] | None = None,
    ) -> RouteDecision:
        """Select a model and ordered candidate chain for the request."""
