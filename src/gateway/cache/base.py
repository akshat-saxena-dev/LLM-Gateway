"""Abstract cache backend interfaces and deterministic SHA-256 namespacing."""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_prompt_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip())


def build_namespace_hash(
    *,
    api_key_hash: str,
    system_prompt: str,
    requested_model: str,
    generation_params: dict[str, Any],
    response_format: dict[str, Any] | None,
    embedding_model_version: str,
) -> str:
    """Compute strict cache isolation namespace across tenants, prompts, and params."""
    canonical = json.dumps(
        {
            "api_key_hash": api_key_hash,
            "system_prompt": system_prompt,
            "requested_model": requested_model,
            "params": generation_params,
            "response_format": response_format,
            "embedding_model_version": embedding_model_version,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_prompt_hash(prompt_text: str) -> str:
    normalized = normalize_prompt_text(prompt_text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class CacheLookupKey:
    namespace_hash: str
    prompt_hash: str
    prompt_text: str
    api_key_hash: str
    requested_model: str
    embedding_model_version: str


@dataclass(slots=True)
class SemanticHit:
    response_json: dict[str, Any]
    served_model: str
    similarity: float
    embedding_tokens: int


class ExactCacheBackend(ABC):
    @abstractmethod
    async def get(self, key: CacheLookupKey) -> dict[str, Any] | None:
        """Return cached OpenAI response dict or None on miss/error."""

    @abstractmethod
    async def set(self, key: CacheLookupKey, response_json: dict[str, Any]) -> None:
        """Store a complete, verified response dict (best-effort, fail-open)."""

    @abstractmethod
    async def acquire_lock(self, key: CacheLookupKey) -> str | None:
        """Acquire single-flight lock and return owner token, or None if held/unavailable."""

    @abstractmethod
    async def release_lock(self, key: CacheLookupKey, token: str) -> None:
        """Release single-flight lock only if caller still owns the token."""


class SemanticCacheBackend(ABC):
    @abstractmethod
    async def lookup(self, key: CacheLookupKey) -> tuple[SemanticHit | None, int]:
        """Return (SemanticHit | None, embedding_tokens_spent)."""

    @abstractmethod
    async def store(
        self,
        key: CacheLookupKey,
        response_json: dict[str, Any],
        *,
        served_model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        """Store response with 768-dim embedding (best-effort, fail-open)."""
