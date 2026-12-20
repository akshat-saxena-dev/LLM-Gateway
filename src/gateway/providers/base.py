"""Abstract provider interfaces and normalized DTOs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class NormalizedUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0


@dataclass(slots=True)
class ChatResult:
    response_id: str
    model: str
    created: int
    choices: list[dict[str, Any]]
    usage: NormalizedUsage = field(default_factory=NormalizedUsage)

    def to_openai_dict(self) -> dict[str, Any]:
        usage_dict: dict[str, Any] = {
            "prompt_tokens": self.usage.prompt_tokens,
            "completion_tokens": self.usage.completion_tokens,
            "total_tokens": self.usage.total_tokens,
        }
        if self.usage.reasoning_tokens > 0:
            usage_dict["completion_tokens_details"] = {
                "reasoning_tokens": self.usage.reasoning_tokens
            }
        return {
            "id": self.response_id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": self.choices,
            "usage": usage_dict,
        }


@dataclass(slots=True)
class ChatStreamChunk:
    response_id: str
    model: str
    created: int
    choices: list[dict[str, Any]]
    usage: NormalizedUsage | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.response_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": self.choices,
        }
        if self.usage is not None:
            payload["usage"] = {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "total_tokens": self.usage.total_tokens,
            }
        return payload


class LLMProvider(ABC):
    """Interface for chat-completion upstream providers."""

    name: str

    @abstractmethod
    async def chat_completion(
        self,
        payload: dict[str, Any],
        *,
        model: str,
        timeout_seconds: float | None = None,
    ) -> ChatResult:
        """Execute a non-streaming chat completion request."""

    @abstractmethod
    def stream_chat_completion(
        self,
        payload: dict[str, Any],
        *,
        model: str,
        timeout_seconds: float | None = None,
    ) -> AsyncIterator[ChatStreamChunk]:
        """Yield normalized SSE chunks from an upstream streaming request."""

    @abstractmethod
    async def aclose(self) -> None:
        """Release underlying HTTP connection pool resources."""
