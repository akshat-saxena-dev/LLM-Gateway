"""Token estimation and micro-USD cost calculation helpers."""

from __future__ import annotations

import math
from typing import Any

from gateway.core.config import ModelConfig

MICRO_USD_PER_USD = 1_000_000


def estimate_text_tokens(text: str) -> int:
    """Conservative heuristic (~4 chars/token) for pre-flight reservations."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate input tokens across OpenAI-style chat messages."""
    total = 0
    for msg in messages:
        total += 4  # message framing overhead
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_text_tokens(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    total += estimate_text_tokens(str(part.get("text", "")))
                else:
                    total += 85  # conservative overhead for non-text parts
        name = msg.get("name")
        if isinstance(name, str):
            total += estimate_text_tokens(name)
    return max(1, total)


def calculate_cost_usd(
    model: ModelConfig,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    input_cost = (max(0, prompt_tokens) / 1_000_000.0) * model.price_input_per_1m_usd
    output_cost = (max(0, completion_tokens) / 1_000_000.0) * model.price_output_per_1m_usd
    return input_cost + output_cost


def usd_to_micro_usd(amount_usd: float) -> int:
    """Convert USD float to integer micro-USD, rounding up to avoid under-reserving."""
    if amount_usd <= 0:
        return 0
    return math.ceil(amount_usd * MICRO_USD_PER_USD)


def estimate_max_cost_micro_usd(
    model: ModelConfig,
    messages: list[dict[str, Any]],
    max_tokens: int | None,
) -> int:
    """Upper-bound reservation cost in integer micro-USD before calling a provider."""
    prompt_tokens = estimate_prompt_tokens(messages)
    requested_out = max_tokens if max_tokens is not None else model.default_max_tokens
    completion_tokens = min(requested_out, model.max_output_tokens)
    return usd_to_micro_usd(calculate_cost_usd(model, prompt_tokens, completion_tokens))
