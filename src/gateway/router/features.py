"""Derived feature extraction for routing (returns no raw prompt text in RouteRequest)."""

from __future__ import annotations

import math
import re
from typing import Any

from gateway.router.base import RouteRequest

_CODE_RE = re.compile(
    r"(```|\bdef\s+\w+|\bclass\s+\w+|\bfunction\s+\w+|\bimport\s+\w+|\bSELECT\s+\w+"
    r"|\btraceback\b|\bexception\b|\brefactor\b|\bdebug\b|\bregex\b|\bSQL\b|\bPython\b|\bRust\b)",
    re.IGNORECASE,
)

_MATH_RE = re.compile(
    r"(\bintegral\b|\bderivative\b|\bmatrix\b|\beigenvalue\b|\bprobability\b|\btheorem\b"
    r"|\bproof\b|\bequation\b|\bsolve\s+for\b|\bquadratic\b|\blogarithm\b|\bfactorial\b"
    r"|\bcompute\b|\bvariance\b|\bgradient\b|[\^=∑∫√])",
    re.IGNORECASE,
)

_MULTISTEP_RE = re.compile(
    r"(\bstep[- ]by[- ]step\b|\barchitecture\b|\bdesign\s+a\b|\btrade[- ]?offs?\b"
    r"|\bcompare\s+and\s+contrast\b|\bmigrate\b|\bfirst\b.*\bthen\b|\bmultiple\s+steps\b)",
    re.IGNORECASE | re.DOTALL,
)


def estimate_prompt_tokens_with_margin(messages: list[dict[str, Any]]) -> int:
    """Estimate prompt tokens using chars/4 heuristic with a +15% safety margin (ESTIMATE)."""
    chars = 0
    framing = 0
    for msg in messages:
        framing += 4
        content = msg.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    chars += len(str(part.get("text", "")))
                else:
                    framing += 85
    raw_est = math.ceil(chars / 4.0) + framing
    return max(1, math.ceil(raw_est * 1.15))


def extract_user_text_for_classifier(payload: dict[str, Any]) -> str:
    """Concatenate user message text solely for transient in-memory classifier scoring."""
    parts: list[str] = []
    for msg in payload.get("messages") or []:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
    return "\n".join(parts)


def extract_route_features(
    payload: dict[str, Any],
    *,
    requested_model: str,
    default_max_tokens: int = 1024,
) -> RouteRequest:
    """Build RouteRequest holding derived boolean/numeric features only."""
    messages = list(payload.get("messages") or [])
    user_text = extract_user_text_for_classifier(payload)
    has_system = any(m.get("role") in ("system", "developer") for m in messages)
    turn_count = sum(1 for m in messages if m.get("role") in ("user", "assistant"))

    requires_vision = False
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "image"):
                    requires_vision = True
                    break
        if requires_vision:
            break

    max_tokens_raw = payload.get("max_tokens")
    max_tokens = int(max_tokens_raw) if max_tokens_raw is not None else default_max_tokens

    return RouteRequest(
        explicit_model=requested_model,
        estimated_prompt_tokens=estimate_prompt_tokens_with_margin(messages),
        turn_count=max(1, turn_count),
        has_system_prompt=has_system,
        has_code=bool(_CODE_RE.search(user_text)),
        has_math=bool(_MATH_RE.search(user_text)),
        requires_json=bool(payload.get("response_format")),
        requires_tools=bool(payload.get("tools")),
        requires_vision=requires_vision,
        max_tokens=max_tokens,
        streaming=bool(payload.get("stream", False)),
        has_multistep_cue=bool(_MULTISTEP_RE.search(user_text)),
    )
