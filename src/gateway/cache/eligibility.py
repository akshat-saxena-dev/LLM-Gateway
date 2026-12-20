"""Cache eligibility checks: single-turn text only with strict bypass rules."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_TIME_SENSITIVE_RE = re.compile(
    r"(?i)\b("
    r"today|tonight|tomorrow|yesterday|now|right now|current|currently|latest|recent|"
    r"live|real[- ]?time|breaking|this week|this month|this year|next week|"
    r"weather|forecast|stock price|share price|exchange rate|score|news"
    r")\b"
)

_PERSONAL_RE = re.compile(
    r"(?i)\b("
    r"my account|my order|my profile|my balance|my password|my email|my phone|"
    r"my address|our account|our invoice|i have|i am|remember me|about me"
    r")\b"
)


@dataclass(slots=True)
class EligibilityResult:
    eligible: bool
    reason: str
    system_prompt: str = ""
    user_prompt: str = ""


def check_cache_eligibility(
    payload: dict[str, Any],
    *,
    x_cache_header: str | None = None,
    stream: bool = False,
) -> EligibilityResult:
    """Determine if a request is eligible for exact/semantic caching."""
    if x_cache_header and x_cache_header.strip().lower() == "bypass":
        return EligibilityResult(False, "header_bypass")

    if stream:
        return EligibilityResult(False, "streaming_bypass")

    if payload.get("tools") or payload.get("tool_choice"):
        return EligibilityResult(False, "tools_present")

    messages = list(payload.get("messages") or [])
    if not messages:
        return EligibilityResult(False, "empty_messages")

    system_parts: list[str] = []
    user_messages: list[str] = []

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if not isinstance(content, str):
            # Reject multimodal / image / non-text content parts
            return EligibilityResult(False, "non_text_content")
        if role in ("system", "developer"):
            system_parts.append(content.strip())
        elif role == "user":
            user_messages.append(content.strip())
        else:
            # assistant or tool history -> multi-turn
            return EligibilityResult(False, "multi_turn")

    if len(user_messages) != 1 or not user_messages[0]:
        return EligibilityResult(False, "not_single_turn_user")

    user_prompt = user_messages[0]
    if _TIME_SENSITIVE_RE.search(user_prompt):
        return EligibilityResult(False, "time_sensitive")
    if _PERSONAL_RE.search(user_prompt):
        return EligibilityResult(False, "personal_query")

    return EligibilityResult(
        eligible=True,
        reason="eligible",
        system_prompt="\n".join(system_parts),
        user_prompt=user_prompt,
    )
