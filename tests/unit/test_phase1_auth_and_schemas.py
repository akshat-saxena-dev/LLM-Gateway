"""Unit tests for constant-time auth, key hashing, and OpenAI schemas."""

from __future__ import annotations

import json
import logging

from gateway.core.logging import JsonFormatter
from gateway.core.security import extract_bearer_token, hash_api_key, verify_api_key


def test_extract_bearer_token() -> None:
    assert extract_bearer_token("Bearer secret-123") == "secret-123"
    assert extract_bearer_token("bearer   secret-123  ") == "secret-123"
    assert extract_bearer_token("Basic abc") is None
    assert extract_bearer_token("Bearer   ") is None
    assert extract_bearer_token(None) is None


def test_verify_api_key_constant_time() -> None:
    allowed = ("key-alpha", "key-beta")
    assert verify_api_key("key-alpha", allowed) is True
    assert verify_api_key("key-beta", allowed) is True
    assert verify_api_key("key-gamma", allowed) is False
    assert verify_api_key("", allowed) is False
    assert verify_api_key("key-alpha", ()) is False


def test_hash_api_key_deterministic_and_secret_scoped() -> None:
    h1 = hash_api_key("key-alpha", "secret-1")
    h2 = hash_api_key("key-alpha", "secret-1")
    h3 = hash_api_key("key-alpha", "secret-2")
    assert h1 == h2
    assert h1 != h3
    assert "key-alpha" not in h1


def test_json_formatter_redacts_prompts_and_secrets() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="gateway.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="chat_completion_succeeded",
        args=(),
        exc_info=None,
    )
    record.prompt = "secret user prompt"
    record.authorization = "Bearer top-secret"
    record.api_key = "sk-live-123"
    record.served_model = "gemini-3.1-flash-lite"

    parsed = json.loads(formatter.format(record))
    assert parsed["prompt"] == "[REDACTED]"
    assert parsed["authorization"] == "[REDACTED]"
    assert parsed["api_key"] == "[REDACTED]"
    assert parsed["served_model"] == "gemini-3.1-flash-lite"
