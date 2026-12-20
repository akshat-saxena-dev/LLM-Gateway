"""Constant-time bearer authentication and HMAC-SHA256 API key hashing."""

from __future__ import annotations

import hashlib
import hmac


def extract_bearer_token(authorization_header: str | None) -> str | None:
    """Extract a Bearer token without raising on malformed headers."""
    if not authorization_header:
        return None
    parts = authorization_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def verify_api_key(candidate: str, allowed_keys: tuple[str, ...]) -> bool:
    """Compare candidate against all configured keys in constant time."""
    if not candidate or not allowed_keys:
        return False
    candidate_bytes = candidate.encode("utf-8")
    matched = False
    for key in allowed_keys:
        if hmac.compare_digest(candidate_bytes, key.encode("utf-8")):
            matched = True
    return matched


def hash_api_key(api_key: str, secret: str) -> str:
    """Return a deterministic HMAC-SHA256 hex digest for safe storage in Redis/Postgres."""
    return hmac.new(
        secret.encode("utf-8"),
        api_key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
