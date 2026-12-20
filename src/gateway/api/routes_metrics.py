"""Authenticated internal metrics endpoint (requires ADMIN_API_KEY, never client keys)."""

from __future__ import annotations

import hmac

from fastapi import APIRouter, Header, Request

from gateway.core.config import Settings
from gateway.core.errors import AuthenticationError
from gateway.core.security import extract_bearer_token

router = APIRouter(prefix="/internal", tags=["metrics"])


@router.get("/metrics")
async def internal_metrics(
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict:
    settings: Settings = request.app.state.settings
    token = extract_bearer_token(authorization)
    expected = settings.admin_api_key
    if not expected or not token or not hmac.compare_digest(
        token.encode("utf-8"),
        expected.encode("utf-8"),
    ):
        raise AuthenticationError("Admin API key required.")

    usage_service = getattr(request.app.state, "usage_service", None)
    sem_cache = getattr(request.app.state, "semantic_cache", None)
    embedder = getattr(request.app.state, "embedder", None)

    return {
        "usage_queue": usage_service.counters() if usage_service is not None else {},
        "semantic_cache": {
            "lookup": dict(getattr(sem_cache, "metrics", {})),
            "store": dict(getattr(sem_cache, "store_metrics", {})),
        },
        "embedding_client": dict(getattr(embedder, "metrics", {})),
    }
