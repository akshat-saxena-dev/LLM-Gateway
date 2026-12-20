"""FastAPI dependency injection helpers for auth and app-scoped services."""

from __future__ import annotations

from fastapi import Header, Request

from gateway.core.config import ModelsRegistry, Settings
from gateway.core.errors import AuthenticationError
from gateway.core.security import extract_bearer_token, hash_api_key, verify_api_key
from gateway.services.gateway_service import GatewayService


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_registry(request: Request) -> ModelsRegistry:
    return request.app.state.registry


def get_gateway_service(request: Request) -> GatewayService:
    return request.app.state.gateway_service


def get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


def require_api_key_hash(
    request: Request,
    authorization: str | None = Header(default=None),
) -> str:
    """Validate Bearer token in constant time and return its HMAC-SHA256 hash."""
    settings: Settings = request.app.state.settings
    token = extract_bearer_token(authorization)
    if not token or not verify_api_key(token, settings.parsed_gateway_keys()):
        raise AuthenticationError()
    return hash_api_key(token, settings.api_key_hash_secret)
