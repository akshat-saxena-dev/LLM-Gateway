"""Typed domain exceptions and OpenAI-compatible error envelope mapping."""

from __future__ import annotations

from typing import Any


class GatewayError(Exception):
    """Base error mapped cleanly to an OpenAI-style JSON error response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_type: str = "server_error",
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.param = param
        self.headers = headers or {}

    def to_openai_payload(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }


class AuthenticationError(GatewayError):
    def __init__(self, message: str = "Invalid or missing API key.") -> None:
        super().__init__(
            message,
            status_code=401,
            error_type="invalid_request_error",
            code="invalid_api_key",
        )


class BadRequestError(GatewayError):
    def __init__(self, message: str, *, param: str | None = None, code: str | None = None) -> None:
        super().__init__(
            message,
            status_code=400,
            error_type="invalid_request_error",
            param=param,
            code=code or "invalid_request",
        )


class PayloadTooLargeError(GatewayError):
    def __init__(self, max_bytes: int) -> None:
        super().__init__(
            f"Request body exceeds maximum allowed size of {max_bytes} bytes.",
            status_code=413,
            error_type="invalid_request_error",
            code="payload_too_large",
        )


class RateLimitError(GatewayError):
    def __init__(
        self,
        message: str = "Rate limit exceeded.",
        *,
        code: str = "rate_limit_exceeded",
        retry_after: int | None = None,
    ) -> None:
        headers = {"Retry-After": str(retry_after)} if retry_after is not None else {}
        super().__init__(
            message,
            status_code=429,
            error_type="rate_limit_error",
            code=code,
            headers=headers,
        )


class ServiceUnavailableError(GatewayError):
    def __init__(
        self,
        message: str = "Service temporarily unavailable.",
        *,
        code: str = "service_unavailable",
    ) -> None:
        super().__init__(
            message,
            status_code=503,
            error_type="service_unavailable",
            code=code,
        )


class ProviderError(GatewayError):
    """Normalized upstream provider error with retryability metadata."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int = 502,
        retryable: bool = False,
        retry_after: float | None = None,
        code: str | None = None,
    ) -> None:
        error_type = "rate_limit_error" if status_code == 429 else "upstream_error"
        super().__init__(
            message,
            status_code=status_code,
            error_type=error_type,
            code=code or "provider_error",
        )
        self.provider = provider
        self.retryable = retryable
        self.retry_after = retry_after
