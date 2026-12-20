"""HTTP middleware for request IDs and request body size enforcement."""

from __future__ import annotations

import uuid

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from gateway.core.errors import PayloadTooLargeError


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns X-Request-ID and enforces max request body size early."""

    def __init__(self, app, *, max_body_bytes: int) -> None:
        super().__init__(app)
        self._max_body_bytes = max_body_bytes

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > self._max_body_bytes:
                    err = PayloadTooLargeError(self._max_body_bytes)
                    return JSONResponse(
                        status_code=err.status_code,
                        content=err.to_openai_payload(),
                        headers={"X-Request-ID": request_id},
                    )
            except ValueError:
                pass

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response
