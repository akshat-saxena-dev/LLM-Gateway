"""GET /health (liveness) and GET /ready (dependency readiness) endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from gateway.storage.db import check_db_health
from gateway.storage.redis_client import check_redis_health

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request) -> JSONResponse:
    redis_ok = await check_redis_health(getattr(request.app.state, "redis", None))
    db_ok = await check_db_health(getattr(request.app.state, "db_pool", None))

    is_ready = redis_ok and db_ok
    payload = {
        "status": "ready" if is_ready else "not_ready",
        "checks": {
            "redis": "ok" if redis_ok else "unavailable",
            "postgres": "ok" if db_ok else "unavailable",
        },
    }
    return JSONResponse(status_code=200 if is_ready else 503, content=payload)
