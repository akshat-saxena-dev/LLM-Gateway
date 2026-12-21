"""POST /v1/chat/completions endpoint supporting stream and non-stream responses."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.api.dependencies import (
    get_gateway_service,
    get_request_id,
    require_api_key_hash,
)
from gateway.api.schemas import ChatCompletionRequest
from gateway.core.errors import GatewayError
from gateway.services.gateway_service import GatewayService

router = APIRouter(prefix="/v1", tags=["chat"])


def _format_sse(payload: dict | str) -> str:
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {data}\n\n"


@router.post("/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    x_cache: str | None = Header(default=None),
    api_key_hash: str = Depends(require_api_key_hash),
    request_id: str = Depends(get_request_id),
    gateway: GatewayService = Depends(get_gateway_service),
):
    payload = body.to_provider_payload()

    if not body.stream:
        proxy_resp = await gateway.handle_chat_completion(
            payload=payload,
            requested_model=body.model,
            api_key_hash=api_key_hash,
            request_id=request_id,
            x_cache_header=x_cache,
        )
        fallback_used = (
            proxy_resp.route_reason == "fallback"
            or (
                proxy_resp.route_strategy == "explicit"
                and proxy_resp.result.model != body.model
                and proxy_resp.provider != "cache"
            )
        )
        headers = {
            "X-Model-Requested": body.model,
            "X-Model-Served": proxy_resp.result.model,
            "X-Model-Used": proxy_resp.result.model,
            "X-Provider-Used": proxy_resp.provider,
            "X-Route-Strategy": proxy_resp.route_strategy,
            "X-Route-Reason": proxy_resp.route_reason,
            "X-Fallback-Used": "true" if fallback_used else "false",
            "X-Cache-Status": proxy_resp.cache_status,
            "X-Attempts": str(proxy_resp.attempts),
        }
        if proxy_resp.cache_similarity is not None:
            headers["X-Cache-Similarity"] = f"{proxy_resp.cache_similarity:.4f}"
        return JSONResponse(content=proxy_resp.result.to_openai_dict(), headers=headers)

    decision = await gateway.route_request(
        payload=payload,
        requested_model=body.model,
        api_key_hash=api_key_hash,
        request_id=request_id,
        streaming=True,
    )

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for chunk in gateway.stream_chat_completion(
                payload=payload,
                requested_model=body.model,
                api_key_hash=api_key_hash,
                request_id=request_id,
                is_disconnected=request.is_disconnected,
                decision=decision,
            ):
                yield _format_sse(chunk.to_openai_dict())
            yield _format_sse("[DONE]")
        except GatewayError as exc:
            yield _format_sse(exc.to_openai_payload())
            yield _format_sse("[DONE]")

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Model-Requested": body.model,
            "X-Model-Served": decision.chosen_model,
            "X-Route-Strategy": decision.strategy.value,
            "X-Route-Reason": decision.reason.value,
            "X-Fallback-Used": "false",
            "X-Cache-Status": "bypass",
        },
    )
