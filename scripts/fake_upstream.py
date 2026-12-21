"""Local OpenAI-compatible fake upstream server for offline load testing.

Returns deterministic chat completions and SSE streams after a fixed latency
so gateway overhead can be measured as (measured_latency - fake_latency).
Zero external network calls.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def build_app(latency_ms: float = 50.0) -> FastAPI:
    app = FastAPI(title="Fake OpenAI Upstream")
    sleep_s = max(0.0, latency_ms / 1000.0)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        model = str(body.get("model") or "mock-model")
        stream = bool(body.get("stream"))
        created = int(time.time())

        if sleep_s > 0:
            await asyncio.sleep(sleep_s)

        if not stream:
            return JSONResponse(
                {
                    "id": "chatcmpl-fake-upstream",
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "OK"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                }
            )

        async def _sse():
            c1 = {
                "id": "chatcmpl-fake-stream",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}}],
            }
            c2 = {
                "id": "chatcmpl-fake-stream",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }
            yield f"data: {json.dumps(c1)}\n\n"
            yield f"data: {json.dumps(c2)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Local fake OpenAI upstream server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9099)
    parser.add_argument("--latency-ms", type=float, default=50.0)
    args = parser.parse_args()
    uvicorn.run(build_app(args.latency_ms), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
