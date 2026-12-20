r"""Live smoke test for Phase 1 LLM Gateway (minimal spend, free-tier aware).

Usage (from repo root, with Redis running via `docker compose up -d redis`):
    .\.venv\Scripts\python.exe scripts/smoke_test.py

To start the gateway server manually in PowerShell instead:
    .\.venv\Scripts\uvicorn.exe gateway.main:app --host 127.0.0.1 --port 8000
    .\.venv\Scripts\python.exe scripts/smoke_test.py --base-url http://127.0.0.1:8000

Security contract:
- Loads settings via gateway.core.config.Settings (never reads/prints .env directly).
- Keeps gateway API key in memory only; never prints keys, auth headers, or prompts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from dataclasses import dataclass

import httpx
from openai import OpenAI

from gateway.core.config import Settings

SMOKE_MODELS = [
    "openai/gpt-oss-20b",
    "gemini-3.8-flash",
]

PROMPT_TEXT = "Say OK"
MAX_TOKENS = 50
CLIENT_TIMEOUT_SECONDS = 45.0


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


def _safe_error_summary(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            err = data["error"]
            return f"HTTP {response.status_code} code={err.get('code')} msg={err.get('message')}"
    except Exception:
        pass
    return f"HTTP {response.status_code} body={response.text[:160]!r}"


async def _wait_for_server(
    base_url: str,
    proc: subprocess.Popen[str] | None = None,
    timeout_s: float = 30.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout is not None else ""
                raise RuntimeError(
                    f"Gateway server exited early with code {proc.returncode}:\n{out}"
                )
            try:
                r = await client.get(f"{base_url}/health")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.25)
    if proc is not None:
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
        raise RuntimeError(
            f"Gateway server did not become healthy at {base_url} within {timeout_s}s:\n{out}"
        )
    raise RuntimeError(f"Gateway server did not become healthy at {base_url} within {timeout_s}s")


async def run_smoke(base_url: str, api_key: str) -> list[CheckResult]:
    results: list[CheckResult] = []
    auth_headers = {"Authorization": f"Bearer {api_key}"}

    async with httpx.AsyncClient(base_url=base_url, timeout=CLIENT_TIMEOUT_SECONDS) as client:
        # 1. GET /health
        r = await client.get("/health")
        results.append(
            CheckResult(
                "GET /health",
                r.status_code == 200 and r.json().get("status") == "ok",
                f"status={r.status_code} body={r.text}",
            )
        )

        # 2. GET /ready
        r = await client.get("/ready")
        results.append(
            CheckResult(
                "GET /ready",
                r.status_code in (200, 503),
                f"status={r.status_code} checks={r.json().get('checks')}",
            )
        )

        # 3. Wrong key -> 401 OpenAI error format
        r = await client.get("/v1/models", headers={"Authorization": "Bearer wrong-key-smoke"})
        ok_401 = (
            r.status_code == 401
            and isinstance(r.json().get("error"), dict)
            and r.json()["error"].get("code") == "invalid_api_key"
        )
        results.append(
            CheckResult(
                "Wrong key -> 401 OpenAI error",
                ok_401,
                f"status={r.status_code} code={r.json().get('error', {}).get('code')}",
            )
        )

        # 4. One tiny non-streaming request per model
        for model in SMOKE_MODELS:
            t0 = time.monotonic()
            try:
                r = await client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json={
                        "model": model,
                        "max_tokens": MAX_TOKENS,
                        "messages": [{"role": "user", "content": PROMPT_TEXT}],
                    },
                    timeout=CLIENT_TIMEOUT_SECONDS,
                )
            except httpx.RequestError as exc:
                latency_ms = int((time.monotonic() - t0) * 1000)
                res = CheckResult(
                    f"chat:{model}",
                    False,
                    f"exception={type(exc).__name__} latency={latency_ms}ms",
                )
                results.append(res)
                print(f"[{'PASS' if res.passed else 'FAIL'}] {res.name}: {res.detail}", flush=True)
                continue
            latency_ms = int((time.monotonic() - t0) * 1000)
            if r.status_code == 200:
                body = r.json()
                usage = body.get("usage", {})
                choices = body.get("choices") or []
                content = ""
                if choices and isinstance(choices[0].get("message"), dict):
                    content = str(choices[0]["message"].get("content") or "")
                non_empty = len(content.strip()) > 0
                req_hdr = r.headers.get("x-model-requested", "?")
                served_hdr = r.headers.get("x-model-served", "?")
                fb_hdr = r.headers.get("x-fallback-used", "?")
                provider_used = r.headers.get("x-provider-used", "?")
                route_reason = r.headers.get("x-route-reason", "?")
                detail = (
                    f"status=200 req={req_hdr} served={served_hdr} fallback={fb_hdr} "
                    f"provider={provider_used} reason={route_reason} tokens={usage} "
                    f"latency={latency_ms}ms non_empty={non_empty}"
                )
                res = CheckResult(f"chat:{model}", True, detail)
            else:
                detail = f"{_safe_error_summary(r)} latency={latency_ms}ms"
                res = CheckResult(f"chat:{model}", False, detail)
            results.append(res)
            print(f"[{'PASS' if res.passed else 'FAIL'}] {res.name}: {res.detail}", flush=True)

        # 5. One streaming request ends with data: [DONE]
        done_seen = False
        chunks_seen = 0
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=auth_headers,
            json={
                "model": "gemini-3.1-flash-lite",
                "max_tokens": 30,
                "stream": True,
                "messages": [{"role": "user", "content": PROMPT_TEXT}],
            },
        ) as resp:
            if resp.status_code == 200:
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        data = line[5:].strip()
                        if data == "[DONE]":
                            done_seen = True
                            break
                        chunks_seen += 1
        results.append(
            CheckResult(
                "stream ends with [DONE]",
                done_seen,
                f"chunks={chunks_seen} done_seen={done_seen}",
            )
        )

        # 6. Streaming request cancelled midway
        mid_chunks = 0
        cancelled_ok = False
        try:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "gemini-3.1-flash-lite",
                    "max_tokens": 120,
                    "stream": True,
                    "messages": [
                        {"role": "user", "content": "Count from 1 to 50 separated by spaces."}
                    ],
                },
            ) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        mid_chunks += 1
                        if mid_chunks >= 1:
                            cancelled_ok = True
                            break
        except Exception as exc:
            cancelled_ok = mid_chunks >= 1
            detail = f"chunks_before_cancel={mid_chunks} exc={type(exc).__name__}"
        else:
            detail = f"chunks_before_cancel={mid_chunks} closed_cleanly={cancelled_ok}"
        results.append(CheckResult("stream cancel midway", cancelled_ok, detail))

        # 7. OpenAI Python SDK call with only base_url changed
        try:
            sdk = OpenAI(
                base_url=f"{base_url}/v1",
                api_key=api_key,
                timeout=CLIENT_TIMEOUT_SECONDS,
                max_retries=0,
            )
            sdk_resp = await asyncio.to_thread(
                lambda: sdk.chat.completions.create(
                    model="gemini-3.1-flash-lite",
                    max_tokens=20,
                    messages=[{"role": "user", "content": PROMPT_TEXT}],
                )
            )
            sdk_content = sdk_resp.choices[0].message.content or ""
            results.append(
                CheckResult(
                    "OpenAI SDK compatibility",
                    bool(sdk_resp.id),
                    f"model={sdk_resp.model} non_empty={bool(sdk_content.strip())}",
                )
            )
        except Exception as exc:
            results.append(
                CheckResult("OpenAI SDK compatibility", False, f"{type(exc).__name__}: {exc}")
            )

        # 8. 11 rapid requests to openai/gpt-oss-20b (spread slightly, run ONCE only)
        burst_statuses: dict[str, int] = {}
        fallback_count = 0
        crashed = False

        async def _burst_one(idx: int):
            await asyncio.sleep(idx * 0.05)
            return await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "openai/gpt-oss-20b",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": PROMPT_TEXT}],
                },
                timeout=CLIENT_TIMEOUT_SECONDS,
            )

        burst_resps = await asyncio.gather(
            *[_burst_one(i) for i in range(11)],
            return_exceptions=True,
        )
        for item in burst_resps:
            if isinstance(item, BaseException):
                crashed = True
                key = type(item).__name__
            else:
                key = str(item.status_code)
                if item.status_code == 200 and item.headers.get("x-route-reason") == "fallback":
                    fallback_count += 1
                elif item.status_code >= 500:
                    crashed = True
            burst_statuses[key] = burst_statuses.get(key, 0) + 1

        saw_fallback_or_429 = fallback_count > 0 or burst_statuses.get("429", 0) > 0
        results.append(
            CheckResult(
                "11 rapid Groq requests",
                (not crashed) and saw_fallback_or_429,
                f"statuses={json.dumps(burst_statuses)} fallbacks={fallback_count}",
            )
        )

    return results


def _print_table(results: list[CheckResult]) -> None:
    width = max(len(r.name) for r in results) + 2
    print("\n" + "=" * 96)
    print(f"{'CHECK'.ljust(width)} {'STATUS':<8} DETAIL")
    print("-" * 96)
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"{r.name.ljust(width)} {status:<8} {r.detail}")
    print("=" * 96)
    passed = sum(1 for r in results if r.passed)
    print(f"Summary: {passed}/{len(results)} checks passed\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live smoke test for LLM Gateway")
    parser.add_argument("--base-url", default="", help="Existing server URL (optional)")
    parser.add_argument("--port", type=int, default=18080, help="Port when auto-starting server")
    args = parser.parse_args()

    settings = Settings()
    keys = settings.parsed_gateway_keys()
    if not keys:
        print(
            "ERROR: No gateway API keys configured in Settings (GATEWAY_API_KEYS).",
            file=sys.stderr,
        )
        return 1
    api_key = keys[0]

    proc: subprocess.Popen[str] | None = None
    base_url = args.base_url.rstrip("/") if args.base_url else f"http://127.0.0.1:{args.port}"

    try:
        if not args.base_url:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "gateway.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(args.port),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            asyncio.run(_wait_for_server(base_url, proc=proc, timeout_s=30.0))

        results = asyncio.run(run_smoke(base_url, api_key))
        _print_table(results)

        if proc is not None and proc.stdout is not None:
            proc.terminate()
            try:
                out, _ = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, _ = proc.communicate()
            cancel_lines = [
                line for line in out.splitlines() if "client_disconnected_mid_stream" in line
            ]
            print(f"Server disconnect log entries captured: {len(cancel_lines)}")
            for line in cancel_lines:
                print(f"  {line}")

        return 0 if all(r.passed for r in results) else 1
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
