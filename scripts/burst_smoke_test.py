r"""Targeted 11-request live burst smoke test (run ONCE, client timeout 45s).

Uses a background pipe-reader thread for uvicorn stdout/stderr so the Windows OS
pipe buffer can NEVER fill and deadlock the gateway's event loop.

Usage:
    .\.venv\Scripts\python.exe scripts/burst_smoke_test.py
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time

import httpx

from gateway.core.config import Settings

CLIENT_TIMEOUT_SECONDS = 45.0
BURST_SIZE = 11


async def _wait_for_server(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 30.0):
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited early with code {proc.returncode}")
            try:
                r = await client.get(f"{base_url}/health")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.25)
    raise RuntimeError(f"Server not healthy within {timeout_s}s")


async def _run_burst(base_url: str, api_key: str) -> tuple[dict[str, int], int, int, list[str]]:
    headers = {"Authorization": f"Bearer {api_key}"}
    statuses: dict[str, int] = {}
    fallbacks = 0
    latencies: list[int] = []
    rows: list[str] = []

    async def _one(client: httpx.AsyncClient, idx: int) -> None:
        nonlocal fallbacks
        t0 = time.monotonic()
        try:
            r = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "openai/gpt-oss-20b",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "Say OK"}],
                },
                timeout=CLIENT_TIMEOUT_SECONDS,
            )
            ms = int((time.monotonic() - t0) * 1000)
            latencies.append(ms)
            code = str(r.status_code)
            statuses[code] = statuses.get(code, 0) + 1
            served = r.headers.get("x-model-served", "-")
            fb = r.headers.get("x-fallback-used", "-")
            err_code = ""
            if r.status_code == 200 and fb == "true":
                fallbacks += 1
            elif r.status_code != 200:
                try:
                    err_code = str(r.json().get("error", {}).get("code", ""))
                except Exception:
                    err_code = ""
            rows.append(
                f"req-{idx:02d}  status={code:<4}  latency={ms:>5}ms  "
                f"served={served:<22}  fallback={fb:<5}  {err_code}"
            )
        except Exception as exc:
            ms = int((time.monotonic() - t0) * 1000)
            latencies.append(ms)
            key = type(exc).__name__
            statuses[key] = statuses.get(key, 0) + 1
            rows.append(f"req-{idx:02d}  status={key:<12}  latency={ms:>5}ms")

    async with httpx.AsyncClient(base_url=base_url, timeout=CLIENT_TIMEOUT_SECONDS) as client:
        await asyncio.gather(*[_one(client, i) for i in range(BURST_SIZE)])

    return statuses, fallbacks, max(latencies, default=0), rows


def main() -> int:
    settings = Settings()
    keys = settings.parsed_gateway_keys()
    if not keys:
        print("ERROR: No gateway keys configured.", file=sys.stderr)
        return 1

    port = 18081
    base_url = f"http://127.0.0.1:{port}"
    log_lines: list[str] = []

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "gateway.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def _drain_stdout() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            log_lines.append(line.rstrip("\n"))

    drain_thread = threading.Thread(target=_drain_stdout, daemon=True)
    drain_thread.start()

    try:
        asyncio.run(_wait_for_server(base_url, proc))
        statuses, fallbacks, max_ms, rows = asyncio.run(_run_burst(base_url, keys[0]))
        print("\n=== 11-REQUEST BURST RESULTS ===")
        for row in sorted(rows):
            print(row)
        print("================================")
        print(f"Per-status counts : {json.dumps(statuses, sort_keys=True)}")
        print(f"Fallbacks used    : {fallbacks}")
        print(f"Max latency       : {max_ms} ms")
        has_timeout = any("Timeout" in k for k in statuses)
        return 1 if has_timeout else 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        drain_thread.join(timeout=2)


if __name__ == "__main__":
    raise SystemExit(main())
