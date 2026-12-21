"""Local load test against a separate-process fake upstream server.

Starts:
- fake upstream (scripts/fake_upstream.py) on 127.0.0.1:9099 with fixed 50ms latency
- gateway (uvicorn) on 127.0.0.1:8011 pointing at fake upstream via operator overrides,
  using isolated Redis DB 15 (never touches DB 0, never flushes Redis), high test limits,
  and an ephemeral test API key / admin key.

All three processes share one Windows machine, so reported numbers are a lower bound
for the gateway and NOT production benchmarks.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx

FAKE_PORT = 9099
GATEWAY_PORT = 8011
FAKE_LATENCY_MS = 50.0
TEST_KEY = "loadtest-key-local-only"
ADMIN_KEY = "loadtest-admin-local-only"
REDIS_URL_ISOLATED = "redis://localhost:6379/15"
REQUESTS_PER_LEVEL = {10: 120, 50: 300, 200: 600}


def _drain_stream(stream) -> None:
    try:
        for _ in stream:
            pass
    except Exception:
        pass


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return round(s[idx], 2)


async def _wait_ready(url: str, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            try:
                r = await client.get(url)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.15)
    raise RuntimeError(f"Service did not become ready at {url}")


async def _run_level(
    client: httpx.AsyncClient,
    concurrency: int,
    total_requests: int,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    hdrs = {"Authorization": f"Bearer {TEST_KEY}"}
    by_kind: dict[str, list[float]] = {"exact_hit": [], "miss": [], "stream": []}
    blended: list[float] = []
    errors = 0

    async def _one(i: int) -> None:
        nonlocal errors
        mod = i % 3
        if mod == 0:
            kind = "exact_hit"
            payload = {
                "model": "gemini-3.1-flash-lite",
                "messages": [{"role": "user", "content": "warmup exact prompt"}],
            }
        elif mod == 1:
            kind = "miss"
            payload = {
                "model": "gemini-3.1-flash-lite",
                "messages": [{"role": "user", "content": f"unique load {concurrency}-{i}"}],
            }
        else:
            kind = "stream"
            payload = {
                "model": "gemini-3.1-flash-lite",
                "stream": True,
                "messages": [{"role": "user", "content": f"stream load {concurrency}-{i}"}],
            }

        async with sem:
            t0 = time.monotonic()
            try:
                if kind == "stream":
                    async with client.stream(
                        "POST", "/v1/chat/completions", headers=hdrs, json=payload
                    ) as resp:
                        if resp.status_code != 200:
                            errors += 1
                            return
                        async for _ in resp.aiter_lines():
                            pass
                else:
                    resp = await client.post("/v1/chat/completions", headers=hdrs, json=payload)
                    if resp.status_code != 200:
                        errors += 1
                        return
            except Exception:
                errors += 1
                return
            ms = (time.monotonic() - t0) * 1000.0
            blended.append(ms)
            by_kind[kind].append(ms)

    t_start = time.monotonic()
    await asyncio.gather(*[_one(i) for i in range(total_requests)])
    elapsed = max(0.001, time.monotonic() - t_start)

    metrics_resp = await client.get(
        "/internal/metrics", headers={"Authorization": f"Bearer {ADMIN_KEY}"}
    )
    usage_drops = 0
    if metrics_resp.status_code == 200:
        usage_drops = int((metrics_resp.json().get("usage_queue") or {}).get("dropped", 0))

    def _stats(vals: list[float], subtract_fake: bool) -> dict[str, float]:
        p50 = _pct(vals, 50)
        p95 = _pct(vals, 95)
        p99 = _pct(vals, 99)
        return {
            "n": len(vals),
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
            "overhead_p50_ms": round(p50 - FAKE_LATENCY_MS, 2) if subtract_fake else p50,
        }

    return {
        "concurrency": concurrency,
        "requests": total_requests,
        "throughput_rps": round(total_requests / elapsed, 2),
        "error_rate": round(errors / total_requests, 4),
        "usage_queue_dropped": usage_drops,
        "blended": _stats(blended, subtract_fake=False),
        "exact_hit": _stats(by_kind["exact_hit"], subtract_fake=False),
        "miss": _stats(by_kind["miss"], subtract_fake=True),
        "stream": _stats(by_kind["stream"], subtract_fake=True),
    }


async def _amain() -> int:
    py = sys.executable
    fake_proc = subprocess.Popen(
        [
            py,
            "scripts/fake_upstream.py",
            "--port",
            str(FAKE_PORT),
            "--latency-ms",
            str(FAKE_LATENCY_MS),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    threading.Thread(target=_drain_stream, args=(fake_proc.stdout,), daemon=True).start()

    gw_env = dict(os.environ)
    gw_env.update(
        {
            "GEMINI_API_KEY": "fake-gemini-key",
            "GROQ_API_KEY": "fake-groq-key",
            "GEMINI_BASE_URL_OVERRIDE": f"http://127.0.0.1:{FAKE_PORT}",
            "GROQ_BASE_URL_OVERRIDE": f"http://127.0.0.1:{FAKE_PORT}",
            "GATEWAY_API_KEYS": TEST_KEY,
            "ADMIN_API_KEY": ADMIN_KEY,
            "REDIS_URL": REDIS_URL_ISOLATED,
            "DATABASE_URL": "",
            "MODELS_CONFIG_PATH": "evals/load_test_models.yaml",
            "MAX_CONCURRENCY_GLOBAL": "256",
            "MAX_CONCURRENCY_PER_KEY": "256",
            "RATE_LIMIT_RPM_PER_KEY": "100000",
            "DAILY_SPEND_CAP_PER_KEY_USD": "1000",
            "DAILY_SPEND_CAP_GLOBAL_USD": "1000",
            "USAGE_SINK": "jsonl",
            "USAGE_JSONL_PATH": "evals/runs/loadtest_usage.jsonl",
            "LOG_LEVEL": "ERROR",
        }
    )
    gw_proc = subprocess.Popen(
        [
            py,
            "-m",
            "uvicorn",
            "gateway.main:create_app",
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            str(GATEWAY_PORT),
            "--log-level",
            "error",
        ],
        env=gw_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    threading.Thread(target=_drain_stream, args=(gw_proc.stdout,), daemon=True).start()

    try:
        await _wait_ready(f"http://127.0.0.1:{FAKE_PORT}/health")
        await _wait_ready(f"http://127.0.0.1:{GATEWAY_PORT}/health")

        limits = httpx.Limits(max_connections=300, max_keepalive_connections=300)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{GATEWAY_PORT}",
            timeout=30.0,
            limits=limits,
        ) as client:
            # Warm up exact-hit prompt before measurement
            w = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={
                    "model": "gemini-3.1-flash-lite",
                    "messages": [{"role": "user", "content": "warmup exact prompt"}],
                },
            )
            if w.status_code != 200:
                raise RuntimeError(f"Warmup failed: {w.status_code} {w.text}")
            await asyncio.sleep(0.3)

            results = []
            for conc, count in REQUESTS_PER_LEVEL.items():
                results.append(await _run_level(client, conc, count))

        out = {
            "environment": "Windows single-machine (load generator + gateway + fake upstream)",
            "redis_url": REDIS_URL_ISOLATED,
            "fake_latency_ms": FAKE_LATENCY_MS,
            "results": results,
        }
        out_path = Path("evals/runs/load_test_results.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return 0
    finally:
        gw_proc.terminate()
        fake_proc.terminate()
        gw_proc.wait(timeout=5)
        fake_proc.wait(timeout=5)


def main() -> int:
    return asyncio.run(_amain())


if __name__ == "__main__":
    raise SystemExit(main())
