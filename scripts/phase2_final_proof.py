r"""Final Phase 2 live proof (Part C, run ONCE).

Budget: <= 8 chat calls, <= 12 embedding calls.
Uses SEMANTIC_LOOKUP_MODE=wait, gemini-3.1-flash-lite, temperature=0, max_tokens=300,
a fresh random run_id in the system prompt, and key 2 for F. Does NOT flush Redis.
Then runs ONE test-only semantic-hit demonstration with SEMANTIC_CACHE_THRESHOLD=0.80
(via env override for that subprocess only, NOT a recommended production setting).
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
import uuid

import httpx

from gateway.core.config import Settings

MODEL = "gemini-3.1-flash-lite"
MAX_TOKENS = 300
TEMPERATURE = 0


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


def _spawn(port: int, extra_env: dict[str, str]):
    env = dict(os.environ)
    env.update(extra_env)
    logs: list[str] = []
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
        env=env,
    )

    def _drain() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            logs.append(line.rstrip("\n"))

    t = threading.Thread(target=_drain, daemon=True)
    t.start()
    return proc, logs, t


def _fmt(label: str, r: httpx.Response, ms: int) -> str:
    sim = r.headers.get("x-cache-similarity", "-")
    return (
        f"{label:<28} status={r.status_code} "
        f"x-cache-status={r.headers.get('x-cache-status', '-'):<12} "
        f"sim={sim:<7} "
        f"provider={r.headers.get('x-provider-used', '-'):<7} "
        f"latency={ms}ms"
    )


async def _post(client: httpx.AsyncClient, key: str, sys_msg: str, text: str, extra=None):
    hdrs = {"Authorization": f"Bearer {key}"}
    if extra:
        hdrs.update(extra)
    t0 = time.monotonic()
    r = await client.post(
        "/v1/chat/completions",
        headers=hdrs,
        json={
            "model": MODEL,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": text},
            ],
        },
    )
    return r, int((time.monotonic() - t0) * 1000)


def _stop(proc: subprocess.Popen[str], thread: threading.Thread) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    thread.join(timeout=2)


def main() -> int:
    settings = Settings()
    keys = settings.parsed_gateway_keys()
    if len(keys) < 2:
        print("ERROR: Need 2 keys in GATEWAY_API_KEYS for cross-key proof.", file=sys.stderr)
        return 1

    run_id = uuid.uuid4().hex[:8]
    sys_msg = f"Answer concisely. run_id={run_id}"
    prompt_a = "What is the capital of Japan?"
    prompt_c = "Which city is the capital of Japan?"
    prompt_d = "What is the capital of Italy?"
    prompt_demo = "What is the capital city of Japan?"

    rows: list[str] = []
    # --- Server 1: production threshold 0.92, wait mode ---
    proc1, logs1, t1 = _spawn(18085, {"SEMANTIC_LOOKUP_MODE": "wait"})
    try:
        asyncio.run(_wait_for_server("http://127.0.0.1:18085", proc1))

        async def _run_prod() -> None:
            async with httpx.AsyncClient(base_url="http://127.0.0.1:18085", timeout=30.0) as c:
                r_a, ms = await _post(c, keys[0], sys_msg, prompt_a)
                rows.append(_fmt("A (expect miss)", r_a, ms))
                await asyncio.sleep(5.0)  # allow background store (6s timeout) to finish

                r_b, ms = await _post(c, keys[0], sys_msg, prompt_a)
                rows.append(_fmt("B (expect exact_hit)", r_b, ms))

                r_c, ms = await _post(c, keys[0], sys_msg, prompt_c)
                rows.append(_fmt("C (expect miss @0.92)", r_c, ms))

                r_d, ms = await _post(c, keys[0], sys_msg, prompt_d)
                rows.append(_fmt("D (Italy, expect miss)", r_d, ms))

                r_e, ms = await _post(c, keys[0], sys_msg, prompt_a, {"x-cache": "bypass"})
                rows.append(_fmt("E (expect bypass)", r_e, ms))

                r_f, ms = await _post(c, keys[1], sys_msg, prompt_a)
                rows.append(_fmt("F (key2, expect miss)", r_f, ms))

                await asyncio.sleep(5.0)
                r_g, ms = await _post(c, keys[0], sys_msg, prompt_a)
                rows.append(_fmt("G (after 5s, exact_hit)", r_g, ms))

        asyncio.run(_run_prod())
        time.sleep(2.0)
    finally:
        _stop(proc1, t1)

    # --- Server 2: TEST-ONLY env override threshold=0.80 (demonstration only) ---
    proc2, logs2, t2 = _spawn(
        18086,
        {"SEMANTIC_LOOKUP_MODE": "wait", "SEMANTIC_CACHE_THRESHOLD": "0.80"},
    )
    try:
        asyncio.run(_wait_for_server("http://127.0.0.1:18086", proc2))

        async def _run_demo() -> None:
            async with httpx.AsyncClient(base_url="http://127.0.0.1:18086", timeout=30.0) as c:
                r_h, ms = await _post(c, keys[0], sys_msg, prompt_demo)
                rows.append(_fmt("C_demo (@0.80 override)", r_h, ms))

        asyncio.run(_run_demo())
        time.sleep(1.0)
    finally:
        _stop(proc2, t2)

    print(f"\n=== FINAL PHASE 2 LIVE PROOF (run_id={run_id}) ===")
    for row in rows:
        print(row)
    print("====================================================")

    print("\n=== LOGGED SEMANTIC / STORE EVENTS (server 1, threshold=0.92) ===")
    for line in logs1:
        if "semantic_lookup_" in line or "semantic_store_" in line:
            try:
                print(json.dumps(json.loads(line), ensure_ascii=False))
            except ValueError:
                print(line)

    print("\n=== LOGGED SEMANTIC / STORE EVENTS (server 2, threshold=0.80 DEMO ONLY) ===")
    for line in logs2:
        if "semantic_lookup_" in line or "chat_cache_semantic_hit" in line:
            try:
                print(json.dumps(json.loads(line), ensure_ascii=False))
            except ValueError:
                print(line)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
