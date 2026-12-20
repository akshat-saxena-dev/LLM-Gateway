r"""Phase 2 live cache proof (at most 6 requests A-F).

Uses gemini-3.1-flash-lite, max_tokens=300, temperature=0.
Uses background stdout drain thread so uvicorn never blocks on Windows pipe buffer.
Loads settings via Settings() and never prints keys, auth headers, or prompts.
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


def _fmt(label: str, r: httpx.Response, latency_ms: int) -> str:
    sim = r.headers.get("x-cache-similarity", "-")
    return (
        f"{label:<22} status={r.status_code} "
        f"x-cache-status={r.headers.get('x-cache-status', '-'):<12} "
        f"similarity={sim:<7} "
        f"provider={r.headers.get('x-provider-used', '-'):<7} "
        f"latency={latency_ms}ms"
    )


async def _run(base_url: str, keys: tuple[str, ...]) -> list[str]:
    key1 = keys[0]
    key2 = keys[1] if len(keys) > 1 else None
    prompt_a = "What is the capital of France?"
    prompt_c = "Which city is France's capital?"
    prompt_d = "What is the capital of Germany?"

    rows: list[str] = []
    async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
        def _body(text: str) -> dict:
            return {
                "model": MODEL,
                "max_tokens": MAX_TOKENS,
                "temperature": TEMPERATURE,
                "messages": [{"role": "user", "content": text}],
            }

        # A: miss
        t0 = time.monotonic()
        r_a = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key1}"},
            json=_body(prompt_a),
        )
        rows.append(_fmt("A (expect miss)", r_a, int((time.monotonic() - t0) * 1000)))

        # Wait briefly for background Redis + Neon semantic cache writes to finish
        await asyncio.sleep(3.5)

        # B: exact_hit
        t0 = time.monotonic()
        r_b = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key1}"},
            json=_body(prompt_a),
        )
        rows.append(_fmt("B (expect exact_hit)", r_b, int((time.monotonic() - t0) * 1000)))

        # C: semantic_hit
        t0 = time.monotonic()
        r_c = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key1}"},
            json=_body(prompt_c),
        )
        rows.append(_fmt("C (expect sem_hit)", r_c, int((time.monotonic() - t0) * 1000)))

        # D: entity changed -> miss
        t0 = time.monotonic()
        r_d = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key1}"},
            json=_body(prompt_d),
        )
        rows.append(_fmt("D (expect miss)", r_d, int((time.monotonic() - t0) * 1000)))

        # E: bypass header
        t0 = time.monotonic()
        r_e = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key1}", "x-cache": "bypass"},
            json=_body(prompt_a),
        )
        rows.append(_fmt("E (expect bypass)", r_e, int((time.monotonic() - t0) * 1000)))

        # F: cross-key isolation
        if key2 is not None:
            t0 = time.monotonic()
            r_f = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key2}"},
                json=_body(prompt_a),
            )
            rows.append(_fmt("F (expect miss k2)", r_f, int((time.monotonic() - t0) * 1000)))
        else:
            rows.append(
                "F (expect miss k2)     SKIPPED (only 1 key configured in GATEWAY_API_KEYS)"
            )

    return rows


def main() -> int:
    settings = Settings()
    keys = settings.parsed_gateway_keys()
    if not keys:
        print("ERROR: No gateway keys configured.", file=sys.stderr)
        return 1

    port = 18083
    base_url = f"http://127.0.0.1:{port}"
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
    )

    def _drain() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            logs.append(line.rstrip("\n"))

    t = threading.Thread(target=_drain, daemon=True)
    t.start()
    try:
        asyncio.run(_wait_for_server(base_url, proc))
        rows = asyncio.run(_run(base_url, keys))
        # Allow any hit-count background update to flush
        time.sleep(1.0)
        print("\n=== PHASE 2 LIVE CACHE PROOF (A-F) ===")
        for row in rows:
            print(row)
        print("======================================")
        print("\n=== SEMANTIC LOOKUP / CACHE LOG EVENTS ===")
        for line in logs:
            if "semantic_lookup_" in line or "chat_cache_" in line or "semantic_cache_" in line:
                try:
                    obj = json.loads(line)
                    print(json.dumps(obj, ensure_ascii=False))
                except ValueError:
                    print(line)
        print("==========================================\n")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        t.join(timeout=2)


if __name__ == "__main__":
    raise SystemExit(main())
