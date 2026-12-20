r"""Phase 3 live proof (4 chat calls total, max 5 chat / 10 embed, run ONCE).

Does NOT flush Redis or read/print .env. Uses background stdout drain thread.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
import uuid

import httpx

from gateway.core.config import Settings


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


def _fmt(label: str, r: httpx.Response, ms: int) -> str:
    return (
        f"{label:<22} status={r.status_code} "
        f"cache={r.headers.get('x-cache-status', '-'):<10} "
        f"strategy={r.headers.get('x-route-strategy', '-'):<10} "
        f"reason={r.headers.get('x-route-reason', '-'):<20} "
        f"served={r.headers.get('x-model-served', '-'):<22} "
        f"fb={r.headers.get('x-fallback-used', '-'):<5} "
        f"latency={ms}ms"
    )


def main() -> int:
    settings = Settings()
    keys = settings.parsed_gateway_keys()
    if not keys:
        print("ERROR: No gateway keys configured.", file=sys.stderr)
        return 1

    run_id = uuid.uuid4().hex[:8]
    sys_msg = f"Answer concisely. run_id={run_id}"
    port = 18087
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

        async def _run() -> list[str]:
            rows: list[str] = []
            hdrs = {"Authorization": f"Bearer {keys[0]}"}
            async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as c:
                # (1) auto + simple
                simple_body = {
                    "model": "auto",
                    "max_tokens": 120,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": "What is the capital of Canada?"},
                    ],
                }
                t0 = time.monotonic()
                r1 = await c.post("/v1/chat/completions", headers=hdrs, json=simple_body)
                rows.append(_fmt("1. auto+simple", r1, int((time.monotonic() - t0) * 1000)))

                # (2) auto + hard
                hard_body = {
                    "model": "auto",
                    "max_tokens": 200,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {
                            "role": "user",
                            "content": (
                                "Prove the derivative equation for x^2 and implement "
                                "a gradient descent step in Python step-by-step."
                            ),
                        },
                    ],
                }
                t0 = time.monotonic()
                r2 = await c.post("/v1/chat/completions", headers=hdrs, json=hard_body)
                rows.append(_fmt("2. auto+hard", r2, int((time.monotonic() - t0) * 1000)))

                # (3) explicit model
                exp_body = {
                    "model": "gemini-3.1-flash-lite",
                    "max_tokens": 80,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": "Name one primary color."},
                    ],
                }
                t0 = time.monotonic()
                r3 = await c.post("/v1/chat/completions", headers=hdrs, json=exp_body)
                rows.append(_fmt("3. explicit", r3, int((time.monotonic() - t0) * 1000)))

                # Wait briefly so background exact write from (1) completes
                await asyncio.sleep(2.0)

                # (4) repeat of (1) -> exact_hit with routing headers
                t0 = time.monotonic()
                r4 = await c.post("/v1/chat/completions", headers=hdrs, json=simple_body)
                rows.append(_fmt("4. auto+simple (hit)", r4, int((time.monotonic() - t0) * 1000)))
            return rows

        rows = asyncio.run(_run())
        print(f"\n=== PHASE 3 LIVE PROOF (run_id={run_id}) ===")
        for row in rows:
            print(row)
        print("=============================================")
        print("\n=== ROUTE_DECISION & SEMANTIC/EMBED EVENTS ===")
        embed_tokens_total = 0
        for line in logs:
            if (
                '"route_decision"' in line
                or '"semantic_lookup_' in line
                or '"chat_completion_succeeded"' in line
            ):
                try:
                    obj = json.loads(line)
                    embed_tokens_total += int(obj.get("embedding_tokens") or 0)
                    print(json.dumps(obj, ensure_ascii=False))
                except ValueError:
                    print(line)
        print(f"Total reported embedding_tokens from logs: {embed_tokens_total}")
        print()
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
