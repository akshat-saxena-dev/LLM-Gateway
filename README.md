# LLM Gateway

![CI](https://github.com/akshat-saxena-dev/LLM-Gateway/actions/workflows/ci.yml/badge.svg)
🎥 [60-second demo](https://youtu.be/LEr5vxrcAmo)

OpenAI-compatible proxy (`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, `GET /ready`) with atomic rate/spend/quota limits, circuit breaking, exact + semantic caching, rule & classifier model routing, async usage logging, and an evaluation harness.

### Results at a glance
- **Exact cache speedup**: `exact_hit` p50 **20 ms** vs `miss` p50 **546 ms** (Day 1 `cache_only`).
- **Why raw cosine needs a verifier**: `'enable 2FA'` vs `'disable 2FA'` (**0.79**) outscored a true paraphrase (**0.78**).
- **Quota preservation**: `router_only` moved **22 of 30** eval requests off `openai/gpt-oss-120b`.
- **Verification**: **152** passing tests including real Redis/`pgvector` integration, chaos, and security suites.
- **Local load test**: ~**40 req/s**, **0%** error rate at `c=10` and `c=50` (single Windows machine, fake upstream `50 ms`).

### Why I built it / design decisions
- **Fail-open cache, fail-closed limits**: keep serving when Redis cache, `pgvector`, or embeddings fail; reject (`503`) if rate/spend limits cannot be checked.
- **Atomic Lua spend cap**: enforce per-key and global budgets safely under concurrency with reconciliation.
- **Immediate 429 failover**: record `Retry-After` as a Redis cooldown and skip to the next candidate with zero wait.
- **`race` vs `wait` semantic lookup**: default to `race` so slow embeddings (`984 ms` combined p50) never add tail latency when the upstream wins.
- **Deterministic verifier over raw cosine**: block negation, antonym, number, date, entity, and content-word mismatches regardless of cosine score.
- **Honest limitations**: small `n`, author-drafted datasets, PAWS mismatch, and notional free-tier costs are reported openly rather than overstated.

---

## Architecture

```mermaid
flowchart LR
    C[Client] --> MW["Middleware\n(X-Request-ID sanitize, body limit)"]
    MW --> AUTH["Auth + Limits\n(Bearer HMAC, RPM, concurrency, spend cap)"]
    AUTH --> EC["Redis Exact Cache"]
    EC -- "exact_hit" --> RESP[Response + Headers]
    EC -- "miss" --> R["Router\n(explicit | rules | classifier)"]
    R --> RACE["Semantic Lookup (pgvector HNSW + verifier)\nvs Upstream Chain (race | wait)"]
    RACE --> P["Providers\n(Gemini / Groq, circuit breaker, cooldown, cap)"]
    P --> RESP
    RESP --> Q["Async Bounded Usage Queue\n(JSONL default / Postgres optional)"]
```

---

## Quick Start (`docker compose`)

1. Copy `.env.example` to `.env` and fill in your keys (never commit `.env`):
   ```powershell
   Copy-Item .env.example .env
   ```
2. Start Redis, local `pgvector`, and the gateway:
   ```powershell
   docker compose up -d redis pgvector gateway
   ```
3. Verify health:
   ```powershell
   curl http://localhost:8000/health
   curl http://localhost:8000/ready
   ```

For Neon PostgreSQL setup, run the idempotent DDL in [sql/usage_logs.sql](sql/usage_logs.sql) in the Neon SQL Editor.

---

## Configuration

All environment variables are documented in [.env.example](.env.example). Key settings:
- **Providers & keys**: `GEMINI_API_KEY`, `GROQ_API_KEY`, `GATEWAY_API_KEYS`, `ADMIN_API_KEY` (required for `GET /internal/metrics`).
- **HMAC secret reconciliation**: `USAGE_HMAC_SECRET` is the dedicated env var used by `src/gateway/api/dependencies.py` for truncated HMAC-SHA256 `api_key_hash` values; if unset, `Settings` generates a random per-process secret and logs a warning without printing the secret. `API_KEY_HASH_SECRET` remains in `Settings` with the same ephemeral-fallback behavior and no hardcoded constant default.
- **Operator-only base-URL overrides**: `GEMINI_BASE_URL_OVERRIDE`, `GROQ_BASE_URL_OVERRIDE` (empty by default; logs a startup warning when set; never controllable by client request fields/headers; used only for local fake-upstream load testing).
- **Caching**: `SEMANTIC_CACHE_THRESHOLD=0.92`, `SEMANTIC_STRICT_SIMILARITY=0.95`, `SEMANTIC_CACHE_TIMEOUT_MS=2200`, `SEMANTIC_STORE_TIMEOUT_MS=6000`, `SEMANTIC_LOOKUP_MODE=race` (`race | wait`).
- **Routing & escalation**: `ROUTER_STRATEGY=rules` (`rules | classifier`), `ESCALATION_FLASH_DAILY_CAP=10` (shared across `gemini-3.6-flash` and `gemini-3.8-flash`), `MAX_TOTAL_ATTEMPTS=3`.
- **Observability**: `USAGE_SINK=jsonl` (`jsonl | postgres`), `USAGE_JSONL_PATH=evals/runs/usage.jsonl`, `USAGE_QUEUE_MAX_SIZE=1000`, `USAGE_BATCH_SIZE=50`.
- **CORS stance**: no `CORSMiddleware` is registered by default (same-origin / server-to-server only).

---

## Response Headers Reference

| Header | Description |
| --- | --- |
| `X-Request-ID` | Client-supplied ID if matching `[A-Za-z0-9._-]{1,64}`, else generated UUID (CRLF/over-long values replaced and never logged raw). |
| `X-Attempts` | Number of upstream attempts made (**non-streaming responses only**; omitted on streams because headers precede the first attempt). |
| `X-Cache-Status` | `exact_hit`, `semantic_hit`, `miss`, or `bypass`. |
| `X-Cache-Similarity` | Cosine similarity (4 decimals) when served from semantic cache. |
| `X-Model-Requested` | Model string sent by client (`auto` or explicit ID). |
| `X-Model-Served` | Model that served the response (for streams, reflects the **initial chosen model** because headers precede chunk 1). |
| `X-Provider-Used` | `gemini`, `groq`, or `cache`. |
| `X-Route-Strategy` | `explicit`, `rules`, `classifier`, or `rules_fallback`. |
| `X-Route-Reason` | Header-safe routing reason code. |
| `X-Fallback-Used` | `true` if a fallback model served the request, else `false`. |

---

## Measured Results

Every number below is directly traceable to the script or test named beside it:

### Semantic Cache Latency & Similarity (`scripts/measure_semantic_latency.py`, `scripts/diagnose_similarity.py`, `scripts/eval_cache_threshold.py`)
- **Gemini embedding (`gemini-embedding-001`, 768-dim, WAN)**: p50 **453 ms**, p95 **1500 ms** (cold first run 1500 ms, warm avg 541 ms).
- **Neon `pgvector` HNSW query** (`ef_search=100`, `iterative_scan=relaxed_order`): p50 **525 ms**, p95 **594 ms**.
- **Combined lookup**: p50 **984 ms**, p95 **2072 ms** — why `SEMANTIC_LOOKUP_MODE=race` is default.
- **Why raw cosine needs a verifier**: `'How do I enable 2FA?'` vs `'How do I disable 2FA?'` (opposite) scored **0.79**, above `'How do I enable 2FA?'` vs `'How can I turn on two-factor authentication?'` (paraphrase, **0.78**).
- **Offline sweep (`scripts/eval_cache_threshold.py`, `n=195`: `156` author + `39` third-party PAWS, `SEMANTIC_CACHE_THRESHOLD=0.92` unchanged)**:
  - **Verifier paraphrase acceptance**: `30.56%` overall (`22 / 72`).
  - **Verifier-OFF false-hit rate at `0.92` (`all`)**: **24.39%** (`CI 17.65%–32.68%`; `30 / 123`).
  - **Third-party PAWS (`n=39`) with verifier ON at `0.90–0.94`**: `13/20` paraphrase hits (`65%`), **`12/19` near-miss false hits** (`63.16%`, word-order/role-swap gap).
  - **Dominant author paraphrase rejection reason** (`scripts/diagnose_cache_pairs.py`): `unmatched_content_word` accounted for **33 of 43** author rejections (e.g., paraphrase vocabulary differences such as `explain`, `briefly`, `author`, `acronym`), and `entity_mismatch` accounted for `10`.
  - **Recommendation**: **no threshold change recommended**; data supports no strong claim.

### Routing Held-Out Evaluation (`evals/datasets/routing_heldout.yaml`, `n=36`)
| Router | Correct / Total | Accuracy | Wilson 95% CI | Pure In-Memory p50 | Pure In-Memory p95 |
| --- | --- | --- | --- | --- | --- |
| **`RuleRouter`** *(default)* | `30 / 36` | `83.33%` | `[68.11%, 92.13%]` | `10 µs` | `37 µs` |
| **`ClassifierRouter`** (`scikit-learn==1.10.0`) | `33 / 36` | `91.67%` | `[78.17%, 97.13%]` | `2740 µs` | `4671 µs` |

*(CIs overlap substantially; no statistical superiority claimed. `ROUTER_STRATEGY=rules` remains default.)*

**Owner blind & final relabeling (`scripts/eval_router_relabeled.py`, `RuleRouter` unchanged):**
- Held-out labels were redone blind by the project owner (**`29/36`** agreement with the original agent draft); **`3`** labels (`h08`, `h14`, `h17`) were revised after seeing disagreements (final **`32/36`** agreement). `expected_tier` was preserved untouched; `blind_label`, `blind_unsure`, and `reviewed_by_user_label` were added.
- **Agent labels (`expected_tier`)**: `RuleRouter` `30/36` (`83.33%`, CI `[68.11%, 92.13%]`) | `ClassifierRouter` `33/36` (`91.67%`, CI `[78.17%, 97.13%]`).
- **User blind labels (`blind_label`)**: `RuleRouter` `29/36` (`80.56%`, CI `[64.97%, 90.25%]`) | `ClassifierRouter` `28/36` (`77.78%`, CI `[61.92%, 88.28%]`).
- **User final labels (`reviewed_by_user_label`)**: `RuleRouter` `28/36` (`77.78%`, CI `[61.92%, 88.28%]`) | `ClassifierRouter` `29/36` (`80.56%`, CI `[64.97%, 90.25%]`).
- Tier boundaries are judgment-based and `n=36` produces wide, overlapping confidence intervals; do **not** claim one router beats the other. `RuleRouter` was **not** changed.

### Day 1 & Day 2 Gateway Evals (`scripts/summarize_evals.py` — do NOT compare latency across days)
| Day | Config | n | Checks Passed | Wilson 95% CI | Cache Status Counts | Served Models |
| --- | --- | --- | --- | --- | --- | --- |
| Day 1 | `strong_only` | 30 | `30 / 30` | `[88.65%, 100.00%]` | `bypass: 30` | `openai/gpt-oss-120b: 30` |
| Day 1 | `cache_only` | 30 | `30 / 30` | `[88.65%, 100.00%]` | `miss: 25`, `exact_hit: 5` | `openai/gpt-oss-120b: 30` |
| Day 2 | `router_only` | 30 | `30 / 30` | `[88.65%, 100.00%]` | `bypass: 30` | `gemini-3.1-flash-lite: 18`, `openai/gpt-oss-120b: 8`, `openai/gpt-oss-20b: 4` |
| Day 2 | `cache_router` | 30 | `30 / 30` | `[88.65%, 100.00%]` | `miss: 24`, `exact_hit: 5`, `semantic_hit: 1` | `gemini-3.1-flash-lite: 20`, `openai/gpt-oss-120b: 8`, `openai/gpt-oss-20b: 2` |

- Latency split by `cache_status`: Day 1 `strong_only` `bypass` p50 `605ms`/p95 `996ms`; `cache_only` `exact_hit` p50 `20ms`/p95 `27ms`, `miss` p50 `546ms`/p95 `1850ms`. Day 2 `router_only` `bypass` p50 `1207ms`/p95 `13000ms`; `cache_router` `exact_hit` p50 `42ms`/p95 `202ms`, `miss` p50 `2317ms`/p95 `10726ms`, `semantic_hit` `1936ms`.
- `router_only` moved `22` of `30` requests off `openai/gpt-oss-120b` (quota preservation; `$0` on free tier, notional list-price estimate only).
- **Note on `gpt-oss-20b` retries**: the earlier "5 of 6 took 2 attempts (`12.5–13.8s`)" finding came from `usage.jsonl` rows with latency `> 8s`; it is only per-item reproducible in future runs after Phase 5 Step 0 (`X-Request-ID` + `X-Attempts` recorded in `evals/cli.py`).

### Local Load Test (`scripts/load_test.py` — single Windows machine, fake upstream `50ms`, Redis DB 15, `evals/load_test_models.yaml`)
*Excludes the semantic/`pgvector` path (`DATABASE_URL=""`). Request counts: `120` at `c=10`, `300` at `c=50`, `600` at `c=200` (each split `1/3 exact_hit`, `1/3 miss`, `1/3 stream`).*

| Concurrency | Requests | Throughput (req/s) | Error Rate | Usage Drops | `exact_hit` p50 (ms) | `miss` p50 / overhead (ms) | `stream` p50 / overhead (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `10` | `120` | `40.04` | `0.00%` | `0` | `118.60` | `263.09` / `213.09` | `282.53` / `232.53` |
| `50` | `300` | `41.73` | `0.00%` | `0` | `661.52` | `1217.72` / `1167.72` | `1466.17` / `1416.17` |
| `200` | `600` | `34.39` | `1.50%`* | `0` | `2365.06` | `4104.43` / `4054.43` | `4558.04` / `4508.04` |

*\*At `c=200`, `9 / 600` requests errored (`3 exact_hit`, `6 miss`; `200/200` stream ok) due to single-process Windows event-loop / localhost contention (`p99` reached `16.1s`). Load generator, gateway, and fake upstream share one Windows machine; numbers are a local lower bound, not production benchmarks. CI passes on `ubuntu-24.04`, Python `3.12`, with Redis and `pgvector` service containers.*

---

## Known Limitations
- **Author-written data & single-agent authorship**: `RuleRouter`, `routing_train.jsonl` (`127` rows), `routing_heldout.yaml` (`36` rows), `eval_prompts.yaml` (`30` prompts), and the `156` author cache pairs were drafted by the same author.
- **Small `n`**: `36` routing cases, `30` eval prompts, `195` cache pairs (`39` third-party) yield wide Wilson 95% confidence intervals.
- **PAWS distribution mismatch**: third-party pairs are long Wikipedia statements with adversarial word swaps rather than short user queries.
- **Verifier recall & word-order gap**: overall paraphrase recall is ~`25%` (`30.56%` verifier acceptance before cosine cutoff), with no word-order/role-swap check (e.g., `paws_n04`, `paws_n18`).
- **`gpt-oss-20b` timeouts & tier mapping**: tier rules route some simple prompts to `openai/gpt-oss-20b`, which hit `12s` per-attempt timeouts on Day 2 (not changed).
- **Free-tier notional cost**: costs are notional paid-tier list-price estimates (`$0` on free tier).
- **Local-only load numbers**: single Windows machine sharing load generator, gateway, and fake upstream.
- **Quota reset boundary drift**: Groq resets daily quotas at **00:00 UTC** (matches `_day_bucket`); Gemini API resets at **midnight Pacific Time (PT)** (7–8 hour drift).
- **`joblib` / pickle trust**: only load locally generated, trusted `.joblib` artifacts for `ClassifierRouter`.

---

## Findings and Bugs Fixed
- **Explicit-model fallback bypassed escalation cap** (fixed in Phase 4): `idx > 0` fallback from an explicit model to `escalation_only` models (`gemini-3.6-flash` / `gemini-3.8-flash`) now enforces `reserve_escalation_slot` (`test_explicit_model_fallback_enforces_escalation_cap`).
- **`UsageRecord.cache_status` logged as `"error"` on semantic hits** (fixed in Phase 4): both `wait` and `race` semantic-hit return branches now update `usage_ctx` (`test_exactly_one_usage_record_on_race_cancelled_upstream_and_exception`).
- **Circular author labels**: author-written cache pairs share authorship with `verifier.py`, so `0/104` false hits on the author slice is circular.
- **PAWS dataset label error (`paws_n16`)**: removed identical-text pair (`cos=1.0000`) from `evals/datasets/cache_pairs.yaml` and documented in its header.
- **Streaming `UsageRecord.status_code` & `error_type`** (fixed in Phase 5): `stream_chat_completion` now records `200` on completion, upstream/gateway error status + `error_type` on pre-token or mid-stream failures, and `499` / `ClientDisconnect` on client disconnect (`test_stream_usage_record_statuses`).
- **Upstream JSON error message sanitization** (fixed in Phase 5): `OpenAICompatibleProvider._raise_for_status` returns a static client-facing message (provider name + HTTP status) and logs upstream `error.message` server-side truncated to 200 chars (`test_provider_error_sanitizes_upstream_json_message`).
- **`QueueListener` test race** (fixed in Phase 4): tests reading `capsys.readouterr().out` after requests now flush via `stop_logging()` before reading stdout.
- **GitHub Actions CI collection failure** (fixed): added `"."` to `[tool.pytest.ini_options] pythonpath` in `pyproject.toml`, added `scripts/__init__.py`, exported `LOCAL_PGVECTOR_URL` in `.github/workflows/ci.yml`, and switched CI to `python -m pytest -q`.

---

## How to Run Tests, Evals, and Load Test

```powershell
# Start local dependencies
docker compose up -d redis pgvector

# Lint and full test suite (all offline / local containers, 0 real provider calls)
.\.venv\Scripts\ruff.exe check src tests scripts evals
.\.venv\Scripts\python.exe -m pytest -q

# Dry-run eval projections (0 API calls)
.\.venv\Scripts\python.exe -m evals.cli --configs strong_only,cache_only --dry-run --escalation-cap 3
.\.venv\Scripts\python.exe -m evals.cli --configs router_only,cache_router --dry-run --escalation-cap 3
.\.venv\Scripts\python.exe scripts/eval_cache_threshold.py --dry-run

# Offline eval summary and cache diagnostic
.\.venv\Scripts\python.exe scripts/summarize_evals.py
.\.venv\Scripts\python.exe scripts/diagnose_cache_pairs.py

# Local fake-upstream load test (uses Redis DB 15, never touches DB 0)
.\.venv\Scripts\python.exe scripts/load_test.py
```

Security verification checklist: [docs/SECURITY_CHECKLIST.md](docs/SECURITY_CHECKLIST.md).
