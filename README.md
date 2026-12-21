# LLM Gateway

Production-quality OpenAI-compatible LLM proxy with atomic rate/spend limits, circuit breaking, exact + semantic caching, and model routing (in progress).

## Semantic Cache Findings

All numbers below were measured directly against live `gemini-embedding-001` (768-dim, normalized to unit L2 length) and Neon PostgreSQL + `pgvector`:

### Measured Latency (WAN, 11 embedding calls)
- **Gemini embedding (`gemini-embedding-001`, 768-dim)**: p50 **453 ms**, p95 **1500 ms** (cold first run 1500 ms, warm avg 541 ms).
- **Neon `pgvector` HNSW similarity query** (`ef_search=100`, `iterative_scan=relaxed_order`): p50 **525 ms**, p95 **594 ms** (first run 572 ms, warm avg 532 ms).
- **Combined (embed + Neon query)**: p50 **984 ms**, p95 **2072 ms**.

### Why `race` Is the Default Mode
- Because even a warm combined semantic lookup (`984 ms` p50) can rival or exceed a fast upstream LLM response, `SEMANTIC_LOOKUP_MODE=race` (default) starts the semantic lookup and upstream call concurrently.
- If a verified semantic hit arrives first, the upstream task is cancelled and its quota/spend reservations are reconciled cleanly. If the upstream responds first, the semantic lookup is cancelled with zero added latency.
- `SEMANTIC_LOOKUP_MODE=wait` is available for strict cost-saving workloads that prefer to await the semantic lookup before invoking an upstream model.

### Measured Cosine Similarities & Why the Verifier Exists
- `'What is the capital of Japan?'` vs `'Which city is the capital of Japan?'` (paraphrase): **0.83**
- `'Explain photosynthesis briefly'` vs `'Briefly explain how photosynthesis works'` (paraphrase): **0.89**
- `'How do I enable 2FA?'` vs `'How do I disable 2FA?'` (opposite / must NOT hit): **0.79**
- `'How do I enable 2FA?'` vs `'How can I turn on two-factor authentication?'` (acronym paraphrase): **0.78**
- `'What is the capital of Japan?'` vs `'What is the capital of Italy?'` (entity changed / must NOT hit): **0.71**

**Takeaway:** Raw cosine similarity alone **cannot** separate paraphrases from antonyms (an opposite pair scored **0.79**, slightly above an acronym paraphrase at **0.78**). The deterministic verifier layer (`src/gateway/cache/verifier.py`) enforces negation checks, antonym-pair rejection, exact number/date/entity matching, and content-word agreement below `SEMANTIC_STRICT_SIMILARITY` (`0.95`).

### Known Limitation
- Production `SEMANTIC_CACHE_THRESHOLD` remains at **0.92** until Phase 4 validation-set calibration.

## Phase 4 TODO
- [x] Build a labeled validation set of **150+ pairs** (`evals/datasets/cache_pairs.yaml`, 156 balanced pairs: 52 paraphrase / 52 near-miss / 52 opposite). *Note: currently `source: author` only because no external download was performed; third-party QQP/PAWS sampling remains optional before finalizing a threshold.*
- [ ] Run the live threshold sweep (`scripts/eval_cache_threshold.py`) and gateway eval CLI (`evals/cli.py`) after approval, then decide whether to adjust `SEMANTIC_CACHE_THRESHOLD` (`0.92`).

---

## Phase 3: Routing (Measured Results)

Status: **Phases 1–3 complete; Phase 4 code complete (awaiting approval to run live evals/threshold sweep).**

### Held-Out Evaluation (`evals/datasets/routing_heldout.yaml`, `n=36`, frozen before viewing results)

| Router | Correct / Total | Accuracy | Wilson 95% CI | Pure In-Memory p50 | Pure In-Memory p95 | Fallbacks |
| --- | --- | --- | --- | --- | --- | --- |
| **`RuleRouter`** *(default)* | `30 / 36` | **`83.33%`** | **`[68.11%, 92.13%]`** | `10 µs` | `37 µs` | `0` |
| **`ClassifierRouter`** (`scikit-learn==1.10.0`) | `33 / 36` | **`91.67%`** | **`[78.17%, 97.13%]`** | `2740 µs` | `4671 µs` | `0` |

> **Honest statistical note:** With `n=36`, the Wilson 95% confidence intervals overlap substantially (`[68.11%, 92.13%]` vs `[78.17%, 97.13%]`). We do **not** claim the classifier statistically beats rules; **`ROUTER_STRATEGY=rules`** remains the default.

### Important Operational Notes
- **Routing Redis I/O**: `model: "auto"` reads per-model RPM/RPD/TPM/TPD and cooldown TTLs in **one pipelined Redis round trip** (`read_headroom_snapshot`). Pure in-memory latency above excludes Redis I/O.
- **Cache namespace for `auto`**: requests are namespaced by `"auto"` (the requested model string), recording actual `served_model` on store. Switching `ROUTER_STRATEGY` or retraining the classifier can serve an earlier model's cached response until TTL expiry.
- **Streaming `X-Model-Served`**: for streaming responses, `X-Model-Served` reflects the **initial chosen model** because HTTP headers are sent before the first upstream chunk arrives (pre-first-token failover can still swap the upstream internally).
- **`joblib` / pickle trust caveat**: `ClassifierRouter` loads `artifacts/router_classifier.joblib` once at startup via `joblib.load`. Only load artifacts generated locally from trusted training scripts; never load untrusted `.joblib` / `.pkl` files.
- **Daily quota reset boundary drift**: Groq daily limits (RPD/TPD) reset at **00:00 UTC** (matching our UTC `_day_bucket`). Gemini API daily limits (RPD) reset at **midnight Pacific Time (PT)** (07:00 UTC PDT / 08:00 UTC PST), so our UTC bucket can drift 7–8 hours from Google's real reset.
- **`rule_router.py` immutability statement (Step 0e)**: `rule_router.py` was not modified after the first held-out run, but this is **unverifiable** from git history because the file was untracked until commit.

### Known Limitations (Phase 3)
- Small hand-labeled held-out set (`n=36`) produces wide confidence intervals.
- **Single-author bias**: one agent wrote `RuleRouter`, the training set (`127` rows: 42 `simple`, 42 `medium`, 43 `hard`, all `synthetic_template: false`), and the held-out set (`36` rows).
- Prompt token estimation (`chars / 4 * 1.15`) is a heuristic, not a provider tokenizer.
- Complexity tiers (`simple` / `medium` / `hard`) are judgment-based.

---

## Phase 4: Observability & Evals (Code Ready, Live Runs Pending)

### Async Usage Logging & Non-Blocking Logs
- Bounded `asyncio.Queue` (`UsageService`) emits **exactly one `UsageRecord` per request** (including cache hits with embedding cost, errors, and mid-stream disconnects). Queue overflow drops records and increments `dropped` without blocking requests.
- `api_key_hash` uses truncated HMAC-SHA256 with `API_KEY_HASH_SECRET`. No prompts, completions, auth headers, or raw keys are stored or logged.
- Default sink: `USAGE_SINK=jsonl` (`evals/runs/usage.jsonl`), written off the event loop via `asyncio.to_thread`. Optional `PostgresUsageSink` uses parameterized `asyncpg.executemany`; idempotent DDL is provided as text in `sql/usage_logs.sql` (never executed by the agent).
- Application logs emit through non-blocking `_DroppingQueueHandler` + `QueueListener`.
- `GET /internal/metrics` requires a separate `ADMIN_API_KEY` (constant-time check; normal client keys receive `401`).

### Eval CLI & Threshold Sweep
Run dry-run projections (zero API calls, worst-case 3 attempts/request vs 80% RPD safe cap):
```powershell
.\.venv\Scripts\python.exe -m evals.cli --configs strong_only,cache_only --dry-run
.\.venv\Scripts\python.exe -m evals.cli --configs router_only,cache_router --dry-run
.\.venv\Scripts\python.exe scripts/eval_cache_threshold.py --dry-run
```
- **Recommended two-day live split**: Day 1 `strong_only,cache_only`; Day 2 `router_only,cache_router` (note cross-day latency confound).
- All eval costs are labeled **notional list-price estimate**.
- **Sample-size caveat**: with `104` negative pairs (`52 near_miss + 52 opposite`) in the author set, even `0` false hits yields a Wilson 95% upper bound of **`~3.5%`**, so a `1%` false-hit target cannot be validated on this set alone.
- **Third-party PAWS caveat**: the active 39 PAWS pairs (`google-research-datasets/paws`, `labeled_final/test`, seed 42; `paws_n16` removed due to identical text label error) are long Wikipedia statements with adversarial word swaps rather than typical short user queries, so third-party results may not transfer directly, and `n=39` yields wide confidence intervals.
- **Measured cache-pair findings (offline sweep on cached `gemini-embedding-001` vectors, `n=195`, no threshold change proposed):**
  - **Verifier paraphrase acceptance**: `30.56%` overall (`22 / 72` across author + third-party).
  - **Dominant author rejection reason**: `unmatched_content_word` accounted for **`33` of `43`** author paraphrase rejections (frequently triggered by question-framing words like `explain`, `briefly`, `author`, `acronym`, `temperature`), with `entity_mismatch` accounting for the remaining `10`.
  - **Word-order / role-swap gap**: pairs with identical or near-identical token multisets in swapped roles (e.g., `paws_n04`, `paws_n18`) pass the bag-of-words verifier checks at high cosine (`> 0.99`).
  - **PAWS label noise**: `paws_n16` (identical normalized text, `cos=1.0000`) was removed as a dataset label error; several remaining `near_miss` rows (`paws_n14`, `paws_n07`, `paws_n20`) are arguably paraphrases.
  - **Author-pair circularity**: author-written pairs share an author with `verifier.py`, so `author` slice results (`0/104` false hits with verifier ON) are circular and must not be read as an unbiased generalization estimate.
- **Phase 3 bug fixed in Phase 4**: explicit-model fallback (`idx > 0`) to `escalation_only` models (`gemini-3.6-flash` / `gemini-3.8-flash`) previously bypassed `reserve_escalation_slot`. Fixed in `src/gateway/services/gateway_service.py` so explicit fallback enforces the shared daily Redis escalation cap (`test_explicit_model_fallback_enforces_escalation_cap`).

### Measured Eval Results (Day 1 & Day 2 — do NOT compare latency across days)

| Day | Config | n | Checks Passed | Wilson 95% CI | Fallback Served | Cache Status Counts | Served Models |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Day 1 | `strong_only` | 30 | `30 / 30` | `[88.65%, 100.00%]` | `0` | `bypass: 30` | `openai/gpt-oss-120b: 30` |
| Day 1 | `cache_only` | 30 | `30 / 30` | `[88.65%, 100.00%]` | `0` | `miss: 25`, `exact_hit: 5` | `openai/gpt-oss-120b: 30` |
| Day 2 | `router_only` | 30 | `30 / 30` | `[88.65%, 100.00%]` | `0` | `bypass: 30` | `gemini-3.1-flash-lite: 18`, `openai/gpt-oss-120b: 8`, `openai/gpt-oss-20b: 4` |
| Day 2 | `cache_router` | 30 | `30 / 30` | `[88.65%, 100.00%]` | `0` | `miss: 24`, `exact_hit: 5`, `semantic_hit: 1` | `gemini-3.1-flash-lite: 20`, `openai/gpt-oss-120b: 8`, `openai/gpt-oss-20b: 2` |

**Latency split by `cache_status` (from `scripts/summarize_evals.py`):**
- Day 1 `strong_only`: `bypass` (`n=30`) p50 `605ms`, p95 `996ms`.
- Day 1 `cache_only`: `exact_hit` (`n=5`) p50 `20ms`, p95 `27ms`; `miss` (`n=25`) p50 `546ms`, p95 `1850ms`.
- Day 2 `router_only`: `bypass` (`n=30`) p50 `1207ms`, p95 `13000ms`.
- Day 2 `cache_router`: `exact_hit` (`n=5`) p50 `42ms`, p95 `202ms`; `miss` (`n=24`) p50 `2317ms`, p95 `10726ms`; `semantic_hit` (`n=1`) `1936ms`.

**Measured observations (no new claims):**
- **Quality**: All 4 configs passed `30/30` objective checks (`Wilson 95% CI: 88.65%–100.00%`). No quality difference can be claimed at `n=30`.
- **Quota preservation**: `router_only` moved `22` of `30` requests off `openai/gpt-oss-120b` (`18` to `gemini-3.1-flash-lite`, `4` to `openai/gpt-oss-20b`, `8` stayed on `120b`). This is a quota-preservation result; cost is a notional list-price estimate (`$0` on free tier).
- **Cache hits (`cache_router`)**: `5` exact hits and `1` semantic hit (`p02`, a paraphrase, check passed — `1` of `5` paraphrases; no hit rate claimed). Exact-hit savings depend on the `5` repeats included in the prompt mix.
- **Reliability finding**: `5` of `6` `openai/gpt-oss-20b` requests took `2` attempts after the `12s` per-attempt timeout and returned `200` in `12.5–13.8s`; `fallback_used` stayed `false` because the retry was on the same model. This is not a router-latency cost.
- **Known limitations**: `n=30`, author-written prompts, Day 1 and Day 2 ran on different days (latency confound), and tier mapping sends some simple prompts to `openai/gpt-oss-20b`, which looked slow here (not changed). `evals/runs/usage.jsonl` is not joinable per eval item because `day*.jsonl` lacks `request_id`/`timestamp`.

### Phase 4 Exit Checklist

| Item | Status | Test or Evidence |
| --- | --- | --- |
| Async bounded usage queue + drop counter + shutdown drain | PASS | `test_usage_queue_full_drops_without_blocking`, `test_usage_batch_flush_by_size_and_time`, `test_usage_sink_failure_isolated_and_retried`, `test_usage_shutdown_drains_cleanly_no_leaked_tasks` |
| Dedicated `USAGE_HMAC_SECRET` (ephemeral random + warning if unset) | PASS | `test_usage_hmac_secret_ephemeral_when_unset_and_warns_without_leaking` |
| Exactly one `UsageRecord` per request (disconnect, race cancel, exception) | PASS | `test_exactly_one_usage_record_on_mid_stream_disconnect`, `test_exactly_one_usage_record_on_race_cancelled_upstream_and_exception` |
| Non-blocking `QueueHandler` logging + sentinel no-leak | PASS | `test_queue_handler_slow_sink_does_not_block_caller`, `test_sentinel_never_leaks_and_x_cache_bypass_never_writes`, `test_sentinel_never_leaks_in_logs_or_headers` |
| `/internal/metrics` requires `ADMIN_API_KEY` | PASS | `test_internal_metrics_requires_admin_key_rejects_client_key` |
| 150+ labeled cache pairs (incl. 30+ third-party) | PASS | `evals/datasets/cache_pairs.yaml` (`195` pairs: `156` author + `39` third-party PAWS; `paws_n16` removed as label error) |
| Third-party pair distribution match | PARTIAL | Limitation: third-party pairs are long Wikipedia PAWS statements, not short user queries (`n=39`, wide CIs) |
| Threshold sweep & recommendation | PARTIAL | `scripts/eval_cache_threshold.py` completed offline (`to_embed=0`); **no change recommended, data supports no strong claim** (`SEMANTIC_CACHE_THRESHOLD` remains `0.92`) |
| Resumable eval CLI, budget caps, manifest, purity, TPM pacing | PASS | `test_eval_resumable_and_objective_checks`, `test_eval_cli_hard_caps_refuse_before_live_run`, `test_strong_only_purity_and_paired_unique_analysis`, `test_model_pacer_tpm_counts_reasoning_tokens`, `test_eval_dry_run_makes_zero_provider_calls` |
| Explicit-model fallback enforces shared daily escalation cap | PASS | `test_explicit_model_fallback_enforces_escalation_cap` |
| Day 1 & Day 2 live eval runs summarized offline | PASS | `scripts/summarize_evals.py` on `day1.jsonl` & `day2.jsonl` (`30/30` all 4 configs) |
| Per-item join from `usage.jsonl` to `day*.jsonl` | PARTIAL | Not joinable (`day*.jsonl` lacks `request_id`/`timestamp`; `usage.jsonl` mixes earlier runs) |
