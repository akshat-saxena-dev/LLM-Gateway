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
- [ ] Build a labeled validation set of **150+ pairs** (paraphrase, near-miss, opposite), including pairs not written by the author.
- [ ] Choose `SEMANTIC_CACHE_THRESHOLD` on the validation set at a target false-hit rate, and report the precision/recall tradeoff.

---

## Phase 3: Routing (Measured Results)

Status: **Phases 1–3 complete** (Phase 4 observability & evals next).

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

### Known Limitations (Phase 3)
- Small hand-labeled held-out set (`n=36`) produces wide confidence intervals.
- Initial dataset labels were drafted by the assistant and await user review/relabeling.
- Prompt token estimation (`chars / 4 * 1.15`) is a heuristic, not a provider tokenizer.
- Complexity tiers (`simple` / `medium` / `hard`) are judgment-based.
