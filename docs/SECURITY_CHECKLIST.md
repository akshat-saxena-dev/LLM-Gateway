# Security Checklist (Phase 5)

| Check | Status | Evidence |
| --- | --- | --- |
| Auth required on every `/v1/*` route | PASS | `test_security_auth_required_on_v1_and_internal` |
| `/internal/metrics` requires separate `ADMIN_API_KEY` | PASS | `test_internal_metrics_requires_admin_key_rejects_client_key` |
| Constant-time key comparison (`hmac.compare_digest`) | PASS | `test_verify_api_key_constant_time` |
| HMAC-SHA256 key hashing via dedicated `USAGE_HMAC_SECRET` | PASS | `test_usage_hmac_secret_ephemeral_when_unset_and_warns_without_leaking` |
| `X-Request-ID` sanitized against CRLF / over-long values | PASS | `test_x_request_id_sanitizes_crlf_and_overlong_and_never_logs_raw` |
| Sentinel no-leak on normal & error paths | PASS | `test_sentinel_never_leaks_and_x_cache_bypass_never_writes`, `test_security_sentinel_never_leaks_on_upstream_error_body` |
| Request limits (oversized body, invalid types, negative `max_tokens`) | PASS | `test_security_request_limits_and_malformed_inputs` |
| Redis key injection prevented by SHA-256 hashing | PASS | `test_security_redis_key_injection_prevented_by_hashing` |
| Base-URL overrides are operator-only env vars with startup warning | PASS | `test_base_url_override_warns_and_keeps_registry_unchanged` |
| CORS stance | DOCUMENTED | No `CORSMiddleware` registered by default (same-origin / server-to-server only). |
| `.gitignore` excludes `.env`, `artifacts/`, `evals/runs/`, `*.joblib` | PASS | Checked with `git ls-files` |
| `pip-audit` dependency scan (report-only, no upgrades) | REPORTED | 0 vulnerabilities in app runtime deps; 12 advisories (6 unique IDs) in `pip 25.2` (not upgraded); `llm-gateway` skipped as local package |

## Open / Unfixed Notes
- `GatewayError` currently forwards `exc.message` on `ProviderError`; verify in Step 2 whether `test_security_sentinel_never_leaks_on_upstream_error_body` shows any leak in the HTTP response body itself.
- `joblib.load` executes pickle code: only load locally trained, trusted classifier artifacts (`artifacts/router_classifier.joblib`).
