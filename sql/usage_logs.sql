-- Idempotent usage_logs schema for Neon PostgreSQL (optional USAGE_SINK=postgres).
-- Run manually in Neon SQL Editor if enabling Postgres usage sink.
-- Default gateway setting is USAGE_SINK=jsonl (does not require this sink).

CREATE TABLE IF NOT EXISTS usage_logs (
    id BIGSERIAL PRIMARY KEY,
    request_id TEXT NOT NULL,
    api_key_hash TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    served_model TEXT,
    provider TEXT,
    route_strategy TEXT,
    route_reason TEXT,
    route_tier TEXT,
    cache_status TEXT NOT NULL,
    similarity DOUBLE PRECISION,
    fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
    status_code INTEGER NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    embedding_tokens INTEGER NOT NULL DEFAULT 0,
    tokens_estimated BOOLEAN NOT NULL DEFAULT FALSE,
    cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL,
    ttft_ms INTEGER,
    attempts INTEGER NOT NULL DEFAULT 1,
    error_type TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Idempotent column additions for tables created in Phase 0
ALTER TABLE usage_logs ADD COLUMN IF NOT EXISTS route_tier TEXT;
ALTER TABLE usage_logs ADD COLUMN IF NOT EXISTS similarity DOUBLE PRECISION;
ALTER TABLE usage_logs ADD COLUMN IF NOT EXISTS fallback_used BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE usage_logs ADD COLUMN IF NOT EXISTS tokens_estimated BOOLEAN NOT NULL DEFAULT FALSE;

CREATE INDEX IF NOT EXISTS idx_usage_logs_created_at
    ON usage_logs (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_usage_logs_key_created
    ON usage_logs (api_key_hash, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_usage_logs_request_id
    ON usage_logs (request_id);
