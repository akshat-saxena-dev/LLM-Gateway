"""pgvector semantic cache with hard timeout, verification, metrics, and fail-open behavior."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from gateway.cache.base import CacheLookupKey, SemanticCacheBackend, SemanticHit
from gateway.cache.verifier import verify_semantic_candidate
from gateway.providers.embedding import EmbeddingProvider
from gateway.storage.cache_repo import SemanticCacheRepo

logger = logging.getLogger(__name__)


class PgvectorSemanticCache(SemanticCacheBackend):
    """Coordinates embedding generation, HNSW search, and candidate verification.

    Strict fail-open contract: lookup (embedding + DB query) is wrapped in a hard
    timeout (default 2200ms). Background store has its own longer timeout (default
    6000ms) and logs distinct outcomes: stored, timeout, embed_failed, db_error.
    """

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider | None,
        repo: SemanticCacheRepo | None,
        similarity_threshold: float = 0.92,
        strict_similarity: float = 0.95,
        timeout_ms: int = 2200,
        store_timeout_ms: int = 6000,
        ttl_seconds: int = 86400,
        max_response_bytes: int = 131_072,
    ) -> None:
        self._embedder = embedder
        self._repo = repo
        self._similarity_threshold = similarity_threshold
        self._strict_similarity = strict_similarity
        self._timeout_seconds = timeout_ms / 1000.0
        self._store_timeout_seconds = store_timeout_ms / 1000.0
        self._ttl_seconds = ttl_seconds
        self._max_response_bytes = max_response_bytes
        self.metrics: dict[str, int] = {
            "timeout": 0,
            "embedding_failure": 0,
            "no_candidate": 0,
            "verifier_rejected": 0,
            "verified_hit": 0,
            "db_error": 0,
        }
        self.store_metrics: dict[str, int] = {
            "stored": 0,
            "timeout": 0,
            "embed_failed": 0,
            "db_error": 0,
        }
        self._hit_tasks: set[asyncio.Task[Any]] = set()

    async def drain_tasks(self, timeout_seconds: float = 2.0) -> None:
        """Await or cancel pending background hit-update tasks on shutdown."""
        if not self._hit_tasks:
            return
        tasks = list(self._hit_tasks)
        _done, pending = await asyncio.wait(tasks, timeout=timeout_seconds)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _inc(self, outcome: str) -> None:
        self.metrics[outcome] = self.metrics.get(outcome, 0) + 1

    def _inc_store(self, outcome: str) -> None:
        self.store_metrics[outcome] = self.store_metrics.get(outcome, 0) + 1

    async def lookup(self, key: CacheLookupKey) -> tuple[SemanticHit | None, int]:
        if self._embedder is None or self._repo is None:
            return None, 0

        embed_tokens = 0
        try:
            async with asyncio.timeout(self._timeout_seconds):
                emb = await self._embedder.embed(
                    key.prompt_text,
                    timeout_seconds=self._timeout_seconds,
                )
                if emb is None:
                    self._inc("embedding_failure")
                    logger.info(
                        "semantic_lookup_embedding_failed",
                        extra={"outcome": "embedding_failure"},
                    )
                    return None, 0
                embed_tokens = emb.tokens

                candidates = await self._repo.find_candidates(
                    namespace_hash=key.namespace_hash,
                    embedding=emb.vector,
                    min_similarity=self._similarity_threshold,
                    limit=3,
                    timeout_seconds=self._timeout_seconds,
                )
        except TimeoutError:
            self._inc("timeout")
            logger.info(
                "semantic_lookup_timeout",
                extra={
                    "outcome": "timeout",
                    "timeout_ms": int(self._timeout_seconds * 1000),
                },
            )
            return None, embed_tokens
        except Exception:
            self._inc("db_error")
            logger.warning(
                "semantic_lookup_db_error",
                extra={"outcome": "db_error"},
                exc_info=True,
            )
            return None, embed_tokens

        if not candidates:
            self._inc("no_candidate")
            logger.info(
                "semantic_lookup_no_candidate",
                extra={"outcome": "no_candidate", "threshold": self._similarity_threshold},
            )
            return None, embed_tokens

        for candidate in candidates:
            verdict = verify_semantic_candidate(
                key.prompt_text,
                candidate.prompt_text,
                similarity=candidate.similarity,
                strict_similarity=self._strict_similarity,
            )
            if not verdict.accepted:
                self._inc("verifier_rejected")
                logger.info(
                    "semantic_lookup_verifier_rejected",
                    extra={
                        "outcome": "verifier_rejected",
                        "reason": verdict.reason,
                        "similarity": round(candidate.similarity, 4),
                    },
                )
                continue
            self._inc("verified_hit")
            logger.info(
                "semantic_lookup_verified_hit",
                extra={
                    "outcome": "verified_hit",
                    "similarity": round(candidate.similarity, 4),
                    "served_model": candidate.served_model,
                },
            )
            task = asyncio.create_task(self._repo.record_hit(candidate.id))
            self._hit_tasks.add(task)
            task.add_done_callback(self._hit_tasks.discard)
            return (
                SemanticHit(
                    response_json=candidate.response_json,
                    served_model=candidate.served_model,
                    similarity=candidate.similarity,
                    embedding_tokens=embed_tokens,
                ),
                embed_tokens,
            )

        return None, embed_tokens

    async def store(
        self,
        key: CacheLookupKey,
        response_json: dict[str, Any],
        *,
        served_model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        if self._embedder is None or self._repo is None:
            return
        if len(json.dumps(response_json, ensure_ascii=False).encode("utf-8")) > (
            self._max_response_bytes
        ):
            return

        try:
            async with asyncio.timeout(self._store_timeout_seconds):
                emb = await self._embedder.embed(
                    key.prompt_text,
                    timeout_seconds=self._store_timeout_seconds,
                )
                if emb is None:
                    self._inc_store("embed_failed")
                    logger.info(
                        "semantic_store_embed_failed",
                        extra={"outcome": "embed_failed"},
                    )
                    return

                await self._repo.upsert_entry(
                    namespace_hash=key.namespace_hash,
                    api_key_hash=key.api_key_hash,
                    prompt_hash=key.prompt_hash,
                    prompt_text=key.prompt_text,
                    response_json=response_json,
                    embedding=emb.vector,
                    embedding_model_version=emb.model_version,
                    requested_model=key.requested_model,
                    served_model=served_model,
                    token_count_prompt=prompt_tokens,
                    token_count_completion=completion_tokens,
                    ttl_seconds=self._ttl_seconds,
                )
                self._inc_store("stored")
                logger.info(
                    "semantic_store_stored",
                    extra={
                        "outcome": "stored",
                        "served_model": served_model,
                    },
                )
        except TimeoutError:
            self._inc_store("timeout")
            logger.info(
                "semantic_store_timeout",
                extra={
                    "outcome": "timeout",
                    "timeout_ms": int(self._store_timeout_seconds * 1000),
                },
            )
        except Exception:
            self._inc_store("db_error")
            logger.warning(
                "semantic_store_db_error",
                extra={"outcome": "db_error"},
                exc_info=True,
            )
