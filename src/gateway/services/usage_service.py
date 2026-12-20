"""Non-blocking bounded async usage logging queue and pluggable sinks."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gateway.storage.usage_repo import UsageRepo

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class UsageRecord:
    """Metadata-only request usage record (ZERO prompt text, completions, or secrets)."""

    request_id: str
    api_key_hash: str  # Truncated HMAC-SHA256 digest using server secret (never raw key)
    timestamp: str
    requested_model: str
    served_model: str | None
    provider: str | None
    route_strategy: str | None
    route_reason: str | None
    route_tier: str | None
    cache_status: str
    similarity: float | None
    fallback_used: bool
    attempts: int
    status_code: int
    latency_ms: int
    ttft_ms: int | None
    prompt_tokens: int
    completion_tokens: int
    embedding_tokens: int
    tokens_estimated: bool
    cost_usd: float
    error_type: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class UsageSink(ABC):
    @abstractmethod
    async def write_batch(self, records: list[UsageRecord]) -> None:
        """Persist a batch of usage records."""


class JsonlUsageSink(UsageSink):
    """Appends JSONL records using asyncio.to_thread (no blocking I/O on event loop)."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def _append_sync(self, lines: str) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as f:
            f.write(lines)

    async def write_batch(self, records: list[UsageRecord]) -> None:
        if not records:
            return
        payload = "".join(json.dumps(r.to_dict(), ensure_ascii=False) + "\n" for r in records)
        await asyncio.to_thread(self._append_sync, payload)


class PostgresUsageSink(UsageSink):
    """Batched asyncpg sink (disabled by default; enable via USAGE_SINK=postgres)."""

    def __init__(self, repo: UsageRepo) -> None:
        self._repo = repo

    async def write_batch(self, records: list[UsageRecord]) -> None:
        if not records:
            return
        await self._repo.insert_batch([r.to_dict() for r in records])


class UsageService:
    """Bounded async queue producer + background batch consumer with graceful drain."""

    def __init__(
        self,
        sink: UsageSink,
        *,
        max_queue_size: int = 1000,
        batch_size: int = 50,
        flush_interval_seconds: float = 2.0,
        max_retries: int = 2,
        error_log_interval_seconds: float = 30.0,
    ) -> None:
        self._sink = sink
        self._queue: asyncio.Queue[UsageRecord] = asyncio.Queue(maxsize=max_queue_size)
        self._batch_size = batch_size
        self._flush_interval = flush_interval_seconds
        self._max_retries = max_retries
        self._error_log_interval = error_log_interval_seconds
        self._last_error_log_ts = 0.0
        self._worker: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

        self.written = 0
        self.dropped = 0
        self.sink_errors = 0

    def counters(self) -> dict[str, int]:
        return {
            "queue_depth": self._queue.qsize(),
            "written": self.written,
            "dropped": self.dropped,
            "sink_errors": self.sink_errors,
        }

    def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._stop_event.clear()
            self._worker = asyncio.create_task(self._consume_loop())

    def enqueue(self, record: UsageRecord) -> bool:
        """Non-blocking put_nowait; drops and increments counter when full."""
        try:
            self._queue.put_nowait(record)
            return True
        except asyncio.QueueFull:
            self.dropped += 1
            return False

    async def _flush_batch(self, batch: list[UsageRecord]) -> None:
        if not batch:
            return
        for attempt in range(self._max_retries + 1):
            try:
                await self._sink.write_batch(batch)
                self.written += len(batch)
                return
            except Exception as exc:
                if attempt < self._max_retries:
                    await asyncio.sleep(0.05 * (2**attempt))
                    continue
                self.sink_errors += 1
                self.dropped += len(batch)
                now = time.monotonic()
                if (now - self._last_error_log_ts) >= self._error_log_interval:
                    self._last_error_log_ts = now
                    logger.warning(
                        "usage_sink_write_failed",
                        extra={"error_class": type(exc).__name__, "dropped_count": len(batch)},
                    )

    async def _consume_loop(self) -> None:
        batch: list[UsageRecord] = []
        deadline = time.monotonic() + self._flush_interval

        while not self._stop_event.is_set() or not self._queue.empty():
            timeout = max(0.01, deadline - time.monotonic())
            try:
                item = await asyncio.wait_for(self._queue.get(), timeout=timeout)
                batch.append(item)
                self._queue.task_done()
            except TimeoutError:
                pass
            except asyncio.CancelledError:
                break

            if len(batch) >= self._batch_size or (
                batch and (time.monotonic() >= deadline or self._stop_event.is_set())
            ):
                await self._flush_batch(batch)
                batch = []
                deadline = time.monotonic() + self._flush_interval

        if batch:
            await self._flush_batch(batch)

    async def drain_and_stop(self, timeout_seconds: float = 3.0) -> None:
        """Signal worker to flush remaining records within timeout; never leak tasks."""
        self._stop_event.set()
        if self._worker is None:
            return
        try:
            await asyncio.wait_for(self._worker, timeout=timeout_seconds)
        except TimeoutError:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
        finally:
            self._worker = None
