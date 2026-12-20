"""Structured JSON logging via non-blocking QueueHandler + QueueListener."""

from __future__ import annotations

import json
import logging
import queue
import sys
from datetime import UTC, datetime
from logging.handlers import QueueHandler, QueueListener
from typing import Any

# Fields that must never appear in emitted logs
_BLOCKED_FIELDS = frozenset(
    {
        "authorization",
        "api_key",
        "api_keys",
        "admin_api_key",
        "gateway_api_keys",
        "gemini_api_key",
        "groq_api_key",
        "prompt",
        "prompts",
        "messages",
        "content",
        "completion",
        "database_url",
        "secret",
    }
)

_log_listener: QueueListener | None = None


def _sanitize_value(key: str, value: Any) -> Any:
    if key.lower() in _BLOCKED_FIELDS:
        return "[REDACTED]"
    if isinstance(value, dict):
        return {k: _sanitize_value(str(k), v) for k, v in value.items()}
    return value


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON without leaking prompts or secrets."""

    _STANDARD_ATTRS = frozenset(
        {
            "name",
            "msg",
            "args",
            "levelname",
            "levelno",
            "pathname",
            "filename",
            "module",
            "exc_info",
            "exc_text",
            "stack_info",
            "lineno",
            "funcName",
            "created",
            "msecs",
            "relativeCreated",
            "thread",
            "threadName",
            "processName",
            "process",
            "taskName",
            "message",
        }
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key in self._STANDARD_ATTRS or key.startswith("_"):
                continue
            payload[key] = _sanitize_value(key, value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


class _DroppingQueueHandler(QueueHandler):
    """Non-blocking QueueHandler that drops records when bounded log queue is full."""

    def __init__(self, log_queue: queue.Queue[logging.LogRecord]) -> None:
        super().__init__(log_queue)
        self.dropped = 0

    def enqueue(self, record: logging.LogRecord) -> None:
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            self.dropped += 1


def configure_logging(
    level: str = "INFO",
    *,
    sink_handler: logging.Handler | None = None,
    max_queue_size: int = 10_000,
) -> QueueListener:
    """Configure non-blocking QueueHandler + QueueListener logging."""
    global _log_listener
    stop_logging()

    target = sink_handler or logging.StreamHandler(sys.stdout)
    target.setFormatter(JsonFormatter())

    log_q: queue.Queue[logging.LogRecord] = queue.Queue(maxsize=max_queue_size)
    q_handler = _DroppingQueueHandler(log_q)

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()
    root.addHandler(q_handler)

    listener = QueueListener(log_q, target, respect_handler_level=True)
    listener.start()
    _log_listener = listener

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    return listener


def stop_logging() -> None:
    """Stop active QueueListener cleanly (draining queued records)."""
    global _log_listener
    if _log_listener is not None:
        try:
            _log_listener.stop()
        except Exception:
            pass
        _log_listener = None
