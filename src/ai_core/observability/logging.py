"""Structured JSON logging, enriched with the current request's user and tenant."""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar, Token
from datetime import UTC, datetime

from ai_core.context import RequestContext

_log_context: ContextVar[dict[str, str] | None] = ContextVar("ai_core_log_context", default=None)


def bind_request_context(ctx: RequestContext) -> Token[dict[str, str] | None]:
    """Attach the request's ids to every log line until `reset_request_context` is called."""
    return _log_context.set(
        {
            "request_id": ctx.request_id,
            "site_id": ctx.site_id,
            "archive_id": ctx.archive_id,
            "client": ctx.client,
        }
    )


def reset_request_context(token: Token[dict[str, str] | None]) -> None:
    _log_context.reset(token)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **(_log_context.get() or {}),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
