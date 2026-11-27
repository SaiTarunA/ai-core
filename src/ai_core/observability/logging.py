"""Logging: plain-text lines, enriched with the current request's user and tenant.

    2026-11-27 10:15:02,331 - pid:4121 - INFO - [ai_core.datastores.mysql:212].fetch_all() -
    mysql query ok | request_id=7f3a… site_id=12 archive_id=1001 client=streams-node database=streams

(one line in the file). After the message come the request's ids (when inside a request) and
the call's `extra={"fields": {...}}`, as key=value; values with spaces, quotes or line breaks
are quoted, so one event is always one line (a traceback, when present, follows on its own
lines).

Where lines go:
- `log_dir` unset (local): the console.
- `log_dir` set (servers): `<log_dir>/<file_name>` only, not the console (systemd would keep a
  second copy in its journal). Every process and gunicorn worker appends to the same file; the
  OS's logrotate rotates it (deploy/logrotate.conf). The handler notices the rename and reopens
  the file, so no lock, signal or pidfile is needed, and no line is lost.

Lines are formatted in the calling thread (so the request's ids are right) and written by a
background thread, so a slow disk never blocks a request.
"""

from __future__ import annotations

import atexit
import json
import logging
import logging.handlers
import queue
from contextvars import ContextVar, Token
from pathlib import Path
from typing import Any

from ai_core.context import RequestContext

FORMAT = "%(asctime)s - pid:%(process)d - %(levelname)s - [%(name)s:%(lineno)d].%(funcName)s() - %(message)s"

# Server and framework loggers that come with their own handlers: their lines go through ours.
_FRAMEWORK_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access", "gunicorn.error", "gunicorn.access")

_log_context: ContextVar[dict[str, str] | None] = ContextVar("ai_core_log_context", default=None)
_listener: logging.handlers.QueueListener | None = None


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


def _value(value: Any) -> str:
    text = str(value)
    if not text or any(c.isspace() or c in "\"'=|" for c in text):
        return json.dumps(text, ensure_ascii=False)  # quoted, line breaks escaped
    return text


class TextFormatter(logging.Formatter):
    """`FORMAT`, then ` | key=value ...` with the request's ids and the call's fields."""

    def __init__(self) -> None:
        super().__init__(FORMAT)

    def formatMessage(self, record: logging.LogRecord) -> str:  # noqa: N802 (logging's name)
        # The message itself cannot add lines either (a value logged inside it, say).
        record.message = record.message.replace("\r", "\\r").replace("\n", "\\n")
        line = super().formatMessage(record)
        pairs = dict(_log_context.get() or {})
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            pairs.update(fields)
        if pairs:
            line += " | " + " ".join(f"{key}={_value(value)}" for key, value in pairs.items())
        return line


class _FormattingQueueHandler(logging.handlers.QueueHandler):
    """Formats the full line here, in the caller's thread and context, before queueing it."""

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        line = self.format(record)
        prepared = logging.makeLogRecord(record.__dict__)
        prepared.msg, prepared.args, prepared.message = line, None, line
        prepared.exc_info, prepared.exc_text, prepared.stack_info = None, None, None
        return prepared


def configure_logging(
    level: str = "INFO", log_dir: Path | None = None, file_name: str = "ai-core.log"
) -> None:
    """Send every log line (ours and the server's) to the file in `log_dir`, or the console.

    Call once per process, at startup. A missing `log_dir` fails here, so a misconfigured server
    does not start logging nowhere.
    """
    global _listener
    shutdown_logging()

    if log_dir is None:
        output: logging.Handler = logging.StreamHandler()
    else:
        if not log_dir.is_dir():
            raise RuntimeError(f"log directory {log_dir} does not exist")
        output = logging.handlers.WatchedFileHandler(log_dir / file_name, encoding="utf-8")
    output.setFormatter(logging.Formatter("%(message)s"))  # lines arrive already formatted

    records: queue.SimpleQueue[logging.LogRecord] = queue.SimpleQueue()
    front = _FormattingQueueHandler(records)
    front.setFormatter(TextFormatter())

    root = logging.getLogger()
    root.handlers[:] = [front]
    root.setLevel(level.upper())
    for name in _FRAMEWORK_LOGGERS:
        framework = logging.getLogger(name)
        framework.handlers.clear()
        framework.propagate = True

    _listener = logging.handlers.QueueListener(records, output)
    _listener.start()


def shutdown_logging() -> None:
    """Write out queued lines and close the file. Safe to call more than once."""
    global _listener
    if _listener is None:
        return
    listener, _listener = _listener, None
    listener.stop()
    for handler in listener.handlers:
        handler.close()


atexit.register(shutdown_logging)
