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

User content never reaches the log (docs/google_drive/README.md §5: Drive files, their names,
messages, replies):
- our lines carry ids, counts, sizes and timings only (tests/test_content_not_logged.py);
- below WARNING, only ai-core's own lines and the server's are written (`_VERBOSE_LOGGERS`), whatever
  AI_CORE_LOG_LEVEL says or a library sets for itself (e.g. OPENAI_LOG=debug): libraries log request
  and response bodies, SQL and result rows at debug or info (the model SDKs' request options,
  OpenSearch bodies, SQLAlchemy rows...), and a new dependency is covered without a list to update;
- a traceback keeps its frames and exception types, but only ai-core's own error messages
  (AICoreError: written for users, never with their content): a library's message can hold values
  (pydantic's input, a decode error's text), so it is left out.
"""

from __future__ import annotations

import atexit
import json
import logging
import logging.handlers
import queue
import traceback
from contextvars import ContextVar, Token
from pathlib import Path
from types import TracebackType
from typing import Any

from ai_core.context import RequestContext

FORMAT = "%(asctime)s - pid:%(process)d - %(levelname)s - [%(name)s:%(lineno)d].%(funcName)s() - %(message)s"

# Server and framework loggers that come with their own handlers: their lines go through ours.
_FRAMEWORK_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access", "gunicorn.error", "gunicorn.access")
# Below WARNING, only these loggers' lines are written: ai-core's own (ids, counts, sizes, timings)
# and the server's. Every library's debug and info lines can hold user content (request and response
# bodies, SQL rows, tool payloads), so only their warnings and errors are (module docstring).
_VERBOSE_LOGGERS = frozenset({"ai_core", "uvicorn", "gunicorn"})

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
    """`FORMAT`, then ` | key=value ...` with the request's ids and the call's fields. Tracebacks
    without library exception messages (module docstring)."""

    def __init__(self) -> None:
        super().__init__(FORMAT)

    def formatException(  # noqa: N802 (logging's name)
        self,
        ei: tuple[type[BaseException], BaseException, TracebackType | None] | tuple[None, None, None],
    ) -> str:
        exc = ei[1]
        if exc is None:
            return super().formatException(ei)
        return "\n".join(_redacted_traceback(exc))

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


def _redacted_traceback(exc: BaseException, seen: set[int] | None = None) -> list[str]:
    """Like Python's traceback (chained causes, then frames, then the exception), with each
    exception named by its type only, except ai-core's own errors, whose messages are kept."""
    seen = seen if seen is not None else set()
    seen.add(id(exc))
    lines: list[str] = []
    cause, context = exc.__cause__, exc.__context__
    if cause is not None and id(cause) not in seen:
        lines += _redacted_traceback(cause, seen)
        lines += ["", "The above exception was the direct cause of the following exception:", ""]
    elif context is not None and not exc.__suppress_context__ and id(context) not in seen:
        lines += _redacted_traceback(context, seen)
        lines += ["", "During handling of the above exception, another exception occurred:", ""]
    if exc.__traceback__ is not None:
        lines.append("Traceback (most recent call last):")
        lines += [line.rstrip("\n") for line in traceback.format_tb(exc.__traceback__)]
    kind = type(exc)
    name = kind.__qualname__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__qualname__}"
    if _is_ai_core_error(kind):
        lines.append(f"{name}: {getattr(exc, 'message', '')}")
    else:
        lines.append(f"{name} (message not logged)")
    for number, inner in enumerate(getattr(exc, "exceptions", None) or (), 1):  # exception groups
        if isinstance(inner, BaseException) and id(inner) not in seen:
            lines.append(f"+-- sub-exception {number}:")
            lines += ["|   " + line for line in _redacted_traceback(inner, seen)]
    return lines


def _is_ai_core_error(kind: type[BaseException]) -> bool:
    """An ai_core.errors.AICoreError (by name: this module may not import ai_core.errors)."""
    return any(base.__module__ == "ai_core.errors" and base.__name__ == "AICoreError" for base in kind.mro())


class _LibraryFilter(logging.Filter):
    """Drops lines below WARNING from every logger but `_VERBOSE_LOGGERS`, whatever its level."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING or record.name.split(".", 1)[0] in _VERBOSE_LOGGERS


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
    front.addFilter(_LibraryFilter())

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
