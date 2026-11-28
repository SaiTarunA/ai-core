"""Log lines: format, request context, one event per line, file output and reopening after rotation."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Generator
from pathlib import Path

import pytest

from ai_core.observability.logging import (
    TextFormatter,
    bind_request_context,
    configure_logging,
    reset_request_context,
    shutdown_logging,
)
from tests.fakes import make_ctx


@pytest.fixture(autouse=True)
def _restore_logging() -> Generator[None, None, None]:
    """configure_logging changes the root and framework loggers: put them back after each test."""
    names = ("", "uvicorn", "uvicorn.error", "uvicorn.access", "gunicorn.error", "gunicorn.access")
    saved = {
        name: (
            logging.getLogger(name).handlers[:],
            logging.getLogger(name).level,
            logging.getLogger(name).propagate,
        )
        for name in names
    }
    yield
    shutdown_logging()
    for name, (handlers, level, propagate) in saved.items():
        logger = logging.getLogger(name)
        logger.handlers[:], logger.level, logger.propagate = handlers, level, propagate


def _line(message: str, *args: object, fields: dict[str, object] | None = None) -> str:
    record = logging.LogRecord("ai_core.test", logging.INFO, "x.py", 7, message, args, None, func="handler")
    if fields is not None:
        record.fields = fields
    return TextFormatter().format(record)


def test_line_has_the_old_projects_layout() -> None:
    line = _line("mysql query ok")
    assert line.endswith(" - INFO - [ai_core.test:7].handler() - mysql query ok")
    assert " - pid:" in line


def test_request_ids_and_fields_follow_the_message() -> None:
    ctx = make_ctx(site_id="12", archive_id="1001")
    token = bind_request_context(ctx)
    try:
        line = _line("query", fields={"database": "streams", "ms": 14})
    finally:
        reset_request_context(token)
    assert line.endswith(
        f"- query | request_id={ctx.request_id} site_id=12 archive_id=1001 client=streams-node "
        "database=streams ms=14"
    )


def test_no_request_no_ids() -> None:
    assert _line("startup").endswith("- startup")


def test_one_event_is_one_line_whatever_the_values() -> None:
    line = _line("got %s", "a\nFAKE - ERROR - injected", fields={"reason": 'bad "x"\r\nnext', "empty": ""})
    assert "\n" not in line and "\r" not in line
    assert "got a\\nFAKE - ERROR - injected" in line
    assert 'reason="bad \\"x\\"\\r\\nnext"' in line and 'empty=""' in line


def test_traceback_follows_the_line() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.LogRecord("t", logging.ERROR, "x.py", 1, "failed", None, sys.exc_info())
    first, *rest = TextFormatter().format(record).splitlines()
    assert first.endswith("- failed") and rest[-1] == "ValueError: boom"


def test_file_output_includes_server_logs_and_request_ids(tmp_path: Path) -> None:
    logging.getLogger("uvicorn.error").addHandler(logging.StreamHandler())  # as uvicorn sets it up
    configure_logging("INFO", tmp_path)
    ctx = make_ctx()
    token = bind_request_context(ctx)
    try:
        logging.getLogger("ai_core.test").info("inside", extra={"fields": {"n": 1}})
    finally:
        reset_request_context(token)
    logging.getLogger("uvicorn.error").info("server started")
    logging.getLogger("ai_core.test").debug("below the level")
    shutdown_logging()

    lines = (tmp_path / "ai-core.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[0].endswith(
        f"- inside | request_id={ctx.request_id} site_id=1 archive_id=1001 client=streams-node n=1"
    )
    assert lines[1].endswith("- server started")
    assert logging.getLogger("uvicorn.error").handlers == []  # no second copy on the console


def test_missing_log_dir_fails_at_startup(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="does not exist"):
        configure_logging("INFO", tmp_path / "missing")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot rename a file another handle has open")
def test_reopens_the_file_after_logrotate_renames_it(tmp_path: Path) -> None:
    current, rotated = tmp_path / "ai-core.log", tmp_path / "ai-core.log-2026-11-27_00-00-00"
    configure_logging("INFO", tmp_path)
    log = logging.getLogger("ai_core.test")
    log.info("old file")
    _wait_for(current, "old file")  # lines are written by a background thread
    current.rename(rotated)  # what logrotate does
    log.info("new file")  # a word the test's own name (in every line) does not contain
    shutdown_logging()

    assert "new file" in current.read_text(encoding="utf-8")
    assert "new file" not in rotated.read_text(encoding="utf-8")


def _wait_for(path: Path, text: str) -> None:
    deadline = time.monotonic() + 5
    while not (path.exists() and text in path.read_text(encoding="utf-8")):
        assert time.monotonic() < deadline, f"{text!r} never written"
        time.sleep(0.01)
