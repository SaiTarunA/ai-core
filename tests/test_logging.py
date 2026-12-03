"""Log lines: format, request context, one event per line, file output and reopening after rotation."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Generator
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from ai_core.errors import NotFoundError
from ai_core.observability.logging import (
    _FRAMEWORK_LOGGERS,
    TextFormatter,
    bind_request_context,
    configure_logging,
    reset_request_context,
    shutdown_logging,
)
from tests.fakes import make_ctx

SECRET = "zqxsecretword"  # stands for a Drive file's text, a user's message or a model's reply


@pytest.fixture(autouse=True)
def _restore_logging() -> Generator[None, None, None]:
    """configure_logging changes the root and framework loggers: put them back after each test."""
    names = ("", *_FRAMEWORK_LOGGERS, "openai")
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
    assert first.endswith("- failed") and rest[0] == "Traceback (most recent call last):"
    assert any("test_traceback_follows_the_line" in line for line in rest)  # where it happened
    assert rest[-1] == "ValueError (message not logged)"  # a library's message can hold user content


class _Arguments(BaseModel):
    answer: int


def test_tracebacks_keep_types_and_frames_but_no_library_message() -> None:
    """A chained pydantic error (its message holds the input) and a decode error (the text)."""
    try:
        try:
            _Arguments.model_validate({"answer": f"{SECRET} the model wrote this"})
        except ValidationError as exc:
            raise ValueError(f"invalid arguments: {SECRET}") from exc
    except ValueError:
        chained = logging.LogRecord("t", logging.ERROR, "x.py", 1, "failed", None, sys.exc_info())
    try:
        try:
            (b"\xff" + SECRET.encode()).decode("utf-8")
        except UnicodeDecodeError:
            raise NotFoundError("The chat was not found.") from None
    except NotFoundError:
        ours = logging.LogRecord("t", logging.ERROR, "x.py", 1, "failed", None, sys.exc_info())

    text = TextFormatter().format(chained)
    assert SECRET not in text
    assert "pydantic_core._pydantic_core.ValidationError (message not logged)" in text
    assert "The above exception was the direct cause of the following exception:" in text
    assert text.splitlines()[-1] == "ValueError (message not logged)"
    # ai-core's own errors keep their message: written for users, never with their content.
    assert (
        TextFormatter().format(ours).splitlines()[-1]
        == "ai_core.errors.NotFoundError: The chat was not found."
    )


def test_library_lines_below_warning_never_reach_the_log_whatever_the_level(tmp_path: Path) -> None:
    configure_logging("DEBUG", tmp_path)
    # What the SDKs and clients write at debug/info: request options with the prompt, bodies, rows.
    for name in (
        "openai._base_client",
        "anthropic._base_client",
        "httpx",
        "httpx2",
        "httpcore.http11",
        "opensearch",
        "sqlalchemy.engine.Engine",
        "fastmcp.server",
        "pypdfium2",  # and any library nobody listed: below WARNING only ai-core and the server log
        "a_future_dependency.client",
    ):
        logging.getLogger(name).debug("Request options: %s", {"json_data": {"input": SECRET}})
        logging.getLogger(name).info("body %s", SECRET)
    logging.getLogger("openai").setLevel(logging.DEBUG)  # as OPENAI_LOG=debug does at import
    logging.getLogger("openai._base_client").debug("Request options: %s", SECRET)
    logging.getLogger("opensearch").warning("POST /ai-documents-v1/_search [status:500]")
    logging.getLogger("ai_core.test").debug("our own debug line")
    shutdown_logging()

    text = (tmp_path / "ai-core.log").read_text(encoding="utf-8")
    assert SECRET not in text
    assert "[status:500]" in text  # warnings and errors still logged
    assert "our own debug line" in text  # ai-core's own lines follow AI_CORE_LOG_LEVEL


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
