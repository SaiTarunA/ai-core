"""Maps errors to HTTP responses with the same codes agents see over MCP.

Every error has one shape: `{"status": <HTTP status>, "error": {"code", "message", "retryable",
"hint"?}}`, including invalid requests and unknown routes (which FastAPI would answer otherwise).
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from ai_core.errors import AICoreError, AuthenticationError

# Every error response is logged once here (code, status, route), so a failed request always ends
# with a line saying how it failed. Never logged: request values, tokens, model output.
log = logging.getLogger("ai_core.api.errors")

_HTTP_CODES = {401: "unauthenticated", 403: "permission_denied", 404: "not_found", 405: "method_not_allowed"}


def _response(status: int, error: dict[str, Any], headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"status": status, "error": error}, headers=headers)


def _log(request: Request, status: int, code: str, message: str, **fields: Any) -> None:
    level = logging.ERROR if status >= 500 else logging.WARNING
    log.log(
        level,
        "request failed",
        extra={
            "fields": {
                "method": request.method,
                "path": request.url.path,
                "status": status,
                "code": code,
                "message": message,
                **fields,
            }
        },
    )


async def _handle_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AICoreError)
    # The cause (e.g. the database or provider error) is named when there is one.
    cause = exc.__cause__ or exc.__context__
    _log(
        request,
        exc.http_status,
        exc.code,
        exc.message,
        error=type(exc).__name__,
        cause=type(cause).__name__ if cause else "-",
        retryable=exc.retryable,
    )
    headers = {"WWW-Authenticate": "Bearer"} if isinstance(exc, AuthenticationError) else None
    return _response(exc.http_status, exc.to_dict(), headers)


async def _handle_invalid_request(request: Request, exc: Exception) -> JSONResponse:
    """The request's path, query or body failed validation. The values sent are never echoed."""
    assert isinstance(exc, RequestValidationError)
    first = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(part) for part in first.get("loc", ())[1:])
    message = f"{field}: {first.get('msg', 'invalid')}" if field else "The request is invalid."
    _log(request, 422, "invalid_input", message, field=field or "-", error_type=first.get("type", "-"))
    return _response(422, {"code": "invalid_input", "message": message, "retryable": False})


async def _handle_http_error(request: Request, exc: Exception) -> JSONResponse:
    """Errors the framework raises itself, such as an unknown route (404) or method (405)."""
    assert isinstance(exc, HTTPException)
    status = exc.status_code
    code = _HTTP_CODES.get(status, "internal_error" if status >= 500 else "invalid_input")
    message = exc.detail if isinstance(exc.detail, str) else "The request failed."
    _log(request, status, code, message)
    return _response(status, {"code": code, "message": message, "retryable": False}, exc.headers)


async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    """A bug or an error nothing mapped: logged with its traceback, answered with a generic 500
    (the details are never sent to the caller)."""
    log.exception(
        "unexpected error",
        extra={"fields": {"method": request.method, "path": request.url.path, "error": type(exc).__name__}},
    )
    return _response(500, {"code": "internal_error", "message": "Something went wrong.", "retryable": False})


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AICoreError, _handle_error)
    app.add_exception_handler(RequestValidationError, _handle_invalid_request)
    app.add_exception_handler(HTTPException, _handle_http_error)
    app.add_exception_handler(Exception, _handle_unexpected)
