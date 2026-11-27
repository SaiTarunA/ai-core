"""Maps AICoreError to HTTP responses with the same codes agents see over MCP."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ai_core.errors import AICoreError, AuthenticationError


async def _handle_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AICoreError)
    headers = {"WWW-Authenticate": "Bearer"} if isinstance(exc, AuthenticationError) else None
    return JSONResponse(status_code=exc.http_status, content={"error": exc.to_dict()}, headers=headers)


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AICoreError, _handle_error)
