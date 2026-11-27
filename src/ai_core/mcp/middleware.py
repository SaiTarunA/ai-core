"""The MCP request pipeline: error mapping, caller context, logging, tool policy.

Tenant policy, rate limiting and audit are added here as they are built.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware, MiddlewareContext

from ai_core.errors import AICoreError
from ai_core.mcp.auth import bind_call_context, current_context, resolve_context
from ai_core.mcp.policy import check_tool_call
from ai_core.observability.logging import bind_request_context, reset_request_context

log = logging.getLogger("ai_core.mcp")


class ErrorMappingMiddleware(Middleware):
    """Turns AICoreError into a structured tool error: code, retryable, hint."""

    async def on_call_tool(self, context: MiddlewareContext[Any], call_next: Any) -> Any:
        try:
            return await call_next(context)
        except AICoreError as exc:
            raise ToolError(json.dumps(exc.to_dict())) from exc


class RequestContextMiddleware(Middleware):
    """Resolves the caller once per tool call and binds it to the call and to every log line.

    One context per call means one request id across policy, logs, the tool and (later) audit.
    """

    async def on_call_tool(self, context: MiddlewareContext[Any], call_next: Any) -> Any:
        try:
            ctx = resolve_context()
        except AICoreError:
            log.warning("tool call without a caller", extra={"fields": {"tool": context.message.name}})
            raise
        log_token = bind_request_context(ctx)
        try:
            with bind_call_context(ctx):
                return await call_next(context)
        finally:
            reset_request_context(log_token)


class ToolCallLogMiddleware(Middleware):
    """Logs every tool call with its outcome and duration."""

    async def on_call_tool(self, context: MiddlewareContext[Any], call_next: Any) -> Any:
        tool, started, outcome = context.message.name, time.perf_counter(), "ok"
        try:
            return await call_next(context)
        except Exception:
            outcome = "error"
            raise
        finally:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            log.info(
                "tool call", extra={"fields": {"tool": tool, "outcome": outcome, "duration_ms": elapsed_ms}}
            )


class ToolPolicyMiddleware(Middleware):
    """Deny-by-default: runs the tool policy before every tool call."""

    async def on_call_tool(self, context: MiddlewareContext[Any], call_next: Any) -> Any:
        check_tool_call(context.message.name, current_context())
        return await call_next(context)


def build_middleware() -> list[Middleware]:
    return [
        ErrorMappingMiddleware(),
        RequestContextMiddleware(),
        ToolCallLogMiddleware(),
        ToolPolicyMiddleware(),
    ]
