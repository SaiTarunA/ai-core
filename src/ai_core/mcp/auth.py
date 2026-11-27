"""The RequestContext every MCP tool receives.

v1 has one way in: the internal server, in-process, from the in-app agent. There is no HTTP
and no token: the api process verifies the user's token on the REST request and binds that
RequestContext with `bind_inprocess_context` before the agent opens its tools session. The
internal server is never exposed over HTTP. (Phase 2 adds external clients; see ARCHITECTURE.)
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

from ai_core.context import RequestContext
from ai_core.errors import AuthenticationError

_inprocess_context: ContextVar[RequestContext | None] = ContextVar("ai_core_inprocess_context", default=None)
_call_context: ContextVar[RequestContext | None] = ContextVar("ai_core_call_context", default=None)


@contextmanager
def bind_inprocess_context(ctx: RequestContext) -> Generator[None, None, None]:
    """Make `ctx` the caller for in-process tool calls started inside this block."""
    token = _inprocess_context.set(ctx)
    try:
        yield
    finally:
        _inprocess_context.reset(token)


@contextmanager
def bind_call_context(ctx: RequestContext) -> Generator[None, None, None]:
    """Fix the caller for one tool call, so policy, logs and the tool all see one context.

    Used only by RequestContextMiddleware, with a context it got from `resolve_context`.
    """
    token = _call_context.set(ctx)
    try:
        yield
    finally:
        _call_context.reset(token)


def current_context() -> RequestContext:
    """Tool dependency: the verified caller of the current tool call. Never from tool arguments."""
    ctx = _call_context.get()
    return ctx if ctx is not None else resolve_context()


def resolve_context() -> RequestContext:
    """The caller bound by the api process for this in-process session; no binding, no access."""
    ctx = _inprocess_context.get()
    if ctx is None:
        raise AuthenticationError("This tool requires an authenticated caller.")
    return ctx
