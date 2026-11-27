"""FastAPI dependencies: verify the user token and build the RequestContext."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, Header

from ai_core.auth.user_tokens import verify_user_token
from ai_core.context import RequestContext
from ai_core.errors import AuthenticationError
from ai_core.observability.logging import bind_request_context, reset_request_context


def _bearer_token(authorization: str | None) -> str:
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AuthenticationError("Missing bearer token.")
    return token.strip()


async def get_request_context(
    authorization: Annotated[str | None, Header()] = None,
) -> AsyncGenerator[RequestContext, None]:
    # The token comes only from the Authorization header: never from the query string or body.
    ctx = verify_user_token(_bearer_token(authorization))
    log_token = bind_request_context(ctx)
    try:
        yield ctx
    finally:
        reset_request_context(log_token)


RequestContextDep = Annotated[RequestContext, Depends(get_request_context)]
