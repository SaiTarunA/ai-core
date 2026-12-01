"""Creates the FastAPI app for the api process (called only by the Streams Node backend).

Authentication is a per-route dependency (the signed user token), not global middleware.
No MCP server is mounted here, on purpose: the internal MCP server runs in-process for the
agent and is never reachable over HTTP.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ai_core.api.errors import register_error_handlers
from ai_core.api.routes import auth, health, luna_sessions


def create_api_app(
    *, lifespan: Any = None, enable_docs: bool = False, cors_origins: Sequence[str] = ()
) -> FastAPI:
    """`cors_origins`: local development only (AI_CORE_DEV_CORS_ORIGINS, refused elsewhere by
    config.py). Empty, the default: no CORS headers, so browsers cannot call the api directly."""
    app = FastAPI(
        title="ai-core",
        lifespan=lifespan,
        docs_url="/docs" if enable_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if enable_docs else None,
    )
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),  # exact origins, never "*"
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
            allow_credentials=False,  # the user token is a bearer header, never a cookie
        )
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(luna_sessions.router)
    return app
