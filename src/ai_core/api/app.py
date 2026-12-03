"""Creates the FastAPI app for the api process (called only by the Streams Node backend).

Authentication is a per-route dependency (the signed user token), not global middleware.
No MCP server is mounted here, on purpose: the internal MCP server runs in-process for the
agent and is never reachable over HTTP.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI

from ai_core.api.errors import register_error_handlers
from ai_core.api.routes import auth, drive_data, health, luna_sessions


def create_api_app(*, lifespan: Any = None, enable_docs: bool = False) -> FastAPI:
    app = FastAPI(
        title="ai-core",
        lifespan=lifespan,
        docs_url="/docs" if enable_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if enable_docs else None,
    )
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(luna_sessions.router)
    app.include_router(drive_data.router)
    return app
