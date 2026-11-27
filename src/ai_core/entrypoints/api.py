"""API process (port 8000): REST API, in-app agent, internal MCP server in-process.

Reachable only from the Streams Node backend (host firewall + signed user tokens).
Run: uv run uvicorn ai_core.entrypoints.api:app --port 8000
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from ai_core.api.app import create_api_app
from ai_core.config import get_api_settings
from ai_core.container import close_resources, open_resources
from ai_core.observability.logging import configure_logging, shutdown_logging

settings = get_api_settings()
configure_logging(settings.log_level, settings.log_dir)
log = logging.getLogger("ai_core.api")


@asynccontextmanager
async def lifespan(app: Any) -> AsyncGenerator[None, None]:
    log.info("api process starting", extra={"fields": {"environment": settings.environment}})
    await open_resources(settings)  # MySQL pools (later: Redis, OpenSearch)
    try:
        yield
    finally:
        await close_resources()
        log.info("api process stopped")
        shutdown_logging()  # write out queued lines before the process exits


app = create_api_app(lifespan=lifespan, enable_docs=settings.enable_api_docs)
