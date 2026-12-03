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
from ai_core.features.google_drive.documents.chunk_store import ChunkStore
from ai_core.features.google_drive.documents.service import DocumentService
from ai_core.features.google_drive.service import check_download_space
from ai_core.observability.logging import configure_logging, shutdown_logging

settings = get_api_settings()
configure_logging(settings.log_level, settings.log_dir)
log = logging.getLogger("ai_core.api")


@asynccontextmanager
async def lifespan(app: Any) -> AsyncGenerator[None, None]:
    log.info("api process starting", extra={"fields": {"environment": settings.environment}})
    shared = await open_resources(settings)  # MySQL pools, OpenSearch, model and embedding providers
    try:
        if shared.opensearch is not None:
            # The documents index exists and was built for the configured embedding model; the
            # process does not start otherwise (OpenSearch down, or an index built differently).
            await DocumentService(ChunkStore(shared.opensearch), shared.embedder).ensure_ready()
        if settings.google is not None:
            check_download_space(settings.workers)  # warns only
        yield
    finally:
        await close_resources()
        log.info("api process stopped")
        shutdown_logging()  # write out queued lines before the process exits


app = create_api_app(lifespan=lifespan, enable_docs=settings.enable_api_docs)

# uv run uvicorn ai_core.entrypoints.api:app --host 127.0.0.1 --port 8000 --reload
