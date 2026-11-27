"""Builds the MCP server from the shared component groups.

v1 has only the internal server. Phase 2 adds a public-tools server built from the `public`
provider alone (ARCHITECTURE §6).
"""

from __future__ import annotations

from functools import lru_cache

from fastmcp import FastMCP

from ai_core.mcp import tools  # noqa: F401  (registers components on the providers)
from ai_core.mcp.middleware import build_middleware
from ai_core.mcp.providers import internal_only, public


@lru_cache
def internal_server() -> FastMCP:
    """All tools, for the in-app agent. In-process only: never mount or serve this over HTTP."""
    return FastMCP(
        "streams-internal",
        instructions="Streams tools for the in-app assistant.",
        providers=[public, internal_only],
        middleware=build_middleware(),
        mask_error_details=True,
    )
