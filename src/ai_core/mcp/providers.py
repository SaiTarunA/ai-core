"""Component groups. Where a tool is registered decides which servers expose it.

- public:        on BOTH servers (internal, and public tools for external clients)
- internal_only: only on the internal server (in-app agent, in-process)
"""

from __future__ import annotations

from fastmcp.server.providers import LocalProvider

public = LocalProvider()
internal_only = LocalProvider()
