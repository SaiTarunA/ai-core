"""The gunicorn worker for the api process (deploy/gunicorn.conf.py): uvicorn, made strict.

Differences from uvicorn's defaults:
- lifespan "on": if startup fails (settings, operations, resources), the worker exits and
  gunicorn stops, instead of serving requests without them ("auto" only logs the error).
- proxy headers ignored: nothing sits in front of ai-core, so X-Forwarded-For/-Proto are
  never trusted (they would change the client address in logs).
- no `server: uvicorn` response header.
"""

from __future__ import annotations

from typing import Any, ClassVar

from uvicorn_worker import UvicornWorker


class ApiWorker(UvicornWorker):
    CONFIG_KWARGS: ClassVar[dict[str, Any]] = {
        "loop": "auto",
        "http": "auto",
        "lifespan": "on",
        "proxy_headers": False,
        "server_header": False,
    }
