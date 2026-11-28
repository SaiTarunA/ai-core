"""gunicorn settings for the api process. Started by deploy/systemd/ai-core-api.service:

    gunicorn --config /opt/ai-core/deploy/gunicorn.conf.py

The address and the number of workers come from the api settings (AI_CORE_BIND,
AI_CORE_WORKERS in /etc/ai-core/.env.api), so all per-server values stay in one place. Invalid
settings stop the start here, before any worker is created.

Process model: one master (manages workers, writes nothing but its own lifecycle messages to
the journal) and N workers. Each worker imports the app and opens its own resources (MySQL
pools, model clients) in the app's lifespan, never shared across processes.
"""

from __future__ import annotations

from ai_core.config import get_api_settings

_settings = get_api_settings()

wsgi_app = "ai_core.entrypoints.api:app"
worker_class = "ai_core.entrypoints.api_worker.ApiWorker"  # uvicorn, strict (see that module)
bind = [_settings.bind]
workers = _settings.workers
proc_name = "ai-core-api"

# Each worker imports the app itself. Never preload: database pools and model clients must not
# be created in the master and shared by forked workers.
preload_app = False

# A worker that stops answering gunicorn's heartbeat for this long is killed and replaced.
# Generous because a worker's start (imports, opening MySQL pools, checking every host) counts too.
timeout = 120
# On stop or restart: how long running requests (and model streams) get to finish.
# systemd's TimeoutStopSec must be longer.
graceful_timeout = 60
# Idle keep-alive connections from Node are closed after this. Node's agent must close idle
# sockets sooner (its keep-alive timeout below 5 s), or a request can hit a closing socket.
keepalive = 5

# Request size limits (gunicorn's defaults, written down): request line and header sizes.
limit_request_line = 4094
limit_request_fields = 100
limit_request_field_size = 8190

# gunicorn's own control socket (gunicornc: change workers, reload, kill) is on by default
# since 25.1. systemd manages the process; no other management interface.
control_socket_disable = True

# The master's messages go to stderr, which systemd keeps in its journal
# (journalctl -u ai-core-api). The app's own lines, including uvicorn's request lines, go to
# /var/log/ai-core/ai-core.log (AI_CORE_LOG_DIR).
errorlog = "-"
# One level for everything: gunicorn's and uvicorn's messages follow AI_CORE_LOG_LEVEL like the
# app's. Request lines (uvicorn.access) stay at INFO whatever it is: gunicorn fixes that level.
loglevel = _settings.log_level.lower()
accesslog = None
