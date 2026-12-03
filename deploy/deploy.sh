#!/usr/bin/env bash
# Installs the ai-core release that is in /opt/ai-core and (re)starts it. Run as root:
#
#     bash /opt/ai-core/deploy/deploy.sh
#
# How the release gets into /opt/ai-core (git, svn, a copied archive...) does not matter: this
# script only uses the files it finds there. For an update, stop the service before replacing
# the files (systemctl stop ai-core-api), then run this; rollback = put the previous release
# back and run it again. First install on a server: docs/DEPLOYMENT.md.
#
# Steps: check the release; install exactly the locked dependencies (uv.lock); check this
# server's configuration (/etc/ai-core) with the new code; install the systemd units and the
# logrotate config from the release; start the service and the timers; wait for /health.
set -euo pipefail

APP_DIR=/opt/ai-core
CONFIG_DIR=/etc/ai-core
APP_USER=ai-core
SERVICE=ai-core-api
TIMERS="ai-core-logrotate.timer ai-core-drive-retention.timer"

# uv keeps the Python it installs inside the app folder: root's home is hidden from the service
# (ProtectHome), so a Python under /root would not start.
export UV_PYTHON_INSTALL_DIR="$APP_DIR/.python"
export UV_PROJECT_ENVIRONMENT="$APP_DIR/.venv"
export UV_NO_PROGRESS=1

fail() { echo "deploy: $*" >&2; exit 1; }

[[ $EUID -eq 0 ]] || fail "run as root"
command -v uv >/dev/null || fail "uv not found (docs/DEPLOYMENT.md, First install)"
id "$APP_USER" >/dev/null 2>&1 || fail "user $APP_USER missing (docs/DEPLOYMENT.md, First install)"
for file in .env .env.api; do
    [[ -r "$CONFIG_DIR/$file" ]] || fail "$CONFIG_DIR/$file missing (docs/DEPLOYMENT.md, First install)"
done
cd "$APP_DIR"

echo "--- checking the release in $APP_DIR"
for path in pyproject.toml uv.lock .python-version src/ai_core deploy/gunicorn.conf.py \
            deploy/logrotate.conf deploy/systemd; do
    [[ -e "$path" ]] || fail "incomplete release: $APP_DIR/$path missing"
done
# Windows line endings break shell scripts and unit files. Fix them in the copy/checkout:
# git: core.autocrlf=false (.gitattributes already asks for LF); svn: svn:eol-style=LF.
crlf="$(grep -rlI $'\r' deploy uv.lock pyproject.toml .python-version || true)"
[[ -z "$crlf" ]] || fail "Windows line endings (CRLF) in: $crlf"
# The service must not be able to change its own code: nothing owned or writable by it.
# (uv's own lock files are empty and world-writable by design: not code, so not counted.)
writable="$(find "$APP_DIR" ! -type l ! \( -name .lock -size 0 \) \( -user "$APP_USER" \
            -o \( -group "$APP_USER" -perm -g+w \) -o -perm -o+w \) -print -quit)"
[[ -z "$writable" ]] || fail "$writable is owned or writable by $APP_USER (or everyone); the code must be root's, read-only to $APP_USER"
VERSION="$(sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml | head -n 1)"

echo "--- stopping $SERVICE (if running)"
systemctl stop "$SERVICE" 2>/dev/null || true

echo "--- installing ai-core $VERSION"
uv sync --frozen --no-dev --compile-bytecode
"$APP_DIR/.venv/bin/python" -m compileall -q "$APP_DIR/src"

# The new code must accept this server's configuration before it is started.
BIND="$(AI_CORE_CONFIG_DIR="$CONFIG_DIR" "$APP_DIR/.venv/bin/python" -c \
    "from ai_core.config import get_api_settings; print(get_api_settings().bind)")" \
    || fail "the configuration in $CONFIG_DIR is not valid for this release (see above); service left stopped"
AI_CORE_CONFIG_DIR="$CONFIG_DIR" "$APP_DIR/.venv/bin/python" -c \
    "from ai_core.config import get_job_settings; get_job_settings()" \
    || fail "the configuration in $CONFIG_DIR is not valid for the retention job (see above); service left stopped"

echo "--- installing systemd units and log rotation"
install -o root -g root -m 0644 deploy/logrotate.conf "$CONFIG_DIR/logrotate.conf"
install -o root -g root -m 0644 deploy/systemd/*.service deploy/systemd/*.timer /etc/systemd/system/
systemctl daemon-reload
# shellcheck disable=SC2086  # TIMERS is a list
systemctl enable --quiet "$SERVICE" $TIMERS
# shellcheck disable=SC2086
systemctl start $TIMERS

echo "--- starting $SERVICE"
systemctl start "$SERVICE"

echo "--- waiting for http://$BIND/health"
for _ in $(seq 1 30); do
    if curl --silent --fail --globoff --max-time 2 "http://$BIND/health" >/dev/null; then
        echo "deployed ai-core $VERSION"
        exit 0
    fi
    sleep 2
done
fail "$SERVICE did not become healthy; see journalctl -u $SERVICE -n 50 and /var/log/ai-core/ai-core.log"
