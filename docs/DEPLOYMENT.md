# Deploying ai-core

Manual deployment on Oracle Linux or Debian VMs, no containers. Commands run as root.

This guide says what happens and where it is set; the values themselves live only in the files
named below, so check those for the current numbers.

| File | Sets |
|---|---|
| [`deploy/systemd/ai-core-api.service`](../deploy/systemd/ai-core-api.service) | the service: user, sandbox, folders it may write (logs, cache), start/stop/restart limits, memory limit |
| [`ai-core-drive-retention.service`](../deploy/systemd/ai-core-drive-retention.service) + [`.timer`](../deploy/systemd/ai-core-drive-retention.timer) | the Drive retention job: when it runs, its time limit, its sandbox |
| [`deploy/gunicorn.conf.py`](../deploy/gunicorn.conf.py) | workers: heartbeat timeout, time to finish requests on stop, keep-alive, request size limits |
| [`deploy/logrotate.conf`](../deploy/logrotate.conf) + [`ai-core-logrotate.timer`](../deploy/systemd/ai-core-logrotate.timer) | log rotation: when, how many days kept, compression; how often it runs |
| [`deploy/deploy.sh`](../deploy/deploy.sh) | what a deploy checks and does |
| `/etc/ai-core/.env`, `.env.api` (from [`.env.example`](../.env.example), [`.env.api.example`](../.env.api.example)) | per-server values: environment, log level, address, worker count, databases, keys, retention period |
| [`src/ai_core/datastores/mysql.py`](../src/ai_core/datastores/mysql.py) | MySQL pool sizes |

## Layout

| Path | Owner, mode | Holds |
|---|---|---|
| `/opt/ai-core/` | root, read-only to the app | the release (this repository's files), its `.venv` and the Python uv installs (`.python`); replaced in place, no old releases kept |
| `/etc/ai-core/` | `root:ai-core` `0750`; env files `0640` | `.env`, `.env.api`; `logrotate.conf` (written by `deploy.sh`) |
| `/var/log/ai-core/` | `ai-core`, created by systemd | `ai-core.log` and its rotated backups |
| `/var/cache/ai-core/` | `ai-core`, created by systemd | tokenizer files for OpenAI token counting |

How a release gets into `/opt/ai-core` (git, svn, a copied archive) does not matter: `deploy.sh`
only uses the files it finds there. Whatever the tool, the files must:

- be owned by root and not writable by `ai-core` (the service must not be able to change its
  own code; `deploy.sh` refuses otherwise);
- keep LF line endings (git: `core.autocrlf=false`, the repository's `.gitattributes` already
  asks for LF; svn: `svn:eol-style=LF`). `deploy.sh` refuses CRLF files in `deploy/`.

The configuration never comes with a release: it lives only in `/etc/ai-core`, so a deploy
can neither overwrite nor expose it. The log folder is the exception: the systemd unit both
creates it and tells the app where it is (`AI_CORE_LOG_DIR`), so do not set that in
`/etc/ai-core`.

## Processes

systemd runs `ai-core-api.service`: a gunicorn master (manages workers, reports to systemd) and
`AI_CORE_WORKERS` worker processes, all as the unprivileged user `ai-core`. Each worker is a
uvicorn server handling many requests at once (async), with its own MySQL pools and model
clients.

- **Address:** `AI_CORE_BIND`, the server's private IP and port. Firewall it so only the Node
  servers can connect. Never a public address.
- **Workers:** `AI_CORE_WORKERS`. Requests mostly wait on MySQL and the model providers, so a
  few workers go a long way; at least 2, so one can be replaced while the other serves. Each
  worker keeps its own pool per database host (sizes: `mysql.py`), opened only as needed and
  kept for reuse: check workers × hosts in use × the pool maximum against MySQL's
  `max_connections`.
- **Failures:** gunicorn replaces a worker that crashes or stops answering its heartbeat;
  systemd restarts the master if it fails, a limited number of times.
- **Stopping** gives running requests and streams time to finish, then ends them.
- **Node's HTTP keep-alive timeout** must be shorter than gunicorn's `keepalive`, or a request
  can be sent on a connection gunicorn is closing.
- **Log level:** `AI_CORE_LOG_LEVEL` applies to everything (app, libraries, gunicorn, uvicorn),
  except request lines, which are always written.

The service's sandbox: no capabilities, no new privileges, read-only system and code, no
access to home folders or devices, private `/tmp`, writes only to its log and cache folders,
network limited to IPv4/IPv6/Unix sockets, and a system-call allow-list. Oracle Linux 8
(systemd 239) ignores the few newer settings, with a warning in the journal.

**Encrypted disks (Google's user data policy, docs/google_drive/README.md §5):** the disks holding `/tmp`,
OpenSearch and MySQL must be encrypted (LUKS, or the cloud provider's volume encryption): Drive
files are downloaded to `/tmp` while they are read, and their text is kept in OpenSearch and MySQL.
Encryption, not overwriting, is what makes deleted bytes unreadable on SSDs. `/tmp` needs
`AI_CORE_WORKERS` × 512 MB free: the api process warns at startup when it has less, and a full
`/tmp` answers 503 `server_busy` (retryable).

**TLS to the datastores (required outside local; the api process refuses to start otherwise):**
- MySQL: `AI_CORE_MYSQL__<NAME>__SSL_CA` per database, the CA that signed the servers'
  certificates. Certificates must name the host or IP ai-core connects to (the host name is
  checked). On the servers: `require_secure_transport=ON`, and `REQUIRE SSL` on the ai-core user.
- OpenSearch: `https://` hosts only, certificates verified (`AI_CORE_OPENSEARCH__CA_CERTS` for a
  private CA).

**OpenSearch merges:** ai-core force-merges the documents index to purge deleted chunks (after a
user disconnects Drive, and after each retention run; docs/google_drive/README.md §5). Each rewrites the segments
holding deleted chunks: disk I/O on the cluster, with free disk for a segment's copy while it runs.
A deleted chunk stays until the shard copies' retention leases pass it (about 30 s), or up to
12 h (`index.soft_deletes.retention_lease.period`) while a replica is offline: keep replicas up.

**Retention job:** `ai-core-drive-retention.timer` starts `ai-core-drive-retention.service` every
6 hours (plus up to 15 minutes at random), on every server: `python -m
ai_core.entrypoints.drive_retention`, one run, then it exits (installed and enabled by
`deploy.sh`). Two runs at once are harmless: a second delete matches nothing. It reads the
api's files, `/etc/ai-core/.env` and `.env.api`, and uses only their MySQL, OpenSearch and
`AI_CORE_DRIVE_RETENTION_DAYS` settings. A failed run exits with status 1 (the unit shows as failed; the next run tries again)
and logs "drive retention run failed"; each run logs "drive retention run" with the number of
files deleted. Alert on a failed unit, or on no "drive retention run" line for 12 hours. That line
and the timer's journal are the evidence of scheduled deletion for Google's review.

```bash
systemctl list-timers ai-core-drive-retention.timer   # last and next run
systemctl start ai-core-drive-retention               # a run now (waits for it to finish)
journalctl -u ai-core-drive-retention -n 20           # runs: started, finished, failed
```

**Backups of MySQL and OpenSearch** keep Drive data too: keep them at most as long as
`AI_CORE_DRIVE_RETENTION_DAYS` (30), or state the backup period in the privacy policy.

## First install (once per server)

1. **uv** (installs Python and the dependencies; used by root only):
   `curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh`,
   or copy the `uv` binary to `/usr/local/bin/`. During deploys the server needs HTTPS access
   to `pypi.org`, `files.pythonhosted.org` and `github.com` (Python downloads).
2. **User and config folder:**
   ```bash
   useradd --system --no-create-home --shell /usr/sbin/nologin ai-core
   install -d -o root -g ai-core -m 0750 /etc/ai-core
   ```
3. **The release** in `/opt/ai-core` (see Layout), owned by root and writable by no one else:
   `chown -R root:root /opt/ai-core` and `chmod -R go-w /opt/ai-core`.
4. **Configuration:** copy `/opt/ai-core/.env.example` and `.env.api.example` to
   `/etc/ai-core/.env` and `.env.api`, fill them in there (on servers:
   `AI_CORE_ENVIRONMENT=production`, `AI_CORE_BIND`, `AI_CORE_WORKERS`, and at least one of
   `AI_CORE_LLM__OPENAI_API_KEY` and `AI_CORE_LLM__ANTHROPIC_API_KEY`, and for Google Drive
   `AI_CORE_EMBEDDINGS__OPENAI_API_KEY`; see `.env.api.example` for what works with each), then
   `chown root:ai-core /etc/ai-core/.env*` and `chmod 0640 /etc/ai-core/.env*`.
5. **Deploy** (below). It installs and enables the systemd units, so the service also starts on
   boot.

## Deploy, update, roll back

```bash
systemctl stop ai-core-api              # updates only: before replacing the files
# put the release in /opt/ai-core (git, svn, archive...)
chown -R root:root /opt/ai-core         # the code is root's...
chmod -R go-w /opt/ai-core              # ...and writable by no one else (read access stays)
bash /opt/ai-core/deploy/deploy.sh
```

The `chown` / `chmod` lines matter whatever put the files there: copy tools (SFTP/WinSCP from
Windows, archives extracted with umask `000`) often leave them writable by everyone
(`-rw-rw-rw-`). `deploy.sh` runs as root, so a file any account can edit would let that account
run commands as root on the next deploy; `deploy.sh` refuses such a release rather than
silently fixing it.

`deploy.sh` checks the release, installs exactly the locked dependencies (`uv.lock`), checks
`/etc/ai-core` against the new code (a configuration it rejects leaves the service stopped,
with the reason), installs the systemd units and the logrotate config from the release,
starts the service and the timers (log rotation, Drive retention) and waits for `/health`. Rollback: put the previous release back and run it
again.

```bash
systemctl status ai-core-api            # running? since when? workers
journalctl -u ai-core-api -n 50         # the master's messages and systemd's (start, stop, crashes)
systemctl restart ai-core-api           # after changing /etc/ai-core
```

## Logs

The app's lines, from every worker, go to `/var/log/ai-core/ai-core.log`, including uvicorn's
request lines. Nothing goes to the console on servers, so systemd's journal does not keep a
second copy; the journal has only the gunicorn master's and systemd's messages. One event per
line:

```
2026-11-27 10:15:02,331 - pid:4121 - INFO - [ai_core.datastores.mysql:212].fetch_all() - mysql query ok | request_id=7f3a… site_id=12 archive_id=1001 client=streams-node database=streams
```

The app never rotates the file. `logrotate`, started by `ai-core-logrotate.timer` (installed by
`deploy.sh`), rotates it by date and by size, compresses old files and deletes them after a set
number of days: see `deploy/logrotate.conf`. Size the disk for that many of your busiest days.
Rotated files are named `ai-core.log-<date>_<time>`, compressed (`.gz`) one run later. After the
rename, each worker notices on its next line and opens a new `ai-core.log`: no signal, restart
or lost line. The config is `/etc/ai-core/logrotate.conf`, deliberately not in
`/etc/logrotate.d/` (the system's daily run would rotate the same files a second time).

```bash
logrotate -d /etc/ai-core/logrotate.conf      # dry run: shows what it would do
systemctl list-timers ai-core-logrotate.timer  # next run
tail -f /var/log/ai-core/ai-core.log
zgrep request_id=7f3a /var/log/ai-core/ai-core.log-2026-11-25_*.gz
```
