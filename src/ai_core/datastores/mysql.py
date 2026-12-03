"""MySQL access: named databases, one async engine per host, replica reads, primary writes.

Follows the existing Streams projects' MySQL code (SQLAlchemy async engines on `aiomysql`, the
same pool settings, reads on the slaves and writes on the masters, each host tried up to
`DB_FAILOVER_RETRY_COUNT` times before the next one, every attempt logged at INFO). The
differences are deliberate and few:

1. A write is not retried once it may have reached the server (it could run twice). It is
   retried, as before, while the host cannot be connected to.
2. Failures raise instead of returning `None`: an empty list always means "no rows".
3. Query parameters, results and MySQL error text are never logged (they can hold user data);
   the logs keep database, host, attempt, outcome, row count and duration.
4. The password is escaped into the URL (special characters work) and never logged.
5. A host that is down at startup is still used once it comes back.

This module knows nothing about tables or tenants: feature repositories run their queries
through `datastores.tenant_repository`, which adds the site and user from RequestContext.
"""

from __future__ import annotations

import asyncio
import logging
import ssl
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from sqlalchemy import URL, TextClause, bindparam, text
from sqlalchemy.exc import DataError, DBAPIError, IntegrityError, ProgrammingError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from ai_core.config import MySQLDatabase
from ai_core.errors import DatastoreError, UpstreamUnavailableError

log = logging.getLogger("ai_core.datastores.mysql")

EngineFactory = Callable[[MySQLDatabase, str], AsyncEngine]

# Pool values of the existing projects.
MIN_POOL_SIZE = 50
MAX_OVERFLOW = 20
POOL_RECYCLE_SECONDS = 3600
# Startup check only: how long one host gets to answer (aiomysql's own connect timeout is 60 s).
STARTUP_CHECK_SECONDS = 10


@dataclass(frozen=True, slots=True)
class ExecuteResult:
    rowcount: int
    last_insert_id: int | None


def create_engine_for_host(config: MySQLDatabase, host: str) -> AsyncEngine:
    """One pooled engine for one host, configured as in the existing projects. Does not connect."""
    url = URL.create(
        "mysql+aiomysql",
        username=config.user,
        password=config.password.get_secret_value(),
        host=host,
        database=config.database,
    )
    # TLS when a CA is set (required outside local, config.py): the certificate and host name checked.
    connect_args = {"ssl": ssl.create_default_context(cafile=config.ssl_ca)} if config.ssl_ca else {}
    return create_async_engine(
        url,
        connect_args=connect_args,
        pool_size=max(config.connection_limit, MIN_POOL_SIZE),
        max_overflow=MAX_OVERFLOW,
        pool_timeout=config.connect_timeout,
        pool_pre_ping=True,
        pool_recycle=POOL_RECYCLE_SECONDS,
        echo=False,
        hide_parameters=True,  # keep user data out of exception messages
    )


@dataclass(frozen=True, slots=True)
class _Host:
    name: str
    engine: AsyncEngine


@dataclass(frozen=True, slots=True)
class _Database:
    primaries: tuple[_Host, ...]
    replicas: tuple[_Host, ...]


class MySQL:
    """All MySQL databases one process uses. Create once at startup; close at shutdown."""

    def __init__(
        self,
        databases: Mapping[str, MySQLDatabase],
        *,
        retry_count: int = 3,
        engine_factory: EngineFactory = create_engine_for_host,
    ) -> None:
        self._retry_count = retry_count
        self._databases = {
            name: _Database(
                primaries=tuple(_Host(h, engine_factory(config, h)) for h in config.primary_hosts),
                replicas=tuple(_Host(h, engine_factory(config, h)) for h in config.replica_hosts),
            )
            for name, config in databases.items()
        }

    async def check_connections(self) -> None:
        """Startup check: log which hosts answer. Never raises: a down host is not fatal.

        All hosts are checked at once, each for at most STARTUP_CHECK_SECONDS, so unreachable
        hosts cannot hold up a worker's start (gunicorn replaces a worker that starts too slowly).
        """
        await asyncio.gather(
            *(
                self._check_host(name, role, host)
                for name, database in self._databases.items()
                for role, hosts in (("primary", database.primaries), ("replica", database.replicas))
                for host in hosts
            )
        )

    async def _check_host(self, name: str, role: str, host: _Host) -> None:
        fields = {"database": name, "role": role, "host": host.name}
        try:
            async with asyncio.timeout(STARTUP_CHECK_SECONDS):
                async with host.engine.connect() as conn:
                    await conn.execute(text("SELECT 1"))
            log.info("mysql host reachable", extra={"fields": fields})
        except TimeoutError:
            log.warning(
                "mysql host unreachable",
                extra={"fields": {**fields, "error": "TimeoutError", "mysql_errno": None}},
            )
        except (SQLAlchemyError, OSError) as exc:
            log.warning("mysql host unreachable", extra={"fields": {**fields, **_describe(exc)}})

    async def close(self) -> None:
        for database in self._databases.values():
            for host in (*database.primaries, *database.replicas):
                await host.engine.dispose()

    async def fetch_all(
        self, database: str, sql: str, params: Mapping[str, Any] | None = None, *, from_primary: bool = False
    ) -> list[dict[str, Any]]:
        """A read on the replicas (`from_primary` to read your own writes); rows as dicts."""
        db = self._database(database)
        hosts, role = (db.primaries, "primary") if from_primary else (db.replicas, "replica")
        statement, values = _statement(sql, params), _plain(params)
        last_error: BaseException | None = None
        for host in hosts:
            for attempt in range(1, self._retry_count + 1):
                fields = {"database": database, "role": role, "host": host.name, "attempt": attempt}
                started = time.perf_counter()
                try:
                    async with host.engine.connect() as conn:
                        result = await conn.execute(statement, values)
                        rows = [dict(row) for row in result.mappings().all()]
                    _log_ok(fields, started, rows=len(rows))
                    return rows
                except (SQLAlchemyError, OSError) as exc:
                    _log_failed(fields, started, exc)
                    last_error = exc
        raise _final_error(database, last_error)

    async def execute(
        self, database: str, sql: str, params: Mapping[str, Any] | None = None
    ) -> ExecuteResult:
        """A write on the primaries, committed. Retried only while it cannot have been sent."""
        db = self._database(database)
        statement, values = _statement(sql, params), _plain(params)
        last_error: BaseException | None = None
        for host in db.primaries:
            for attempt in range(1, self._retry_count + 1):
                fields = {"database": database, "role": "primary", "host": host.name, "attempt": attempt}
                started = time.perf_counter()
                try:
                    conn = await host.engine.connect()
                except (SQLAlchemyError, OSError) as exc:  # not sent: safe to retry
                    _log_failed(fields, started, exc)
                    last_error = exc
                    continue
                try:
                    result = await conn.execute(statement, values)
                    await conn.commit()
                except (SQLAlchemyError, OSError) as exc:  # may have run: never retry
                    _log_failed(fields, started, exc)
                    raise _final_error(database, exc, sent_write=True) from None
                finally:
                    await conn.close()
                _log_ok(fields, started, rows=result.rowcount)
                return ExecuteResult(rowcount=result.rowcount, last_insert_id=result.lastrowid or None)
        raise _final_error(database, last_error)

    def _database(self, name: str) -> _Database:
        try:
            return self._databases[name]
        except KeyError:
            raise ValueError(f"MySQL database {name!r} is not configured (AI_CORE_MYSQL__...)") from None


def _statement(sql: str, params: Mapping[str, Any] | None) -> TextClause:
    """A text statement; list, tuple and set values expand into `IN (...)` lists."""
    statement = text(sql)
    for name, value in (params or {}).items():
        if isinstance(value, list | tuple | set | frozenset):
            statement = statement.bindparams(bindparam(name, expanding=True))
    return statement


def _plain(params: Mapping[str, Any] | None) -> dict[str, Any]:
    return {k: list(v) if isinstance(v, set | frozenset) else v for k, v in (params or {}).items()}


def _final_error(
    database: str, error: BaseException | None, *, sent_write: bool = False
) -> DatastoreError | UpstreamUnavailableError:
    """What the caller sees once every attempt has failed. SQL errors (bad query, constraint)
    are DatastoreError; anything else means the database could not be reached or answer."""
    log.error("mysql: giving up", extra={"fields": {"database": database, **_describe(error)}})
    if isinstance(error, DBAPIError) and not error.connection_invalidated and _is_sql_error(error):
        return DatastoreError()
    if sent_write:
        return UpstreamUnavailableError("The database connection was lost during a write.")
    return UpstreamUnavailableError("The database is temporarily unavailable.")


def _is_sql_error(error: DBAPIError) -> bool:
    return isinstance(error, ProgrammingError | IntegrityError | DataError)


def _log_ok(fields: dict[str, Any], started: float, *, rows: int) -> None:
    log.info("mysql query ok", extra={"fields": {**fields, "rows": rows, "duration_ms": _ms(started)}})


def _log_failed(fields: dict[str, Any], started: float, exc: BaseException) -> None:
    log.error(
        "mysql query failed", extra={"fields": {**fields, **_describe(exc), "duration_ms": _ms(started)}}
    )


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


# What common MySQL error numbers mean, for the logs (MySQL's own message is never logged).
_MYSQL_ERRORS = {
    1045: "access_denied",
    1049: "unknown_database",
    1054: "unknown_column",
    1062: "duplicate_key",
    1064: "sql_syntax",
    1142: "table_access_denied",
    1146: "table_missing",
    1205: "lock_wait_timeout",
    1213: "deadlock",
    2003: "cannot_connect",
    2006: "server_gone",
    2013: "connection_lost",
}


def _describe(exc: BaseException | None) -> dict[str, Any]:
    """Loggable facts about an error: its type and MySQL error number (and what it means). Never
    its message, which can contain values from the query."""
    orig = getattr(exc, "orig", None)
    code = orig.args[0] if orig is not None and orig.args and isinstance(orig.args[0], int) else None
    fields: dict[str, Any] = {"error": type(exc).__name__ if exc else None, "mysql_errno": code}
    if code in _MYSQL_ERRORS:
        fields["mysql_error"] = _MYSQL_ERRORS[code]
    return fields
