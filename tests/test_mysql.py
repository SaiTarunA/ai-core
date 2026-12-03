"""MySQL routing and failure handling, with fake engines (no MySQL server needed)."""

from __future__ import annotations

import asyncio
import logging
import ssl
import time
from typing import Any

import certifi
import pytest
from sqlalchemy.exc import IntegrityError, OperationalError, ProgrammingError

from ai_core.config import MySQLDatabase
from ai_core.datastores import mysql as mysql_module
from ai_core.datastores.mysql import MySQL, create_engine_for_host
from ai_core.errors import DatastoreError, UpstreamUnavailableError


def _db(**overrides: Any) -> MySQLDatabase:
    values: dict[str, Any] = {
        "primary_hosts": ["p1", "p2"],
        "replica_hosts": ["r1", "r2"],
        "database": "streams",
        "user": "ai_core",
        "password": "s3cret:/@pass",
    }
    return MySQLDatabase(**{**values, **overrides})


class _Result:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows, self.rowcount, self.lastrowid = rows, len(rows), 7

    def mappings(self) -> _Result:
        return self

    def all(self) -> list[dict[str, Any]]:
        return self._rows


class _Connect:
    """What engine.connect() returns: awaitable and usable as `async with`."""

    def __init__(self, engine: FakeEngine) -> None:
        self.engine = engine

    def __await__(self):  # type: ignore[no-untyped-def]
        return self.engine._open().__await__()

    async def __aenter__(self) -> FakeEngine:
        return await self.engine._open()

    async def __aexit__(self, *exc: object) -> None:
        pass


class FakeEngine:
    """Behaviours (in order, one per attempt; the last repeats): ok, down, hang, lost,
    sql_error, duplicate."""

    def __init__(self, host: str, behaviours: list[str], calls: list[tuple[str, str]]) -> None:
        self.host, self.behaviours, self.calls = host, behaviours, calls
        self.statements: list[Any] = []
        self.disposed = False
        self._current = "ok"

    def connect(self) -> _Connect:
        return _Connect(self)

    async def _open(self) -> FakeEngine:
        self._current = self.behaviours.pop(0) if len(self.behaviours) > 1 else self.behaviours[0]
        self.calls.append((self.host, "connect"))
        if self._current == "down":
            raise OperationalError("connect", {}, Exception(2003, "refused"))
        if self._current == "hang":  # a host that drops packets: no answer at all
            await asyncio.sleep(3600)
        return self

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> _Result:
        self.calls.append((self.host, "execute"))
        self.statements.append((statement, params))
        if self._current == "lost":
            raise OperationalError("q", {}, Exception(2013, "lost"), connection_invalidated=True)
        if self._current == "sql_error":
            raise ProgrammingError("q", {}, Exception(1064, "syntax near 'secret-value'"))
        if self._current == "duplicate":
            raise IntegrityError("q", {}, Exception(1062, "Duplicate entry 'secret-value'"))
        return _Result([{"host": self.host}])

    async def commit(self) -> None:
        self.calls.append((self.host, "commit"))

    async def close(self) -> None:
        pass

    async def dispose(self) -> None:
        self.disposed = True


def _mysql(**behaviours: str | list[str]) -> tuple[MySQL, list[tuple[str, str]], dict[str, FakeEngine]]:
    calls: list[tuple[str, str]] = []
    engines: dict[str, FakeEngine] = {}

    def factory(config: MySQLDatabase, host: str) -> Any:
        wanted = behaviours.get(host, "ok")
        engines[host] = FakeEngine(host, [wanted] if isinstance(wanted, str) else list(wanted), calls)
        return engines[host]

    return MySQL({"streams": _db()}, retry_count=3, engine_factory=factory), calls, engines


def _connects(calls: list[tuple[str, str]], host: str) -> int:
    return calls.count((host, "connect"))


# --- reads: slaves only, each up to 3 attempts, then the next one (as before) ---


async def test_reads_go_to_the_first_replica() -> None:
    db, calls, _ = _mysql()
    assert await db.fetch_all("streams", "SELECT 1") == [{"host": "r1"}]
    assert calls == [("r1", "connect"), ("r1", "execute")]


async def test_reads_retry_a_host_three_times_then_move_on() -> None:
    db, calls, _ = _mysql(r1="down")
    assert await db.fetch_all("streams", "SELECT 1") == [{"host": "r2"}]
    assert _connects(calls, "r1") == 3


async def test_a_retry_on_the_same_host_can_succeed() -> None:
    db, calls, _ = _mysql(r1=["lost", "ok"])
    assert await db.fetch_all("streams", "SELECT 1") == [{"host": "r1"}]
    assert _connects(calls, "r1") == 2


async def test_reads_never_go_to_primaries_unless_asked() -> None:
    db, calls, _ = _mysql(r1="down", r2="down")
    with pytest.raises(UpstreamUnavailableError):
        await db.fetch_all("streams", "SELECT 1")
    assert _connects(calls, "p1") == 0
    assert await db.fetch_all("streams", "SELECT 1", from_primary=True) == [{"host": "p1"}]


async def test_a_bad_query_raises_after_the_retries() -> None:
    db, calls, _ = _mysql(r1="sql_error", r2="sql_error")
    with pytest.raises(DatastoreError):
        await db.fetch_all("streams", "SELEC 1")
    assert _connects(calls, "r1") == 3 and _connects(calls, "r2") == 3


# --- writes: masters, retried only while not sent ---


async def test_writes_go_to_the_primary_and_commit() -> None:
    db, calls, _ = _mysql()
    result = await db.execute("streams", "UPDATE t SET a = 1")
    assert (result.rowcount, result.last_insert_id) == (1, 7)
    assert calls == [("p1", "connect"), ("p1", "execute"), ("p1", "commit")]


async def test_writes_retry_while_the_primary_cannot_be_connected() -> None:
    db, calls, _ = _mysql(p1=["down", "down", "ok"])
    assert (await db.execute("streams", "UPDATE t SET a = 1")).rowcount == 1
    assert _connects(calls, "p1") == 3


async def test_writes_move_to_the_next_primary_after_three_failed_connects() -> None:
    db, calls, _ = _mysql(p1="down")
    assert (await db.execute("streams", "UPDATE t SET a = 1")).rowcount == 1
    assert _connects(calls, "p1") == 3 and _connects(calls, "p2") == 1


async def test_a_write_lost_mid_query_is_never_retried() -> None:
    db, calls, _ = _mysql(p1="lost")
    with pytest.raises(UpstreamUnavailableError):
        await db.execute("streams", "INSERT INTO t VALUES (1)")
    assert calls.count(("p1", "execute")) == 1 and _connects(calls, "p2") == 0


async def test_a_rejected_write_is_not_retried() -> None:
    db, calls, _ = _mysql(p1="duplicate")
    with pytest.raises(DatastoreError):
        await db.execute("streams", "INSERT INTO t VALUES (1)")
    assert calls.count(("p1", "execute")) == 1


async def test_all_primaries_down() -> None:
    db, _, _ = _mysql(p1="down", p2="down")
    with pytest.raises(UpstreamUnavailableError):
        await db.execute("streams", "UPDATE t SET a = 1")


# --- the rest ---


async def test_unknown_database_is_a_bug() -> None:
    db, _, _ = _mysql()
    with pytest.raises(ValueError):
        await db.fetch_all("warehouse", "SELECT 1")


async def test_list_values_expand_for_in() -> None:
    db, _, engines = _mysql()
    await db.fetch_all("streams", "SELECT * FROM t WHERE id IN :ids", {"ids": {3, 4}, "x": 1})
    statement, params = engines["r1"].statements[0]
    assert statement._bindparams["ids"].expanding
    assert sorted(params["ids"]) == [3, 4]


async def test_every_attempt_is_logged_at_info_without_values(caplog) -> None:
    db, _, _ = _mysql(r1=["lost", "ok"])
    with caplog.at_level(logging.INFO, logger="ai_core.datastores.mysql"):
        await db.fetch_all("streams", "SELECT * FROM t WHERE a = :a", {"a": "secret-value"})
    attempts = [r.fields for r in caplog.records if r.getMessage().startswith("mysql query")]
    assert [(f["host"], f["attempt"]) for f in attempts] == [("r1", 1), ("r1", 2)]
    assert attempts[0]["mysql_errno"] == 2013 and attempts[1]["rows"] == 1
    assert "secret-value" not in caplog.text


async def test_error_text_is_never_logged(caplog) -> None:
    db, _, _ = _mysql(p1="duplicate")
    with caplog.at_level(logging.INFO, logger="ai_core.datastores.mysql"), pytest.raises(DatastoreError):
        await db.execute("streams", "INSERT INTO t VALUES (:a)", {"a": "secret-value"})
    assert "secret-value" not in caplog.text


async def test_close_disposes_every_engine() -> None:
    db, _, engines = _mysql()
    await db.close()
    assert all(engine.disposed for engine in engines.values())


def test_engine_matches_the_existing_projects(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(mysql_module, "create_async_engine", lambda url, **kw: captured.update(url=url, **kw))
    create_engine_for_host(_db(), "10.0.0.5")
    url = captured.pop("url")
    assert (url.drivername, url.host, url.port, url.database) == (
        "mysql+aiomysql",
        "10.0.0.5",
        None,
        "streams",
    )
    assert url.password == "s3cret:/@pass" and "s3cret" not in repr(url)  # escaped, never shown
    assert url.query == {}  # no charset or other options: server defaults, as before
    assert captured == {
        "connect_args": {},  # no CA set (local only): no TLS
        "pool_size": 50,  # max(connectionLimit=10, 50)
        "max_overflow": 20,
        "pool_timeout": 30,  # connectTimeout
        "pool_pre_ping": True,
        "pool_recycle": 3600,
        "echo": False,
        "hide_parameters": True,
    }


def test_with_a_ca_every_connection_uses_tls_and_checks_the_certificate_and_host(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(mysql_module, "create_async_engine", lambda url, **kw: captured.update(kw))

    create_engine_for_host(_db(ssl_ca=certifi.where()), "db-1.internal")

    context = captured["connect_args"]["ssl"]
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode is ssl.CERT_REQUIRED and context.check_hostname
    assert context.minimum_version >= ssl.TLSVersion.TLSv1_2


def test_a_larger_connection_limit_is_used() -> None:
    captured: dict[str, Any] = {}
    original = mysql_module.create_async_engine
    try:
        mysql_module.create_async_engine = lambda url, **kw: captured.update(kw)  # type: ignore[assignment]
        create_engine_for_host(_db(connection_limit=80), "h")
    finally:
        mysql_module.create_async_engine = original
    assert captured["pool_size"] == 80


def test_settings_drop_repeated_hosts_and_reject_urls() -> None:
    assert _db(primary_hosts=["a", "a", "b"]).primary_hosts == ["a", "b"]
    for bad in (["user:pw@host"], []):
        with pytest.raises(ValueError):
            _db(primary_hosts=bad)
    with pytest.raises(ValueError):
        _db(replica_hosts=[])


# --- startup check ---


async def test_startup_check_is_bounded_and_checks_hosts_at_once(monkeypatch, caplog) -> None:
    monkeypatch.setattr(mysql_module, "STARTUP_CHECK_SECONDS", 0.2)
    db, _, _ = _mysql(p1="hang", p2="hang", r1="down")
    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger="ai_core.datastores.mysql"):
        await db.check_connections()  # never raises
    assert time.monotonic() - started < 0.35  # two hanging hosts, waited for together
    outcome = {r.fields["host"]: (r.getMessage(), r.fields.get("error")) for r in caplog.records}
    assert outcome == {
        "p1": ("mysql host unreachable", "TimeoutError"),
        "p2": ("mysql host unreachable", "TimeoutError"),
        "r1": ("mysql host unreachable", "OperationalError"),
        "r2": ("mysql host reachable", None),
    }
