"""Every query declares its scope; the site and user always come from RequestContext."""

from __future__ import annotations

from typing import Any

import pytest

from ai_core.context import RequestContext, system_context
from ai_core.datastores.mysql import ExecuteResult
from ai_core.datastores.tenant_repository import Query, Scope, TenantRepository

ALICE = RequestContext(
    site_id="site-1", archive_id="1001", agent_id="alice", site_name="Acme", client="streams-node"
)

MESSAGES_IN_CHAT = Query(
    "streams",
    "SELECT m.id FROM streammessages m JOIN streams s ON s.id = m.sid "
    "WHERE s.siteid = :site_id AND m.sid = :chat_id",
)
MY_CHATS = Query("streams", "SELECT sid FROM streammembersinfo WHERE archiveid = :archive_id", Scope.USER)


class _RecordingMySQL:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = rows if rows is not None else [{"id": 1}, {"id": 2}]
        self.calls: list[tuple[str, str, dict[str, Any], bool]] = []

    async def fetch_all(self, database: str, sql: str, params: dict[str, Any], *, from_primary: bool = False):
        self.calls.append((database, sql, params, from_primary))
        return self.rows

    async def execute(self, database: str, sql: str, params: dict[str, Any]) -> ExecuteResult:
        self.calls.append((database, sql, params, True))
        return ExecuteResult(rowcount=1, last_insert_id=None)


class MessagesRepository(TenantRepository):
    async def message_ids(self, ctx: RequestContext, chat_id: int) -> list[dict[str, Any]]:
        return await self._fetch_all(ctx, MESSAGES_IN_CHAT, chat_id=chat_id)


def _repo(rows: list[dict[str, Any]] | None = None) -> tuple[MessagesRepository, _RecordingMySQL]:
    mysql = _RecordingMySQL(rows)
    return MessagesRepository(mysql), mysql  # type: ignore[arg-type]


async def test_site_comes_from_the_caller() -> None:
    repo, mysql = _repo()
    await repo.message_ids(ALICE, chat_id=5)
    assert mysql.calls[0][2] == {"chat_id": 5, "site_id": "site-1"}  # only what the SQL uses


async def test_user_scoped_query_binds_the_archive_id() -> None:
    repo, mysql = _repo()
    await repo._fetch_all(ALICE, MY_CHATS)
    assert mysql.calls[0][2] == {"archive_id": "1001"}


@pytest.mark.parametrize("name", ["site_id", "archive_id", "agent_id"])
async def test_callers_cannot_supply_identity(name: str) -> None:
    repo, mysql = _repo()
    with pytest.raises(ValueError):
        await repo._fetch_all(ALICE, MESSAGES_IN_CHAT, chat_id=5, **{name: "site-2"})
    assert not mysql.calls


async def test_missing_parameters_fail_before_reaching_mysql() -> None:
    repo, mysql = _repo()
    with pytest.raises(ValueError):
        await repo._fetch_all(ALICE, MESSAGES_IN_CHAT)
    assert not mysql.calls


async def test_fetch_one_and_execute() -> None:
    repo, mysql = _repo()
    assert await repo._fetch_one(ALICE, MESSAGES_IN_CHAT, chat_id=5) == {"id": 1}
    assert await _repo([])[0]._fetch_one(ALICE, MESSAGES_IN_CHAT, chat_id=5) is None
    write = Query("streams", "UPDATE t SET a = :a WHERE siteid = :site_id")
    assert (await repo._execute(ALICE, write, a=1)).rowcount == 1
    assert mysql.calls[-1][2] == {"a": 1, "site_id": "site-1"}


async def test_reads_can_ask_for_the_primary() -> None:
    repo, mysql = _repo()
    await repo._fetch_all(ALICE, MESSAGES_IN_CHAT, from_primary=True, chat_id=5)
    assert mysql.calls[0][3] is True


@pytest.mark.parametrize(
    ("sql", "scope", "reason"),
    [
        pytest.param(
            "SELECT * FROM streammessages WHERE sid = :sid", Scope.SITE, "", id="site-without-site_id"
        ),
        pytest.param("SELECT * FROM streammessages WHERE siteid = 1", Scope.SITE, "", id="hard-coded-site"),
        pytest.param("SELECT * FROM t WHERE sid = :sid", Scope.USER, "", id="user-without-archive_id"),
        pytest.param("SELECT * FROM msgtypes", Scope.UNSCOPED, " ", id="unscoped-without-reason"),
        pytest.param(
            "SELECT * FROM streams WHERE createdby = :agent_id",
            Scope.UNSCOPED,
            "x",
            id="agent_id-without-site",
        ),
        pytest.param("SELECT * FROM t WHERE x = ':site_id'", Scope.SITE, "", id="site_id-only-in-a-string"),
    ],
)
def test_badly_scoped_queries_fail_when_defined(sql: str, scope: Scope, reason: str) -> None:
    with pytest.raises(ValueError):
        Query("streams", sql, scope, reason)


def test_unscoped_query_with_a_reason() -> None:
    query = Query("streams", "SELECT id, name FROM msgtypes", Scope.UNSCOPED, "global lookup table")
    assert query.placeholders == frozenset()


def test_placeholders_ignore_casts_and_times() -> None:
    query = Query("streams", "SELECT CAST(x AS CHAR), '10:30:00', a::text FROM t WHERE siteid = :site_id")
    assert query.placeholders == frozenset({"site_id"})


async def test_an_unscoped_query_runs_without_a_caller_and_binds_no_identity() -> None:
    repo, mysql = _repo()
    listing = Query("streams", "SELECT siteid FROM t LIMIT :limit", Scope.UNSCOPED, "a job's listing")

    assert await repo._fetch_all_unscoped(listing, limit=5) == [{"id": 1}, {"id": 2}]
    assert mysql.calls[0][2] == {"limit": 5}


@pytest.mark.parametrize(
    ("query", "params"),
    [
        pytest.param(MESSAGES_IN_CHAT, {"chat_id": 5}, id="site-scoped"),
        pytest.param(
            Query("streams", "SELECT 1 FROM t WHERE siteid = :site_id", Scope.UNSCOPED, "reason"),
            {},
            id="identity-placeholder",
        ),
        pytest.param(
            Query("streams", "SELECT 1 FROM t LIMIT :limit", Scope.UNSCOPED, "reason"),
            {"limit": 1, "site_id": "site-2"},
            id="identity-passed",
        ),
        pytest.param(
            Query("streams", "SELECT 1 FROM t LIMIT :limit", Scope.UNSCOPED, "reason"), {}, id="missing"
        ),
    ],
)
async def test_only_unscoped_queries_without_identity_run_without_a_caller(
    query: Query, params: dict[str, Any]
) -> None:
    repo, mysql = _repo()
    with pytest.raises(ValueError):
        await repo._fetch_all_unscoped(query, **params)
    assert not mysql.calls


async def test_a_context_without_a_user_cannot_run_a_user_query() -> None:
    """A scheduled job's context has a site and no user: a query naming the user is refused, so
    an empty archive id never matches rows written before read_by existed (read_by = '')."""
    repo, mysql = _repo()
    job = system_context("7", "drive-retention")

    with pytest.raises(ValueError, match="for a user"):
        await repo._fetch_all(job, MY_CHATS)
    await repo.message_ids(job, 42)  # a site query: fine
    assert len(mysql.calls) == 1
