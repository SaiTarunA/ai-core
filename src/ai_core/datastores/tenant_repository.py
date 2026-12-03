"""The only way feature code runs SQL: queries declared with their scope, ids bound from the caller.

Every query is a `Query` constant in the owning area's `queries.py`, declaring how it is
scoped:

- `Scope.SITE` (the default): the SQL must use `:site_id`. Works for tables with a site
  column (`WHERE m.siteid = :site_id`) and for tables scoped through a join
  (`JOIN streams s ON s.id = m.sid ... WHERE s.siteid = :site_id`).
- `Scope.USER`: the SQL must use `:archive_id` (globally unique, so it implies the site), for
  data that belongs to the user (`WHERE smi.archiveid = :archive_id`).
- `Scope.UNSCOPED`: data that belongs to no tenant (lookup tables). Needs a written reason,
  and is a reviewed exception.

`:site_id`, `:archive_id` and `:agent_id` are reserved: they are always bound from the
verified RequestContext, and a caller passing them explicitly is a bug that raises. `:agent_id`
is unique only within a site, so a query using it must also use `:site_id`.

These checks run when a query is defined (at import), so a missing scope fails at startup
and in tests, not in production. They prove the scoping value is present and comes from the
caller's token; that the SQL uses it correctly is for review and the isolation tests.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeVar

from ai_core.context import RequestContext
from ai_core.datastores.mysql import ExecuteResult, MySQL

log = logging.getLogger("ai_core.datastores.repository")

T = TypeVar("T")

RESERVED_PARAMS = frozenset({"site_id", "archive_id", "agent_id"})
# The tables a statement reads or writes, for logs: names from our own SQL, never values.
_TABLES = re.compile(r"\b(?:FROM|JOIN|INTO|UPDATE)\s+`?([A-Za-z_][\w.]*)`?", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"(?<![:\w]):([A-Za-z_]\w*)")
# String literals and comments, removed before looking for placeholders: a `:site_id` there
# does not filter anything.
_LITERALS_AND_COMMENTS = re.compile(
    r"'(?:[^'\\]|\\.|'')*'"  # 'single-quoted', with \' or '' escapes
    r'|"(?:[^"\\]|\\.|"")*"'  # "double-quoted"
    r"|`[^`]*`"  # `identifier`
    r"|/\*.*?\*/"  # /* block comment */
    r"|(?:--|#)[^\n]*",  # -- or # line comment
    re.DOTALL,
)


class Scope(Enum):
    SITE = "site"
    USER = "user"
    UNSCOPED = "unscoped"


@dataclass(frozen=True, slots=True)
class Query:
    """One SQL statement, the named database it runs on, and how it is tenant-scoped."""

    database: str
    sql: str
    scope: Scope = Scope.SITE
    unscoped_reason: str = ""
    placeholders: frozenset[str] = field(init=False)
    tables: tuple[str, ...] = field(init=False)  # for logs: which tables a failed query touched

    def __post_init__(self) -> None:
        bare_sql = _LITERALS_AND_COMMENTS.sub(" ", self.sql)
        names = frozenset(_PLACEHOLDER.findall(bare_sql))
        object.__setattr__(self, "placeholders", names)
        object.__setattr__(self, "tables", tuple(dict.fromkeys(_TABLES.findall(self.sql))))
        if self.scope is Scope.SITE and "site_id" not in names:
            raise ValueError("A site-scoped query must filter on :site_id.")
        if self.scope is Scope.USER and "archive_id" not in names:
            raise ValueError("A user-scoped query must filter on :archive_id.")
        if self.scope is Scope.UNSCOPED and not self.unscoped_reason.strip():
            raise ValueError("An unscoped query needs `unscoped_reason`.")
        if "agent_id" in names and "site_id" not in names:
            raise ValueError(":agent_id is unique only within a site: also filter on :site_id.")


class TenantRepository:
    """Base class for every repository. Subclasses expose domain methods built on these."""

    def __init__(self, mysql: MySQL) -> None:
        self._mysql = mysql

    async def _fetch_all(
        self, ctx: RequestContext, query: Query, /, *, from_primary: bool = False, **params: Any
    ) -> list[dict[str, Any]]:
        return await _logged(
            query,
            self._mysql.fetch_all(
                query.database, query.sql, _bind(ctx, query, params), from_primary=from_primary
            ),
        )

    async def _fetch_one(
        self, ctx: RequestContext, query: Query, /, *, from_primary: bool = False, **params: Any
    ) -> dict[str, Any] | None:
        """The first row, or None. Write the query to return at most one row (LIMIT 1)."""
        rows = await self._fetch_all(ctx, query, from_primary=from_primary, **params)
        return rows[0] if rows else None

    async def _execute(self, ctx: RequestContext, query: Query, /, **params: Any) -> ExecuteResult:
        return await _logged(query, self._mysql.execute(query.database, query.sql, _bind(ctx, query, params)))

    async def _fetch_all_unscoped(
        self, query: Query, /, *, from_primary: bool = False, **params: Any
    ) -> list[dict[str, Any]]:
        """An UNSCOPED query, run with no caller (a scheduled job's listing across sites). It binds
        no identity, so it cannot use :site_id, :archive_id or :agent_id."""
        return await _logged(
            query,
            self._mysql.fetch_all(
                query.database, query.sql, _bind_unscoped(query, params), from_primary=from_primary
            ),
        )


async def _logged(query: Query, call: Awaitable[T]) -> T:
    """Runs the query; on failure, logs which database and tables it was for (the MySQL layer logs
    the error number, never values), then raises the same error."""
    try:
        return await call
    except Exception as exc:
        log.error(
            "repository query failed",
            extra={
                "fields": {
                    "database": query.database,
                    "tables": ",".join(query.tables) or "-",
                    "scope": query.scope.value,
                    "error": type(exc).__name__,
                }
            },
        )
        raise


def _bind(ctx: RequestContext, query: Query, params: Mapping[str, Any]) -> dict[str, Any]:
    _check_params(query, params)
    identity = RESERVED_PARAMS & query.placeholders
    if identity - {"site_id"} and not ctx.archive_id:
        # A scheduled job's context (context.system_context) has a site but no user.
        raise ValueError("This query is for a user; a context without one cannot run it.")
    caller = {"site_id": ctx.site_id, "archive_id": ctx.archive_id, "agent_id": ctx.agent_id}
    return {**params, **{name: caller[name] for name in identity}}


def _bind_unscoped(query: Query, params: Mapping[str, Any]) -> dict[str, Any]:
    if query.scope is not Scope.UNSCOPED:
        raise ValueError("Only an unscoped query runs without a caller.")
    if RESERVED_PARAMS & query.placeholders:
        raise ValueError("A query run without a caller cannot use identity placeholders.")
    _check_params(query, params)
    return dict(params)


def _check_params(query: Query, params: Mapping[str, Any]) -> None:
    """The caller passes every value but the identity ones, which only RequestContext gives."""
    reserved = RESERVED_PARAMS & params.keys()
    if reserved:
        raise ValueError(f"{sorted(reserved)} are bound from RequestContext; do not pass them.")
    missing = query.placeholders - RESERVED_PARAMS - params.keys()
    if missing:
        raise ValueError(f"Missing query parameters: {sorted(missing)}.")
