"""The Drive retention job's process (entrypoints/drive_retention.py, started by a systemd timer):
one run with its own settings, its connections closed, exit status 1 when the run fails."""

from __future__ import annotations

from typing import Any

import pytest

from ai_core.config import JobSettings
from ai_core.entrypoints import drive_retention as job

SETTINGS = JobSettings(
    environment="local",
    mysql={
        "streams": {
            "primary_hosts": ["p1"],
            "replica_hosts": ["r1"],
            "user": "u",
            "password": "p",
            "database": "streams",
        }
    },
    opensearch={"hosts": ["http://search-1:9200"]},
    drive_retention_days=14,
)


class _Connection:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def connections(monkeypatch: pytest.MonkeyPatch) -> list[_Connection]:
    opened: list[_Connection] = []

    def connection(*args: Any, **kwargs: Any) -> _Connection:
        opened.append(_Connection())
        return opened[-1]

    monkeypatch.setattr(job, "MySQL", connection)
    monkeypatch.setattr(job, "OpenSearch", connection)
    return opened


async def test_a_run_deletes_with_the_job_settings_and_closes_its_connections(
    connections: list[_Connection], monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[int] = []

    async def run_retention(repository: Any, documents: Any, *, days: int) -> int:
        runs.append(days)
        return 3

    monkeypatch.setattr(job, "run_retention", run_retention)

    assert await job.run(SETTINGS) is True
    assert runs == [14] and len(connections) == 2 and all(c.closed for c in connections)


async def test_a_failed_run_is_logged_and_still_closes(
    connections: list[_Connection], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def run_retention(*args: Any, **kwargs: Any) -> int:
        raise ConnectionError("MySQL down")

    monkeypatch.setattr(job, "run_retention", run_retention)

    assert await job.run(SETTINGS) is False
    assert any(r.getMessage() == "drive retention run failed" for r in caplog.records)
    assert all(c.closed for c in connections)


@pytest.mark.parametrize(("ok", "status"), [(True, 0), (False, 1)])
def test_the_exit_status_says_whether_the_run_worked(
    ok: bool, status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run(settings: JobSettings) -> bool:
        return ok

    monkeypatch.setattr(job, "get_job_settings", lambda: SETTINGS)
    monkeypatch.setattr(job, "configure_logging", lambda *args: None)
    monkeypatch.setattr(job, "shutdown_logging", lambda: None)
    monkeypatch.setattr(job, "run", run)

    assert job.main() == status
