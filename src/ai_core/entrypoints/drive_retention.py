"""Drive retention job (docs/google_drive/README.md §5): one run of features/google_drive/retention.py,
then the process exits. Started every 6 hours by deploy/systemd/ai-core-drive-retention.timer, on
every api server (two runs at once are harmless). Exit status 1 when the run fails: systemd marks
the unit failed, and the next run tries again. Settings: `JobSettings` (`.env` + `.env.api`, keeping
only MySQL, OpenSearch and the retention period).

Run: uv run python -m ai_core.entrypoints.drive_retention
"""

from __future__ import annotations

import asyncio
import logging
import sys

from ai_core.config import JobSettings, get_job_settings
from ai_core.datastores.mysql import MySQL
from ai_core.datastores.opensearch import OpenSearch
from ai_core.features.google_drive.documents.chunk_store import ChunkStore
from ai_core.features.google_drive.documents.service import DocumentService
from ai_core.features.google_drive.mysql_store import DriveMySQLStore
from ai_core.features.google_drive.retention import run_retention
from ai_core.observability.logging import configure_logging, shutdown_logging

log = logging.getLogger("ai_core.drive.retention")


async def run(settings: JobSettings) -> bool:
    """One run; False if it failed (logged)."""
    assert settings.opensearch is not None  # JobSettings requires it
    mysql = MySQL(settings.mysql, retry_count=settings.mysql_failover_retry_count)
    opensearch = OpenSearch(settings.opensearch)
    try:
        documents = DocumentService(ChunkStore(opensearch), None)  # deletes only: no embedding model
        await run_retention(DriveMySQLStore(mysql), documents, days=settings.drive_retention_days)
        return True
    except Exception:
        log.exception("drive retention run failed", extra={"fields": {"days": settings.drive_retention_days}})
        return False
    finally:
        await opensearch.close()
        await mysql.close()


def main() -> int:
    settings = get_job_settings()
    configure_logging(settings.log_level, settings.log_dir)
    try:
        return 0 if asyncio.run(run(settings)) else 1
    finally:
        shutdown_logging()  # write out queued lines before the process exits


if __name__ == "__main__":
    sys.exit(main())
