"""Drive data retention (docs/google_drive/README.md §5): a file's record, summary, text and
embeddings are deleted once the file has not been used for the retention period
(AI_CORE_DRIVE_RETENTION_DAYS). Used: a summary or search request for it passed the access checks.

`run_retention` is one run, started every 6 hours by a cron job (a systemd timer). Running it twice
at once, or on two servers, is harmless: a second delete matches nothing. The job has no caller: it
lists expired files across sites with an unscoped query (ids only), then deletes each through a
context of its own site (`context.system_context`). The text and embeddings go first, then the
record: if a step fails, the record is still there and the next run tries again; nothing is left
behind without a record. Each run ends with a purge of the index's deleted chunks
(DocumentService.purge_removed).
"""

from __future__ import annotations

import asyncio
import logging
import time

from ai_core.context import system_context
from ai_core.features.google_drive.constants import RETENTION_BATCH
from ai_core.features.google_drive.documents.models import PURGE_DELAY_SECONDS
from ai_core.features.google_drive.documents.service import DocumentService
from ai_core.features.google_drive.mysql_store import DriveMySQLStore
from ai_core.features.google_drive.service import delete_files

log = logging.getLogger("ai_core.drive.retention")

JOB = "drive-retention"


async def remove_expired_files(
    repository: DriveMySQLStore, documents: DocumentService, *, days: int, batch: int = RETENTION_BATCH
) -> int:
    """Delete every file unused for `days`; the number deleted."""
    started = time.perf_counter()
    removed = 0
    while True:
        expired = await repository.expired_files(days=days, limit=batch)
        by_site: dict[str, list[str]] = {}
        for site_id, file_id in expired:
            by_site.setdefault(site_id, []).append(file_id)
        for site_id, file_ids in by_site.items():
            await delete_files(repository, documents, system_context(site_id, JOB), file_ids)
        removed += len(expired)
        if len(expired) < batch:
            break
    log.info(
        "drive retention run",
        extra={
            "fields": {
                "days": days,
                "removed": removed,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        },
    )
    return removed


async def run_retention(
    repository: DriveMySQLStore,
    documents: DocumentService,
    *,
    days: int,
    purge_delay: float = PURGE_DELAY_SECONDS,
) -> int:
    """One run: delete every expired file, then purge the index's deleted chunks; the number of
    files deleted. Raises on failure (logged by the caller): the next run tries again."""
    removed = await remove_expired_files(repository, documents, days=days)
    if removed:
        await asyncio.sleep(purge_delay)  # until OpenSearch's leases pass the deletes
    # Deleted chunks leave the index's disk and memory: these files', old revisions replaced by a
    # re-read, and any purge a disconnect scheduled but a restart dropped.
    await documents.purge_removed()
    return removed
