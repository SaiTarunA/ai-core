"""SQL of the Google Drive feature (database `streams`; tables in docs/google_drive/schema.sql).

- `ai_drive_files`: per site and Drive file, the revision indexed and the summary. ai-core's own.
- `ai_google_drive_connections`: each user's Drive connection, owned by the team that connects
  Drive (not created by ai-core); ai-core only reads it. PLACEHOLDER name and columns until that
  team's table is known (docs/google_drive/README.md, section 2).
- `streammembersinfo`: chat membership (Streams), as in docs/FEATURE_GUIDE.md. Until
  governance/access.py exists the Drive service checks membership itself (FEATURE_GUIDE §5).
"""

from __future__ import annotations

from ai_core.datastores.tenant_repository import Query, Scope

# TODO(external): confirm with the Streams team that chat membership is this table and these
# columns (sid, archiveid, isdeleted); taken from the FEATURE_GUIDE example.
IS_CHAT_MEMBER = Query(  # the caller's own membership row: archive_id is globally unique
    "streams",
    "SELECT 1 FROM streammembersinfo "
    "WHERE sid = :chat_id AND archiveid = :archive_id AND isdeleted = 0 LIMIT 1",
    Scope.USER,
)

# TODO(external): PLACEHOLDER table and columns. Replace `ai_google_drive_connections`,
# `refresh_token`, `archiveid`, `siteid` and `revoked_at` with the Drive-connection team's real
# table and column names once they share them.
DRIVE_REFRESH_TOKEN = Query(  # the caller's own Drive connection, encrypted
    "streams",
    "SELECT refresh_token FROM ai_google_drive_connections "
    "WHERE archiveid = :archive_id AND siteid = :site_id AND revoked_at IS NULL LIMIT 1",
    Scope.USER,
)

FILE_RECORD = Query(
    "streams",
    "SELECT revision, text_hash, summary, summary_text_hash, num_pages, partial "
    "FROM ai_drive_files WHERE siteid = :site_id AND file_id = :file_id LIMIT 1",
)

# read_by: the caller, whose Google account downloaded this copy (deleted if they disconnect Drive).
SAVE_INDEX = Query(  # the summary columns are left as they are
    "streams",
    "INSERT INTO ai_drive_files (siteid, file_id, md5_checksum, drive_version, revision, text_hash, "
    "num_pages, partial, last_used_at, read_by) "
    "VALUES (:site_id, :file_id, :md5_checksum, :drive_version, :revision, :text_hash, :num_pages, :partial, "
    "UTC_TIMESTAMP(3), :archive_id) "
    "ON DUPLICATE KEY UPDATE md5_checksum = VALUES(md5_checksum), drive_version = VALUES(drive_version), "
    "revision = VALUES(revision), text_hash = VALUES(text_hash), num_pages = VALUES(num_pages), "
    "partial = VALUES(partial), last_used_at = VALUES(last_used_at), read_by = VALUES(read_by)",
)

SAVE_SUMMARY = Query(
    "streams",
    "UPDATE ai_drive_files SET summary = :summary, summary_text_hash = :text_hash "
    "WHERE siteid = :site_id AND file_id = :file_id",
)

# Retention (docs/google_drive/README.md §5): a file's data is deleted once unused for the retention period.
MARK_USED = Query(  # at most one write per file and hour
    "streams",
    "UPDATE ai_drive_files SET last_used_at = UTC_TIMESTAMP(3) WHERE siteid = :site_id "
    "AND file_id = :file_id AND last_used_at < UTC_TIMESTAMP(3) - INTERVAL 1 HOUR",
)

EXPIRED_FILES = Query(
    "streams",
    "SELECT siteid, file_id FROM ai_drive_files "
    "WHERE last_used_at < UTC_TIMESTAMP(3) - INTERVAL :days DAY ORDER BY last_used_at LIMIT :limit",
    Scope.UNSCOPED,
    unscoped_reason=(
        "Drive retention job (ARCHITECTURE §14, 2026-12-02): lists every site's files unused for the "
        "retention period, ids only; each is then deleted through a context of its own site."
    ),
)

DELETE_FILES = Query(
    "streams",
    "DELETE FROM ai_drive_files WHERE siteid = :site_id AND file_id IN :file_ids",
)

FILES_READ_BY = Query(  # the files whose stored copy the caller's Google account downloaded
    "streams",
    "SELECT file_id FROM ai_drive_files WHERE siteid = :site_id AND read_by = :archive_id",
    Scope.USER,
)
