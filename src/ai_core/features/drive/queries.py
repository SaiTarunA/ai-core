"""SQL of the Google Drive feature (database `streams`; tables in docs/drive/schema.sql).

- `ai_drive_files`: per site and Drive file, the revision indexed and the summary. ai-core's own.
- `ai_drive_file_chats`: per site, the chats each file has been shared in. ai-core's own.
- `ai_google_drive_connections`: each user's Drive connection, written by the team that owns
  connecting Drive; ai-core only reads it. PROPOSED: its name and columns are to be agreed with
  that team.
- `streammembersinfo`: chat membership (Streams), as in docs/FEATURE_GUIDE.md. Until
  governance/access.py exists the Drive service checks membership itself (FEATURE_GUIDE §5).
"""

from __future__ import annotations

from ai_core.datastores.tenant_repository import Query, Scope

IS_CHAT_MEMBER = Query(  # the caller's own membership row: archive_id is globally unique
    "streams",
    "SELECT 1 FROM streammembersinfo "
    "WHERE sid = :chat_id AND archiveid = :archive_id AND isdeleted = 0 LIMIT 1",
    Scope.USER,
)

DRIVE_REFRESH_TOKEN = Query(  # the caller's own Drive connection, encrypted
    "streams",
    "SELECT refresh_token FROM ai_google_drive_connections "
    "WHERE archiveid = :archive_id AND siteid = :site_id AND revoked_at IS NULL LIMIT 1",
    Scope.USER,
)

FILE_RECORD = Query(
    "streams",
    "SELECT file_id, name, mime_type, md5_checksum, drive_version, revision, text_hash, num_chunks, "
    "partial, summary, summary_revision, summary_text_hash "
    "FROM ai_drive_files WHERE siteid = :site_id AND file_id = :file_id LIMIT 1",
)

SAVE_INDEX = Query(
    "streams",
    "INSERT INTO ai_drive_files (siteid, file_id, name, mime_type, md5_checksum, drive_version, "
    "modified_time, revision, text_hash, num_chunks, num_pages, partial, indexed_at) "
    "VALUES (:site_id, :file_id, :name, :mime_type, :md5_checksum, :drive_version, :modified_time, "
    ":revision, :text_hash, :num_chunks, :num_pages, :partial, UTC_TIMESTAMP(3)) "
    "ON DUPLICATE KEY UPDATE name = VALUES(name), mime_type = VALUES(mime_type), "
    "md5_checksum = VALUES(md5_checksum), drive_version = VALUES(drive_version), "
    "modified_time = VALUES(modified_time), revision = VALUES(revision), text_hash = VALUES(text_hash), "
    "num_chunks = VALUES(num_chunks), num_pages = VALUES(num_pages), partial = VALUES(partial), "
    "indexed_at = VALUES(indexed_at)",
)

SAVE_SUMMARY = Query(
    "streams",
    "UPDATE ai_drive_files SET summary = :summary, summary_revision = :revision, "
    "summary_text_hash = :text_hash, summarized_at = UTC_TIMESTAMP(3) "
    "WHERE siteid = :site_id AND file_id = :file_id",
)

LINK_CHAT = Query(  # once per chat: the first share is kept, with who shared it
    "streams",
    "INSERT INTO ai_drive_file_chats (siteid, file_id, chat_id, shared_by_archiveid) "
    "VALUES (:site_id, :file_id, :chat_id, :archive_id) ON DUPLICATE KEY UPDATE chat_id = chat_id",
)

CHAT_COUNT = Query(
    "streams",
    "SELECT COUNT(*) AS chats FROM ai_drive_file_chats WHERE siteid = :site_id AND file_id = :file_id",
)

# --- ai_drive_jobs: the background work on a file, one row per site and file ---------------------

JOB = Query(
    "streams",
    "SELECT revision, status, stage, done, total, error_code, error_message, retryable, "
    "lease_until > UTC_TIMESTAMP(3) AS leased, "
    "updated_at < UTC_TIMESTAMP(3) - INTERVAL :retry_after SECOND AS retry_due "
    "FROM ai_drive_jobs WHERE siteid = :site_id AND file_id = :file_id LIMIT 1",
)

NEW_JOB = Query(  # the row to claim, if the file has none yet
    "streams",
    "INSERT INTO ai_drive_jobs (siteid, file_id, revision, status, stage, lease_until, started_at, "
    "updated_at) VALUES (:site_id, :file_id, :revision, 'new', '', UTC_TIMESTAMP(3), UTC_TIMESTAMP(3), "
    "UTC_TIMESTAMP(3)) ON DUPLICATE KEY UPDATE file_id = file_id",
)

# Taken only if nobody works on the file now (no running job with a live lease), and not to repeat
# a failure for the same revision that retrying cannot fix, or that is too recent to retry.
CLAIM_JOB = Query(
    "streams",
    "UPDATE ai_drive_jobs SET revision = :revision, status = 'running', stage = 'queued', done = 0, "
    "total = 0, error_code = NULL, error_message = NULL, retryable = 0, owner = :owner, "
    "lease_until = UTC_TIMESTAMP(3) + INTERVAL :lease SECOND, started_at = UTC_TIMESTAMP(3), "
    "updated_at = UTC_TIMESTAMP(3) "
    "WHERE siteid = :site_id AND file_id = :file_id "
    "AND (status <> 'running' OR lease_until < UTC_TIMESTAMP(3)) "
    "AND NOT (status = 'failed' AND revision = :revision AND (retryable = 0 "
    "OR updated_at > UTC_TIMESTAMP(3) - INTERVAL :retry_after SECOND))",
)

JOB_PROGRESS = Query(  # also renews the lease
    "streams",
    "UPDATE ai_drive_jobs SET stage = :stage, done = :done, total = :total, "
    "lease_until = UTC_TIMESTAMP(3) + INTERVAL :lease SECOND, updated_at = UTC_TIMESTAMP(3) "
    "WHERE siteid = :site_id AND file_id = :file_id AND owner = :owner AND status = 'running'",
)

JOB_DONE = Query(
    "streams",
    "UPDATE ai_drive_jobs SET status = 'done', stage = '', updated_at = UTC_TIMESTAMP(3) "
    "WHERE siteid = :site_id AND file_id = :file_id AND owner = :owner",
)

JOB_FAILED = Query(
    "streams",
    "UPDATE ai_drive_jobs SET status = 'failed', error_code = :error_code, "
    "error_message = :error_message, retryable = :retryable, updated_at = UTC_TIMESTAMP(3) "
    "WHERE siteid = :site_id AND file_id = :file_id AND owner = :owner",
)
