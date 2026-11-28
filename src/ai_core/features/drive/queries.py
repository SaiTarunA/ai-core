"""SQL of the Google Drive feature (database `streams`; tables in docs/drive/schema.sql).

- `ai_drive_files`: per site and Drive file, the revision indexed and the summary. ai-core's own.
- `ai_google_drive_connections`: each user's Drive connection, owned by the team that connects
  Drive (not created by ai-core); ai-core only reads it. PLACEHOLDER name and columns until that
  team's table is known (docs/DRIVE.md, section 2).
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
    "SELECT revision, text_hash, summary, summary_text_hash "
    "FROM ai_drive_files WHERE siteid = :site_id AND file_id = :file_id LIMIT 1",
)

SAVE_INDEX = Query(  # the summary columns are left as they are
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
    "UPDATE ai_drive_files SET summary = :summary, summary_text_hash = :text_hash, "
    "summarized_at = UTC_TIMESTAMP(3) WHERE siteid = :site_id AND file_id = :file_id",
)
