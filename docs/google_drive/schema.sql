-- Google Drive feature (src/ai_core/features/google_drive): ai-core's one MySQL table, database `streams`.
-- PROPOSED: to be reviewed by the DB team before it is applied.
--
-- One row per site and Google Drive file that a user asked Luna to summarise or search: which
-- version of the file ai-core holds (its text and embeddings are in OpenSearch) and its summary.
-- A row is deleted 30 days after the file's last use, and at once when the user whose Google account
-- downloaded the file disconnects Drive (Google API Services User Data Policy).
--
-- Drive file ids are case-sensitive: id columns are ASCII with a binary collation, or two
-- different files ("aB1", "ab1") would collide under the default case-insensitive collation.
-- Sizes hold every value ai-core accepts: site and archive ids up to 128 characters (the user
-- token's check), Drive file ids up to 200 (features/google_drive/constants.py FILE_ID_PATTERN).
CREATE TABLE ai_drive_files (
  siteid            VARCHAR(128) CHARACTER SET ascii COLLATE ascii_bin NOT NULL
                    COMMENT 'tenant: every query filters on it',
  file_id           VARCHAR(200) CHARACTER SET ascii COLLATE ascii_bin NOT NULL
                    COMMENT 'Google Drive file id: the same through edits, renames and moves',
  md5_checksum      CHAR(32) CHARACTER SET ascii NULL
                    COMMENT 'Drive md5Checksum of the bytes held (uploaded files only; NULL for Google Docs, Sheets, Slides)',
  drive_version     BIGINT NULL
                    COMMENT 'Drive version of the file held: grows with every change, renames and shares too',
  revision          VARCHAR(80) CHARACTER SET ascii COLLATE ascii_bin NOT NULL
                    COMMENT 'version held, from the two above: md5:<md5> if there is one, else v:<version>; if Drive reports the same, the file is not downloaded again',
  text_hash         CHAR(64) CHARACTER SET ascii NOT NULL
                    COMMENT 'SHA-256 of the text held: a new version with the same text (e.g. a rename) keeps its summary',
  num_pages         INT NULL
                    COMMENT 'page count (PDFs): decides, without downloading again, whether the file can go to the model whole',
  partial           TINYINT(1) NOT NULL DEFAULT 0
                    COMMENT '1: only part of a very large file is held; it is never sent to the model whole',
  summary           MEDIUMTEXT NULL
                    COMMENT 'the summary: asking again costs no model call',
  summary_text_hash CHAR(64) CHARACTER SET ascii NULL
                    COMMENT 'text_hash of the text summarised: when it differs from text_hash the summary is out of date',
  last_used_at      DATETIME(3) NOT NULL
                    COMMENT 'last summary or search (UTC): the row is deleted 30 days after it',
  read_by           VARCHAR(128) CHARACTER SET ascii COLLATE ascii_bin NOT NULL
                    COMMENT 'archive id whose Google account downloaded the file: deleted when they disconnect Drive',
  PRIMARY KEY (siteid, file_id),
  KEY idx_last_used (last_used_at),   -- the retention job's scan
  KEY idx_read_by (siteid, read_by)   -- the delete when a user disconnects Drive
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Every query ai-core runs on it (src/ai_core/features/google_drive/queries.py; keep the two in step).
-- :site_id and :archive_id come only from the caller's verified token.
--
-- Each summary or search request (primary key):
--   SELECT revision, text_hash, summary, summary_text_hash, num_pages, partial FROM ai_drive_files
--     WHERE siteid = :site_id AND file_id = :file_id LIMIT 1;                -- on the primary
--   UPDATE ai_drive_files SET last_used_at = UTC_TIMESTAMP(3)
--     WHERE siteid = :site_id AND file_id = :file_id
--       AND last_used_at < UTC_TIMESTAMP(3) - INTERVAL 1 HOUR;               -- at most one write per file and hour
--
-- A file read for the first time, or again after it changed (the summary columns are kept):
--   INSERT INTO ai_drive_files (siteid, file_id, md5_checksum, drive_version, revision, text_hash,
--       num_pages, partial, last_used_at, read_by)
--     VALUES (:site_id, :file_id, :md5_checksum, :drive_version, :revision, :text_hash, :num_pages,
--       :partial, UTC_TIMESTAMP(3), :archive_id)
--     ON DUPLICATE KEY UPDATE md5_checksum = VALUES(md5_checksum), drive_version = VALUES(drive_version),
--       revision = VALUES(revision), text_hash = VALUES(text_hash), num_pages = VALUES(num_pages),
--       partial = VALUES(partial), last_used_at = VALUES(last_used_at), read_by = VALUES(read_by);
--
-- A summary made:
--   UPDATE ai_drive_files SET summary = :summary, summary_text_hash = :text_hash
--     WHERE siteid = :site_id AND file_id = :file_id;
--
-- Retention job, every 6 hours (cron), all sites, ids only (idx_last_used), 500 at a time:
--   SELECT siteid, file_id FROM ai_drive_files
--     WHERE last_used_at < UTC_TIMESTAMP(3) - INTERVAL :days DAY ORDER BY last_used_at LIMIT 500;
--   DELETE FROM ai_drive_files WHERE siteid = :site_id AND file_id IN (...);  -- up to 500 ids
--
-- A user disconnects Drive (idx_read_by), then the same DELETE:
--   SELECT file_id FROM ai_drive_files WHERE siteid = :site_id AND read_by = :archive_id;
