-- Google Drive feature (src/ai_core/features/drive): MySQL tables, database `streams`.
-- PROPOSED: to be reviewed (ARCHITECTURE: schema questions go to a human) before it is applied.
--
-- Drive file ids are case-sensitive: id columns are ASCII with a binary collation, or two
-- different files ("aB1", "ab1") would collide under the default case-insensitive collation.

-- One row per site and Drive file: the file's metadata when it was indexed, the revision indexed
-- and the summary. Written by ai-core.
CREATE TABLE ai_drive_files (
  siteid            VARCHAR(128) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  file_id           VARCHAR(128) CHARACTER SET ascii COLLATE ascii_bin NOT NULL
                    COMMENT 'Google Drive file id: the same through edits, renames and moves',
  name              VARCHAR(1024) NOT NULL,
  mime_type         VARCHAR(255) NOT NULL,
  md5_checksum      CHAR(32) CHARACTER SET ascii NULL COMMENT 'Drive md5Checksum (uploaded files only)',
  drive_version     BIGINT NULL COMMENT 'Drive version: grows with every change (renames and shares too)',
  modified_time     DATETIME(3) NULL,
  revision          VARCHAR(80) CHARACTER SET ascii COLLATE ascii_bin NOT NULL
                    COMMENT 'the content indexed: md5:<md5> or v:<version>',
  text_hash         CHAR(64) CHARACTER SET ascii NOT NULL COMMENT 'SHA-256 of the text indexed',
  num_chunks        INT NOT NULL,
  num_pages         INT NULL,
  partial           TINYINT(1) NOT NULL DEFAULT 0 COMMENT 'only part of the text is indexed',
  indexed_at        DATETIME(3) NOT NULL,
  summary           MEDIUMTEXT NULL,
  summary_text_hash CHAR(64) CHARACTER SET ascii NULL COMMENT 'text_hash of the text summarised',
  summarized_at     DATETIME(3) NULL,
  PRIMARY KEY (siteid, file_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
