-- Google Drive feature (src/ai_core/features/drive): MySQL tables, database `streams`.
-- PROPOSED: to be reviewed (ARCHITECTURE: schema questions go to a human) before it is applied.
--
-- Drive file ids are case-sensitive: id columns are ASCII with a binary collation, or two
-- different files ("aB1", "ab1") would collide under the default case-insensitive collation.

-- One row per site and Drive file: the revision indexed and the summary. Written by ai-core.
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
  summary_revision  VARCHAR(80) CHARACTER SET ascii COLLATE ascii_bin NULL,
  summary_text_hash CHAR(64) CHARACTER SET ascii NULL,
  summarized_at     DATETIME(3) NULL,
  PRIMARY KEY (siteid, file_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Chats each file has been shared in (per site): COUNT(*) is the number of chats. Written by ai-core.
CREATE TABLE ai_drive_file_chats (
  siteid              VARCHAR(128) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  file_id             VARCHAR(128) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  chat_id             BIGINT NOT NULL COMMENT 'Streams chat (sid)',
  shared_by_archiveid VARCHAR(128) NOT NULL COMMENT 'who shared it in this chat first',
  shared_at           DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  PRIMARY KEY (siteid, file_id, chat_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- The background work on a file (per site): which revision, how far, its lease, how it ended.
-- One process works on a file at a time: it holds the lease and renews it while it works.
CREATE TABLE ai_drive_jobs (
  siteid        VARCHAR(128) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  file_id       VARCHAR(128) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  revision      VARCHAR(80) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  status        VARCHAR(16) NOT NULL COMMENT 'new | running | done | failed',
  stage         VARCHAR(32) NOT NULL DEFAULT '' COMMENT 'queued | downloading | reading | embedding | summarising',
  done          INT NOT NULL DEFAULT 0,
  total         INT NOT NULL DEFAULT 0,
  error_code    VARCHAR(64) NULL,
  error_message VARCHAR(512) NULL,
  retryable     TINYINT(1) NOT NULL DEFAULT 0 COMMENT '0: a fault of the file, not retried until it changes',
  owner         CHAR(32) CHARACTER SET ascii NULL COMMENT 'the run holding the lease',
  lease_until   DATETIME(3) NOT NULL,
  started_at    DATETIME(3) NOT NULL,
  updated_at    DATETIME(3) NOT NULL,
  PRIMARY KEY (siteid, file_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Each user's Google Drive connection. PROPOSED for the team that owns connecting Drive (it writes
-- this table; ai-core only reads `refresh_token` for the caller): name and columns to be agreed.
-- The refresh token is encrypted with Fernet (keys in AI_CORE_GOOGLE__TOKEN_ENCRYPTION_KEYS) and
-- was issued to the OAuth client in AI_CORE_GOOGLE__CLIENT_ID (scope drive.readonly or drive.file).
CREATE TABLE ai_google_drive_connections (
  archiveid     VARCHAR(128) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  siteid        VARCHAR(128) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
  google_email  VARCHAR(320) NOT NULL,
  refresh_token TEXT NOT NULL COMMENT 'Fernet token: never stored in the clear',
  scopes        VARCHAR(1024) NOT NULL,
  connected_at  DATETIME(3) NOT NULL,
  revoked_at    DATETIME(3) NULL,
  PRIMARY KEY (archiveid)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
