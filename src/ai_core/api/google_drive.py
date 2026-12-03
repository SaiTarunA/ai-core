"""The Drive service for the routes that use it (Luna sessions, Drive data), with the process-wide
objects it shares: each user's Drive access token until it expires, the background work on files,
and the purge of deleted chunks after a user disconnects Drive."""

from __future__ import annotations

from ai_core.config import get_api_settings
from ai_core.container import resources
from ai_core.errors import UpstreamUnavailableError
from ai_core.features.google_drive.background_jobs import FileJobs
from ai_core.features.google_drive.documents.chunk_store import ChunkStore
from ai_core.features.google_drive.documents.service import DocumentService, RemovalPurge
from ai_core.features.google_drive.google_api.client import GoogleDrive
from ai_core.features.google_drive.google_api.credentials import AccessTokenCache, DriveCredentials
from ai_core.features.google_drive.mysql_store import DriveMySQLStore
from ai_core.features.google_drive.service import DriveService

_tokens = AccessTokenCache()
_jobs = FileJobs()
_purge = RemovalPurge()


def drive_service() -> DriveService:
    """Built from the process's shared resources when a Drive function runs (503 when Drive is not
    configured on this server)."""
    shared = resources()
    google_settings = get_api_settings().google
    if shared.opensearch is None or google_settings is None:
        raise UpstreamUnavailableError("Google Drive is not configured on this server.")
    repository = DriveMySQLStore(shared.mysql)
    google = GoogleDrive(shared.http, google_settings)
    credentials = DriveCredentials(repository, google, google_settings, _tokens)
    documents = DocumentService(ChunkStore(shared.opensearch), shared.embedder)
    return DriveService(repository, credentials, google, documents, shared.llm, _jobs, purge=_purge)
