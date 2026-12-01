"""Luna sessions: the only Luna endpoint, also for Google Drive files shared in chats (their summary
and search used to be /v1/drive-files/summary and /search).

The user sends a message; Luna runs the function the caller names (`reqtype`, e.g.
drive_file_summary for "What is this?" on a file) or the one intent detection picks, and replies.
A session about a Drive file sends the chat (`sid`) and the file (`params`) with every message. The
site and user come from the token.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from ai_core.api.dependencies import RequestContextDep
from ai_core.api.schemas.luna_sessions import SendMessageRequest, SendMessageResponse
from ai_core.config import get_api_settings
from ai_core.container import resources
from ai_core.errors import UpstreamUnavailableError
from ai_core.features.documents.service import DocumentService
from ai_core.features.documents.store import ChunkStore
from ai_core.features.drive.credentials import AccessTokenCache, DriveCredentials
from ai_core.features.drive.google import GoogleDrive
from ai_core.features.drive.jobs import FileJobs
from ai_core.features.drive.repository import DriveRepository
from ai_core.features.drive.service import DriveService
from ai_core.features.luna_chat.service import LunaChatService

router = APIRouter(prefix="/v1/luna_sessions", tags=["luna"])

# Process-wide: each user's Drive access token until it expires, and the background work on files.
_tokens = AccessTokenCache()
_jobs = FileJobs()


def drive_service() -> DriveService:
    """Built from the process's shared resources when a Drive function runs (503 when Drive is not
    configured on this server)."""
    shared = resources()
    settings = get_api_settings()
    google_settings = settings.google
    if settings.dev_no_db and google_settings is not None:  # local only: in-memory stores (devmode.py)
        from ai_core.devmode import drive_service as dev_drive_service

        return dev_drive_service(shared.http, shared.llm, google_settings, _tokens, _jobs)
    if shared.opensearch is None or google_settings is None:
        raise UpstreamUnavailableError("Google Drive is not configured on this server.")
    repository = DriveRepository(shared.mysql)
    google = GoogleDrive(shared.http, google_settings)
    credentials = DriveCredentials(repository, google, google_settings, _tokens)
    documents = DocumentService(ChunkStore(shared.opensearch), shared.llm)
    return DriveService(repository, credentials, google, documents, shared.llm, _jobs)


def luna_chat_service(ctx: RequestContextDep) -> LunaChatService:
    """Depends on the caller's token, so an unauthenticated request never reaches the service."""
    return LunaChatService(resources().llm, drive=drive_service)


ServiceDep = Annotated[LunaChatService, Depends(luna_chat_service)]


@router.post("/send_message", response_model=SendMessageResponse)
async def send_message(
    ctx: RequestContextDep, body: SendMessageRequest, service: ServiceDep
) -> SendMessageResponse:
    reply = await service.send_message(ctx, body.to_request())
    return SendMessageResponse.from_reply(reply)
