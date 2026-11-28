"""Google Drive files shared in chats: the file's summary and the parts of it that match the user's
question (no answer is written yet). Contract: docs/drive/FRONTEND_API.md.

The caller sends only the chat (`sid` header) and Google's file id (`file-id` header), with the
user's token. ai-core reads the file
with the user's own Drive connection (DriveService checks chat membership and Drive access first).
A file seen for the first time, or changed since, is read before the request answers.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Header

from ai_core.api.dependencies import RequestContextDep
from ai_core.api.schemas.drive import ChunkOut, SearchRequest, SearchResponse, SummaryResponse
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

router = APIRouter(prefix="/v1/drive-files", tags=["drive"])

# Ids come in headers (no underscores in their names: some proxies drop such headers).
Sid = Annotated[int, Header(alias="sid", gt=0, description="The Streams chat (sid) the file is shared in.")]
FileId = Annotated[
    str,
    Header(alias="file-id", pattern=r"^[A-Za-z0-9_-]{10,200}$", description="Google's id of the Drive file."),
]

# Process-wide: each user's Drive access token until it expires, and the background work on files.
_tokens = AccessTokenCache()
_jobs = FileJobs()


def drive_service(ctx: RequestContextDep) -> DriveService:
    """Built per request from the process's shared resources. Depends on the caller's token, so an
    unauthenticated request never learns how the server is configured."""
    shared = resources()
    google_settings = get_api_settings().google
    if shared.opensearch is None or google_settings is None:
        raise UpstreamUnavailableError("Google Drive is not configured on this server.")
    repository = DriveRepository(shared.mysql)
    google = GoogleDrive(shared.http, google_settings)
    credentials = DriveCredentials(repository, google, google_settings, _tokens)
    documents = DocumentService(ChunkStore(shared.opensearch), shared.llm)
    return DriveService(repository, credentials, google, documents, shared.llm, _jobs)


ServiceDep = Annotated[DriveService, Depends(drive_service)]


@router.post("/summary", response_model=SummaryResponse)
async def summary(sid: Sid, file_id: FileId, ctx: RequestContextDep, service: ServiceDep) -> SummaryResponse:
    """The file's summary, written the first time the file (or its new content) is seen."""
    result = await service.summary(ctx, chat_id=sid, file_id=file_id)
    return SummaryResponse(site_id=ctx.site_id, sid=sid, file_id=file_id, summary=result.summary)


@router.post("/search", response_model=SearchResponse)
async def search(
    sid: Sid, file_id: FileId, body: SearchRequest, ctx: RequestContextDep, service: ServiceDep
) -> SearchResponse:
    """The chunks of the file that best match the question, best first (ai-core picks how many)."""
    result = await service.search(ctx, chat_id=sid, file_id=file_id, query=body.query)
    return SearchResponse(
        site_id=ctx.site_id,
        sid=sid,
        file_id=file_id,
        chunks=[ChunkOut.from_passage(rank, p) for rank, p in enumerate(result.passages, 1)],
    )
