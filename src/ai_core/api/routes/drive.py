"""Google Drive files shared in chats: the file's summary and the parts of it that match the user's
question (no answer is written yet). Contract: docs/drive/FRONTEND_API.md.

The caller sends only the chat (`sid` header) and the file (`file-id` header with Google's file id,
or `file-link` with its link), with the user's token; the site and the user come from the token.
ai-core reads the file with the user's own Drive connection (DriveService checks chat membership and
Drive access first).
A file seen for the first time, or changed since, is read before the request answers.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Header
from fastapi.exceptions import RequestValidationError

from ai_core.api.dependencies import RequestContextDep
from ai_core.api.schemas.drive import ChunkOut, SearchRequest, SearchResponse, SummaryResponse
from ai_core.config import get_api_settings
from ai_core.container import resources
from ai_core.errors import UpstreamUnavailableError
from ai_core.features.documents.service import DocumentService
from ai_core.features.documents.store import ChunkStore
from ai_core.features.drive.constants import FILE_ID_PATTERN
from ai_core.features.drive.credentials import AccessTokenCache, DriveCredentials
from ai_core.features.drive.google import GoogleDrive, file_id_from_link
from ai_core.features.drive.jobs import FileJobs
from ai_core.features.drive.repository import DriveRepository
from ai_core.features.drive.service import DriveService

router = APIRouter(prefix="/v1/drive-files", tags=["drive"])

# Ids come in headers (no underscores in their names: some proxies drop such headers).
Sid = Annotated[int, Header(alias="sid", gt=0, description="The Streams chat (sid) the file is shared in.")]
FileIdHeader = Annotated[
    str | None,
    Header(alias="file-id", pattern=f"^{FILE_ID_PATTERN}$", description="Google's id of the Drive file."),
]
FileLinkHeader = Annotated[
    str | None,
    Header(alias="file-link", max_length=2048, description="The file's Google Docs or Drive link."),
]


def file_id(file_id: FileIdHeader = None, file_link: FileLinkHeader = None) -> str:
    """Google's id of the file, from `file-id` or from `file-link` (at least one; when both are sent,
    they must name the same file)."""
    from_link = None
    if file_link is not None:
        from_link = file_id_from_link(file_link)
        if from_link is None:
            raise _invalid("file-link", "not a link to a Google Drive file")
    if file_id is not None and from_link is not None and file_id != from_link:
        raise _invalid("file-link", "names a different file than file-id")
    resolved = file_id or from_link
    if resolved is None:
        raise _invalid("file-id", "send file-id or file-link")
    return resolved


def _invalid(header: str, message: str) -> RequestValidationError:
    return RequestValidationError([{"type": "value_error", "loc": ("header", header), "msg": message}])


FileId = Annotated[str, Depends(file_id)]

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


# `ctx` comes first in each route: the token is checked before anything else is looked at.
@router.post("/summary", response_model=SummaryResponse)
async def summary(ctx: RequestContextDep, sid: Sid, file_id: FileId, service: ServiceDep) -> SummaryResponse:
    """The file's summary, written the first time the file (or its new content) is seen."""
    result = await service.summary(ctx, chat_id=sid, file_id=file_id)
    return SummaryResponse(site_id=ctx.site_id, sid=sid, file_id=file_id, summary=result.summary)


@router.post("/search", response_model=SearchResponse)
async def search(
    ctx: RequestContextDep, sid: Sid, file_id: FileId, body: SearchRequest, service: ServiceDep
) -> SearchResponse:
    """The chunks of the file that best match the question, best first (ai-core picks how many)."""
    result = await service.search(ctx, chat_id=sid, file_id=file_id, query=body.query)
    return SearchResponse(
        site_id=ctx.site_id,
        sid=sid,
        file_id=file_id,
        chunks=[ChunkOut.from_passage(rank, p) for rank, p in enumerate(result.passages, 1)],
    )
