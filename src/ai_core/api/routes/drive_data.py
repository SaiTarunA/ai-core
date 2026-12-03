"""The caller's Google Drive data in ai-core, deleted when they disconnect Drive
(docs/google_drive/README.md §2).

`DELETE /v1/drive_data` with a user token for the user who disconnected, from any trusted caller
(the service that connects Drive, or Node). Every file whose stored copy that user's Google account
downloaded (`read_by`) is deleted for the whole site: its record, summary, text and embeddings.
Files they only used stay (others read them). Idempotent: after a failure, call it again.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from ai_core.api.dependencies import RequestContextDep
from ai_core.api.google_drive import drive_service
from ai_core.api.schemas.drive_data import DeleteDriveDataResponse
from ai_core.features.google_drive.service import DriveService

router = APIRouter(prefix="/v1/drive_data", tags=["drive"])


def drive_data_service(ctx: RequestContextDep) -> DriveService:
    """Depends on the caller's token, so an unauthenticated request never reaches the service."""
    return drive_service()


ServiceDep = Annotated[DriveService, Depends(drive_data_service)]


@router.delete("", response_model=DeleteDriveDataResponse)
async def delete_drive_data(ctx: RequestContextDep, service: ServiceDep) -> DeleteDriveDataResponse:
    return DeleteDriveDataResponse(deleted_files=await service.delete_user_data(ctx))
