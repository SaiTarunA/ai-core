"""Response of DELETE /v1/drive_data (docs/google_drive/README.md §2)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DeleteDriveDataResponse(BaseModel):
    status: int = Field(default=200, description="The HTTP status code: 200 here; errors carry theirs too.")
    deleted_files: int = Field(
        description="Files the user's Google account downloaded, now deleted for the whole site (0 when "
        "called again)."
    )
