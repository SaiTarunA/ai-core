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
from ai_core.api.google_drive import drive_service
from ai_core.api.schemas.luna_sessions import SendMessageRequest, SendMessageResponse
from ai_core.container import resources
from ai_core.features.luna_chat.service import LunaChatService

router = APIRouter(prefix="/v1/luna_sessions", tags=["luna"])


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
