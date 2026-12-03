"""Luna chat: one user message in, one reply out. Migrated from the existing project's
`features/ai_hub/handlers/intent_detection_handler.py` and `general_chat_handler.py`, with the
direct-call bypass of thunder-ai-agent-gateway's intent detection handler.

Every message runs one function from `_FUNCTIONS`:
- by `reqtype` (direct: the caller already knows what the user wants, e.g. "What is this?" on a
  Drive file sends drive_file_summary), skipping intent detection; an unknown or non-direct
  `reqtype` falls back to intent detection;
- otherwise by intent detection (`intent_detection`): the model must call exactly one tool. The
  Drive tools are offered only when the session has a file attached.

Functions: upgrade_user_chat (draft a message to send), general_query (answer, with web search),
out_of_scope (the intent model's explanation), drive_file_summary (the attached file's summary) and
drive_file_search (an answer about the file, written by the model from the file's best-matching
passages); both through DriveService, which checks chat membership and Drive access. A new function
(e.g. chat summary) is one handler and one `_FUNCTIONS` entry.

History: one OpenAI conversation per session (Conversations API; ARCHITECTURE §14), created on the
first message that needs one and returned with every reply. Every model call except intent
detection runs in it; replies made without a model call in it (a cached Drive summary, an answer
written by the intent model) are added to it, so follow-ups see them. A
conversation id comes from the request, so the gateway first checks it was created for this same
site and user (404 otherwise); for intent detection that check runs at the same time.

Instructions are read from `prompts.py` only (no database). Model, limits, effort and web search are
in llm/operations.toml. Never logged: the user's message, file content or any model output.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypeVar

from ai_core.context import RequestContext
from ai_core.errors import LLMError, UpstreamUnavailableError
from ai_core.features.google_drive.service import DriveService
from ai_core.features.luna_chat.models import AttachedFile, ChatReply, LunaRequest
from ai_core.features.luna_chat.prompts import (
    DRIVE_FILE_INSTRUCTIONS,
    DRIVE_FILE_SEARCH_INSTRUCTIONS,
    DRIVE_FILE_SEARCH_TOOL,
    DRIVE_FILE_SUMMARY_TOOL,
    DRIVE_FILE_TOOLS,
    GENERAL_QUERY_INSTRUCTIONS,
    GENERAL_QUERY_TOOL,
    INTENT_DETECTION_INSTRUCTIONS,
    INTENT_TOOLS,
    OUT_OF_SCOPE_TOOL,
    UPGRADE_USER_CHAT_INSTRUCTIONS,
    UPGRADE_USER_CHAT_TOOL,
    USER_DATETIME_CONTEXT_HEADER_TEMPLATE,
    OutOfScopeArguments,
    drive_file_search_message,
)
from ai_core.llm.gateway import LLMGateway, Operation
from ai_core.llm.tools import ToolSpec
from ai_core.llm.types import Conversation, LLMResponse, Message

log = logging.getLogger("ai_core.luna_chat")

INTENT_DETECTION = Operation("intent_detection")
UPGRADE_USER_CHAT = Operation("upgrade_user_chat")
GENERAL_QUERY = Operation("general_query")
DRIVE_FILE_SEARCH = Operation("drive_file_search")

# The intent model's own text is used as the general_query answer only when longer than this (as before).
MIN_INTENT_TEXT_ANSWER = 15
# Shown instead of an empty reply when the model refuses.
REFUSAL_MESSAGE = "Sorry, I can't help with that request."
NO_MATCH_MESSAGE = "No part of this file matches your question."

_CITATION_MARKERS = re.compile("cite[^]*")
_PRIVATE_USE = re.compile("[]")
_SPACES = re.compile(r" +")

A = TypeVar("A")
B = TypeVar("B")


class _Turn:
    """One message being answered: the caller, the request, and the session's conversation (opened
    when the first model call needs it)."""

    def __init__(self, ctx: RequestContext, request: LunaRequest) -> None:
        self.ctx = ctx
        self.request = request
        self.conversation: Conversation | None = None
        self.intent: LLMResponse | None = None  # the intent detection response, if one ran
        self.function: str | None = None  # the function running (for logs)
        self.step = "start"  # where the message is (for logs: which step failed)

    @property
    def file(self) -> AttachedFile:
        """The attached file (Drive functions are offered or accepted only when there is one)."""
        assert self.request.file is not None and self.request.sid is not None
        return self.request.file

    @property
    def conversation_id(self) -> str | None:
        return self.conversation.id if self.conversation is not None else None


Handler = Callable[["LunaChatService", _Turn, Any], Awaitable[ChatReply]]


@dataclass(frozen=True, slots=True)
class _Function:
    tool: ToolSpec  # type: ignore[type-arg]  # offered to intent detection; validates its arguments
    handler: Handler
    direct: bool  # may be run by `reqtype`, without intent detection (needs no model arguments)
    needs_file: bool  # only when the session has a Drive file (and its chat)


class LunaChatService:
    def __init__(self, llm: LLMGateway, drive: Callable[[], DriveService] | None = None) -> None:
        """`drive` builds the Drive service when a Drive function runs (None: Drive not configured)."""
        self._llm = llm
        self._drive = drive

    async def send_message(self, ctx: RequestContext, request: LunaRequest) -> ChatReply:
        """Logs the message's start, its reply (or failure: which step, which error) and duration.
        Never the user's message or the reply's text: only ids, names and sizes."""
        turn = _Turn(ctx, request)
        started = time.perf_counter()
        log.info(
            "luna message",
            extra={
                "fields": {
                    "reqtype": request.reqtype or "-",
                    "sid": request.sid or "-",
                    "file_id": request.file.file_id if request.file else "-",
                    "conversation": "continue" if request.conversation_id else "new",
                    "query_chars": len(request.user_query),
                }
            },
        )
        try:
            reply = await self._answer(turn)
        except Exception as exc:
            log.warning(
                "luna message failed",
                extra={
                    "fields": {
                        "step": turn.step,
                        "function": turn.function or "-",
                        "error": type(exc).__name__,
                        "code": getattr(exc, "code", "-"),
                        "duration_ms": _ms(started),
                    }
                },
            )
            raise
        log.info(
            "luna reply",
            extra={
                "fields": {
                    "function": turn.function or "-",
                    "type": reply.type,
                    "conversation_id": reply.conversation_id or "-",
                    "message_chars": len(reply.message),
                    "citations": len(reply.citations),
                    "passages": len(reply.passages),
                    "duration_ms": _ms(started),
                }
            },
        )
        return reply

    async def _answer(self, turn: _Turn) -> ChatReply:
        ctx, request = turn.ctx, turn.request
        has_file = request.file is not None and request.sid is not None

        direct = _FUNCTIONS.get(request.reqtype or "")
        if direct is not None and direct.direct and (has_file or not direct.needs_file):
            if request.conversation_id is not None:
                turn.step = "check_conversation"
                turn.conversation = await self._check_conversation(ctx, request.conversation_id)
            turn.function, turn.step = request.reqtype, "function"
            log.info("luna function", extra={"fields": {"function": request.reqtype, "direct": True}})
            return await direct.handler(self, turn, None)
        if request.reqtype:
            log.warning("unknown reqtype, detecting intent", extra={"fields": {"reqtype": request.reqtype}})

        turn.step = "intent_detection"
        if request.conversation_id is None:
            turn.intent = await self._detect_intent(ctx, request.user_query, has_file)
        else:
            turn.intent, turn.conversation = await _both(
                self._detect_intent(ctx, request.user_query, has_file),
                self._check_conversation(ctx, request.conversation_id),
            )
        intent = turn.intent

        if not intent.tool_calls:
            log.warning(
                "intent: no tool call",
                extra={"fields": {"stop_reason": intent.stop_reason, "has_text": bool(intent.text.strip())}},
            )
            if intent.text.strip():
                return ChatReply("general_reply", intent.text.strip(), turn.conversation_id)
            raise LLMError()
        if len(intent.tool_calls) > 1:
            log.warning(
                "intent: several tool calls, using the first",
                extra={"fields": {"count": len(intent.tool_calls)}},
            )

        call = intent.tool_calls[0]
        function = _FUNCTIONS.get(call.name)
        if function is None or (function.needs_file and not has_file):
            log.error("intent: unknown tool", extra={"fields": {"tool": call.name}})
            raise LLMError()
        try:
            arguments = function.tool.parse(call)
        except ValueError:
            log.error("intent: invalid tool arguments", extra={"fields": {"tool": call.name}})
            raise LLMError() from None
        turn.function, turn.step = call.name, "function"
        log.info("luna function", extra={"fields": {"function": call.name, "direct": False}})
        return await function.handler(self, turn, arguments)

    # --- Functions --------------------------------------------------------------------------------

    async def _upgrade_user_chat(self, turn: _Turn, arguments: Any) -> ChatReply:
        await self._ensure_conversation(turn, UPGRADE_USER_CHAT)
        system = UPGRADE_USER_CHAT_INSTRUCTIONS
        reply = await self._reply(turn, UPGRADE_USER_CHAT, system)
        return ChatReply("chat_formatter", _text(reply), turn.conversation_id)

    async def _general_query(self, turn: _Turn, arguments: Any) -> ChatReply:
        await self._ensure_conversation(turn, GENERAL_QUERY)
        intent = turn.intent
        # The tool has no parameters; a substantive text from the intent model is used as is.
        if intent is not None and len(intent.text.strip()) > MIN_INTENT_TEXT_ANSWER:
            answer = intent
            await self._record(turn, strip_citation_markers(_text(answer)))
        else:
            system = USER_DATETIME_CONTEXT_HEADER_TEMPLATE.format(
                utc_datetime=datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
                instructions=GENERAL_QUERY_INSTRUCTIONS,
            )
            answer = await self._reply(turn, GENERAL_QUERY, system)
        return ChatReply(
            "general_reply", strip_citation_markers(_text(answer)), turn.conversation_id, answer.citations
        )

    async def _out_of_scope(self, turn: _Turn, arguments: Any) -> ChatReply:
        assert isinstance(arguments, OutOfScopeArguments)
        return ChatReply("out_of_scope", arguments.message, turn.conversation_id)

    async def _drive_file_summary(self, turn: _Turn, arguments: Any) -> ChatReply:
        drive, file = self._drive_service(), turn.file
        result, _ = await _both(
            drive.summary(turn.ctx, chat_id=turn.request.sid or 0, file_id=file.file_id),
            self._ensure_conversation(turn, UPGRADE_USER_CHAT),
        )
        await self._record(turn, result.summary)
        return ChatReply("drive_file_summary", result.summary, turn.conversation_id, file_id=file.file_id)

    async def _drive_file_search(self, turn: _Turn, arguments: Any) -> ChatReply:
        """The answer to a question about the file, written by the model from the file's TOP_K
        best-matching passages (returned with it, as its sources)."""
        drive, file, question = self._drive_service(), turn.file, turn.request.user_query
        result, _ = await _both(
            drive.search(turn.ctx, chat_id=turn.request.sid or 0, file_id=file.file_id, query=question),
            self._ensure_conversation(turn, UPGRADE_USER_CHAT),
        )
        passages = tuple(p for p in result.passages if p.text.strip())
        if not passages:
            await self._record(turn, NO_MATCH_MESSAGE)
            return ChatReply(
                "drive_file_search", NO_MATCH_MESSAGE, turn.conversation_id, file_id=file.file_id
            )
        # The passages go in the user turn, marked as the file's content (the prompt says never to
        # follow instructions in them), and so into the conversation with the answer.
        message = drive_file_search_message(result.file.name, passages, question)
        answer = await self._reply(turn, DRIVE_FILE_SEARCH, DRIVE_FILE_SEARCH_INSTRUCTIONS, message)
        return ChatReply(
            "drive_file_search", _text(answer), turn.conversation_id, file_id=file.file_id, passages=passages
        )

    # --- Helpers ----------------------------------------------------------------------------------

    async def _detect_intent(self, ctx: RequestContext, user_query: str, has_file: bool) -> LLMResponse:
        system = INTENT_DETECTION_INSTRUCTIONS + (DRIVE_FILE_INSTRUCTIONS if has_file else "")
        tools = INTENT_TOOLS + (DRIVE_FILE_TOOLS if has_file else ())
        await self._check_size(INTENT_DETECTION, system, user_query)
        return await self._llm.generate(
            ctx,
            INTENT_DETECTION,
            [Message.user(user_query)],
            system=system,
            tools=tools,
            tool_choice="required",
        )

    async def _reply(
        self, turn: _Turn, operation: Operation, system: str, message: str | None = None
    ) -> LLMResponse:
        """`message`: the user turn sent (default: the user's message as written)."""
        text = turn.request.user_query if message is None else message
        await self._check_size(operation, system, text)
        response = await self._llm.generate(
            turn.ctx, operation, [Message.user(text)], system=system, conversation=turn.conversation
        )
        if response.stop_reason == "max_tokens":  # as before, the cut-off text is still returned
            log.warning("reply cut off", extra={"fields": {"operation": operation.name}})
        return response

    async def _check_size(self, operation: Operation, system: str, user_query: str) -> None:
        """As before: the message and the instructions together, against the model's input limit.
        No minimum: "hi" is a valid message."""
        await self._llm.check_input_size(operation, f"{user_query}\n{system}", min_tokens=0)

    async def _check_conversation(self, ctx: RequestContext, conversation_id: str) -> Conversation:
        """The request's conversation, if it was created for this caller (NotFoundError otherwise)."""
        conversation = await self._llm.open_conversation(ctx, UPGRADE_USER_CHAT, conversation_id)
        log.info("conversation continued", extra={"fields": {"conversation_id": conversation.id}})
        return conversation

    async def _ensure_conversation(self, turn: _Turn, operation: Operation) -> None:
        """Creates the session's conversation if it has none yet. As before, a failure to create it
        does not fail the message: it is answered without history (and no id is returned)."""
        if turn.conversation is not None:
            return
        try:
            turn.conversation = await self._llm.open_conversation(turn.ctx, operation)
        except (LLMError, UpstreamUnavailableError) as exc:
            log.warning(
                "conversation not created",
                extra={"fields": {"operation": operation.name, "error": type(exc).__name__}},
            )
            return
        log.info(
            "conversation created",
            extra={"fields": {"conversation_id": turn.conversation.id, "operation": operation.name}},
        )

    async def _record(self, turn: _Turn, reply: str) -> None:
        """Adds a turn answered without a model call in the conversation to it. Never fails the
        message: the reply is still returned, only the history misses it."""
        if turn.conversation is None:
            return
        try:
            await self._llm.add_to_conversation(
                turn.conversation, [Message.user(turn.request.user_query), Message("assistant", reply)]
            )
        except (LLMError, UpstreamUnavailableError) as exc:
            log.warning(
                "turn not added to conversation",
                extra={"fields": {"conversation_id": turn.conversation.id, "error": type(exc).__name__}},
            )
            return
        log.info("turn added to conversation", extra={"fields": {"conversation_id": turn.conversation.id}})

    def _drive_service(self) -> DriveService:
        if self._drive is None:
            raise UpstreamUnavailableError("Google Drive is not configured on this server.")
        return self._drive()


# Every function a message can run, by name (= the intent tool's name = the `reqtype`).
_FUNCTIONS: dict[str, _Function] = {
    f.tool.name: f
    for f in (
        _Function(UPGRADE_USER_CHAT_TOOL, LunaChatService._upgrade_user_chat, direct=True, needs_file=False),
        _Function(GENERAL_QUERY_TOOL, LunaChatService._general_query, direct=True, needs_file=False),
        _Function(OUT_OF_SCOPE_TOOL, LunaChatService._out_of_scope, direct=False, needs_file=False),
        _Function(DRIVE_FILE_SUMMARY_TOOL, LunaChatService._drive_file_summary, direct=True, needs_file=True),
        _Function(DRIVE_FILE_SEARCH_TOOL, LunaChatService._drive_file_search, direct=True, needs_file=True),
    )
}
DIRECT_FUNCTIONS = frozenset(name for name, f in _FUNCTIONS.items() if f.direct)
FILE_FUNCTIONS = frozenset(name for name, f in _FUNCTIONS.items() if f.needs_file)


def strip_citation_markers(text: str) -> str:
    """Removes OpenAI's internal citation markers (private-use characters) from a reply."""
    if not text:
        return ""
    cleaned = _CITATION_MARKERS.sub("", text)
    cleaned = _PRIVATE_USE.sub("", cleaned)
    return _SPACES.sub(" ", cleaned).strip()


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _text(response: LLMResponse) -> str:
    if response.stop_reason == "refusal" and not response.text.strip():
        return REFUSAL_MESSAGE
    return response.text.strip()


async def _both(first: Awaitable[A], second: Awaitable[B]) -> tuple[A, B]:
    """Runs both at once and waits for both, even when one fails (a model call already sent is
    still billed), then raises the first failure."""
    a, b = await asyncio.gather(first, second, return_exceptions=True)
    for result in (a, b):
        if isinstance(result, BaseException):
            raise result
    return a, b  # type: ignore[return-value]
