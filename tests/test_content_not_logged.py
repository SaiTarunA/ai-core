"""Google API Services User Data Policy (docs/google_drive/README.md §5): a Drive file's content and name, the
user's messages and the model's replies never reach the logs, whether a message succeeds or fails."""

from __future__ import annotations

import logging
from pathlib import Path

import anthropic
import httpx2
import openai
import pytest

from ai_core.config import LLMSettings
from ai_core.errors import AICoreError
from ai_core.features.google_drive.background_jobs import FileJobs
from ai_core.features.google_drive.documents.service import EMBEDDING, DocumentService
from ai_core.features.google_drive.google_api.credentials import AccessTokenCache, DriveCredentials
from ai_core.features.google_drive.service import DriveService
from ai_core.features.google_drive.summary import DRIVE_SUMMARY
from ai_core.features.luna_chat.models import AttachedFile, LunaRequest
from ai_core.features.luna_chat.service import (
    DRIVE_FILE_SEARCH,
    GENERAL_QUERY,
    INTENT_DETECTION,
    UPGRADE_USER_CHAT,
    LunaChatService,
)
from ai_core.llm.choices import Defaults, ModelChoices, OperationChoice
from ai_core.llm.gateway import LLMGateway
from ai_core.llm.providers.anthropic_provider import AnthropicProvider
from ai_core.llm.providers.openai_provider import OpenAIProvider
from ai_core.llm.types import Message
from ai_core.observability.logging import TextFormatter, configure_logging, shutdown_logging
from tests.fakes import (
    ConversationProvider,
    FakeLLMProvider,
    RecordingBilling,
    make_ctx,
    make_embedder,
    make_gateway,
)
from tests.features.google_drive.documents.fakes import InMemoryChunkStore, read_here
from tests.features.google_drive.documents.helpers import make_pdf
from tests.features.google_drive.fakes import GOOGLE, FakeGoogle, InMemoryDriveMySQLStore

SECRET = "zqxsecretword"  # in the file's name and text, the user's messages and the model's replies
CTX = make_ctx(site_id="1", archive_id="1001")
FILE_ID = "1aBcD_efGhIjKlMn"
BROKEN_ID = "2xYzW_brokenFile1"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TEXT = "\n".join(
    f"# {SECRET} part {part}\n" + " ".join(f"{SECRET} rule {n} applies to every team." for n in range(60))
    for part in range(3)
).encode()


async def test_no_file_content_name_message_or_reply_is_ever_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    provider = ConversationProvider(text=f"The reply mentions {SECRET}.")
    gateway, _, _ = make_gateway(
        DRIVE_SUMMARY.name,
        INTENT_DETECTION.name,
        UPGRADE_USER_CHAT.name,
        GENERAL_QUERY.name,
        DRIVE_FILE_SEARCH.name,
        provider=provider,
    )
    embedder, _, _ = make_embedder(EMBEDDING.name)
    repository, google = InMemoryDriveMySQLStore(), FakeGoogle()
    repository.connect(CTX, "refresh-alice", 42)
    google.tokens["refresh-alice"] = "token-alice"
    google.put(FILE_ID, f"{SECRET} plan.md", "text/markdown", TEXT, md5="aaa")
    google.put(BROKEN_ID, f"{SECRET} broken.docx", DOCX, f"{SECRET} is not a docx".encode(), md5="bbb")
    documents = DocumentService(InMemoryChunkStore(), embedder, reader=read_here)  # type: ignore[arg-type]
    credentials = DriveCredentials(repository, google, GOOGLE, AccessTokenCache())  # type: ignore[arg-type]
    drive = DriveService(repository, credentials, google, documents, gateway, FileJobs())  # type: ignore[arg-type]
    luna = LunaChatService(gateway, lambda: drive)
    file = AttachedFile(FILE_ID, f"{SECRET} plan.md")
    query = f"What does {SECRET} say?"

    summary = await luna.send_message(
        CTX, LunaRequest(query, reqtype="drive_file_summary", sid=42, file=file)
    )
    session = summary.conversation_id
    found = await luna.send_message(
        CTX, LunaRequest(query, session, reqtype="drive_file_search", sid=42, file=file)
    )
    for reqtype in ("general_query", "upgrade_user_chat", None):  # None: intent detection decides
        await luna.send_message(CTX, LunaRequest(query, session, reqtype=reqtype))
    broken = AttachedFile(BROKEN_ID, f"{SECRET} broken.docx")
    with pytest.raises(AICoreError):
        await luna.send_message(CTX, LunaRequest(query, reqtype="drive_file_summary", sid=42, file=broken))

    assert SECRET in summary.message and SECRET in found.message  # the secret went all the way through
    lines = [TextFormatter().format(record) for record in caplog.records]
    assert any("drive file indexed" in line for line in lines)
    assert sum("luna reply" in line for line in lines) == 5
    assert any("luna message failed" in line for line in lines)
    leaked = [line for line in lines if SECRET in line.lower()]
    assert not leaked, leaked


async def test_files_sent_to_claude_leave_no_name_or_content_in_the_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    provider = FakeLLMProvider(name="anthropic", text=f"The reply mentions {SECRET}.", supports_files=True)
    provider.fail_delete = True  # the warning path logs too
    gateway, _, _ = make_gateway(DRIVE_SUMMARY.name, provider=provider, model="claude-haiku-5-5")
    embedder, _, _ = make_embedder(EMBEDDING.name)
    repository, google = InMemoryDriveMySQLStore(), FakeGoogle()
    repository.connect(CTX, "refresh-alice", 42)
    google.tokens["refresh-alice"] = "token-alice"
    pages = [f"{SECRET} page {n} says the board approved line {n} of the budget." for n in range(3)]
    google.put(FILE_ID, f"{SECRET} minutes.pdf", "application/pdf", make_pdf(pages), md5="aaa")
    documents = DocumentService(InMemoryChunkStore(), embedder, reader=read_here)  # type: ignore[arg-type]
    credentials = DriveCredentials(repository, google, GOOGLE, AccessTokenCache())  # type: ignore[arg-type]
    drive = DriveService(repository, credentials, google, documents, gateway, FileJobs())  # type: ignore[arg-type]

    result = await drive.summary(CTX, chat_id=42, file_id=FILE_ID)

    assert SECRET in result.summary and provider.uploads == 1
    assert all(SECRET not in upload["filename"] for upload in provider.files.values())  # neutral name
    lines = [TextFormatter().format(record) for record in caplog.records]
    assert any("llm file uploaded" in line for line in lines)
    assert any("llm file not deleted" in line for line in lines)
    leaked = [line for line in lines if SECRET in line.lower()]
    assert not leaked, leaked


async def test_the_sdks_own_debug_lines_never_reach_the_log_file(tmp_path: Path) -> None:
    """The real OpenAI and Anthropic SDKs (on a fake network) log each request's body, prompt
    included, at debug level. Even at AI_CORE_LOG_LEVEL=DEBUG, and with the SDKs' loggers turned up
    as OPENAI_LOG / ANTHROPIC_LOG do, none of it reaches the log file."""

    def claude(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v1/files" and request.method == "POST":
            return httpx2.Response(200, json=_CLAUDE_FILE)
        if request.url.path.startswith("/v1/files/"):
            return httpx2.Response(200, json={"id": "file_1", "type": "file_deleted"})
        return httpx2.Response(200, json=_CLAUDE_MESSAGE)

    def gpt(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_GPT_RESPONSE)

    sdk_lines: list[str] = []
    capture = logging.Handler()
    capture.emit = lambda record: sdk_lines.append(record.getMessage())  # type: ignore[method-assign]
    configure_logging("DEBUG", tmp_path)
    try:
        for name in ("anthropic", "openai"):
            logging.getLogger(name).setLevel(logging.DEBUG)  # what ANTHROPIC_LOG / OPENAI_LOG=debug do
            logging.getLogger(name).addHandler(capture)  # only to prove the SDKs wrote the secret
        anthropic_client = anthropic.AsyncAnthropic(
            api_key="test",
            http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(claude)),
        )
        openai_client = openai.AsyncOpenAI(
            api_key="test", http_client=openai.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(gpt))
        )
        providers = {
            "anthropic": AnthropicProvider(anthropic_client),
            "openai": OpenAIProvider(openai_client),
        }
        claude_gateway = LLMGateway(
            providers, RecordingBilling(), LLMSettings(), _choices("claude-haiku-5-5")
        )
        gpt_gateway = LLMGateway(providers, RecordingBilling(), LLMSettings(), _choices("gpt-6-luna"))
        pdf = tmp_path / "file"
        pdf.write_bytes(make_pdf([f"{SECRET} board minutes"]))
        question = Message.user(f"Summarise what {SECRET} says.")

        async with claude_gateway.attach_file(DRIVE_SUMMARY, pdf, media_type="application/pdf") as file:
            await claude_gateway.generate(
                CTX, DRIVE_SUMMARY, [Message.user(question.text, files=(file,))], system=f"About {SECRET}."
            )
        await gpt_gateway.generate(CTX, DRIVE_SUMMARY, [question], system=f"About {SECRET}.")
    finally:
        for name in ("anthropic", "openai"):
            logging.getLogger(name).removeHandler(capture)
        shutdown_logging()

    assert any(SECRET in line for line in sdk_lines)  # the SDKs did log the prompt...
    text = (tmp_path / "ai-core.log").read_text(encoding="utf-8")
    assert "llm call" in text and "llm file deleted" in text
    assert SECRET not in text  # ...but none of it reached the log


def _choices(model: str) -> ModelChoices:
    return ModelChoices(
        defaults=Defaults(model=model, max_output_tokens=500),
        operations={DRIVE_SUMMARY.name: OperationChoice()},
    )


_CLAUDE_FILE = {
    "id": "file_1",
    "type": "file",
    "filename": "document.pdf",
    "mime_type": "application/pdf",
    "size_bytes": 10,
    "created_at": "2026-12-02T00:00:00Z",
    "downloadable": False,
    "expires_at": None,
}
_CLAUDE_MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "A summary."}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 3},
}
_GPT_RESPONSE = {
    "id": "resp_1",
    "object": "response",
    "created_at": 0,
    "model": "gpt-6-luna",
    "status": "completed",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "A summary.", "annotations": []}],
        }
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {
        "input_tokens": 10,
        "output_tokens": 3,
        "total_tokens": 13,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}
