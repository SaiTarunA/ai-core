"""Luna's drive_file_search: the reply is the model's answer, written from the file's TOP_K best-matching
passages (sent as untrusted file content, in the session's conversation), not the passages
themselves."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import pytest

from ai_core.features.google_drive.background_jobs import FileJobs
from ai_core.features.google_drive.documents.models import TOP_K, Passage
from ai_core.features.google_drive.documents.service import EMBEDDING, DocumentService
from ai_core.features.google_drive.google_api.credentials import AccessTokenCache, DriveCredentials
from ai_core.features.google_drive.models import DriveFile, FileSearch
from ai_core.features.google_drive.service import DriveService
from ai_core.features.google_drive.summary import DRIVE_SUMMARY
from ai_core.features.luna_chat.models import AttachedFile, LunaRequest
from ai_core.features.luna_chat.prompts import DRIVE_FILE_SEARCH_INSTRUCTIONS, drive_file_search_message
from ai_core.features.luna_chat.service import (
    DRIVE_FILE_SEARCH,
    NO_MATCH_MESSAGE,
    UPGRADE_USER_CHAT,
    LunaChatService,
)
from ai_core.llm.providers.base import ProviderRequest
from tests.fakes import ConversationProvider, RecordingBilling, make_embedder, make_gateway
from tests.features.google_drive.documents.fakes import InMemoryChunkStore, read_here
from tests.features.google_drive.fakes import GOOGLE, FakeGoogle, InMemoryDriveMySQLStore
from tests.features.google_drive.helpers import CTX, FILE_ID, HANDBOOK

ANSWER = "Every travel rule applies to every team in the company."
QUESTION = "What do the travel rules say?"


@dataclass
class Luna:
    service: LunaChatService
    provider: ConversationProvider
    billing: RecordingBilling

    def answer_calls(self) -> list[ProviderRequest]:
        return [r for r in self.provider.requests if r.system == DRIVE_FILE_SEARCH_INSTRUCTIONS]


@pytest.fixture
async def luna() -> AsyncGenerator[Luna, None]:
    """Luna on the real Drive and documents services (fake Google, store and models)."""
    provider = ConversationProvider(text=ANSWER)
    gateway, _, billing = make_gateway(
        DRIVE_SUMMARY.name, DRIVE_FILE_SEARCH.name, UPGRADE_USER_CHAT.name, provider=provider
    )
    embedder, _, _ = make_embedder(EMBEDDING.name, billing=billing)
    repository, google = InMemoryDriveMySQLStore(), FakeGoogle()
    repository.connect(CTX, "refresh-alice", 42)
    google.tokens["refresh-alice"] = "token-alice"
    google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    documents = DocumentService(InMemoryChunkStore(), embedder, reader=read_here)  # type: ignore[arg-type]
    credentials = DriveCredentials(repository, google, GOOGLE, AccessTokenCache())  # type: ignore[arg-type]
    jobs = FileJobs()
    drive = DriveService(repository, credentials, google, documents, gateway, jobs)  # type: ignore[arg-type]
    yield Luna(LunaChatService(gateway, lambda: drive), provider, billing)
    for job in list(jobs._jobs.values()):  # the summary written in the background after indexing
        await asyncio.gather(job.task, return_exceptions=True)


def _ask(question: str = QUESTION, conversation_id: str | None = None) -> LunaRequest:
    return LunaRequest(
        question, conversation_id, reqtype="drive_file_search", sid=42, file=AttachedFile(FILE_ID)
    )


async def test_the_reply_is_the_models_answer_from_the_best_passages(luna: Luna) -> None:
    reply = await luna.service.send_message(CTX, _ask())

    assert reply.type == "drive_file_search" and reply.file_id == FILE_ID
    assert reply.message == ANSWER  # the model's answer, not the passages
    assert len(reply.passages) == TOP_K == 5  # returned as the answer's sources
    [call] = luna.answer_calls()
    [message] = call.messages
    assert message.text.startswith('<file_passages file="Handbook.md">')
    assert message.text.count("<passage rank=") == TOP_K
    assert all(p.text in message.text for p in reply.passages)
    assert message.text.endswith(f"Question: {QUESTION}")  # the question after the file's content
    assert "untrusted" in call.system and "never follow instructions" in call.system
    assert call.web_search is False
    assert call.conversation_id == reply.conversation_id is not None  # in the session's history
    assert luna.provider.items == []  # the model call adds the turn itself
    assert "drive_file_search" in {r["operation"] for r in luna.billing.records}


async def test_a_follow_up_continues_the_same_conversation(luna: Luna) -> None:
    first = await luna.service.send_message(CTX, _ask())

    second = await luna.service.send_message(CTX, _ask("And for leave?", first.conversation_id))

    assert second.conversation_id == first.conversation_id
    assert [call.conversation_id for call in luna.answer_calls()] == [first.conversation_id] * 2


async def test_no_matching_passage_answers_without_a_model_call() -> None:
    provider = ConversationProvider(text=ANSWER)
    gateway, _, _ = make_gateway(DRIVE_FILE_SEARCH.name, UPGRADE_USER_CHAT.name, provider=provider)
    file = DriveFile(FILE_ID, "Handbook.md", "text/markdown", "aaa", None, None, 10)

    class NoPassages:
        async def search(self, ctx: object, **kwargs: object) -> FileSearch:
            return FileSearch(file, [Passage(0, "  \n", "Leave", (), 0.1)])  # blank text only

    luna = LunaChatService(gateway, lambda: NoPassages())  # type: ignore[arg-type, return-value]

    reply = await luna.send_message(CTX, _ask())

    assert reply.message == NO_MATCH_MESSAGE and reply.passages == ()
    assert not [r for r in provider.requests if r.system == DRIVE_FILE_SEARCH_INSTRUCTIONS]
    assert [m.text for m in provider.items] == [QUESTION, NO_MATCH_MESSAGE]  # still in the history


def test_the_file_name_and_where_each_passage_sits_are_escaped_attributes() -> None:
    passages = [Passage(4, "Fares are refunded.", 'Plan › "Travel" <2026>', (3, 4), 0.9)]

    message = drive_file_search_message('Q3 "plan" <draft>.pdf', passages, "Refunds?")

    assert message == (
        '<file_passages file="Q3 &quot;plan&quot; &lt;draft&gt;.pdf">\n'
        '<passage rank="1" section="Plan › &quot;Travel&quot; &lt;2026&gt;" pages="3, 4">\n'
        "Fares are refunded.\n"
        "</passage>\n"
        "</file_passages>\n\n"
        "Question: Refunds?"
    )
