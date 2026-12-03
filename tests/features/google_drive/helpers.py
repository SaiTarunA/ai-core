"""The Drive service wired to fakes, shared by the Drive tests: Alice (CTX) has connected her Drive
and is in chats 42 and 43; the model, its provider and whether it takes files are parameters."""

from __future__ import annotations

import asyncio

from ai_core.context import RequestContext
from ai_core.features.google_drive.background_jobs import FileJobs
from ai_core.features.google_drive.documents.service import EMBEDDING, DocumentService
from ai_core.features.google_drive.google_api.credentials import AccessTokenCache, DriveCredentials
from ai_core.features.google_drive.models import FileSummary
from ai_core.features.google_drive.service import DriveService
from ai_core.features.google_drive.summary import DRIVE_SUMMARY
from tests.fakes import FakeLLMProvider, make_ctx, make_embedder, make_gateway
from tests.features.google_drive.documents.fakes import InMemoryChunkStore, read_here
from tests.features.google_drive.fakes import GOOGLE, FakeGoogle, InMemoryDriveMySQLStore

CTX = make_ctx(site_id="1", archive_id="1001")
BOB = make_ctx(site_id="1", archive_id="1002", agent_id="bob")
FILE_ID = "1aBcD_efGhIjKlMn"
SUMMARY = "- The handbook covers leave and travel."


def _sentences(topic: str, count: int) -> str:
    return " ".join(f"{topic} rule {n} applies to every team in the company." for n in range(count))


HANDBOOK = f"# Leave\n{_sentences('Leave', 120)}\n# Travel\n{_sentences('Travel', 120)}\n".encode()


class Setup:
    def __init__(
        self,
        *,
        model: str = "gpt-6-luna",
        provider: str = "openai",
        supports_files: bool = False,
        summary: str = SUMMARY,
    ) -> None:
        self.repository = InMemoryDriveMySQLStore()
        self.google = FakeGoogle()
        self.store = InMemoryChunkStore()
        self.provider = FakeLLMProvider(name=provider, text=summary, supports_files=supports_files)
        gateway, _, self.billing = make_gateway(DRIVE_SUMMARY.name, provider=self.provider, model=model)
        embedder, self.embeddings, _ = make_embedder(EMBEDDING.name, billing=self.billing)
        self.documents = DocumentService(self.store, embedder, reader=read_here)  # type: ignore[arg-type]
        credentials = DriveCredentials(self.repository, self.google, GOOGLE, AccessTokenCache())  # type: ignore[arg-type]
        self.jobs = FileJobs()
        self.service = DriveService(
            self.repository,  # type: ignore[arg-type]
            credentials,
            self.google,  # type: ignore[arg-type]
            self.documents,
            gateway,
            self.jobs,
        )
        self.repository.connect(CTX, "refresh-alice", 42, 43)
        self.google.tokens["refresh-alice"] = "token-alice"

    async def summary(self, ctx: RequestContext = CTX, chat_id: int = 42) -> FileSummary:
        result = await self.service.summary(ctx, chat_id=chat_id, file_id=FILE_ID)
        assert isinstance(result, FileSummary), result
        return result

    async def drain(self) -> None:
        """Let background work finish (the summary after a search, say)."""
        for job in list(self.jobs._jobs.values()):
            await asyncio.gather(job.task, return_exceptions=True)

    @property
    def summaries_written(self) -> int:
        return len(self.provider.requests)

    @property
    def embedded(self) -> int:
        return sum(len(batch) for batch in self.embeddings.embedded)

    @property
    def systems(self) -> list[str]:
        """The system prompt of each summary call, in order."""
        return [request.system for request in self.provider.requests]

    @property
    def attached(self) -> list[str]:
        """The media type of every file uploaded for a call."""
        return [upload["media_type"] for upload in self.provider.uploaded]
