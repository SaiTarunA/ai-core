"""The Drive service: access checks before anything is read, change detection, re-indexing only what
changed, summaries kept while the text is unchanged, the chat count, and background work on large
files (waited for, one process per file, failures)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from ai_core.context import RequestContext
from ai_core.errors import (
    ConnectionRequiredError,
    FileTooLargeError,
    NotFoundError,
    ProcessingTimeoutError,
    UnreadableDocumentError,
    UnsupportedFileTypeError,
)
from ai_core.features.documents.models import MAX_FILE_BYTES
from ai_core.features.documents.service import EMBEDDING, DocumentService
from ai_core.features.drive import service as service_module
from ai_core.features.drive import summary as summary_module
from ai_core.features.drive.constants import GOOGLE_DOC
from ai_core.features.drive.credentials import AccessTokenCache, DriveCredentials
from ai_core.features.drive.jobs import FileJobs
from ai_core.features.drive.models import FileSearch, FileSummary
from ai_core.features.drive.service import DriveService
from ai_core.features.drive.summary import DRIVE_SUMMARY
from tests.fakes import FakeLLMProvider, make_ctx, make_gateway
from tests.features.documents.fakes import InMemoryChunkStore, read_here
from tests.features.documents.helpers import make_docx
from tests.features.drive.fakes import GOOGLE, FakeGoogle, InMemoryDriveRepository

CTX = make_ctx(site_id="1", archive_id="1001")
BOB = make_ctx(site_id="1", archive_id="1002", agent_id="bob")
FILE_ID = "1aBcD_efGhIjKlMn"
SUMMARY = "- The handbook covers leave and travel."


def _sentences(topic: str, count: int) -> str:
    return " ".join(f"{topic} rule {n} applies to every team in the company." for n in range(count))


HANDBOOK = f"# Leave\n{_sentences('Leave', 120)}\n# Travel\n{_sentences('Travel', 120)}\n".encode()


class Setup:
    def __init__(self) -> None:
        self.repository = InMemoryDriveRepository()
        self.google = FakeGoogle()
        self.store = InMemoryChunkStore()
        self.provider = FakeLLMProvider(text=SUMMARY)
        gateway, _, self.billing = make_gateway(
            DRIVE_SUMMARY.name, embedding_operations=[EMBEDDING.name], provider=self.provider
        )
        documents = DocumentService(self.store, gateway, reader=read_here)  # type: ignore[arg-type]
        credentials = DriveCredentials(self.repository, self.google, GOOGLE, AccessTokenCache())  # type: ignore[arg-type]
        self.jobs = FileJobs()
        self.service = DriveService(
            self.repository,  # type: ignore[arg-type]
            credentials,
            self.google,  # type: ignore[arg-type]
            documents,
            gateway,
            self.jobs,
        )
        # Alice has connected her Drive and is in chats 42 and 43.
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
        return sum(len(batch) for batch in self.provider.embedded)


@pytest.fixture
def setup() -> Setup:
    return Setup()


def _job(revision: str, **values: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "revision": revision,
        "status": "new",
        "stage": "",
        "done": 0,
        "total": 0,
        "error_code": None,
        "error_message": None,
        "retryable": False,
        "owner": None,
        "lease_until": 0.0,
        "updated_at": 0.0,
    }
    return row | values


async def test_first_summary_reads_indexes_and_summarises_the_file(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")

    result = await setup.summary()

    assert result.summary == SUMMARY and result.file.revision == "md5:aaa" and result.chats == 1
    assert not result.partial
    record = setup.repository.records[("1", FILE_ID)]
    assert record.revision == record.summary_revision == "md5:aaa"
    assert setup.google.downloads == 1 and setup.summaries_written == 1 and setup.embedded > 0
    assert {r["operation"] for r in setup.billing.records} == {"document_embedding", "drive_summary"}
    assert setup.repository.jobs[("1", FILE_ID)]["status"] == "done"


async def test_the_same_revision_again_reads_and_writes_nothing_but_still_checks_access(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    await setup.summary()
    embedded, metadata = setup.embedded, setup.google.metadata_calls

    again = await setup.summary()

    assert again.summary == SUMMARY
    assert setup.google.downloads == 1 and setup.summaries_written == 1 and setup.embedded == embedded
    assert setup.google.metadata_calls == metadata + 1  # Drive is asked every time: access can change


async def test_an_edited_file_is_indexed_again_embedding_only_what_changed(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    first = await setup.summary()
    chunks, embedded = setup.repository.records[("1", FILE_ID)].num_chunks, setup.embedded

    edited = HANDBOOK.replace(b"Travel rule 3 ", b"Travel rule three ")
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", edited, md5="bbb")
    second = await setup.summary()

    assert second.file.revision == "md5:bbb" != first.file.revision
    assert 0 < setup.embedded - embedded < chunks  # only the edited chunks
    assert setup.summaries_written == 2  # the text changed: a new summary
    assert setup.store.revisions("1", f"gdrive:{FILE_ID}") == {"md5:bbb"}  # the old revision is gone


async def test_a_renamed_google_doc_keeps_its_summary(setup: Setup) -> None:
    doc = make_docx(
        [("h1", "Leave"), ("p", _sentences("Leave", 120)), ("h1", "Travel"), ("p", _sentences("Travel", 120))]
    )
    setup.google.put(FILE_ID, "Handbook", GOOGLE_DOC, doc, version=7)
    await setup.summary()

    setup.google.put(
        FILE_ID, "Handbook 2026", GOOGLE_DOC, doc, version=8
    )  # renamed: Drive's version moves on
    result = await setup.summary()

    assert result.file.revision == "v:8" and setup.summaries_written == 1  # same text, same summary
    assert setup.repository.records[("1", FILE_ID)].summary_revision == "v:8"


async def test_each_chat_counts_once(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    await setup.summary(chat_id=42)
    await setup.summary(chat_id=42)
    result = await setup.summary(chat_id=43)

    assert result.chats == 2
    assert setup.repository.chats[("1", FILE_ID)] == {42: "1001", 43: "1001"}  # shared by: the caller


async def test_not_a_member_of_the_chat_is_not_found_before_drive_is_asked(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")

    with pytest.raises(NotFoundError):
        await setup.service.summary(CTX, chat_id=99, file_id=FILE_ID)

    assert setup.google.token_calls == setup.google.metadata_calls == setup.google.downloads == 0


async def test_a_file_the_user_cannot_open_is_not_found_and_not_recorded(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Salaries.md", "text/markdown", HANDBOOK, md5="aaa")
    setup.google.allowed[FILE_ID] = {"token-bob"}  # only Bob may open it

    with pytest.raises(NotFoundError):
        await setup.service.summary(CTX, chat_id=42, file_id=FILE_ID)

    assert setup.google.downloads == 0 and setup.repository.chats == {} and setup.repository.records == {}


async def test_a_cached_summary_is_never_shown_to_someone_drive_refuses(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    await setup.summary()  # Alice: summarised and stored
    setup.repository.connect(BOB, "refresh-bob", 42)  # Bob is in the same chat ...
    setup.google.tokens["refresh-bob"] = "token-bob"
    setup.google.allowed[FILE_ID] = {"token-alice"}  # ... but Drive does not let him open the file

    with pytest.raises(NotFoundError):
        await setup.service.summary(BOB, chat_id=42, file_id=FILE_ID)


async def test_without_a_drive_connection_the_user_must_connect(setup: Setup) -> None:
    setup.repository.members.add(("1", "1002", 42))  # Bob is in the chat, never connected Drive
    with pytest.raises(ConnectionRequiredError):
        await setup.service.summary(BOB, chat_id=42, file_id=FILE_ID)


async def test_access_tokens_are_cached_and_forgotten_when_google_refuses_them(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    await setup.summary()
    await setup.summary()
    assert setup.google.token_calls == 1

    setup.google.refuse_access_tokens.add("token-alice")  # e.g. the user revoked access at Google
    with pytest.raises(ConnectionRequiredError):
        await setup.service.summary(CTX, chat_id=42, file_id=FILE_ID)
    setup.google.refuse_access_tokens.clear()
    await setup.summary()
    assert setup.google.token_calls == 2  # the refused token was not reused


async def test_unsupported_or_too_large_files_are_refused_before_download(setup: Setup) -> None:
    setup.google.put("form_1234567890", "Survey", "application/vnd.google-apps.form", b"")
    setup.google.put(
        "huge_1234567890", "Video.pdf", "application/pdf", b"%PDF", md5="x", size=MAX_FILE_BYTES + 1
    )

    with pytest.raises(UnsupportedFileTypeError):
        await setup.service.summary(CTX, chat_id=42, file_id="form_1234567890")
    with pytest.raises(FileTooLargeError):
        await setup.service.summary(CTX, chat_id=42, file_id="huge_1234567890")
    assert setup.google.downloads == 0


async def test_search_answers_once_indexed_and_the_summary_follows_in_the_background(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")

    found = await setup.service.search(CTX, chat_id=42, file_id=FILE_ID, query="Travel rule", top_k=2)

    assert isinstance(found, FileSearch) and len(found.passages) == 2
    assert all(p.context.endswith("Travel") for p in found.passages)
    await setup.drain()
    assert setup.repository.records[("1", FILE_ID)].summary == SUMMARY  # written after the search
    assert (await setup.summary()).summary == SUMMARY and setup.google.downloads == 1


async def test_sites_never_share_an_index_or_a_summary(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    await setup.summary()
    other_site = make_ctx(site_id="2", archive_id="2001")
    setup.repository.connect(other_site, "refresh-alice", 7)

    await setup.summary(ctx=other_site, chat_id=7)

    assert setup.google.downloads == 2  # read again for the other site, not served from site 1
    assert set(setup.repository.records) == {("1", FILE_ID), ("2", FILE_ID)}


async def test_concurrent_requests_read_and_summarise_a_file_once(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")

    results = await asyncio.gather(*(setup.summary() for _ in range(3)))

    assert {r.summary for r in results} == {SUMMARY}
    assert setup.google.downloads == 1 and setup.summaries_written == 1


async def test_a_tiny_file_is_its_own_summary(setup: Setup) -> None:
    setup.google.put(FILE_ID, "note.txt", "text/plain", b"Lunch moved to 1 pm.", md5="aaa")

    result = await setup.summary()

    assert "Lunch moved to 1 pm." in result.summary and setup.summaries_written == 0


# --- large files: background work ------------------------------------------------------------


async def test_a_slow_file_is_waited_for_then_the_result_is_returned(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service_module, "INLINE_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(service_module, "POLL_SECONDS", 0.01)
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    setup.google.gate = asyncio.Event()  # the download takes "minutes"

    request = asyncio.create_task(setup.service.summary(CTX, chat_id=42, file_id=FILE_ID))
    await asyncio.sleep(0.2)  # several rounds of waiting
    assert not request.done()

    setup.google.gate.set()
    done = await request
    assert isinstance(done, FileSummary) and setup.google.downloads == 1  # one job, however many rounds


async def test_a_file_not_ready_in_time_is_a_retryable_timeout(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service_module, "INLINE_WAIT_SECONDS", 0.01)
    monkeypatch.setattr(service_module, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(service_module, "MAX_WAIT_SECONDS", 0.05)
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    setup.google.gate = asyncio.Event()

    with pytest.raises(ProcessingTimeoutError) as raised:
        await setup.service.summary(CTX, chat_id=42, file_id=FILE_ID)
    assert raised.value.retryable

    setup.google.gate.set()  # the work went on: the next request gets the summary
    await setup.drain()
    assert (await setup.summary()).summary == SUMMARY and setup.google.downloads == 1


async def test_a_file_another_process_is_reading_is_not_read_twice(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service_module, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(service_module, "MAX_WAIT_SECONDS", 0.05)
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    setup.repository.jobs[("1", FILE_ID)] = _job(
        "md5:aaa",
        status="running",
        owner="other-process",
        lease_until=time.monotonic() + 60,
        stage="embedding",
        done=300,
        total=900,
    )

    with pytest.raises(ProcessingTimeoutError):  # waited on the other process's work
        await setup.service.summary(CTX, chat_id=42, file_id=FILE_ID)

    assert setup.google.downloads == 0


async def test_work_left_by_a_dead_process_is_taken_over_when_its_lease_runs_out(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    setup.repository.jobs[("1", FILE_ID)] = _job(
        "md5:aaa", status="running", owner="dead-process", lease_until=time.monotonic() - 1
    )

    assert (await setup.summary()).summary == SUMMARY


async def test_a_file_that_cannot_be_read_fails_once_and_is_not_retried(setup: Setup) -> None:
    setup.google.put(FILE_ID, "blank.md", "text/markdown", b"\n\n", md5="aaa")

    with pytest.raises(UnreadableDocumentError):
        await setup.service.summary(CTX, chat_id=42, file_id=FILE_ID)
    with pytest.raises(UnreadableDocumentError):
        await setup.service.summary(CTX, chat_id=42, file_id=FILE_ID)

    assert setup.google.downloads == 1  # the stored failure answers, until the file changes
    setup.google.put(FILE_ID, "blank.md", "text/markdown", HANDBOOK, md5="bbb")
    assert (await setup.summary()).summary == SUMMARY


async def test_a_passing_failure_is_retried_by_the_next_request(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    setup.store.fail_writes_after = 0  # e.g. the search cluster was away

    with pytest.raises(RuntimeError):
        await setup.service.summary(CTX, chat_id=42, file_id=FILE_ID)
    assert setup.repository.jobs[("1", FILE_ID)]["retryable"]

    setup.store.fail_writes_after = None
    assert (await setup.summary()).summary == SUMMARY and setup.google.downloads == 2


async def test_a_partly_exported_file_says_so(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Budget", "application/vnd.google-apps.spreadsheet", b"a,b\n1,2\n", version=3)
    setup.google.partial_exports.add(FILE_ID)  # past Google's export limit: the first sheet as CSV

    assert (await setup.summary()).partial


async def test_a_long_file_is_summarised_in_parts(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(summary_module, "SUMMARY_INPUT_TOKENS", 500)
    monkeypatch.setattr(summary_module, "SUMMARY_PART_TOKENS", 1000)
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")

    await setup.summary()

    assert setup.summaries_written - 1 >= 2  # notes on each part, then one call over the notes
    last = setup.provider.requests[-1]
    assert "<part number=" in last.messages[0].text and "based on parts" not in last.system


async def test_a_very_long_file_is_summarised_from_evenly_spaced_samples(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(summary_module, "SUMMARY_INPUT_TOKENS", 300)
    monkeypatch.setattr(summary_module, "SUMMARY_PART_TOKENS", 300)
    monkeypatch.setattr(summary_module, "SUMMARY_MAX_TOKENS", 600)
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")

    await setup.summary()

    assert setup.summaries_written - 1 == summary_module.SUMMARY_SAMPLES  # not every part: cost stays bounded
    assert "based on parts of the document" in setup.provider.requests[-1].system
