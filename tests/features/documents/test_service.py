"""Indexing and searching documents: only new chunk text is embedded, batch by batch; an interrupted
run resumes; search is per revision."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_core.errors import UnreadableDocumentError
from ai_core.features.documents.constants import EMBEDDING_BATCH, MAX_TOP_K
from ai_core.features.documents.service import EMBEDDING, DocumentService
from tests.fakes import make_ctx, make_gateway
from tests.features.documents.fakes import InMemoryChunkStore, read_here

CTX = make_ctx(site_id="site-a")


def _sentences(topic: str, count: int) -> str:
    return " ".join(f"{topic} rule {n} applies to every team in the company." for n in range(count))


LEAVE = _sentences("Leave", 120)
TRAVEL = _sentences("Travel", 120)
HANDBOOK = f"# Leave\n{LEAVE}\n# Travel\n{TRAVEL}\n".encode()
EDITED = f"# Leave\n{LEAVE}\n# Travel\n{TRAVEL.replace('rule 3 ', 'rule three ')}\n".encode()


class Setup:
    def __init__(self, tmp_path: Path) -> None:
        gateway, self.provider, self.billing = make_gateway(embedding_operations=[EMBEDDING.name])
        self.store = InMemoryChunkStore()
        self.service = DocumentService(self.store, gateway, reader=read_here)  # type: ignore[arg-type]
        self._tmp = tmp_path
        self.progress: list[tuple[str, int, int]] = []

    def file(self, name: str, data: bytes) -> Path:
        path = self._tmp / name
        path.write_bytes(data)
        return path

    async def index(self, data: bytes, revision: str, previous: str | None = None, name: str = "handbook.md"):  # type: ignore[no-untyped-def]
        async def progress(stage: str, done: int, total: int) -> None:
            self.progress.append((stage, done, total))

        return await self.service.index(
            CTX,
            document_id="doc",
            revision=revision,
            filename=name,
            path=self.file(name, data),
            previous_revision=previous,
            progress=progress,
        )

    @property
    def embedded(self) -> int:
        return sum(len(batch) for batch in self.provider.embedded)


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path)


async def test_first_index_embeds_every_chunk_and_bills_it_to_the_caller(setup: Setup) -> None:
    result = await setup.index(HANDBOOK, "r1")

    assert len(result.chunks) > 2 and result.embedded == len(result.chunks) and result.reused == 0
    assert setup.embedded == len(result.chunks)
    assert setup.store.revisions("site-a", "doc") == {"r1"}
    assert {record["operation"] for record in setup.billing.records} == {"document_embedding"}
    assert all(record["ctx"] is CTX for record in setup.billing.records)
    assert setup.progress[0] == ("reading", 0, 0) and setup.progress[-1][1:] == (len(result.chunks),) * 2


async def test_a_new_revision_embeds_only_the_changed_chunks(setup: Setup) -> None:
    first = await setup.index(HANDBOOK, "r1")
    before = setup.embedded

    second = await setup.index(EDITED, "r2", previous="r1")

    assert 0 < second.embedded < len(second.chunks)
    assert setup.embedded - before == second.embedded
    assert second.reused == len(second.chunks) - second.embedded
    assert second.text_hash != first.text_hash
    assert setup.store.revisions("site-a", "doc") == {"r1", "r2"}  # the old one stays until the switch

    await setup.service.remove_other_revisions(CTX, document_id="doc", keep="r2")
    assert setup.store.revisions("site-a", "doc") == {"r2"}


async def test_unchanged_text_under_a_new_revision_embeds_nothing(setup: Setup) -> None:
    await setup.index(HANDBOOK, "r1")
    before = setup.embedded

    result = await setup.index(HANDBOOK, "r2", previous="r1")

    assert result.embedded == 0 and setup.embedded == before


async def test_an_interrupted_run_resumes_without_embedding_again(setup: Setup) -> None:
    rows = "\n".join(f"Employee {n} | Team {n % 7} | Code {1000 + n}" for n in range(20_000))
    staff = f"name | team | code\n{rows}".encode()  # ~5 batches of chunks
    setup.store.fail_writes_after = 2  # the process dies after two batches were written
    with pytest.raises(RuntimeError):
        await setup.index(staff, "r1", name="staff.csv")
    setup.store.fail_writes_after = None
    written, embedded = len(setup.store.rows), setup.embedded

    result = await setup.index(staff, "r1", name="staff.csv")  # the same revision, again

    assert written >= 2 * EMBEDDING_BATCH
    assert result.embedded == len(result.chunks) - written
    assert setup.embedded - embedded == result.embedded


async def test_writes_go_batch_by_batch_and_refresh_once(setup: Setup) -> None:
    rows = "\n".join(f"Employee {n} | Team {n % 7}" for n in range(5000))
    result = await setup.index(f"name | team\n{rows}".encode(), "r1", name="staff.csv")

    assert setup.store.writes == -(-len(result.chunks) // EMBEDDING_BATCH)  # one write per batch
    assert setup.store.refreshes == 1


async def test_search_finds_the_matching_section_of_that_revision_only(setup: Setup) -> None:
    await setup.index(HANDBOOK, "r1")

    passages = await setup.service.search(CTX, document_id="doc", revision="r1", query="Travel rule", top_k=2)

    assert len(passages) == 2 and all(p.context.endswith("Travel") for p in passages)
    assert setup.billing.records[-1]["usage"].input_tokens == 2  # the question was embedded and billed
    assert await setup.service.search(CTX, document_id="doc", revision="r9", query="Travel", top_k=2) == []


async def test_another_site_never_finds_the_document(setup: Setup) -> None:
    await setup.index(HANDBOOK, "r1")
    other = make_ctx(site_id="site-b")
    assert await setup.service.search(other, document_id="doc", revision="r1", query="Travel", top_k=5) == []


async def test_top_k_is_capped(setup: Setup) -> None:
    rows = "\n".join(f"Employee {n} | Team {n % 7}" for n in range(3000))
    await setup.index(f"name | team\n{rows}".encode(), "r", name="staff.csv")
    found = await setup.service.search(CTX, document_id="doc", revision="r", query="Team", top_k=500)
    assert len(found) <= MAX_TOP_K


async def test_unreadable_files_store_and_embed_nothing(setup: Setup) -> None:
    with pytest.raises(UnreadableDocumentError):
        await setup.index(b"\n\n", "r1", name="blank.md")
    assert setup.store.rows == {} and setup.provider.embedded == []


async def test_startup_checks_the_index_against_the_embedding_model(setup: Setup) -> None:
    await setup.service.ensure_ready()
    assert setup.store.ready == ("text-embedding-3-small", 1536)
