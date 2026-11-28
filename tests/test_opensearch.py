"""The OpenSearch layer: every document and query is scoped to the caller's site, whatever the
feature asks for. No cluster: a fake client records what would be sent."""

from __future__ import annotations

import pytest
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import NotFoundError, TransportError

from ai_core.datastores.opensearch import BULK_BATCH, HybridQuery, OpenSearch
from ai_core.errors import DatastoreError, UpstreamUnavailableError
from tests.fakes import FakeOpenSearchClient as FakeClient
from tests.fakes import fake_opensearch, make_ctx

CTX = make_ctx(site_id="site-a")
OTHER = make_ctx(site_id="site-b")
SITE_A = {"term": {"site_id": "site-a"}}


def _store(client: FakeClient) -> OpenSearch:
    return fake_opensearch(client)


async def test_write_stamps_the_site_on_every_document_id_and_routing_then_refreshes() -> None:
    client = FakeClient()
    await _store(client).write(CTX, "docs", [("file-1:0", {"text": "a"}), ("file-1:1", {"text": "b"})])

    [lines] = client.bulks
    assert lines[0] == {"index": {"_index": "docs", "_id": "site-a:file-1:0", "routing": "site-a"}}
    assert lines[1] == {"text": "a", "site_id": "site-a"}
    assert lines[3] == {"text": "b", "site_id": "site-a"}
    assert client.indices.refreshed == ["docs"]


async def test_a_document_cannot_claim_another_site() -> None:
    client = FakeClient()
    await _store(client).write(CTX, "docs", [("x", {"text": "a", "site_id": "site-b"})])
    assert client.bulks[0][1]["site_id"] == "site-a"


async def test_large_writes_go_in_batches() -> None:
    client = FakeClient()
    await _store(client).write(CTX, "docs", [(str(n), {"n": n}) for n in range(BULK_BATCH + 1)])
    assert [len(lines) // 2 for lines in client.bulks] == [BULK_BATCH, 1]


async def test_busy_cluster_is_retried_then_other_failures_raise() -> None:
    client = FakeClient()
    busy = {"errors": True, "items": [{"index": {"status": 429, "error": {"type": "rejected"}}}]}
    client.bulk_responses = [busy, {"errors": False, "items": []}]
    await _store(client).write(CTX, "docs", [("x", {})])
    assert len(client.bulks) == 2

    broken = {"errors": True, "items": [{"index": {"status": 400, "error": {"type": "mapper_parsing"}}}]}
    client.bulk_responses = [broken]
    with pytest.raises(DatastoreError):
        await _store(client).write(CTX, "docs", [("x", {})])


async def test_search_always_filters_and_routes_by_the_callers_site() -> None:
    hit = {"_id": "site-a:file-1:0", "_score": 1.5, "_source": {"text": "a", "site_id": "site-a"}}
    client = FakeClient([hit])

    hits = await _store(client).search(CTX, "docs", filters={"document_id": "f"}, size=5, fields=["text"])

    [sent] = client.searches
    assert sent["body"]["query"]["bool"]["filter"] == [SITE_A, {"term": {"document_id": "f"}}]
    assert sent["params"] == {"routing": "site-a"}
    assert sent["body"]["_source"] == ["text"]
    assert hits[0].id == "file-1:0" and hits[0].source == {"text": "a"}  # no site prefix or field


async def test_a_feature_cannot_pass_its_own_site_filter() -> None:
    with pytest.raises(ValueError):
        await _store(FakeClient()).search(CTX, "docs", filters={"site_id": "site-b"}, size=5)


async def test_hybrid_search_filters_both_the_keyword_and_the_vector_part() -> None:
    client = FakeClient()
    query = HybridQuery("keywords", "leave days", "embedding", [0.1, 0.2], k=10, pipeline="docs-hybrid")

    await _store(client).hybrid_search(
        OTHER, "docs", query, filters={"document_id": "f"}, size=10, exclude_fields=["embedding"]
    )

    [sent] = client.searches
    scope = [{"term": {"site_id": "site-b"}}, {"term": {"document_id": "f"}}]
    keyword, vector = sent["body"]["query"]["hybrid"]["queries"]
    assert keyword["bool"]["filter"] == scope
    assert vector["knn"]["embedding"]["filter"] == {"bool": {"filter": scope}}
    assert sent["params"] == {"search_pipeline": "docs-hybrid", "routing": "site-b"}
    assert sent["body"]["_source"] == {"excludes": ["embedding"]}


async def test_delete_is_scoped_routed_and_can_keep_some_documents() -> None:
    client = FakeClient()
    deleted = await _store(client).delete(
        CTX, "docs", filters={"document_id": "f"}, exclude={"revision": "r2"}
    )

    [sent] = client.deletes
    assert sent["body"]["query"]["bool"] == {
        "filter": [SITE_A, {"term": {"document_id": "f"}}],
        "must_not": [{"term": {"revision": "r2"}}],
    }
    assert sent["params"]["routing"] == "site-a" and deleted == 3


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (OpenSearchConnectionError("N/A", "refused", Exception()), UpstreamUnavailableError),
        (TransportError(503, "unavailable", {}), UpstreamUnavailableError),
        (TransportError(400, "parsing_exception", {}), DatastoreError),
        (NotFoundError(404, "index_not_found_exception", {}), DatastoreError),
    ],
)
async def test_failures_become_ai_core_errors(error: Exception, expected: type) -> None:
    client = FakeClient()
    client.error = error
    with pytest.raises(expected):
        await _store(client).search(CTX, "docs", filters={}, size=1)


async def test_index_administration() -> None:
    client = FakeClient()
    store = _store(client)
    assert await store.index_definition("docs") is None
    assert await store.create_index("docs", {"mappings": {}}) is True

    client.indices.existing["docs"] = {"mappings": {"_meta": {"v": 1}}}
    assert await store.index_definition("docs") == {"mappings": {"_meta": {"v": 1}}}
    assert await store.create_index("docs", {}) is False  # created meanwhile by another process

    await store.put_search_pipeline("docs-hybrid", {"phase_results_processors": []})
    assert client.search_pipeline.put_calls == [("docs-hybrid", {"phase_results_processors": []})]
