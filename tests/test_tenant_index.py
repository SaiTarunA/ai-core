"""The tenant layer over OpenSearch: every document and query is scoped to the caller's site,
whatever the feature asks for, and every index carries the tenant parts of its mapping. No
cluster: a fake client records what would be sent."""

from __future__ import annotations

import pytest

from ai_core.datastores.opensearch import BULK_BATCH
from ai_core.datastores.tenant_index import HybridQuery, TenantIndex
from tests.fakes import FakeOpenSearchClient as FakeClient
from tests.fakes import fake_opensearch, make_ctx

CTX = make_ctx(site_id="site-a")
OTHER = make_ctx(site_id="site-b")
SITE_A = {"term": {"site_id": "site-a"}}


def _docs(client: FakeClient) -> TenantIndex:
    return TenantIndex(fake_opensearch(client), "docs")


async def test_write_stamps_the_site_on_every_document_id_and_routing_then_refreshes() -> None:
    client = FakeClient()
    await _docs(client)._write(CTX, [("file-1:0", {"text": "a"}), ("file-1:1", {"text": "b"})])

    [lines] = client.bulks
    assert lines[0] == {"index": {"_index": "docs", "_id": "site-a:file-1:0", "routing": "site-a"}}
    assert lines[1] == {"text": "a", "site_id": "site-a"}
    assert lines[3] == {"text": "b", "site_id": "site-a"}
    assert client.indices.refreshed == ["docs"]


async def test_a_document_cannot_claim_another_site() -> None:
    client = FakeClient()
    await _docs(client)._write(CTX, [("x", {"text": "a", "site_id": "site-b"})])
    assert client.bulks[0][1]["site_id"] == "site-a"


async def test_large_writes_go_in_batches() -> None:
    client = FakeClient()
    await _docs(client)._write(CTX, [(str(n), {"n": n}) for n in range(BULK_BATCH + 1)])
    assert [len(lines) // 2 for lines in client.bulks] == [BULK_BATCH, 1]


async def test_search_always_filters_and_routes_by_the_callers_site() -> None:
    hit = {"_id": "site-a:file-1:0", "_score": 1.5, "_source": {"text": "a", "site_id": "site-a"}}
    client = FakeClient([hit])

    hits = await _docs(client)._search(CTX, filters={"document_id": "f"}, size=5, fields=["text"])

    [sent] = client.searches
    assert sent["body"]["query"]["bool"]["filter"] == [SITE_A, {"term": {"document_id": "f"}}]
    assert sent["params"] == {"routing": "site-a"}
    assert sent["body"]["_source"] == ["text"]
    assert hits[0].id == "file-1:0" and hits[0].source == {"text": "a"}  # no site prefix or field


async def test_iterate_is_scoped_and_routed() -> None:
    client = FakeClient([{"_id": "site-a:c:1", "_source": {"number": 1, "site_id": "site-a"}, "sort": [1]}])
    store = _docs(client)

    hits = [
        hit
        async for hit in store._iterate(
            CTX, filters={"document_id": "f"}, fields=["number"], order_by="number"
        )
    ]

    assert [(hit.id, hit.source) for hit in hits] == [("c:1", {"number": 1})]  # a short page: the last
    [sent] = client.searches
    assert sent["body"]["query"]["bool"]["filter"] == [SITE_A, {"term": {"document_id": "f"}}]
    assert sent["body"]["sort"] == [{"number": "asc"}]
    assert sent["params"] == {"routing": "site-a"}


async def test_a_feature_cannot_pass_its_own_site_filter() -> None:
    with pytest.raises(ValueError):
        await _docs(FakeClient())._search(CTX, filters={"site_id": "site-b"}, size=5)


async def test_hybrid_search_filters_both_the_keyword_and_the_vector_part() -> None:
    client = FakeClient()
    query = HybridQuery("keywords", "leave days", "embedding", [0.1, 0.2], k=10, pipeline="docs-hybrid")

    await _docs(client)._hybrid_search(
        OTHER, query, filters={"document_id": "f"}, size=10, exclude_fields=["embedding"]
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
    deleted = await _docs(client)._delete(CTX, filters={"document_id": "f"}, exclude={"revision": "r2"})

    [sent] = client.deletes
    assert sent["body"]["query"]["bool"] == {
        "filter": [SITE_A, {"term": {"document_id": "f"}}],
        "must_not": [{"term": {"revision": "r2"}}],
    }
    assert sent["params"]["routing"] == "site-a" and deleted == 3


async def test_delete_can_keep_any_of_several_values() -> None:
    client = FakeClient()
    await _docs(client)._delete(CTX, filters={"document_id": "f"}, exclude={"revision": ["r2", "r3"]})
    assert client.deletes[0]["body"]["query"]["bool"]["must_not"] == [{"terms": {"revision": ["r2", "r3"]}}]


async def test_every_index_gets_the_tenant_mapping() -> None:
    client = FakeClient()
    await _docs(client)._create_index({"mappings": {"properties": {"text": {"type": "text"}}}})

    [(index, body)] = client.indices.created
    assert index == "docs"
    assert body["mappings"]["_routing"] == {"required": True}
    assert body["mappings"]["properties"] == {"text": {"type": "text"}, "site_id": {"type": "keyword"}}


@pytest.mark.parametrize(
    "mappings",
    [
        pytest.param({"properties": {"site_id": {"type": "text"}}}, id="site-not-keyword"),
        pytest.param({"_routing": {"required": False}}, id="routing-optional"),
    ],
)
async def test_a_mapping_cannot_weaken_the_tenant_parts(mappings: dict) -> None:
    client = FakeClient()
    with pytest.raises(ValueError):
        await _docs(client)._create_index({"mappings": mappings})
    assert client.indices.created == []
