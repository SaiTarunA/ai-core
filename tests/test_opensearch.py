"""The OpenSearch connection: error translation, bulk retries, index administration and the
cluster-level settings it applies. No cluster: a fake client records what would be sent.
Tenant scoping is tested in test_tenant_index.py."""

from __future__ import annotations

import pytest
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import NotFoundError, TransportError

from ai_core.errors import DatastoreError, UpstreamUnavailableError
from tests.fakes import FakeOpenSearchClient as FakeClient
from tests.fakes import fake_opensearch


async def test_busy_cluster_is_retried_then_other_failures_raise() -> None:
    client = FakeClient()
    busy = {"errors": True, "items": [{"index": {"status": 429, "error": {"type": "rejected"}}}]}
    client.bulk_responses = [busy, {"errors": False, "items": []}]
    await fake_opensearch(client).raw_bulk("docs", [{"index": {"_index": "docs", "_id": "x"}}, {}])
    assert len(client.bulks) == 2

    broken = {"errors": True, "items": [{"index": {"status": 400, "error": {"type": "mapper_parsing"}}}]}
    client.bulk_responses = [broken]
    with pytest.raises(DatastoreError):
        await fake_opensearch(client).raw_bulk("docs", [{"index": {"_index": "docs", "_id": "x"}}, {}])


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
        await fake_opensearch(client).raw_search("docs", {"query": {"match_all": {}}}, {})


async def test_index_administration() -> None:
    client = FakeClient()
    opensearch = fake_opensearch(client)
    assert await opensearch.index_definition("docs") is None
    assert await opensearch.create_index("docs", {"mappings": {}}) is True

    client.indices.existing["docs"] = {"mappings": {"_meta": {"v": 1}}}
    assert await opensearch.index_definition("docs") == {"mappings": {"_meta": {"v": 1}}}
    assert await opensearch.create_index("docs", {}) is False  # created meanwhile by another process

    await opensearch.put_search_pipeline("docs-hybrid", {"phase_results_processors": []})
    assert client.search_pipeline.put_calls == [("docs-hybrid", {"phase_results_processors": []})]
    await opensearch.put_index_settings("docs", {"index.merge.policy.expunge_deletes_allowed": 0})
    assert client.indices.settings == [("docs", {"index.merge.policy.expunge_deletes_allowed": 0})]
    await opensearch.expunge_deletes("docs")
    [(index, params)] = client.indices.merges
    assert index == "docs" and params["only_expunge_deletes"] is True
    client.indices.deleted = 4
    assert await opensearch.deleted_documents("docs") == 4  # what a purge has left
    assert client.indices.refreshed[-1] == "docs"  # counted after a refresh


async def test_replicas_come_from_config_not_from_the_feature() -> None:
    client = FakeClient()
    opensearch = fake_opensearch(client)  # configured with number_of_replicas=0
    await opensearch.create_index("docs", {"settings": {"index": {"number_of_shards": 3}}, "mappings": {}})
    [(_, body)] = client.indices.created
    assert body["settings"]["index"] == {"number_of_shards": 3, "number_of_replicas": 0}

    with pytest.raises(ValueError, match="NUMBER_OF_REPLICAS"):
        await opensearch.create_index("other", {"settings": {"index": {"number_of_replicas": 2}}})
