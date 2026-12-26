import pytest

from src.retrieval.indexer import get_qdrant_client, index_sops
from src.retrieval.searcher import hybrid_search_sops


@pytest.fixture(scope="module")
def qdrant_client(tmp_path_factory):
    db_dir = tmp_path_factory.mktemp("qdrant_sop_test")
    mp = pytest.MonkeyPatch()
    mp.setenv("SOP_QDRANT_PATH", str(db_dir))

    client = get_qdrant_client()
    count = index_sops(client=client)
    assert count > 0
    yield client
    client.close()
    mp.undo()


def test_excludes_deprecated_v1_refund_policy(qdrant_client):
    results = hybrid_search_sops(
        qdrant_client,
        query="Customer asks for a $120 refund on a 45-day-old monthly plan citing 60 day policy",
        top_k=5,
        only_active=True,
    )
    assert len(results) > 0
    assert all(r["is_active"] is True for r in results)
    assert all(
        not (r["doc_id"] == "SOP-BILL-001" and r["version"] == "1.0")
        for r in results
    )
    assert results[0]["doc_id"] == "SOP-BILL-001"
    assert results[0]["version"] == "2.0"


def test_chargeback_query_retrieves_sop_004(qdrant_client):
    results = hybrid_search_sops(
        qdrant_client,
        query="Customer opened a bank chargeback dispute and asks for a manual refund",
        top_k=3,
        only_active=True,
    )
    assert results[0]["doc_id"] == "SOP-BILL-004"
    assert "NEVER issue a manual refund" in results[0]["raw_text"]