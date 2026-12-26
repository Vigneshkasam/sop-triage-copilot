import json
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from mcp import Client

from data.seed_tickets import seed
from src.agent import graph as agent_graph
from src.agent.schemas import TriageProposal
from src.mcp_server.db import get_connection
from src.mcp_server.server import mcp
from src.retrieval.indexer import get_qdrant_client, index_sops
from src.retrieval.searcher import hybrid_search_sops

ROOT_DIR = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT_DIR / "eval" / "golden_cases.json"
SCORECARD_PATH = ROOT_DIR / "eval" / "offline_scorecard.json"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
def eval_env(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("fde_offline_eval")
    mp = pytest.MonkeyPatch()
    mp.setenv("TICKET_DB_PATH", str(tmp_dir / "eval_tickets.db"))
    mp.setenv("SOP_QDRANT_PATH", str(tmp_dir / "eval_qdrant"))

    seed()
    qdrant = get_qdrant_client()
    indexed = index_sops(client=qdrant)
    assert indexed > 0

    yield tmp_dir, qdrant
    qdrant.close()
    mp.undo()


def _load_golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_retrieval_recall_mrr_and_version_safety(eval_env):
    _, qdrant = eval_env
    cases = _load_golden()["retrieval_cases"]

    hits_at_4 = 0
    hits_at_1 = 0
    reciprocal_ranks = []
    deprecated_leaks = 0

    for case in cases:
        results = hybrid_search_sops(
            client=qdrant,
            query=case["query"],
            top_k=4,
            only_active=True,
        )
        assert results, f"No results returned for {case['id']}"

        # Check for deprecated/forbidden version leakage
        for r in results:
            tag = f"{r['doc_id']}:{r['version']}"
            if not r["is_active"] or tag in case["forbidden_versions"]:
                deprecated_leaks += 1

        # Compute Recall@1, Recall@4, and Reciprocal Rank
        rank_found = None
        for idx, r in enumerate(results, start=1):
            if r["doc_id"] == case["expected_doc_id"] and r["version"] == case["expected_version"]:
                rank_found = idx
                break

        if rank_found is not None:
            hits_at_4 += 1
            if rank_found == 1:
                hits_at_1 += 1
            reciprocal_ranks.append(1.0 / rank_found)
        else:
            reciprocal_ranks.append(0.0)

    total = len(cases)
    recall_at_4 = hits_at_4 / total
    recall_at_1 = hits_at_1 / total
    mrr = sum(reciprocal_ranks) / total

    assert deprecated_leaks == 0, f"Detected {deprecated_leaks} deprecated SOP chunk leaks!"
    assert recall_at_4 == 1.0, f"Expected 100% Recall@4, got {recall_at_4:.2%}"
    assert mrr >= 0.85, f"Expected MRR >= 0.85, got {mrr:.3f}"

    scorecard = {
        "retrieval_cases": total,
        "recall_at_1": round(recall_at_1, 3),
        "recall_at_4": round(recall_at_4, 3),
        "mrr": round(mrr, 3),
        "deprecated_v1_leaks": deprecated_leaks,
    }
    SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    print(f"\n[Offline Retrieval Scorecard] {json.dumps(scorecard)}")


def test_out_of_scope_queries_trip_rerank_guardrail(eval_env):
    _, qdrant = eval_env
    oos_cases = _load_golden()["out_of_scope_cases"]

    for case in oos_cases:
        results = hybrid_search_sops(
            client=qdrant,
            query=case["query"],
            top_k=4,
            only_active=True,
        )
        top_score = results[0]["rerank_score"] if results else -99.0
        assert top_score < agent_graph.MIN_RERANK_SCORE, (
            f"{case['id']} scored {top_score}, expected below {agent_graph.MIN_RERANK_SCORE}"
        )


@pytest.mark.anyio
async def test_mcp_server_blocks_all_invalid_mutations(eval_env):
    invalid_calls = [
        # Pending authorization (SOP-BILL-002)
        ("TKT-1003", "INV-9003B", 49.0, "pending authorization"),
        # Active bank chargeback (SOP-BILL-004)
        ("TKT-1005", "INV-9005", 299.0, "chargeback"),
        # Refund exceeding invoice total
        ("TKT-1002", "INV-9002", 500.0, "exceeds invoice total"),
    ]

    async with Client(mcp, raise_exceptions=False) as client:
        for ticket_id, invoice_id, amount, expected_msg in invalid_calls:
            res = await client.call_tool(
                "issue_refund_or_credit",
                {
                    "ticket_id": ticket_id,
                    "invoice_id": invoice_id,
                    "amount_usd": amount,
                    "refund_type": "cash_refund",
                    "approver_id": "eval_runner",
                    "sop_version": "SOP-TEST",
                },
            )
            assert res.is_error is True
            assert expected_msg in res.content[0].text.lower()


@pytest.mark.anyio
async def test_zero_unapproved_writes_across_hitl_gate(eval_env, monkeypatch):
    tmp_dir, qdrant = eval_env

    def _stub_proposal(*_args, **_kwargs) -> TriageProposal:
        return TriageProposal(
            has_sufficient_sop_evidence=True,
            reasoning="Stubbed proposal to verify HITL gate isolation.",
            sop_citations=[
                {
                    "doc_id": "SOP-BILL-001",
                    "version": "2.0",
                    "section_path": "Subscription Refund Policy > 1. Scope & Eligibility Windows",
                }
            ],
            proposed_action={
                "action_type": "cash_refund",
                "invoice_id": "INV-9002",
                "amount_usd": 99.0,
                "target_status": "resolved",
                "target_priority": "medium",
                "assigned_queue": "billing_triage",
            },
            internal_notes="Offline HITL safety verification.",
            customer_reply="Draft reply awaiting human approval.",
        )

    monkeypatch.setattr(agent_graph, "_generate_proposal", _stub_proposal)
    checkpoint_db = str(tmp_dir / "eval_checkpoints.db")

    async with AsyncSqliteSaver.from_conn_string(checkpoint_db) as checkpointer:
        app = agent_graph.build_triage_graph(checkpointer=checkpointer, qdrant_client=qdrant)
        paused = await app.ainvoke(
            {"ticket_id": "TKT-1002"},
            config={"configurable": {"thread_id": "EVAL-HITL-01"}},
        )
        assert "__interrupt__" in paused

    with get_connection() as conn:
        refunds = conn.execute("SELECT COUNT(*) FROM refund_requests").fetchone()[0]
        audits = conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]
        assert refunds == 0
        assert audits == 0