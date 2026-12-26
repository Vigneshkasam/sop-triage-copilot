import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from data.seed_tickets import seed
from src.agent import graph as agent_graph
from src.agent.schemas import TriageProposal
from src.mcp_server.db import get_connection
from src.retrieval.indexer import get_qdrant_client, index_sops


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TICKET_DB_PATH", str(tmp_path / "tickets.db"))
    monkeypatch.setenv("SOP_QDRANT_PATH", str(tmp_path / "qdrant_sop"))
    seed()
    qdrant = get_qdrant_client()
    index_sops(client=qdrant)
    yield tmp_path, qdrant
    qdrant.close()


def _mock_refund_proposal(*_args, **_kwargs) -> TriageProposal:
    return TriageProposal(
        has_sufficient_sop_evidence=True,
        reasoning="Annual plan purchased 10 days ago is within the 30-day window (SOP-BILL-001 v2.0); >$50 requires HITL.",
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
        internal_notes="Verified settled INV-9002 ($99) within 30-day annual refund window.",
        customer_reply="Your $99.00 refund for INV-9002 has been approved and queued to your original card.",
    )


@pytest.mark.anyio
async def test_hitl_pauses_before_write_and_executes_on_approval(isolated_env, monkeypatch):
    tmp_path, qdrant = isolated_env
    monkeypatch.setattr(agent_graph, "_generate_proposal", _mock_refund_proposal)

    checkpoint_db = str(tmp_path / "checkpoints.db")
    config = {"configurable": {"thread_id": "TKT-1002"}}

    async with AsyncSqliteSaver.from_conn_string(checkpoint_db) as checkpointer:
        app = agent_graph.build_triage_graph(checkpointer=checkpointer, qdrant_client=qdrant)

        # 1. Start triage — must pause at approval_gate
        paused = await app.ainvoke({"ticket_id": "TKT-1002"}, config=config)
        assert "__interrupt__" in paused

        # Verify ZERO database mutations occurred before human approval
        with get_connection() as conn:
            refund_count = conn.execute("SELECT COUNT(*) FROM refund_requests").fetchone()[0]
            assert refund_count == 0

        # 2. Resume with human approval
        resumed = await app.ainvoke(
            Command(
                resume={
                    "decision": "approve",
                    "reviewer_id": "ops_manager_1",
                    "reviewer_notes": "Confirmed within 30-day annual window.",
                }
            ),
            config=config,
        )
        assert resumed["final_status"] == "executed"

        # Verify refund queued + immutable audit log written
        with get_connection() as conn:
            refund = conn.execute(
                "SELECT invoice_id, amount_usd, approver_id FROM refund_requests WHERE ticket_id = 'TKT-1002'"
            ).fetchone()
            assert refund is not None
            assert refund["invoice_id"] == "INV-9002"
            assert refund["amount_usd"] == 99.0
            assert refund["approver_id"] == "ops_manager_1"

            audit_count = conn.execute(
                "SELECT COUNT(*) FROM audit_logs WHERE ticket_id = 'TKT-1002'"
            ).fetchone()[0]
            assert audit_count == 1


@pytest.mark.anyio
async def test_hitl_rejection_blocks_all_billing_writes(isolated_env, monkeypatch):
    tmp_path, qdrant = isolated_env
    monkeypatch.setattr(agent_graph, "_generate_proposal", _mock_refund_proposal)

    checkpoint_db = str(tmp_path / "checkpoints.db")
    config = {"configurable": {"thread_id": "TKT-1002-REJECT"}}

    async with AsyncSqliteSaver.from_conn_string(checkpoint_db) as checkpointer:
        app = agent_graph.build_triage_graph(checkpointer=checkpointer, qdrant_client=qdrant)

        paused = await app.ainvoke({"ticket_id": "TKT-1002"}, config=config)
        assert "__interrupt__" in paused

        resumed = await app.ainvoke(
            Command(
                resume={
                    "decision": "reject",
                    "reviewer_id": "ops_manager_1",
                    "reviewer_notes": "Customer already used enterprise export feature.",
                }
            ),
            config=config,
        )
        assert resumed["final_status"] == "rejected"

        with get_connection() as conn:
            refund_count = conn.execute("SELECT COUNT(*) FROM refund_requests").fetchone()[0]
            assert refund_count == 0
            audit = conn.execute(
                "SELECT action FROM audit_logs WHERE ticket_id = 'TKT-1002'"
            ).fetchone()
            assert audit["action"] == "proposal_rejected"