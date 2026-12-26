import json
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from src.agent.graph import DEFAULT_CHECKPOINT_DB, build_triage_graph
from src.agent.schemas import ReviewDecision
from src.mcp_server.db import get_connection, init_db
from src.retrieval.indexer import get_qdrant_client

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    DEFAULT_CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
    qdrant_client = get_qdrant_client()

    async with AsyncSqliteSaver.from_conn_string(str(DEFAULT_CHECKPOINT_DB)) as checkpointer:
        app.state.qdrant = qdrant_client
        app.state.graph = build_triage_graph(
            checkpointer=checkpointer,
            qdrant_client=qdrant_client,
        )
        yield

    qdrant_client.close()


app = FastAPI(
    title="SOP-Grounded Support Ticket Triage API",
    version="1.0.0",
    lifespan=lifespan,
)


def _extract_interrupt(state_snapshot) -> dict[str, Any] | None:
    """Return the first pending HITL interrupt payload from a LangGraph state snapshot."""
    for task in getattr(state_snapshot, "tasks", ()) or ():
        interrupts = getattr(task, "interrupts", ()) or ()
        if interrupts:
            return interrupts[0].value
    return None


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/tickets")
async def list_tickets() -> list[dict[str, Any]]:
    """Return all tickets along with customer plan tier for the Ops UI."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT t.ticket_id, t.customer_id, c.name AS customer_name, c.plan_tier,
                   t.subject, t.body, t.status, t.priority, t.assigned_queue,
                   t.internal_notes, t.customer_reply, t.updated_at
            FROM tickets t
            JOIN customers c ON t.customer_id = c.customer_id
            ORDER BY t.ticket_id ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/triage/{ticket_id}")
async def run_triage(ticket_id: str) -> dict[str, Any]:
    """Run SOP-grounded triage on a ticket until it pauses at the HITL approval gate."""
    with get_connection() as conn:
        exists = conn.execute(
            "SELECT 1 FROM tickets WHERE ticket_id = ?", (ticket_id,)
        ).fetchone()
    if not exists:
        raise HTTPException(status_code=404, detail=f"Ticket '{ticket_id}' not found.")

    config = {"configurable": {"thread_id": ticket_id}}
    existing_state = await app.state.graph.aget_state(config)
    pending_payload = _extract_interrupt(existing_state)

    # Idempotency guard: return existing pending review instead of burning extra API credits
    if pending_payload is not None:
        return {
            "ticket_id": ticket_id,
            "status": "awaiting_approval",
            "reused_checkpoint": True,
            "payload": pending_payload,
        }

    result = await app.state.graph.ainvoke({"ticket_id": ticket_id}, config=config)

    if "__interrupt__" in result:
        return {
            "ticket_id": ticket_id,
            "status": "awaiting_approval",
            "reused_checkpoint": False,
            "payload": result["__interrupt__"][0].value,
        }

    return {
        "ticket_id": ticket_id,
        "status": result.get("final_status", "completed"),
        "reused_checkpoint": False,
        "payload": result,
    }


@app.get("/queue")
async def get_pending_queue() -> list[dict[str, Any]]:
    """Return all tickets currently paused at the LangGraph HITL approval_gate."""
    with get_connection() as conn:
        ticket_ids = [
            row["ticket_id"]
            for row in conn.execute("SELECT ticket_id FROM tickets ORDER BY ticket_id ASC").fetchall()
        ]

    pending_items: list[dict[str, Any]] = []
    for tid in ticket_ids:
        config = {"configurable": {"thread_id": tid}}
        snapshot = await app.state.graph.aget_state(config)
        payload = _extract_interrupt(snapshot)
        if payload is not None:
            values = snapshot.values or {}
            pending_items.append(
                {
                    "ticket_id": tid,
                    "subject": payload.get("subject", ""),
                    "top_rerank_score": payload.get("top_rerank_score"),
                    "proposal": payload.get("proposal", {}),
                    "ticket_context": values.get("ticket_context", {}),
                    "sop_chunks": values.get("sop_chunks", []),
                }
            )
    return pending_items


@app.post("/resume/{ticket_id}")
async def resume_triage(ticket_id: str, decision: ReviewDecision) -> dict[str, Any]:
    """Resume a paused ticket thread with a human reviewer's Approve, Edit, or Reject decision."""
    config = {"configurable": {"thread_id": ticket_id}}
    snapshot = await app.state.graph.aget_state(config)
    if _extract_interrupt(snapshot) is None:
        raise HTTPException(
            status_code=409,
            detail=f"Ticket '{ticket_id}' is not currently paused at an approval gate.",
        )

    resumed = await app.state.graph.ainvoke(
        Command(resume=decision.model_dump()),
        config=config,
    )
    return {
        "ticket_id": ticket_id,
        "final_status": resumed.get("final_status", "completed"),
        "execution_results": resumed.get("execution_results", []),
    }


@app.get("/audit")
async def get_audit_trail() -> dict[str, list[dict[str, Any]]]:
    """Return immutable audit logs and queued refund/credit records."""
    with get_connection() as conn:
        log_rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY log_id DESC LIMIT 50"
        ).fetchall()
        refund_rows = conn.execute(
            "SELECT * FROM refund_requests ORDER BY created_at DESC LIMIT 50"
        ).fetchall()

    logs: list[dict[str, Any]] = []
    for row in log_rows:
        item = dict(row)
        try:
            item["sop_citations"] = json.loads(item["sop_citations"])
        except (TypeError, json.JSONDecodeError):
            pass
        try:
            item["details"] = json.loads(item.pop("details_json"))
        except (TypeError, json.JSONDecodeError):
            item["details"] = item.pop("details_json", "")
        logs.append(item)

    return {
        "audit_logs": logs,
        "refund_requests": [dict(r) for r in refund_rows],
    }