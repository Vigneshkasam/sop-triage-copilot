import json
import os
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from openai import OpenAI
from qdrant_client import QdrantClient

from src.agent.mcp_client import call_mcp_tool
from src.agent.schemas import ReviewDecision, TriageProposal
from src.retrieval.indexer import get_qdrant_client
from src.retrieval.searcher import hybrid_search_sops

load_dotenv()

MIN_RERANK_SCORE = -2.0
DEFAULT_CHECKPOINT_DB = Path(__file__).resolve().parents[2] / "data" / "checkpoints.db"


class TriageState(TypedDict, total=False):
    ticket_id: str
    ticket_context: dict[str, Any]
    sop_chunks: list[dict[str, Any]]
    top_rerank_score: float
    proposal: dict[str, Any]
    review_decision: dict[str, Any]
    execution_results: list[dict[str, Any]]
    final_status: str


def _get_llm_client() -> tuple[OpenAI, str]:
    """Support OpenAI by default, or Gemini via OpenAI-compatible endpoint."""
    if os.getenv("OPENAI_API_KEY"):
        return OpenAI(), os.getenv("LLM_MODEL", "gpt-4o-mini")
    if os.getenv("GEMINI_API_KEY"):
        return (
            OpenAI(
                api_key=os.getenv("GEMINI_API_KEY"),
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            ),
            os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        )
    raise RuntimeError("Set OPENAI_API_KEY or GEMINI_API_KEY in your .env file.")


def _generate_proposal(
    ticket_context: dict[str, Any],
    sop_chunks: list[dict[str, Any]],
) -> TriageProposal:
    """Generate a structured TriageProposal grounded strictly in active SOP chunks."""
    client, model_name = _get_llm_client()

    sop_context = "\n\n".join(
        f"[{c['doc_id']} v{c['version']} | {c['section_path']}]\n{c['raw_text']}"
        for c in sop_chunks
    )

    system_prompt = (
        "You are a strict SaaS Billing Operations Triage Copilot. "
        "Base your triage decision ONLY on the active SOP excerpts and ticket/invoice data provided. "
        "Never issue a manual refund for pending authorizations or disputed/chargeback invoices. "
        "For chargebacks, always choose action_type='freeze_and_escalate', target_priority='urgent', "
        "target_status='escalated', and assigned_queue='finance_risk'. "
        "Cite exact SOP doc_id, version, and section_path values."
    )

    user_prompt = (
        f"### Ticket & Account Context\n{json.dumps(ticket_context, indent=2)}\n\n"
        f"### Active SOP Clauses\n{sop_context}"
    )

    completion = client.beta.chat.completions.parse(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=TriageProposal,
    )
    return completion.choices[0].message.parsed


def build_triage_graph(checkpointer, qdrant_client: QdrantClient | None = None):
    """Compile the LangGraph triage state machine with a persistent checkpointer."""

    async def fetch_context(state: TriageState) -> dict[str, Any]:
        res = await call_mcp_tool("get_ticket_context", {"ticket_id": state["ticket_id"]})
        if res["is_error"]:
            raise ValueError(f"Failed to load ticket context: {res['error']}")
        return {"ticket_context": res["data"]}

    async def retrieve_sops(state: TriageState) -> dict[str, Any]:
        ticket = state["ticket_context"]["ticket"]
        query = f"{ticket['subject']}\n{ticket['body']}"

        owns_client = qdrant_client is None
        client = qdrant_client or get_qdrant_client()
        try:
            chunks = hybrid_search_sops(
                client=client,
                query=query,
                top_k=4,
                only_active=True,
            )
        finally:
            if owns_client:
                client.close()

        top_score = chunks[0]["rerank_score"] if chunks else -99.0
        return {"sop_chunks": chunks, "top_rerank_score": top_score}

    async def draft_proposal(state: TriageState) -> dict[str, Any]:
        chunks = state.get("sop_chunks", [])
        top_score = state.get("top_rerank_score", -99.0)

        # Guardrail: skip LLM call if no relevant active SOP clause was retrieved
        if not chunks or top_score < MIN_RERANK_SCORE:
            fallback = TriageProposal(
                has_sufficient_sop_evidence=False,
                reasoning="No active SOP clause met the minimum relevance threshold.",
                sop_citations=[],
                proposed_action={
                    "action_type": "escalate_only",
                    "invoice_id": None,
                    "amount_usd": None,
                    "target_status": "escalated",
                    "target_priority": "high",
                    "assigned_queue": "senior_billing_ops",
                },
                internal_notes="Automated retrieval guardrail triggered; manual SOP review required.",
                customer_reply=(
                    "Thank you for reaching out. Your request has been escalated to our "
                    "Senior Billing team for manual review."
                ),
            )
            return {"proposal": fallback.model_dump()}

        proposal = _generate_proposal(state["ticket_context"], chunks)
        return {"proposal": proposal.model_dump()}

    async def approval_gate(state: TriageState) -> dict[str, Any]:
        """Side-effect-free HITL gate: pauses execution until a human reviewer responds."""
        ticket = state["ticket_context"]["ticket"]
        payload = {
            "ticket_id": state["ticket_id"],
            "subject": ticket["subject"],
            "proposal": state["proposal"],
            "top_rerank_score": state.get("top_rerank_score"),
            "instructions": "Resume with ReviewDecision JSON (approve, edit, or reject).",
        }
        raw_decision = interrupt(payload)
        validated = ReviewDecision.model_validate(raw_decision)
        return {"review_decision": validated.model_dump()}

    def route_after_review(state: TriageState) -> str:
        if state["review_decision"]["decision"] == "reject":
            return "log_rejection"
        return "execute_action"

    async def execute_action(state: TriageState) -> dict[str, Any]:
        """Executes approved mutating MCP tools and records an immutable audit trail."""
        proposal = state["proposal"]
        action = proposal["proposed_action"]
        review = state["review_decision"]
        ticket_id = state["ticket_id"]
        customer_id = state["ticket_context"]["customer"]["customer_id"]

        final_reply = review.get("edited_customer_reply") or proposal["customer_reply"]
        final_amount = (
            review["edited_amount_usd"]
            if review.get("edited_amount_usd") is not None
            else action.get("amount_usd")
        )
        sop_tags = [f"{c['doc_id']} v{c['version']}" for c in proposal.get("sop_citations", [])]
        primary_sop = sop_tags[0] if sop_tags else "manual_review"

        results: list[dict[str, Any]] = []

        if action["action_type"] in ("cash_refund", "invoice_credit") and action.get("invoice_id"):
            res = await call_mcp_tool(
                "issue_refund_or_credit",
                {
                    "ticket_id": ticket_id,
                    "invoice_id": action["invoice_id"],
                    "amount_usd": float(final_amount),
                    "refund_type": action["action_type"],
                    "approver_id": review["reviewer_id"],
                    "sop_version": primary_sop,
                },
            )
            results.append(res)

        if action["action_type"] == "freeze_and_escalate":
            res = await call_mcp_tool(
                "freeze_account_billing",
                {
                    "customer_id": customer_id,
                    "ticket_id": ticket_id,
                    "reason": proposal["reasoning"],
                    "approver_id": review["reviewer_id"],
                },
            )
            results.append(res)

        update_res = await call_mcp_tool(
            "update_ticket",
            {
                "ticket_id": ticket_id,
                "status": action["target_status"],
                "priority": action["target_priority"],
                "assigned_queue": action["assigned_queue"],
                "internal_notes": (
                    f"{proposal['internal_notes']}\n"
                    f"[Reviewer: {review['reviewer_id']} | Decision: {review['decision']}] "
                    f"{review.get('reviewer_notes', '')}"
                ).strip(),
                "customer_reply": final_reply,
            },
        )
        results.append(update_res)

        audit_res = await call_mcp_tool(
            "record_audit_log",
            {
                "ticket_id": ticket_id,
                "action": f"approved_{action['action_type']}",
                "actor": review["reviewer_id"],
                "sop_citations": sop_tags,
                "details": {
                    "decision": review["decision"],
                    "proposed_action": action,
                    "final_amount_usd": final_amount,
                    "tool_results": results,
                },
            },
        )
        results.append(audit_res)
        return {"execution_results": results, "final_status": "executed"}

    async def log_rejection(state: TriageState) -> dict[str, Any]:
        """Records rejected proposals without mutating billing or sending customer replies."""
        proposal = state["proposal"]
        review = state["review_decision"]
        sop_tags = [f"{c['doc_id']} v{c['version']}" for c in proposal.get("sop_citations", [])]

        audit_res = await call_mcp_tool(
            "record_audit_log",
            {
                "ticket_id": state["ticket_id"],
                "action": "proposal_rejected",
                "actor": review["reviewer_id"],
                "sop_citations": sop_tags,
                "details": {
                    "reviewer_notes": review.get("reviewer_notes", ""),
                    "rejected_action": proposal["proposed_action"],
                },
            },
        )
        return {"execution_results": [audit_res], "final_status": "rejected"}

    builder = StateGraph(TriageState)
    builder.add_node("fetch_context", fetch_context)
    builder.add_node("retrieve_sops", retrieve_sops)
    builder.add_node("draft_proposal", draft_proposal)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("execute_action", execute_action)
    builder.add_node("log_rejection", log_rejection)

    builder.add_edge(START, "fetch_context")
    builder.add_edge("fetch_context", "retrieve_sops")
    builder.add_edge("retrieve_sops", "draft_proposal")
    builder.add_edge("draft_proposal", "approval_gate")
    builder.add_conditional_edges(
        "approval_gate",
        route_after_review,
        {"execute_action": "execute_action", "log_rejection": "log_rejection"},
    )
    builder.add_edge("execute_action", END)
    builder.add_edge("log_rejection", END)

    return builder.compile(checkpointer=checkpointer)