from typing import Literal
from pydantic import BaseModel, Field


class SOPCitation(BaseModel):
    doc_id: str = Field(description="SOP identifier, e.g. SOP-BILL-001")
    version: str = Field(description="Active SOP version, e.g. 2.0")
    section_path: str = Field(description="Exact section heading retrieved from Qdrant")


class ProposedAction(BaseModel):
    action_type: Literal[
        "reply_only",
        "cash_refund",
        "invoice_credit",
        "freeze_and_escalate",
        "escalate_only",
    ]
    invoice_id: str | None = Field(
        default=None,
        description="Target invoice ID when proposing a refund or invoice credit",
    )
    amount_usd: float | None = Field(
        default=None,
        description="Dollar amount for cash_refund or invoice_credit",
    )
    target_status: Literal["open", "pending_review", "escalated", "resolved"]
    target_priority: Literal["low", "medium", "high", "urgent"]
    assigned_queue: str = Field(
        description="Target ops queue, e.g. billing_triage, senior_billing_ops, finance_risk"
    )


class TriageProposal(BaseModel):
    has_sufficient_sop_evidence: bool
    reasoning: str = Field(
        description="Concise step-by-step justification grounded in ticket facts and active SOPs"
    )
    sop_citations: list[SOPCitation]
    proposed_action: ProposedAction
    internal_notes: str = Field(
        description="Internal audit summary and evidence notes for the ops team"
    )
    customer_reply: str = Field(
        description="Polite, policy-accurate response drafted for the customer"
    )


class ReviewDecision(BaseModel):
    decision: Literal["approve", "edit", "reject"]
    reviewer_id: str = Field(min_length=2, description="Ops reviewer username or ID")
    reviewer_notes: str = ""
    edited_customer_reply: str | None = None
    edited_amount_usd: float | None = None