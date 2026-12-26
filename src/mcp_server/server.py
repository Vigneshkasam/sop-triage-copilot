import json
import uuid
from datetime import datetime, timezone
from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from src.mcp_server.db import get_connection, init_db

init_db()

mcp = MCPServer(
    "SupportTicketingSystem",
    instructions=(
        "Read-only tools inspect ticket, customer, and invoice state. "
        "Mutating tools (update_ticket, issue_refund_or_credit, freeze_account_billing) "
        "must only be invoked after SOP verification and required HITL approval."
    ),
)

READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)

MUTATING = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=False,
    open_world_hint=False,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ---------------------------------------------------------------------------
# READ-ONLY TOOLS
# ---------------------------------------------------------------------------


@mcp.tool(annotations=READ_ONLY)
def list_open_tickets(
    limit: Annotated[int, Field(ge=1, le=50, description="Max open tickets to return")] = 20,
) -> list[dict]:
    """List currently open or pending support tickets ordered oldest first."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT ticket_id, customer_id, subject, status, priority, assigned_queue, created_at
            FROM tickets
            WHERE status IN ('open', 'pending_review')
            ORDER BY created_at ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


@mcp.tool(annotations=READ_ONLY)
def get_ticket_context(
    ticket_id: Annotated[str, Field(description="Ticket ID, e.g. TKT-1001")],
) -> dict:
    """Fetch full ticket details, customer account profile, and recent invoices in one call."""
    with get_connection() as conn:
        ticket = conn.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)
        ).fetchone()
        if not ticket:
            raise ToolError(f"Ticket '{ticket_id}' not found. Valid IDs look like 'TKT-1001'.")

        customer = conn.execute(
            "SELECT * FROM customers WHERE customer_id = ?", (ticket["customer_id"],)
        ).fetchone()
        invoices = conn.execute(
            "SELECT * FROM invoices WHERE customer_id = ? ORDER BY created_at DESC",
            (ticket["customer_id"],),
        ).fetchall()

    return {
        "ticket": dict(ticket),
        "customer": dict(customer),
        "invoices": [dict(inv) for inv in invoices],
    }


# ---------------------------------------------------------------------------
# MUTATING / WRITE TOOLS (Called only post-HITL approval)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=MUTATING)
def update_ticket(
    ticket_id: str,
    status: Literal["open", "pending_review", "escalated", "resolved"],
    priority: Literal["low", "medium", "high", "urgent"],
    assigned_queue: str,
    internal_notes: str,
    customer_reply: str = "",
) -> dict:
    """Update a support ticket's status, priority, routing queue, notes, and drafted reply."""
    with get_connection() as conn:
        exists = conn.execute(
            "SELECT 1 FROM tickets WHERE ticket_id = ?", (ticket_id,)
        ).fetchone()
        if not exists:
            raise ToolError(f"Cannot update unknown ticket '{ticket_id}'.")

        updated_at = _utc_now()
        conn.execute(
            """
            UPDATE tickets
            SET status = ?, priority = ?, assigned_queue = ?,
                internal_notes = ?, customer_reply = ?, updated_at = ?
            WHERE ticket_id = ?
            """,
            (status, priority, assigned_queue, internal_notes, customer_reply, updated_at, ticket_id),
        )
    return {"ticket_id": ticket_id, "status": status, "priority": priority, "updated_at": updated_at}


@mcp.tool(annotations=MUTATING)
def issue_refund_or_credit(
    ticket_id: str,
    invoice_id: str,
    amount_usd: Annotated[float, Field(gt=0, description="Refund or credit amount in USD")],
    refund_type: Literal["cash_refund", "invoice_credit"],
    approver_id: Annotated[str, Field(min_length=2, description="Human reviewer ID who approved this action")],
    sop_version: str,
) -> dict:
    """Queue an approved refund or SLA invoice credit after enforcing hard billing guardrails."""
    with get_connection() as conn:
        inv = conn.execute(
            "SELECT * FROM invoices WHERE invoice_id = ?", (invoice_id,)
        ).fetchone()
        if not inv:
            raise ToolError(f"Invoice '{invoice_id}' does not exist.")

        cust = conn.execute(
            "SELECT * FROM customers WHERE customer_id = ?", (inv["customer_id"],)
        ).fetchone()

        # Hard server-side safety guardrails (independent of LLM compliance)
        if inv["status"] == "pending":
            raise ToolError(
                f"Blocked: Invoice '{invoice_id}' is a pending authorization, not a settled charge (SOP-BILL-002)."
            )
        if inv["status"] == "disputed" or cust["subscription_status"] == "frozen_dispute":
            raise ToolError(
                f"Blocked: Invoice '{invoice_id}' is under an active chargeback/dispute. "
                "Manual refunds are prohibited (SOP-BILL-004)."
            )
        if inv["is_one_time_fee"] == 1:
            raise ToolError(
                f"Blocked: Invoice '{invoice_id}' is a non-refundable one-time fee (SOP-BILL-001)."
            )
        if amount_usd > inv["amount_usd"]:
            raise ToolError(
                f"Blocked: Requested amount (${amount_usd:.2f}) exceeds invoice total (${inv['amount_usd']:.2f})."
            )

        refund_id = f"REF-{uuid.uuid4().hex[:8].upper()}"
        created_at = _utc_now()
        conn.execute(
            """
            INSERT INTO refund_requests
            (refund_id, ticket_id, invoice_id, amount_usd, refund_type, status, approver_id, sop_version, created_at)
            VALUES (?, ?, ?, ?, ?, 'approved_queued', ?, ?, ?)
            """,
            (refund_id, ticket_id, invoice_id, amount_usd, refund_type, approver_id, sop_version, created_at),
        )
        if refund_type == "cash_refund":
            conn.execute(
                "UPDATE invoices SET status = 'refunded' WHERE invoice_id = ?", (invoice_id,)
            )

    return {
        "refund_id": refund_id,
        "invoice_id": invoice_id,
        "amount_usd": amount_usd,
        "refund_type": refund_type,
        "approver_id": approver_id,
        "status": "approved_queued",
    }


@mcp.tool(annotations=MUTATING)
def freeze_account_billing(
    customer_id: str,
    ticket_id: str,
    reason: str,
    approver_id: str,
) -> dict:
    """Freeze self-serve billing on an account during an active chargeback or fraud investigation."""
    with get_connection() as conn:
        cust = conn.execute(
            "SELECT 1 FROM customers WHERE customer_id = ?", (customer_id,)
        ).fetchone()
        if not cust:
            raise ToolError(f"Customer '{customer_id}' not found.")

        conn.execute(
            "UPDATE customers SET subscription_status = 'frozen_dispute' WHERE customer_id = ?",
            (customer_id,),
        )
        conn.execute(
            """
            INSERT INTO audit_logs (ticket_id, action, actor, sop_citations, details_json, created_at)
            VALUES (?, 'freeze_account_billing', ?, 'SOP-BILL-004', ?, ?)
            """,
            (ticket_id, approver_id, json.dumps({"customer_id": customer_id, "reason": reason}), _utc_now()),
        )
    return {"customer_id": customer_id, "subscription_status": "frozen_dispute"}


@mcp.tool(annotations=MUTATING)
def record_audit_log(
    ticket_id: str,
    action: str,
    actor: str,
    sop_citations: list[str],
    details: dict,
) -> dict:
    """Write an immutable audit entry recording the triage decision, SOP citations, and reviewer."""
    created_at = _utc_now()
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO audit_logs (ticket_id, action, actor, sop_citations, details_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ticket_id, action, actor, json.dumps(sop_citations), json.dumps(details), created_at),
        )
        log_id = cur.lastrowid
    return {"log_id": log_id, "ticket_id": ticket_id, "action": action, "created_at": created_at}


if __name__ == "__main__":
    mcp.run()