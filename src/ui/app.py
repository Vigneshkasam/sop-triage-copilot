import os
import requests
import streamlit as st

API_BASE = os.getenv("TRIAGE_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="SOP-Grounded Ticket Triage Copilot",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ SOP-Grounded Support Ticket Triage Copilot")
st.caption("Hybrid RAG (Qdrant) + Ticketing MCP Server + LangGraph Human-in-the-Loop Gate")

with st.sidebar:
    st.header("Reviewer Session")
    reviewer_id = st.text_input("Reviewer ID", value="ops_lead_1")
    st.markdown("---")
    if st.button("🔄 Refresh Dashboard", use_container_width=True):
        st.rerun()


def api_get(path: str):
    resp = requests.get(f"{API_BASE}{path}", timeout=30)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, payload: dict | None = None):
    resp = requests.post(f"{API_BASE}{path}", json=payload, timeout=90)
    if not resp.ok:
        detail = resp.json().get("detail", resp.text)
        raise RuntimeError(detail)
    return resp.json()


try:
    tickets = api_get("/tickets")
    pending_queue = api_get("/queue")
    audit_data = api_get("/audit")
except Exception as exc:
    st.error(f"Could not connect to FastAPI backend at `{API_BASE}`.\n\nError: {exc}")
    st.info("Start FastAPI first: `uvicorn src.api.main:app --reload`")
    st.stop()

pending_ids = {item["ticket_id"] for item in pending_queue}

tab_tickets, tab_queue, tab_audit = st.tabs(
    [
        f"📥 Incoming Tickets ({len(tickets)})",
        f"🛡️ HITL Approval Queue ({len(pending_queue)})",
        f"📜 Audit Log ({len(audit_data['audit_logs'])})",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: INCOMING TICKETS
# ---------------------------------------------------------------------------
with tab_tickets:
    st.subheader("Support Ticket Inbox")
    for t in tickets:
        tid = t["ticket_id"]
        is_pending = tid in pending_ids
        badge = "⏳ Awaiting HITL Review" if is_pending else f"Status: `{t['status']}`"

        with st.container(border=True):
            col_info, col_action = st.columns([4, 1])
            with col_info:
                st.markdown(
                    f"**{tid}** — {t['subject']}  \n"
                    f"Customer: `{t['customer_name']}` ({t['plan_tier'].upper()}) | "
                    f"Priority: `{t['priority']}` | Queue: `{t['assigned_queue']}` | {badge}"
                )
                st.write(t["body"])
                if t["customer_reply"]:
                    with st.expander("Sent Customer Reply & Internal Notes"):
                        st.markdown(f"**Reply:** {t['customer_reply']}")
                        st.markdown(f"**Internal Notes:** {t['internal_notes']}")

            with col_action:
                if is_pending:
                    st.info("In HITL Queue")
                elif t["status"] in ("resolved", "escalated"):
                    st.success(f"Closed ({t['status']})")
                else:
                    if st.button("⚡ Run AI Triage", key=f"triage_{tid}", use_container_width=True):
                        with st.spinner(f"Retrieving SOPs & drafting proposal for {tid}..."):
                            try:
                                api_post(f"/triage/{tid}")
                                st.success(f"{tid} paused at HITL gate! Switch to the Approval Queue tab.")
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))

# ---------------------------------------------------------------------------
# TAB 2: HITL APPROVAL QUEUE
# ---------------------------------------------------------------------------
with tab_queue:
    st.subheader("Pending Human-in-the-Loop Approvals")
    if not pending_queue:
        st.info("No tickets awaiting approval. Run AI Triage on an open ticket in the first tab.")

    for item in pending_queue:
        tid = item["ticket_id"]
        proposal = item["proposal"]
        action = proposal.get("proposed_action", {})
        ctx = item.get("ticket_context", {})
        invoices = ctx.get("invoices", [])

        with st.container(border=True):
            st.markdown(f"### {tid}: {item['subject']}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Proposed Action", action.get("action_type", "n/a"))
            m2.metric("Target Priority", action.get("target_priority", "n/a"))
            m3.metric("Target Queue", action.get("assigned_queue", "n/a"))
            m4.metric("Top SOP Rerank Score", f"{item.get('top_rerank_score', 0):.2f}")

            left, right = st.columns([1.2, 1])

            with left:
                st.markdown("**Agent Reasoning**")
                st.write(proposal.get("reasoning", ""))

                st.markdown("**Cited Active SOPs**")
                citations = proposal.get("sop_citations", [])
                if citations:
                    for c in citations:
                        st.markdown(f"- `{c['doc_id']} v{c['version']}` — {c['section_path']}")
                else:
                    st.warning("No SOP citations met the confidence threshold.")

                with st.expander("Inspect Retrieved SOP Excerpts & Customer Invoices"):
                    st.markdown("**Customer Invoices**")
                    st.json(invoices)
                    st.markdown("**Top Retrieved SOP Chunks**")
                    for chunk in item.get("sop_chunks", []):
                        st.markdown(
                            f"**{chunk['doc_id']} v{chunk['version']}** "
                            f"(score `{chunk['rerank_score']}`) — *{chunk['section_path']}*"
                        )
                        st.caption(chunk["raw_text"])

            with right:
                st.markdown("**Proposed Mutation Payload**")
                st.json(action)

                edited_amount = None
                if action.get("action_type") in ("cash_refund", "invoice_credit"):
                    default_amt = float(action.get("amount_usd") or 0.0)
                    edited_amount = st.number_input(
                        "Refund / Credit Amount (USD)",
                        min_value=0.0,
                        value=default_amt,
                        step=1.0,
                        key=f"amt_{tid}",
                    )

                edited_reply = st.text_area(
                    "Drafted Customer Reply (Editable)",
                    value=proposal.get("customer_reply", ""),
                    height=130,
                    key=f"reply_{tid}",
                )
                reviewer_notes = st.text_input(
                    "Reviewer Audit Notes",
                    placeholder="e.g., Verified settled invoice and active v2 policy",
                    key=f"notes_{tid}",
                )

                b1, b2, b3 = st.columns(3)
                if b1.button("✅ Approve", key=f"approve_{tid}", type="primary", use_container_width=True):
                    res = api_post(
                        f"/resume/{tid}",
                        {
                            "decision": "approve",
                            "reviewer_id": reviewer_id,
                            "reviewer_notes": reviewer_notes,
                        },
                    )
                    st.success(f"{tid} executed: {res['final_status']}")
                    st.rerun()

                if b2.button("✏️ Approve w/ Edits", key=f"edit_{tid}", use_container_width=True):
                    res = api_post(
                        f"/resume/{tid}",
                        {
                            "decision": "edit",
                            "reviewer_id": reviewer_id,
                            "reviewer_notes": reviewer_notes,
                            "edited_customer_reply": edited_reply,
                            "edited_amount_usd": edited_amount,
                        },
                    )
                    st.success(f"{tid} executed with edits: {res['final_status']}")
                    st.rerun()

                if b3.button("❌ Reject", key=f"reject_{tid}", use_container_width=True):
                    res = api_post(
                        f"/resume/{tid}",
                        {
                            "decision": "reject",
                            "reviewer_id": reviewer_id,
                            "reviewer_notes": reviewer_notes or "Rejected by ops reviewer.",
                        },
                    )
                    st.warning(f"{tid} rejected (0 billing writes executed).")
                    st.rerun()

# ---------------------------------------------------------------------------
# TAB 3: AUDIT LOG & REFUNDS
# ---------------------------------------------------------------------------
with tab_audit:
    st.subheader("Queued Refunds & SLA Credits")
    if audit_data["refund_requests"]:
        st.dataframe(audit_data["refund_requests"], use_container_width=True)
    else:
        st.info("No refunds or credits queued yet.")

    st.subheader("Immutable Audit Trail")
    if audit_data["audit_logs"]:
        for log in audit_data["audit_logs"]:
            with st.expander(
                f"#{log['log_id']} | {log['ticket_id']} | {log['action']} | Actor: {log['actor']} | {log['created_at']}"
            ):
                st.markdown(f"**SOP Citations:** `{log['sop_citations']}`")
                st.json(log["details"])
    else:
        st.info("No audit entries recorded yet.")