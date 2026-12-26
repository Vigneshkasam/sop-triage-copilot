---
doc_id: SOP-BILL-001
title: Subscription Refund Policy
version: "2.0"
is_active: true
effective_date: "2026-01-01"
category: refunds
owner: Billing Operations
---

# SOP-BILL-001: Subscription Refund Policy (v2.0)

## 1. Scope & Eligibility Windows
- **Monthly Plans:** Eligible for a full refund within **14 calendar days** of the initial purchase only. Recurring monthly renewals are non-refundable unless caused by a verified billing error.
- **Annual Plans:** Eligible for a full refund within **30 calendar days** of purchase or annual renewal.
- **Non-Refundable Items:** One-time onboarding/setup fees, consumed API overage credits, and custom integration retainers are strictly non-refundable.

## 2. Mandatory Verification Steps
Before proposing any refund, the agent must verify:
1. Account ownership matches the requester email on file.
2. Transaction status is `settled` (never refund `pending` authorizations).
3. Refund destination strictly matches the **original payment method** used on the invoice.

## 3. Approval Authority & HITL Rules
- **Up to $50.00 (Within Policy):** Eligible for standard queue processing; still requires reviewer sign-off before write-back if external customer reply is included.
- **Above $50.00 OR Outside Policy Window:** Mandatory **Human-in-the-Loop (HITL)** Manager approval before executing `issue_refund_request`.
- **Reconciliation:** Every approved refund must be logged with `invoice_id`, `amount`, `approver_id`, and `sop_version` in the audit log.