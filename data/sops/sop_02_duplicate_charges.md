---
doc_id: SOP-BILL-002
title: Duplicate Charge Verification & Resolution
version: "1.0"
is_active: true
effective_date: "2026-01-01"
category: billing_errors
owner: Billing Operations
---

# SOP-BILL-002: Duplicate Charge Verification & Resolution

## 1. Pending Authorization vs. Settled Duplicate
- **Pending Authorization:** Two identical line items where one status is `pending` and one is `settled` are temporary bank holds, not duplicate charges. Do **not** issue a refund; inform the customer the hold drops automatically within 3–5 business days.
- **Confirmed Duplicate Charge:** Two or more `settled` transactions for the exact same `plan_id` and dollar amount posted within a **24-hour window** on the same account.

## 2. Resolution Procedure
1. Verify both transaction IDs in customer billing history.
2. Retain the earliest settled invoice and mark the duplicate invoice for a **100% full refund** to the original payment method.
3. Keep the customer's active subscription untouched—do not cancel or pause service.

## 3. Approval Authority & HITL Rules
- Verified duplicate refunds up to **$200.00** require standard ops reviewer approval.
- Duplicate claims exceeding **$200.00**, or cases where transaction amounts differ, must be escalated to **Senior Billing Ops** with `priority: high`.