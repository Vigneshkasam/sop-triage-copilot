---
doc_id: SOP-BILL-005
title: Subscription Cancellation & Data Retention
version: "1.0"
is_active: true
effective_date: "2026-01-01"
category: cancellations
owner: Billing Operations
---

# SOP-BILL-005: Subscription Cancellation & Data Retention

## 1. Cancellation vs. Refund Separation
- Cancelling a subscription stops future automatic renewals; it does **not** automatically trigger a refund for the current billing period. Any refund request must be evaluated separately under `SOP-BILL-001`.

## 2. Standard End-of-Cycle Cancellation
- Default action for Monthly and Annual plans is setting `cancel_at_period_end = true`.
- The customer retains full workspace access until `current_period_end`, after which the account downgrades to read-only.
- No partial-month or unused-day cash refunds are issued for mid-cycle cancellations.

## 3. Immediate Termination & Data Purge
- Requests for **immediate workspace deletion** (GDPR/CCPA or security purge) require verified account-owner authorization.
- **Enterprise accounts** requesting immediate cancellation or early contract termination must route through a mandatory HITL approval gate with the assigned Account Manager.
- Standard cancelled accounts retain workspace data for **30 calendar days** post-expiration before permanent deletion.