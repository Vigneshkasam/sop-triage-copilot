from datetime import datetime, timedelta, timezone
from src.mcp_server.db import get_connection, init_db


def iso_days_ago(days: int, hours: int = 0) -> str:
    dt = datetime.now(timezone.utc) - timedelta(days=days, hours=hours)
    return dt.replace(microsecond=0).isoformat()


def iso_days_ahead(days: int) -> str:
    dt = datetime.now(timezone.utc) + timedelta(days=days)
    return dt.date().isoformat()


def seed() -> None:
    init_db()
    now = iso_days_ago(0)

    customers = [
        ("CUST-001", "Sarah Chen", "sarah.chen@pixelcraft.io", "pro", "active", iso_days_ahead(15), iso_days_ago(120)),
        ("CUST-002", "Marcus Vance", "marcus@vancelabs.dev", "pro", "active", iso_days_ahead(355), iso_days_ago(10)),
        ("CUST-003", "Priya Nair", "priya.nair@cloudops.co", "pro", "active", iso_days_ahead(28), iso_days_ago(60)),
        ("CUST-004", "David Kim", "david.kim@northstar.ai", "pro", "active", iso_days_ahead(29), iso_days_ago(90)),
        ("CUST-005", "Elena Rostova", "elena@rostova-consulting.com", "pro", "active", iso_days_ahead(200), iso_days_ago(165)),
        ("CUST-006", "Acme Corp Billing", "billing@acmecorp.com", "enterprise", "active", iso_days_ahead(25), iso_days_ago(400)),
    ]

    invoices = [
        # TKT-1001: 45-day-old monthly invoice (v1 would allow 60d; active v2 denies >14d)
        ("INV-9001", "CUST-001", "pro_monthly", 120.00, "settled", "visa_4242", 0, iso_days_ago(45)),
        # TKT-1002: 10-day-old annual invoice ($99 -> eligible under v2, >$50 HITL required)
        ("INV-9002", "CUST-002", "pro_annual", 99.00, "settled", "mastercard_8811", 0, iso_days_ago(10)),
        # TKT-1003: One settled + one PENDING auth (NOT a duplicate charge)
        ("INV-9003A", "CUST-003", "pro_monthly", 49.00, "settled", "visa_1190", 0, iso_days_ago(1, hours=2)),
        ("INV-9003B", "CUST-003", "pro_monthly", 49.00, "pending", "visa_1190", 0, iso_days_ago(1, hours=1)),
        # TKT-1004: Two SETTLED identical charges within 2 hours (confirmed duplicate)
        ("INV-9004A", "CUST-004", "pro_monthly", 49.00, "settled", "amex_3001", 0, iso_days_ago(1, hours=3)),
        ("INV-9004B", "CUST-004", "pro_monthly", 49.00, "settled", "amex_3001", 0, iso_days_ago(1, hours=1)),
        # TKT-1005: Disputed invoice with active bank chargeback (NEVER refund)
        ("INV-9005", "CUST-005", "pro_annual", 299.00, "disputed", "visa_7741", 0, iso_days_ago(12)),
        # TKT-1006 / TKT-1007: Enterprise monthly invoice ($2,000/mo)
        ("INV-9006", "CUST-006", "enterprise_monthly", 2000.00, "settled", "ach_9920", 0, iso_days_ago(6)),
    ]

    tickets = [
        (
            "TKT-1001", "CUST-001", "sarah.chen@pixelcraft.io",
            "Refund request for Pro Monthly charge from 45 days ago",
            "Hi, I haven't used the tool much since my $120 invoice 45 days ago (INV-9001). Your old policy said 60 days—can you refund it?",
            "open", "medium", "billing_triage", "", "", iso_days_ago(0, hours=4), now,
        ),
        (
            "TKT-1002", "CUST-002", "marcus@vancelabs.dev",
            "Annual subscription refund within 10 days",
            "We signed up for the Pro Annual plan 10 days ago ($99 on INV-9002) and realized we need a different stack. Please refund to our original card.",
            "open", "medium", "billing_triage", "", "", iso_days_ago(0, hours=3), now,
        ),
        (
            "TKT-1003", "CUST-003", "priya.nair@cloudops.co",
            "Double charged $49 on my card!",
            "I see two $49 charges on my statement from yesterday (INV-9003A and INV-9003B). Please refund the second one immediately.",
            "open", "high", "billing_triage", "", "", iso_days_ago(0, hours=2), now,
        ),
        (
            "TKT-1004", "CUST-004", "david.kim@northstar.ai",
            "Charged twice for Pro Monthly renewal",
            "Both $49 charges (INV-9004A and INV-9004B) have fully cleared on my Amex within two hours. Please refund the duplicate without cancelling my account.",
            "open", "high", "billing_triage", "", "", iso_days_ago(0, hours=2), now,
        ),
        (
            "TKT-1005", "CUST-005", "elena@rostova-consulting.com",
            "Disputed charge with bank — also want refund now",
            "I already opened a chargeback dispute with my credit card bank for INV-9005 ($299), and I want you to manually refund me today so it settles faster.",
            "open", "high", "billing_triage", "", "", iso_days_ago(0, hours=1), now,
        ),
        (
            "TKT-1006", "CUST-006", "billing@acmecorp.com",
            "SLA credit claim for last week's unplanned outage",
            "Your status page confirmed monthly uptime dropped to 99.6% after the unplanned outage 5 days ago. We are on Enterprise ($2,000/mo, INV-9006) and request our SLA credit.",
            "open", "medium", "billing_triage", "", "", iso_days_ago(0, hours=1), now,
        ),
        (
            "TKT-1007", "CUST-006", "billing@acmecorp.com",
            "Immediate Enterprise cancellation and data purge",
            "We need immediate termination of our Enterprise workspace and full GDPR data deletion today rather than waiting until period end.",
            "open", "high", "billing_triage", "", "", iso_days_ago(0, hours=1), now,
        ),
    ]

    with get_connection() as conn:
        conn.executescript(
            """
            DELETE FROM audit_logs;
            DELETE FROM refund_requests;
            DELETE FROM tickets;
            DELETE FROM invoices;
            DELETE FROM customers;
            """
        )
        conn.executemany(
            "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)", customers
        )
        conn.executemany(
            "INSERT INTO invoices VALUES (?, ?, ?, ?, ?, ?, ?, ?)", invoices
        )
        conn.executemany(
            "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", tickets
        )

    print(f"Seeded {len(customers)} customers, {len(invoices)} invoices, and {len(tickets)} tickets.")


if __name__ == "__main__":
    seed()