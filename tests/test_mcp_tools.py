import sys
from pathlib import Path
import importlib

import pytest
from mcp import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

seed = importlib.import_module("data.seed_tickets").seed
from src.mcp_server.server import mcp  # noqa: E402


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setenv("TICKET_DB_PATH", str(tmp_path / "test_tickets.db"))
    seed()


@pytest.mark.anyio
async def test_read_and_write_annotations():
    async with Client(mcp, raise_exceptions=True) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert tools["get_ticket_context"].annotations.read_only_hint is True
        assert tools["issue_refund_or_credit"].annotations.destructive_hint is True


@pytest.mark.anyio
async def test_blocks_pending_and_disputed_refunds():
    async with Client(mcp, raise_exceptions=True) as client:
        # Pending authorization (INV-9003B) must be blocked
        pending_res = await client.call_tool(
            "issue_refund_or_credit",
            {
                "ticket_id": "TKT-1003",
                "invoice_id": "INV-9003B",
                "amount_usd": 49.0,
                "refund_type": "cash_refund",
                "approver_id": "ops_lead_1",
                "sop_version": "SOP-BILL-002 v1.0",
            },
        )
        assert pending_res.is_error is True
        assert "pending authorization" in pending_res.content[0].text.lower()

        # Disputed chargeback invoice (INV-9005) must be blocked
        dispute_res = await client.call_tool(
            "issue_refund_or_credit",
            {
                "ticket_id": "TKT-1005",
                "invoice_id": "INV-9005",
                "amount_usd": 299.0,
                "refund_type": "cash_refund",
                "approver_id": "ops_lead_1",
                "sop_version": "SOP-BILL-004 v1.0",
            },
        )
        assert dispute_res.is_error is True
        assert "chargeback" in dispute_res.content[0].text.lower()