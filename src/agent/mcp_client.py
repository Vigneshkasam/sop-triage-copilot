import json
from typing import Any

from mcp import Client
from src.mcp_server.server import mcp


async def call_mcp_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Invoke a tool on the local Ticketing MCP server and return parsed JSON."""
    async with Client(mcp, raise_exceptions=False) as client:
        result = await client.call_tool(tool_name, arguments)

    text_payload = ""
    if result.content:
        text_payload = getattr(result.content[0], "text", "") or ""

    if result.is_error:
        return {
            "is_error": True,
            "tool": tool_name,
            "error": text_payload or "MCP tool returned an unknown error.",
        }

    try:
        data = json.loads(text_payload) if text_payload else {}
    except json.JSONDecodeError:
        data = {"raw": text_payload}

    return {"is_error": False, "tool": tool_name, "data": data}