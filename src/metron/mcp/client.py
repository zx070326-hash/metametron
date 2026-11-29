"""Real JSON-RPC stdio MCP client supporting single & multi-call sessions for speed."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def _async_call_sequence(
    *,
    workspace: str | Path,
    domain: str,
    calls: list[tuple[str, dict[str, Any]]],
    session_id: str = "mcp-client",
    role: str = "agent",
    python_executable: str | None = None,
) -> list[dict[str, Any]]:
    py = python_executable or sys.executable
    params = StdioServerParameters(
        command=py,
        args=[
            "-m",
            "metron.cli",
            "mcp",
            "--workspace",
            str(Path(workspace).resolve()),
            "--domain",
            domain,
            "--session-id",
            session_id,
            "--role",
            role,
        ],
    )
    outputs: list[dict[str, Any]] = []
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            for tool_name, arguments in calls:
                if tool_name == "__list_tools__":
                    tools = await session.list_tools()
                    outputs.append(
                        {
                            "tools": [
                                {
                                    "name": t.name,
                                    "description": t.description,
                                    "inputSchema": getattr(
                                    t, "input_schema", getattr(t, "inputSchema", None)
                                ),
                                }
                                for t in tools.tools
                            ]
                        }
                    )
                    continue
                res = await session.call_tool(tool_name, arguments=arguments)
                texts = [getattr(c, "text", str(c)) for c in res.content]
                raw = "\n".join(texts)
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    parsed = {"text": raw}
                outputs.append(
                    {"tool": tool_name, "isError": bool(getattr(res, "isError", False)), "result": parsed}
                )
    return outputs


def mcp_call_sync(
    *,
    workspace: str | Path,
    domain: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    session_id: str = "mcp-client",
    role: str = "agent",
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Execute one real JSON-RPC stdio MCP call against `metron mcp`."""
    return asyncio.run(
        _async_call_sequence(
            workspace=workspace,
            domain=domain,
            calls=[(tool_name, arguments or {})],
            session_id=session_id,
            role=role,
            python_executable=python_executable,
        )
    )[0]


def mcp_batch_sync(
    *,
    workspace: str | Path,
    domain: str,
    calls: list[tuple[str, dict[str, Any]]],
    session_id: str = "mcp-client",
    role: str = "agent",
    python_executable: str | None = None,
) -> list[dict[str, Any]]:
    """Execute multiple MCP tool calls over a single persistent stdio MCP session."""
    return asyncio.run(
        _async_call_sequence(
            workspace=workspace,
            domain=domain,
            calls=calls,
            session_id=session_id,
            role=role,
            python_executable=python_executable,
        )
    )
