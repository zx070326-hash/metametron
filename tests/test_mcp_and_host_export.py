"""Tests for the domain-agnostic MCP server surface and host project export."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from metron.domains.structural_truss_2d import StructuralTruss2DPack
from metron.host import export_host_project
from metron.mcp.server import build_mcp_server


def test_mcp_server_tools_and_skills(tmp_path: Path) -> None:
    # 1. Default role="agent": untrusted AI scientist surface (18 tools = 16 core + 2 skill; NO spec_amend!)
    server, harness = build_mcp_server(
        workspace=tmp_path / "ws_agent",
        domain_pack=StructuralTruss2DPack(),
    )
    try:
        tools = asyncio.run(server.list_tools())
        names = {t.name for t in tools}
        expected_agent = {
            "skill_list",
            "skill_read",
            "spec_get",
            "budget_status",
            "trace_inspect",
            "tool_register",
            "tool_qualify",
            "tool_list",
            "tool_check_envelope",
            "candidate_canonicalize",
            "oracle_evaluate",
            "oracle_evaluate_batch",
            "authority_request",
            "scientist_checkpoint",
            "journal_record",
            "journal_admission",
            "rsi_propose_revision",
            "rsi_resolve_revision",
        }
        assert names == expected_agent
        assert len(names) == 18  # 16 core + 2 skill verbs
        assert "spec_amend" not in names
        assert "authority_approve" not in names
        assert "anchor_register" not in names

        # Waiver authority_request in agent mode MUST queue pending_human_approval (never mint grant)
        res = asyncio.run(
            server.call_tool(
                "authority_request",
                {
                    "action": "waiver",
                    "subject_digest": "cand:test-subject",
                    "signer_role": "scientist",
                    "signer_id": "spoofed-agent",
                    "reason": "attempt waiver",
                },
            )
        )
        content = res[0] if isinstance(res, tuple) else getattr(res, "content", res)
        parsed = json.loads("\n".join(getattr(c, "text", str(c)) for c in content))
        assert parsed["ok"] is True
        assert parsed["status"] == "pending_human_approval"
        assert parsed["grant"] is None
        assert parsed["request_id"].startswith("authreq:")
    finally:
        harness.close()

    # 2. role="scientist": out-of-band human scientist surface exposes spec_amend, authority_approve, anchor_register
    sci_server, sci_harness = build_mcp_server(
        workspace=tmp_path / "ws_scientist",
        domain_pack=StructuralTruss2DPack(),
        role="scientist",
    )
    try:
        sci_tools = asyncio.run(sci_server.list_tools())
        sci_names = {t.name for t in sci_tools}
        assert {"spec_amend", "authority_approve", "anchor_register"}.issubset(sci_names)
        assert expected_agent.issubset(sci_names)
        assert len(sci_names) <= 22  # Thin harness invariant: never bloat into an 89-verb cathedral!
    finally:
        sci_harness.close()


def test_real_stdio_mcp_roundtrip(tmp_path: Path) -> None:
    from metron.mcp.client import mcp_batch_sync

    ws = tmp_path / "stdio_ws"
    ws.mkdir()
    listed, budget_resp, trace_resp, err_resp = mcp_batch_sync(
        workspace=ws,
        domain=StructuralTruss2DPack.PACK_ID,
        calls=[
            ("__list_tools__", {}),
            ("budget_status", {}),
            ("trace_inspect", {"limit": 10}),
            ("skill_read", {"skill_name": "nonexistent-skill"}),
        ],
    )
    tool_map = {t["name"]: t for t in listed["tools"]}
    assert "tool_qualify" in tool_map and "trace_inspect" in tool_map
    assert "enum" in tool_map["tool_register"]["inputSchema"]["properties"]["kind"]
    assert budget_resp["isError"] is False
    assert budget_resp["result"]["budget"]["domain_pack_id"] == StructuralTruss2DPack.PACK_ID
    assert trace_resp["isError"] is False
    assert trace_resp["result"]["count"] >= 1
    # Structured actionable error instead of opaque crash string
    assert err_resp["result"]["ok"] is False
    assert err_resp["result"]["error_type"] == "FileNotFoundError"
    assert "hint" in err_resp["result"]


def test_host_export_claude_and_codex(tmp_path: Path) -> None:
    pack = StructuralTruss2DPack()
    for host, skills_sub in [("claude", ".claude/skills"), ("codex", ".codex/skills")]:
        dest = tmp_path / f"proj-{host}"
        out = export_host_project(target=dest, host=host, domain_pack=pack)
        assert (out / ".mcp.json").is_file()
        cfg = json.loads((out / ".mcp.json").read_text(encoding="utf-8"))
        assert "metron" in cfg["mcpServers"]
        assert (out / skills_sub / "self-tooling-metrology" / "SKILL.md").is_file()
        assert (out / skills_sub / "bounded-tool-rsi" / "SKILL.md").is_file()
        assert (out / skills_sub / "beat-the-paper-protocol" / "SKILL.md").is_file()
        assert (out / skills_sub / "structural-truss-2d" / "SKILL.md").is_file()

        # Refuses overwriting existing directory
        with pytest.raises(FileExistsError):
            export_host_project(target=dest, host=host, domain_pack=pack)
