"""Command-line entrypoint for Metron (server, real stdio MCP client, host export, human authority & spec CLI)."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
import sys
from pathlib import Path
from typing import Any

from metron.core.authority import AuthorityGate
from metron.core.harness import MetronHarness
from metron.core.journal import JournalStore
from metron.core.types import Spec
from metron.domains import get_default_registry
from metron.host import export_host_project
from metron.mcp.client import mcp_call_sync
from metron.mcp.server import build_mcp_server


def _load_spec_from_json(spec_path: Path, expected_domain: str) -> Spec:
    """Load and validate a Zone C `Spec` JSON file for `metron evolve`."""
    raw = json.loads(Path(spec_path).resolve().read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Spec file must contain a JSON object, got {type(raw).__name__}.")
    spec_domain = str(raw.get("domain_pack_id") or expected_domain)
    if spec_domain != expected_domain:
        raise ValueError(
            f"Spec domain_pack_id '{spec_domain}' does not match --domain '{expected_domain}'."
        )
    return Spec(
        spec_id=str(raw["spec_id"]),
        domain_pack_id=spec_domain,
        title=str(raw.get("title", raw["spec_id"])),
        objectives=dict(raw["objectives"]),
        constraints=dict(raw.get("constraints", {})),
        robustness_spec=dict(raw.get("robustness_spec", {})),
        budget_limits=dict(raw.get("budget_limits", {})),
        parent_spec_digest=raw.get("parent_spec_digest"),
        spec_digest=str(raw.get("spec_digest", "")),
    )


def _mcp_call_with_tool_library(
    *,
    workspace: Path,
    domain: str,
    tool_name: str,
    arguments: dict[str, Any],
    session_id: str,
    role: str,
    tool_library: str | Path,
) -> dict[str, Any]:
    """Execute one JSON-RPC stdio call against `metron mcp --tool-library`."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def _run() -> dict[str, Any]:
        params = StdioServerParameters(
            command=sys.executable,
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
                "--tool-library",
                str(Path(tool_library).resolve()),
            ],
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                if tool_name == "__list_tools__":
                    tools = await session.list_tools()
                    return {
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
                res = await session.call_tool(tool_name, arguments=arguments)
                texts = [getattr(c, "text", str(c)) for c in res.content]
                raw = "\n".join(texts)
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    parsed = {"text": raw}
                return {
                    "tool": tool_name,
                    "isError": bool(getattr(res, "isError", False)),
                    "result": parsed,
                }

    return asyncio.run(_run())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="metron",
        description="Metron: Domain-agnostic scientific metrology & self-tooling RSI harness.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("domains", help="List registered pluggable DomainPacks.")

    p_mcp = sub.add_parser("mcp", help="Run the stdio MCP server for a workspace and DomainPack.")
    p_mcp.add_argument("--workspace", required=True, help="Workspace directory path.")
    p_mcp.add_argument("--domain", required=True, help="Registered DomainPack id.")
    p_mcp.add_argument("--session-id", default="mcp-session", help="Session identifier.")
    p_mcp.add_argument(
        "--role",
        choices=["agent", "scientist"],
        default="agent",
        help="Authority role for MCP tool surface (default: agent).",
    )
    p_mcp.add_argument(
        "--candidate-root",
        default=None,
        help="Optional sandbox root directory scoping MCP `candidate_path` .json reads.",
    )
    p_mcp.add_argument(
        "--tool-library",
        default=None,
        help="Optional shared Zone B tool library SQLite database path.",
    )

    p_call = sub.add_parser(
        "mcp-call",
        help="Invoke a tool over real JSON-RPC stdio against `metron mcp`.",
    )
    p_call.add_argument("--workspace", required=True, help="Workspace directory path.")
    p_call.add_argument("--domain", required=True, help="Registered DomainPack id.")
    p_call.add_argument(
        "--tool",
        required=True,
        help="MCP tool name (or '__list_tools__' to enumerate server tools).",
    )
    p_call.add_argument("--args", default="{}", help="JSON object of tool arguments.")
    p_call.add_argument("--args-file", default=None, help="Path to JSON file of tool arguments.")
    p_call.add_argument("--session-id", default="mcp-client", help="Session identifier.")
    p_call.add_argument(
        "--role",
        choices=["agent", "scientist"],
        default="agent",
        help="Authority role for MCP server session (default: agent).",
    )
    p_call.add_argument(
        "--tool-library",
        default=None,
        help="Optional shared Zone B tool library SQLite database path.",
    )

    p_host = sub.add_parser("host-export", help="Export MCP config and skills for Claude/Codex.")
    p_host.add_argument("--target", required=True, help="New target directory (must not exist).")
    p_host.add_argument("--host", choices=["claude", "codex"], required=True)
    p_host.add_argument("--domain", required=True, help="Registered DomainPack id.")

    # Out-of-band human Authority CLI: `metron authority list|approve|reject`
    p_auth = sub.add_parser("authority", help="Out-of-band human authority review & approval CLI.")
    auth_sub = p_auth.add_subparsers(dest="auth_cmd", required=True)

    p_auth_list = auth_sub.add_parser("list", help="List pending/resolved authority requests.")
    p_auth_list.add_argument("--workspace", required=True, help="Workspace directory path.")
    p_auth_list.add_argument("--status", default=None, help="Optional status filter.")

    p_auth_approve = auth_sub.add_parser("approve", help="Approve a pending authority request.")
    p_auth_approve.add_argument("--workspace", required=True, help="Workspace directory path.")
    p_auth_approve.add_argument("--request-id", required=True, help="Pending request_id to approve.")
    p_auth_approve.add_argument("--signer-id", required=True, help="Human scientist/maintainer ID.")
    p_auth_approve.add_argument(
        "--signer-role",
        choices=["scientist", "human_maintainer"],
        default="scientist",
        help="Human signer role.",
    )
    p_auth_approve.add_argument("--reason", default="", help="Optional approval decision note.")

    p_auth_reject = auth_sub.add_parser("reject", help="Reject a pending authority request.")
    p_auth_reject.add_argument("--workspace", required=True, help="Workspace directory path.")
    p_auth_reject.add_argument("--request-id", required=True, help="Pending request_id to reject.")
    p_auth_reject.add_argument("--signer-id", required=True, help="Human scientist/maintainer ID.")
    p_auth_reject.add_argument(
        "--signer-role",
        choices=["scientist", "human_maintainer"],
        default="scientist",
        help="Human signer role.",
    )
    p_auth_reject.add_argument("--reason", default="", help="Optional rejection note.")

    # Out-of-band human Spec Amendment CLI: `metron spec amend`
    p_spec = sub.add_parser("spec", help="Out-of-band human Spec management CLI.")
    spec_sub = p_spec.add_subparsers(dest="spec_cmd", required=True)
    p_spec_amend = spec_sub.add_parser("amend", help="Sign a Track A Spec Amendment.")
    p_spec_amend.add_argument("--workspace", required=True, help="Workspace directory path.")
    p_spec_amend.add_argument("--domain", required=True, help="Registered DomainPack id.")
    p_spec_amend.add_argument("--scientist-id", required=True, help="Human scientist ID.")
    p_spec_amend.add_argument(
        "--base-spec-digest",
        default=None,
        help="Base spec_digest to amend (defaults to latest spec in workspace).",
    )
    p_spec_amend.add_argument(
        "--new-constraints",
        required=True,
        help="JSON dict of amended constraints with EvidenceSource under 'source'.",
    )
    p_spec_amend.add_argument(
        "--new-robustness-spec",
        default=None,
        help="Optional JSON dict of robustness_spec overrides.",
    )
    p_spec_amend.add_argument("--rationale", default="", help="Rationale for amendment.")

    # Shared Zone B Tool Library CLI: `metron library list|promote`
    p_lib = sub.add_parser("library", help="Manage shared Zone B cross-task tool libraries.")
    lib_sub = p_lib.add_subparsers(dest="lib_cmd", required=True)

    p_lib_list = lib_sub.add_parser(
        "list", help="List qualified tools stored in a shared Zone B tool library."
    )
    p_lib_list.add_argument(
        "--tool-library", required=True, help="Path to shared Zone B tool library SQLite DB."
    )
    p_lib_list.add_argument("--domain", default=None, help="Optional DomainPack id filter.")
    p_lib_list.add_argument(
        "--zone-c-digest", default=None, help="Optional Zone C digest filter."
    )
    p_lib_list.add_argument(
        "--include-revoked",
        action="store_true",
        help="Include revoked tools in the listing.",
    )

    p_lib_promote = lib_sub.add_parser(
        "promote",
        help="Promote a verified TIER1_CALIBRATED tool from a workspace into a shared tool library.",
    )
    p_lib_promote.add_argument("--workspace", required=True, help="Source workspace directory path.")
    p_lib_promote.add_argument(
        "--tool-library", required=True, help="Target shared Zone B tool library SQLite DB."
    )
    p_lib_promote.add_argument("--tool-digest", required=True, help="Tool digest to promote.")
    p_lib_promote.add_argument(
        "--session-id", default="cli-promote", help="Optional source session id."
    )
    p_lib_promote.add_argument("--task-id", default="", help="Optional source task id.")

    # Zero-Glue Automated Outer-Harness Evolution CLI: `metron evolve`
    p_evolve = sub.add_parser(
        "evolve",
        help="Run zero-glue automated Outer-Harness evolution for any registered DomainPack + Spec.",
    )
    p_evolve.add_argument("--domain", required=True, help="Registered DomainPack id.")
    p_evolve.add_argument("--spec", required=True, help="Path to Spec JSON file.")
    p_evolve.add_argument(
        "--workspace", required=True, help="Workspace directory for bundles, journal, archive, and SDPO."
    )
    p_evolve.add_argument(
        "--tool-library",
        default=None,
        help="Optional shared Zone B tool library SQLite database path.",
    )
    p_evolve.add_argument(
        "--generations",
        type=int,
        default=3,
        help="Maximum Outer-Harness evolution generations (default: 3).",
    )
    p_evolve.add_argument(
        "--agent-cmd",
        default=None,
        help="Optional external solver CLI command template (defaults to Codex CLI).",
    )
    p_evolve.add_argument(
        "--meta-cmd",
        default=None,
        help="Optional external meta-proposer LLM CLI command template (defaults to Codex CLI).",
    )
    p_evolve.add_argument(
        "--train-budget",
        type=int,
        default=None,
        help="Optional higher Reference Oracle budget for Train episodes (enabling tool qualification & ZoneBToolLibrary investment while keeping Val tight).",
    )
    p_evolve.add_argument(
        "--solver-timeout",
        type=float,
        default=300.0,
        help="Per-episode solver subprocess timeout in seconds (default: 300.0).",
    )
    p_evolve.add_argument(
        "--timeout-retries",
        type=int,
        default=0,
        help="Bounded transient-timeout retries per episode with honest cost billing (default: 0).",
    )
    p_evolve.add_argument(
        "--no-robustness",
        action="store_true",
        help="Disable Tier 2 perturbation robustness checks during evolution episodes.",
    )
    p_evolve.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify Spec loading, DomainPack, ZoneBToolLibrary sync, and H_0 init without calling external LLMs.",
    )

    args = parser.parse_args(argv)
    reg = get_default_registry()

    if args.cmd == "domains":
        print(json.dumps({"domains": reg.list_packs()}, indent=2))
        return 0

    if args.cmd == "host-export":
        pack = reg.get(args.domain)
        out = export_host_project(target=Path(args.target), host=args.host, domain_pack=pack)
        print(json.dumps({"exported": str(out), "host": args.host, "domain": pack.pack_id}, indent=2))
        return 0

    if args.cmd == "mcp-call":
        if args.args_file:
            payload = json.loads(Path(args.args_file).read_text(encoding="utf-8"))
        else:
            payload = json.loads(args.args)
        if args.tool_library:
            resp = _mcp_call_with_tool_library(
                workspace=Path(args.workspace),
                domain=args.domain,
                tool_name=args.tool,
                arguments=payload,
                session_id=args.session_id,
                role=args.role,
                tool_library=args.tool_library,
            )
        else:
            resp = mcp_call_sync(
                workspace=Path(args.workspace),
                domain=args.domain,
                tool_name=args.tool,
                arguments=payload,
                session_id=args.session_id,
                role=args.role,
            )
        print(json.dumps(resp, ensure_ascii=False, indent=2))
        return 1 if resp.get("isError") else 0

    if args.cmd == "mcp":
        pack = reg.get(args.domain)
        server, harness = build_mcp_server(
            workspace=Path(args.workspace),
            domain_pack=pack,
            session_id=args.session_id,
            role=args.role,
            candidate_root=args.candidate_root,
            tool_library=args.tool_library,
        )
        try:
            server.run()
        finally:
            harness.close()
        return 0

    if args.cmd == "authority":
        journal = JournalStore(Path(args.workspace).resolve() / "metron_journal.sqlite")
        try:
            gate = AuthorityGate(journal)
            if args.auth_cmd == "list":
                items = journal.list_pending_authorities(status=args.status)
                print(json.dumps({"ok": True, "count": len(items), "requests": items}, indent=2))
                return 0
            if args.auth_cmd == "approve":
                grant, resolved = gate.approve_pending(
                    request_id=args.request_id,
                    signer_role=args.signer_role,
                    signer_id=args.signer_id,
                    decision_reason=args.reason,
                )
                print(
                    json.dumps(
                        {"ok": True, "grant": asdict(grant), "request": resolved},
                        indent=2,
                        default=str,
                    )
                )
                return 0
            if args.auth_cmd == "reject":
                resolved = gate.reject_pending(
                    request_id=args.request_id,
                    signer_role=args.signer_role,
                    signer_id=args.signer_id,
                    reason=args.reason,
                )
                print(json.dumps({"ok": True, "request": resolved}, indent=2, default=str))
                return 0
        finally:
            journal.close()
        return 1

    if args.cmd == "spec":
        if args.spec_cmd == "amend":
            pack = reg.get(args.domain)
            harness = MetronHarness(
                workspace=Path(args.workspace),
                domain_pack=pack,
                session_id="cli-scientist",
            )
            try:
                base_digest = args.base_spec_digest or harness.journal.get_latest_spec().spec_digest
                new_constraints = json.loads(args.new_constraints)
                new_rob = (
                    json.loads(args.new_robustness_spec)
                    if args.new_robustness_spec
                    else None
                )
                amended, tid = harness.spec_amend(
                    base_spec_digest=base_digest,
                    scientist_id=args.scientist_id,
                    new_constraints=new_constraints,
                    new_robustness_spec=new_rob,
                    rationale=args.rationale,
                )
                print(
                    json.dumps(
                        {"ok": True, "trace_id": tid, "spec": asdict(amended)},
                        indent=2,
                        default=str,
                    )
                )
                return 0
            finally:
                harness.close()
        return 1

    if args.cmd == "library":
        from metron.core.tool_library import ZoneBToolLibrary

        lib = ZoneBToolLibrary(Path(args.tool_library))
        try:
            if args.lib_cmd == "list":
                items = lib.list_tools(
                    domain_pack_id=args.domain,
                    zone_c_digest=args.zone_c_digest,
                    active_only=not bool(args.include_revoked),
                )
                print(
                    json.dumps(
                        {"ok": True, "count": len(items), "tools": items},
                        ensure_ascii=False,
                        indent=2,
                        default=str,
                    )
                )
                return 0
            if args.lib_cmd == "promote":
                journal = JournalStore(Path(args.workspace).resolve() / "metron_journal.sqlite")
                try:
                    summary = lib.promote_from_journal(
                        journal,
                        args.tool_digest,
                        source_session_id=args.session_id,
                        task_id=args.task_id,
                    )
                finally:
                    journal.close()
                print(
                    json.dumps(
                        {"ok": True, "promotion": summary},
                        ensure_ascii=False,
                        indent=2,
                        default=str,
                    )
                )
                return 0
        finally:
            lib.close()
        return 1

    if args.cmd == "evolve":
        from metron.outer.engine import HeuristicMetabolismProposer, OuterHarnessEngine
        from metron.outer.llm_driver import (
            CLIExecMetaProposer,
            CLIExecSolverAdapter,
            run_automated_outer_loop,
        )
        from metron.outer.protocol import MetronDomainTaskEnv

        if args.generations < 1:
            raise ValueError(f"--generations must be >= 1, got {args.generations}")

        pack = reg.get(args.domain)
        spec = _load_spec_from_json(Path(args.spec), pack.pack_id)
        ws_dir = Path(args.workspace).resolve()
        ws_dir.mkdir(parents=True, exist_ok=True)
        run_robustness = not bool(args.no_robustness)

        if args.dry_run:
            # Verify Spec sealing, DomainPack instantiation, ZoneBToolLibrary sync, and H_0 init.
            probe_ws = ws_dir / "dry_run_probe"
            harness = MetronHarness(
                workspace=probe_ws,
                domain_pack=pack,
                session_id="cli-evolve-dry-run",
                tool_library=args.tool_library,
            )
            try:
                sealed_spec, _ = harness.spec_init(spec)
                synced_tools = list(harness.synced_library_tools)
                zone_c_digest = harness.zone_c_digest
            finally:
                harness.close()

            env = MetronDomainTaskEnv(
                domain_pack=pack,
                spec=sealed_spec,
                run_robustness=run_robustness,
                tool_library=args.tool_library,
            )
            engine = OuterHarnessEngine(
                env=env,
                root_dir=ws_dir,
                proposer=HeuristicMetabolismProposer(),
                tool_library=args.tool_library,
            )
            try:
                h0 = engine.initialize_empty_bundle()
            finally:
                engine.close()

            plan_out = {
                "ok": True,
                "dry_run": True,
                "domain_pack_id": pack.pack_id,
                "zone_c_digest": zone_c_digest,
                "spec_id": sealed_spec.spec_id,
                "spec_digest": sealed_spec.spec_digest,
                "workspace": str(ws_dir),
                "tool_library": (
                    str(Path(args.tool_library).resolve()) if args.tool_library else None
                ),
                "synced_library_tools": synced_tools,
                "initial_bundle": {
                    "gen_id": h0.gen_id,
                    "bundle_digest": h0.bundle_digest,
                    "bundle_dir": str(h0.root_dir),
                    "integrity_ok": h0.verify_integrity(),
                },
                "execution_plan": {
                    "generations": int(args.generations),
                    "run_robustness": run_robustness,
                    "train_oracle_budget": args.train_budget,
                    "solver_timeout_sec": float(args.solver_timeout),
                    "timeout_retries": int(args.timeout_retries),
                    "timeout_aware_selection": True,
                    "agent_cmd": args.agent_cmd or "codex (default)",
                    "meta_cmd": args.meta_cmd or "codex (default)",
                    "sdpo_export_path": str(ws_dir / "sdpo_privileged_feedback.jsonl"),
                    "pareto_archive_path": str(ws_dir / "pareto_archive.json"),
                    "unified_journal_path": str(ws_dir / "metron_outer_journal.sqlite"),
                },
            }
            print(json.dumps(plan_out, ensure_ascii=False, indent=2, default=str))
            return 0

        solver = CLIExecSolverAdapter(
            cmd_template=args.agent_cmd,
            tool_library=args.tool_library,
            timeout_sec=float(args.solver_timeout),
        )
        proposer = CLIExecMetaProposer(
            cmd_template=args.meta_cmd,
            log_dir=ws_dir / "meta_proposer_logs",
        )
        summary = run_automated_outer_loop(
            domain_pack=pack,
            spec=spec,
            workspace_dir=ws_dir,
            proposer=proposer,
            solver_fn=solver,
            tool_library=args.tool_library,
            max_generations=int(args.generations),
            run_robustness=run_robustness,
            train_oracle_budget=args.train_budget,
            timeout_aware_selection=True,
            max_timeout_retries=int(args.timeout_retries),
        )
        print(json.dumps({"ok": True, **summary}, ensure_ascii=False, indent=2, default=str))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
