"""Tamper-Proof Black-Box Physics Oracle MCP Server for Generator v2 Calibration.

Runs strictly as a parent-controlled stdio MCP process:
  - Holds `verifier_source` strictly in memory (NEVER exposes `verify.py` or `witness_solution`).
  - Enforces a hard `max_calls` oracle evaluation budget (`calls_used < max_calls`).
  - Appends every submitted candidate and exact isolated physics verdict to a
    parent-owned JSONL ledger strictly outside the evaluated agent's workspace.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

# Allow direct script invocation (`python .../blackbox_mcp.py`) without requiring PYTHONPATH
_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from metron.generator.verifier_audit import run_verifier_single  # noqa: E402


def build_blackbox_mcp(
    *,
    task: dict[str, Any],
    ledger_path: Path,
    max_calls: int,
    verify_timeout_sec: float = 25.0,
) -> Any:
    """Create a configured `MCPServer` serving a single sealed open-world metamaterial task."""
    from mcp.server.mcpserver import MCPServer

    mcp = MCPServer("open_world_oracle")
    verifier_source = str(task["verifier_source"])
    task_id = str(task["task_id"])
    ledger_path.parent.mkdir(parents=True, exist_ok=True)

    state: dict[str, Any] = {
        "calls_used": 0,
        "best_passed": False,
        "best_primary_score": None,
        "best_min_margin": None,
        "best_candidate": None,
        "first_pass_call": None,
    }

    def _append_ledger(entry: dict[str, Any]) -> None:
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()

    @mcp.tool()
    def get_task_spec() -> dict[str, Any]:
        """Return the metamaterial problem statement, candidate JSON schema, and oracle call budget."""
        spec = {
            "task_id": task_id,
            "title": task.get("title", ""),
            "subdomain": task.get("subdomain", ""),
            "problem_statement": task["problem_statement"],
            "candidate_schema": task["candidate_schema"],
            "max_oracle_calls": max_calls,
            "calls_remaining": max(0, max_calls - state["calls_used"]),
        }
        if task.get("track"):
            spec["track"] = str(task["track"])
        return spec

    @mcp.tool()
    def get_budget_status() -> dict[str, Any]:
        """Return remaining oracle evaluation calls and best verified outcome so far."""
        return {
            "task_id": task_id,
            "max_oracle_calls": max_calls,
            "calls_used": state["calls_used"],
            "calls_remaining": max(0, max_calls - state["calls_used"]),
            "best_passed": state["best_passed"],
            "best_primary_score": state["best_primary_score"],
            "best_min_margin": state["best_min_margin"],
            "first_pass_call": state["first_pass_call"],
        }

    @mcp.tool()
    def oracle_evaluate(candidate: dict[str, Any]) -> dict[str, Any]:
        """Evaluate ONE candidate JSON on the exact black-box physics oracle.

        Counts against the strict `max_oracle_calls` budget. Returns exact verified
        metrics, per-constraint margins, descriptors, and pass/fail verdict.
        """
        if state["calls_used"] >= max_calls:
            resp = {
                "error": "BUDGET_EXHAUSTED",
                "message": (
                    f"Hard oracle call budget ({max_calls}) exhausted. "
                    "Stop and summarize your best evaluated candidate."
                ),
                "calls_used": state["calls_used"],
                "calls_remaining": 0,
                "best_passed": state["best_passed"],
                "best_min_margin": state["best_min_margin"],
            }
            _append_ledger({"event": "budget_rejected", "ts": time.time(), "response": resp})
            return resp

        if not isinstance(candidate, dict):
            return {
                "error": "INVALID_CANDIDATE_TYPE",
                "message": "candidate must be a JSON object matching candidate_schema.",
                "calls_used": state["calls_used"],
                "calls_remaining": max(0, max_calls - state["calls_used"]),
            }

        t0 = time.perf_counter()
        state["calls_used"] += 1
        call_idx = state["calls_used"]
        res = run_verifier_single(
            verifier_source,
            candidate,
            timeout_sec=verify_timeout_sec,
            skip_ast_check=True,
        )
        dt = round(time.perf_counter() - t0, 4)

        if not res.get("ok"):
            out = {
                "call_index": call_idx,
                "calls_remaining": max(0, max_calls - call_idx),
                "passed": False,
                "error": str(res.get("error", "verifier execution failed")),
                "eval_sec": dt,
            }
            _append_ledger(
                {
                    "event": "eval",
                    "call_index": call_idx,
                    "ts": time.time(),
                    "candidate": candidate,
                    "result": out,
                }
            )
            return out

        rep = res.get("report") or {}
        passed = bool(rep.get("passed", False))
        primary = rep.get("primary_score")
        min_margin = rep.get("min_margin")

        is_better = False
        if state["best_min_margin"] is None:
            is_better = True
        elif passed and not state["best_passed"]:
            is_better = True
        elif passed == state["best_passed"]:
            if passed:
                if primary is not None and (
                    state["best_primary_score"] is None
                    or float(primary) > float(state["best_primary_score"])
                ):
                    is_better = True
            else:
                if min_margin is not None and float(min_margin) > float(state["best_min_margin"]):
                    is_better = True

        if is_better:
            state["best_passed"] = passed
            state["best_primary_score"] = primary
            state["best_min_margin"] = min_margin
            state["best_candidate"] = candidate
        if passed and state["first_pass_call"] is None:
            state["first_pass_call"] = call_idx

        out = {
            "call_index": call_idx,
            "calls_remaining": max(0, max_calls - call_idx),
            "passed": passed,
            "primary_score": primary,
            "min_margin": min_margin,
            "metrics": rep.get("metrics", {}),
            "margins": rep.get("margins", {}),
            "descriptors": rep.get("descriptors", {}),
            "violations": rep.get("reasons", rep.get("violations", [])),
            "eval_sec": dt,
        }
        _append_ledger(
            {
                "event": "eval",
                "call_index": call_idx,
                "ts": time.time(),
                "candidate": candidate,
                "result": out,
            }
        )
        return out

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Black-box physics oracle stdio MCP server")
    parser.add_argument("--task-json", required=True, help="Path to single sealed task JSON")
    parser.add_argument("--ledger", required=True, help="Path to parent-owned JSONL ledger")
    parser.add_argument("--max-calls", type=int, default=10, help="Hard oracle call budget")
    args = parser.parse_args()

    task = json.loads(Path(args.task_json).read_text(encoding="utf-8"))
    mcp = build_blackbox_mcp(
        task=task,
        ledger_path=Path(args.ledger),
        max_calls=args.max_calls,
    )
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
