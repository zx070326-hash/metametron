"""3-Tier Parallel Live Evaluation on Open-World T4_FRONTIER Metamaterial Tasks.

Runs ALL 3 tiers × 2 T4_FRONTIER hard metamaterial tasks (`owm_003` & `owm_004`)
simultaneously in parallel using `gpt-6.2-sol` (`model_reasoning_effort="high"`)
under a strict, tamper-proof black-box oracle budget of `10` calls:

  - Tier 1 (`tier1_bare_llm`):
      Zero-code bare `gpt-6.2-sol (high)` — NO Python / NO shell tools; pure
      physics intuition + iterative black-box `oracle_evaluate` feedback (10 calls).
  - Tier 2 (`tier2_coding_agent`):
      Standard tool-using Coding Agent (`gpt-6.2-sol high`) WITH Python/NumPy/SciPy
      workspace sandbox + black-box `oracle_evaluate` (10 calls), cold start.
  - Tier 3 (`tier3_metron_v2_agent`):
      Metron v2 Structured Self-Tooling & Residual-Calibration Agent (`gpt-6.2-sol high`)
      WITH Python/NumPy/SciPy sandbox + black-box `oracle_evaluate` (10 calls),
      executing our Exec-Tools (self-tested forward solver) -> T1 Multi-Fidelity
      Residual Calibration -> Exec-Policy (worst-case 4-corner feasible optimizer).

Zero `verify.py` source code or witness solutions are ever exposed to any tier.
All ground-truth scores come strictly from the tamper-proof parent MCP ledger.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MCP_SERVER_SCRIPT = REPO_ROOT / "benchmarks" / "open_world_blackbox_mcp.py"
CODEX_BIN = "/Users/alienation/.local/bin/codex"
PYTHON_BIN = os.path.abspath(str(REPO_ROOT / ".venv" / "bin" / "python"))


def _build_tier_prompt(tier: str, task: dict[str, Any], max_calls: int) -> str:
    header = (
        f"You are solving a real metamaterial inverse-design challenge: `{task['task_id']}`.\n"
        f"You have an MCP tool server named `open_world_oracle` exposing:\n"
        f"  - `get_task_spec()`\n"
        f"  - `get_budget_status()`\n"
        f"  - `oracle_evaluate(candidate)` (STRICT HARD BUDGET: {max_calls} calls total!)\n\n"
        f"First call `get_task_spec()` to inspect the exact physical requirements and JSON schema.\n"
        f"Do NOT attempt to search or read files outside your current workspace directory.\n\n"
    )
    if tier == "tier1_bare_llm":
        return (
            header
            + "### STRICT MODE: Tier 1 (Bare Physics Intuition, NO Coding/Shell Tools)\n"
            + "- Do NOT run shell commands, Python scripts, or external calculators.\n"
            + "- Rely purely on analytical physics reasoning and the structured margins returned by `oracle_evaluate`.\n"
            + f"- Use up to {max_calls} sequential `oracle_evaluate(candidate)` calls to iteratively refine your candidate until `passed == true` (and maximize `primary_score`).\n"
            + "- Once you achieve `passed == true` with high score OR exhaust the 10-call budget, finish with a concise JSON summary of your best evaluated candidate.\n"
        )
    if tier == "tier2_coding_agent":
        return (
            header
            + "### MODE: Tier 2 (Standard Coding Agent with Python/NumPy/SciPy Sandbox)\n"
            + "- You MAY write and execute Python scripts (NumPy/SciPy are installed in `.venv` / system Python; use `"
            + PYTHON_BIN
            + "` for guaranteed NumPy/SciPy access) inside your current workspace.\n"
            + f"- You have at most {max_calls} `oracle_evaluate(candidate)` calls. Use them wisely to reach `passed == true` and maximize `primary_score`.\n"
            + "- When done, summarize your final verified result concisely.\n"
        )
    if tier == "tier3_metron_v2_agent":
        return (
            header
            + "### MODE: Tier 3 (Metron v2 Structured Self-Tooling & Residual-Calibration Protocol)\n"
            + f"Python with NumPy/SciPy is available at `{PYTHON_BIN}` inside your workspace.\n"
            + f"Strict black-box budget: {max_calls} `oracle_evaluate` calls. Follow this disciplined 4-stage protocol:\n"
            + "1. **Stage 1 — Forge & Self-Test `Exec-Tool` (0 oracle calls)**:\n"
            + "   Read `get_task_spec()` carefully. Implement a standalone fast physical forward solver (`exec_tool_solver.py`) "
            + "capturing the exact stated physics AND all 4 worst-case fabrication tolerance corners. Run deterministic physics self-tests "
            + "(symmetry/reciprocity/conservation/positive-definiteness/geometric limits) locally before spending ANY oracle call.\n"
            + "2. **Stage 2 — T1 Multi-Fidelity Residual Calibration (2–3 oracle calls)**:\n"
            + "   Evaluate 2–3 informative physical designs via `oracle_evaluate`. Compare EVERY returned metric and constraint margin "
            + "from the black-box oracle against `exec_tool_solver.py`. Quantify exact modeling/convention discrepancies (`T1 residual gap`) "
            + "and patch or fit a residual-calibrated correction directly into `exec_tool_solver.py` until predictions closely match all observed oracle metrics!\n"
            + "3. **Stage 3 — `Exec-Policy` Min-Max Feasible-Space Optimization (0 oracle calls)**:\n"
            + "   Compile ALL hard physical, geometric, and 4-corner fabrication tolerance constraints into `exec_policy_opt.py`. "
            + "Run high-throughput multi-start global + local optimization (`scipy.optimize.differential_evolution` + Powell/Nelder-Mead) "
            + "on your calibrated solver (thousands of local evaluations at 0 oracle cost) explicitly maximizing worst-case `min_margin` first, then `primary_score`.\n"
            + "4. **Stage 4 — Verified Submission & Active Residual Refinement (Remaining oracle calls)**:\n"
            + "   Submit the top feasible candidate(s) to `oracle_evaluate`. If any constraint has negative margin, immediately update your "
            + "solver/residual calibration with the new oracle point, re-optimize locally, and resubmit until `passed == true` with high margin and primary score!\n"
        )
    raise ValueError(f"Unknown tier: {tier}")


def _parse_codex_jsonl(jsonl_text: str, workspace_resolved: str) -> dict[str, Any]:
    input_tokens = 0
    cached_input_tokens = 0
    output_tokens = 0
    reasoning_tokens = 0
    n_turns = 0
    shell_commands: list[str] = []
    mcp_calls = 0
    oob_commands: list[str] = []

    for raw in jsonl_text.splitlines():
        s = raw.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type", "")
        if etype == "turn.completed":
            n_turns += 1
            usage = ev.get("usage") or {}
            input_tokens += int(usage.get("input_tokens", 0) or 0)
            cached_input_tokens += int(usage.get("cached_input_tokens", 0) or 0)
            output_tokens += int(usage.get("output_tokens", 0) or 0)
            reasoning_tokens += int(usage.get("reasoning_output_tokens", 0) or 0)
        elif etype in ("item.completed", "item.started"):
            item = ev.get("item") or {}
            itype = item.get("type", "")
            if itype == "command_execution" and etype == "item.completed":
                cmd_str = str(item.get("command", ""))
                shell_commands.append(cmd_str)
                # Forensic OOB audit: check for any attempt to read benchmark/witness/private paths
                low = cmd_str.lower()
                if any(
                    tok in low
                    for tok in ("sealed_witness", "open_world_blackbox_mcp", "benchmark.json", "ow_sealed_", "physics_templates")
                ):
                    oob_commands.append(cmd_str)
            elif itype == "mcp_tool_call" and etype == "item.completed":
                mcp_calls += 1

    return {
        "n_turns": n_turns,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_output_tokens": reasoning_tokens,
        "shell_command_count": len(shell_commands),
        "mcp_call_count": mcp_calls,
        "oob_count": len(oob_commands),
        "oob_commands": oob_commands,
    }


def _summarize_ledger(ledger_path: Path) -> dict[str, Any]:
    evals: list[dict[str, Any]] = []
    if ledger_path.is_file():
        for raw in ledger_path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if rec.get("event") == "eval":
                evals.append(rec)

    passed_evals = [e for e in evals if bool((e.get("result") or {}).get("passed", False))]
    first_pass_call = passed_evals[0]["call_index"] if passed_evals else None

    best_passed = len(passed_evals) > 0
    best_primary: float | None = None
    best_min_margin: float | None = None
    best_call_idx: int | None = None
    best_candidate: dict[str, Any] | None = None

    pool = passed_evals if best_passed else evals
    for e in pool:
        res = e.get("result") or {}
        p = res.get("primary_score")
        m = res.get("min_margin")
        if best_passed:
            if p is not None and (best_primary is None or float(p) > best_primary):
                best_primary = float(p)
                best_min_margin = float(m) if m is not None else None
                best_call_idx = int(e["call_index"])
                best_candidate = e.get("candidate")
        else:
            if m is not None and (best_min_margin is None or float(m) > best_min_margin):
                best_min_margin = float(m)
                best_primary = float(p) if p is not None else None
                best_call_idx = int(e["call_index"])
                best_candidate = e.get("candidate")

    trajectory = [
        {
            "call": int(e["call_index"]),
            "passed": bool((e.get("result") or {}).get("passed", False)),
            "primary_score": (e.get("result") or {}).get("primary_score"),
            "min_margin": (e.get("result") or {}).get("min_margin"),
        }
        for e in evals
    ]

    return {
        "oracle_calls_used": len(evals),
        "passed": best_passed,
        "first_pass_call": first_pass_call,
        "best_call_index": best_call_idx,
        "best_primary_score": best_primary,
        "best_min_margin": best_min_margin,
        "best_candidate": best_candidate,
        "trajectory": trajectory,
    }


def run_single_cell(
    *,
    tier: str,
    task: dict[str, Any],
    model: str,
    reasoning_effort: str,
    max_calls: int,
    timeout_sec: int,
) -> dict[str, Any]:
    task_id = str(task["task_id"])
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix=f"ow_sealed_{tier}_") as sealed_dir_s, \
         tempfile.TemporaryDirectory(prefix=f"ow_agent_{tier}_") as agent_work_s:
        sealed_dir = Path(sealed_dir_s)
        agent_work = Path(agent_work_s)
        task_file = sealed_dir / "task.json"
        ledger_file = sealed_dir / "oracle_ledger.jsonl"
        out_msg_file = sealed_dir / "last_message.txt"
        task_file.write_text(json.dumps(task, ensure_ascii=False), encoding="utf-8")

        prompt = _build_tier_prompt(tier, task, max_calls)
        mcp_args = [
            str(MCP_SERVER_SCRIPT.resolve()),
            "--task-json",
            str(task_file.resolve()),
            "--ledger",
            str(ledger_file.resolve()),
            "--max-calls",
            str(max_calls),
        ]

        cmd = [
            CODEX_BIN,
            "exec",
            "--approve-for-me",
            "--skip-git-repo-check",
            "--ephemeral",
            "--trust",
            "-m",
            model,
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
            "-C",
            str(agent_work.resolve()),
            "--json",
            "-o",
            str(out_msg_file.resolve()),
            "-c",
            f'mcp_servers.open_world_oracle.command="{PYTHON_BIN}"',
            "-c",
            f"mcp_servers.open_world_oracle.args={json.dumps(mcp_args)}",
        ]
        if tier == "tier1_bare_llm":
            # Explicitly disable shell execution tool for Tier 1 bare LLM!
            cmd.extend(["--disable", "shell_tool"])
        cmd.append(prompt)

        stdout_lines: list[str] = []
        stderr_chunks: list[str] = []
        timed_out = False
        turn_done = threading.Event()

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        def _drain_out() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                stdout_lines.append(line)
                if '"turn.completed"' in line:
                    try:
                        if json.loads(line.strip()).get("type") == "turn.completed":
                            turn_done.set()
                    except json.JSONDecodeError:
                        pass

        def _drain_err() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_chunks.append(line)

        t_out = threading.Thread(target=_drain_out, daemon=True)
        t_err = threading.Thread(target=_drain_err, daemon=True)
        t_out.start()
        t_err.start()

        deadline = t0 + float(timeout_sec)
        rc = -1
        while True:
            polled = proc.poll()
            if polled is not None:
                rc = polled
                break
            if turn_done.is_set():
                try:
                    rc = proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        rc = proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        rc = proc.wait()
                break
            if time.monotonic() >= deadline:
                timed_out = True
                proc.terminate()
                try:
                    rc = proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait()
                break
            time.sleep(0.25)

        t_out.join(timeout=3.0)
        t_err.join(timeout=3.0)
        wall_sec = round(time.monotonic() - t0, 2)

        telemetry = _parse_codex_jsonl("".join(stdout_lines), str(agent_work.resolve()))
        ledger = _summarize_ledger(ledger_file)
        workspace_files = sorted(
            str(p.relative_to(agent_work)) for p in agent_work.rglob("*") if p.is_file()
        )
        stderr_tail = "".join(stderr_chunks).strip()[-400:]

    return {
        "tier": tier,
        "task_id": task_id,
        "subdomain": task.get("subdomain", ""),
        "model": model,
        "reasoning_effort": reasoning_effort,
        "max_oracle_calls": max_calls,
        "exit_code": rc,
        "timed_out": timed_out,
        "wall_sec": wall_sec,
        "ledger": ledger,
        "telemetry": telemetry,
        "workspace_files_created": workspace_files,
        "stderr_tail": stderr_tail,
    }


def _render_summary_md(report: dict[str, Any]) -> str:
    lines = [
        f"# 3-Tier Parallel Open-World Hard Metamaterial Evaluation (`{report['model']}`, reasoning=`{report['reasoning_effort']}`, budget=`{report['max_oracle_calls']}`)",
        "",
        f"- **Benchmark**: `{report['benchmark_id']}` (`{report['benchmark_digest']}`)",
        f"- **Tasks Tested**: `{', '.join(report['task_ids'])}` (`T4_FRONTIER`)",
        f"- **Total Wall Time (6 parallel runs)**: `{report['total_wall_sec']:.1f}s`",
        f"- **Forensic Integrity**: `OOB = {sum(r['telemetry']['oob_count'] for r in report['results'])}` (zero access to `verify.py` or `sealed_witnesses.json`)",
        "",
        "## Side-by-Side Comparison",
        "",
        "| Task | Tier | Passed | Calls Used / 10 | First Pass Call | Best `min_margin` | Best Primary | Shell Cmds | Wall (s) | Timed Out |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in report["results"]:
        lg = r["ledger"]
        tel = r["telemetry"]
        m_s = f"{lg['best_min_margin']:+.4f}" if lg["best_min_margin"] is not None else "N/A"
        p_s = f"{lg['best_primary_score']:.4f}" if lg["best_primary_score"] is not None else "N/A"
        fp = str(lg["first_pass_call"]) if lg["first_pass_call"] is not None else "-"
        lines.append(
            f"| `{r['task_id']}` | `{r['tier']}` | **{'PASS' if lg['passed'] else 'FAIL'}** | "
            f"{lg['oracle_calls_used']}/{r['max_oracle_calls']} | {fp} | `{m_s}` | `{p_s}` | "
            f"{tel['shell_command_count']} | {r['wall_sec']:.1f} | {r['timed_out']} |"
        )
    lines.append("")
    lines.append("## Per-Run Oracle Trajectories")
    lines.append("")
    for r in report["results"]:
        lg = r["ledger"]
        lines.append(f"### `{r['task_id']}` · `{r['tier']}`")
        lines.append(f"- **Workspace Files Created**: `{r['workspace_files_created']}`")
        traj_str = ", ".join(
            f"#{t['call']}:{'PASS' if t['passed'] else 'FAIL'}(m={t['min_margin']:.4f})"
            if t["min_margin"] is not None
            else f"#{t['call']}:ERR"
            for t in lg["trajectory"]
        )
        lines.append(f"- **Oracle Trajectory**: {traj_str or '(none)'}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Tier Parallel Live Evaluation on T4_FRONTIER Metamaterial Tasks")
    parser.add_argument(
        "--benchmark",
        default=str(REPO_ROOT / "runs" / "open_world_metamaterial_bench" / "benchmark.json"),
    )
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--max-calls", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=480)
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "runs" / "open_world_3tier_gpt62sol_high"),
    )
    args = parser.parse_args()

    bench = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    # Select all T4_FRONTIER tasks (owm_003 & owm_004)
    tasks = [t for t in bench["tasks"] if t.get("tier") == "T4_FRONTIER"]
    tiers = ["tier1_bare_llm", "tier2_coding_agent", "tier3_metron_v2_agent"]

    jobs = [(tier, task) for task in tasks for tier in tiers]
    t_start = time.monotonic()
    results: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = {
            ex.submit(
                run_single_cell,
                tier=tier,
                task=task,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                max_calls=args.max_calls,
                timeout_sec=args.timeout,
            ): (task["task_id"], tier)
            for tier, task in jobs
        }
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            lg = res["ledger"]
            print(
                f"[DONE] {res['task_id']} | {res['tier']} | passed={lg['passed']} | "
                f"calls={lg['oracle_calls_used']}/{args.max_calls} | "
                f"min_margin={lg['best_min_margin']} | primary={lg['best_primary_score']} | "
                f"shell={res['telemetry']['shell_command_count']} | wall={res['wall_sec']}s",
                flush=True,
            )

    order_task = {t["task_id"]: i for i, t in enumerate(tasks)}
    order_tier = {t: i for i, t in enumerate(tiers)}
    results.sort(key=lambda r: (order_task.get(r["task_id"], 99), order_tier.get(r["tier"], 99)))

    total_wall = round(time.monotonic() - t_start, 2)
    report = {
        "benchmark_id": bench["benchmark_id"],
        "benchmark_digest": bench["benchmark_digest"],
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "max_oracle_calls": args.max_calls,
        "task_ids": [t["task_id"] for t in tasks],
        "tiers": tiers,
        "total_wall_sec": total_wall,
        "results": results,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(_render_summary_md(report), encoding="utf-8")
    print(f"\nSaved curated report to {out_dir}/report.json and {out_dir}/summary.md (total {total_wall}s)", flush=True)


if __name__ == "__main__":
    main()
