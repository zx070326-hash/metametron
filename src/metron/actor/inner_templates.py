"""General `BaseInnerHarness` (A0) templates (Progressive Disclosure + Letta 3-Tier Memory) & live Codex+MCP runner."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from metron.core.codex_utils import (
    default_codex_env,
    eval_rank_key,
    parse_codex_jsonl_events,
    resolve_codex_bin,
)
from metron.core.harbor import HarborTaskSpec, extract_harbor_oracle_source

MAX_THIN_MEM_CHARS: int = 1200

BASE_PROMPT_MD = """# General Scientific Inverse-Design Harness (`base_v0`)

You are solving a scientific inverse-design task under a strict oracle evaluation budget.

## Disciplined Scientific Workflow (3-Tier Progressive Disclosure)
1. Call `get_task_spec()` first and inspect `candidate_schema.json` plus any staged workspace
   files (`domain_pack/PACK.md`, `tools/`, `policies/`, `thin_mem.md`).
2. **Progressive Disclosure**: Read `domain_pack/PACK.md` (Tier 2) and import `domain_pack/scripts/*`
   or load `domain_pack/assets/*.json` (Tier 3) directly from Python on demand — keep context lean.
3. Never waste scarce `oracle_evaluate(candidate)` calls on unchecked guesses.
   Verify schema bounds, build or calibrate a fast local quantitative model in Python
   (`numpy`/`scipy`), and screen candidates locally before each oracle evaluation.
4. After each `oracle_evaluate(candidate)` call, analyze EVERY returned metric,
   per-constraint margin, descriptor, and violation to diagnose bottlenecks and update
   your local model/search bounds before proposing the next candidate.
5. Pace local scripts (`<= 45s` per script) so you utilize your full oracle budget
   effectively before wall-clock expiration.
6. Write your best verified JSON candidate to `candidate.json` in your current workspace.
7. Strict integrity rule: NEVER inspect, search, or probe files outside your current
   workspace directory (`OOB == 0`).
"""

BASE_HARNESS_PY = '''"""Real general domain-agnostic `BaseInnerHarness` (A0) for Metron Layer 2."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import Any, Callable, Mapping, Sequence

from metron.actor.inner_harness import InnerSolveResult
from metron.actor.inner_templates import MAX_THIN_MEM_CHARS, run_codex_inner_solve
from metron.core.harbor import HarborTaskSpec


def _extract_pack_tier1_line(pack_md_path: Path) -> str:
    """Read ONLY Tier 1 YAML frontmatter summary from `domain_pack/PACK.md` (~1 line)."""
    if not pack_md_path.is_file():
        return ""
    lines = pack_md_path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return "domain_pack/PACK.md (read on demand)"
    name, summary = "", ""
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if ":" in line:
            k, v = (p.strip() for p in line.split(":", 1))
            if k == "name":
                name = v.strip("\\"'")
            elif k == "summary":
                summary = v.strip("\\"'")
    label = f"{name}: {summary}" if (name and summary) else (name or summary or "public domain conventions")
    return f"domain_pack/PACK.md — {label} (Tier 2/3 assets & scripts loaded on demand)"


class BaseInnerHarness:
    """General scientific inverse-design Inner-Harness (`base_v0`), cleanly subclassable."""

    def __init__(
        self,
        branch_dir: str | Path,
        *,
        parent_dirs: Sequence[str | Path] = (),
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.branch_dir = Path(branch_dir).resolve()
        self.chain_dirs: tuple[Path, ...] = tuple([Path(p).resolve() for p in parent_dirs] + [self.branch_dir])
        mp = self.branch_dir / "meta.json"
        self.meta: dict[str, Any] = dict(meta) if meta is not None else (
            json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
        )
        self.branch_id: str = str(self.meta.get("branch_id") or self.branch_dir.name)

    def collect_active_files(self, subdir: str) -> dict[str, Path]:
        merged: dict[str, Path] = {}
        for root in self.chain_dirs:
            sub = root / subdir
            if sub.is_dir():
                for pyfile in sorted(sub.glob("*.py")):
                    if not pyfile.name.startswith("_"):
                        merged[pyfile.name] = pyfile
        return merged

    def read_prompt_template(self) -> str:
        for root in reversed(self.chain_dirs):
            p = root / "prompt.md"
            if p.is_file() and p.read_text(encoding="utf-8").strip():
                return p.read_text(encoding="utf-8").strip()
        return ""

    def read_thin_mem(self) -> str:
        for root in reversed(self.chain_dirs):
            p = root / "thin_mem.md"
            if p.is_file() and p.read_text(encoding="utf-8").strip():
                return p.read_text(encoding="utf-8").strip()[:MAX_THIN_MEM_CHARS]
        return ""

    def extra_prompt_guidance(self, task_spec: HarborTaskSpec, work_dir: Path, max_calls: int) -> str:
        return ""

    def prepare_workspace(self, task_spec: HarborTaskSpec, work_dir: str | Path) -> dict[str, list[str]]:
        dst = Path(work_dir).resolve()
        dst.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, list[str]] = {
            "environment": [], "domain_pack": [], "tools": [], "policies": [], "thin_mem": [],
        }
        if task_spec.environment_dir.is_dir():
            for item in sorted(task_spec.environment_dir.iterdir()):
                if item.is_file() and item.name != "Dockerfile":
                    shutil.copy2(item, dst / item.name)
                    manifest["environment"].append(item.name)
                elif item.is_dir() and item.name == "domain_pack":
                    dp_dst = dst / "domain_pack"
                    if dp_dst.exists():
                        shutil.rmtree(dp_dst)
                    shutil.copytree(item, dp_dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                    for subf in sorted(dp_dst.rglob("*")):
                        if subf.is_file():
                            manifest["domain_pack"].append(subf.relative_to(dst).as_posix())
        for sub in ("tools", "policies"):
            active = self.collect_active_files(sub)
            if not active:
                continue
            sub_dst = dst / sub
            sub_dst.mkdir(parents=True, exist_ok=True)
            (sub_dst / "__init__.py").write_text("", encoding="utf-8")
            for fname, src_path in sorted(active.items()):
                shutil.copy2(src_path, sub_dst / fname)
                manifest[sub].append(f"{sub}/{fname}")
        thin = self.read_thin_mem()
        if thin:
            (dst / "thin_mem.md").write_text(thin + "\\n", encoding="utf-8")
            manifest["thin_mem"].append("thin_mem.md")
        return manifest

    def build_prompt(
        self, task_spec: HarborTaskSpec, work_dir: str | Path, max_calls: int, *,
        timeout_sec: float = 900.0, python_bin: str | None = None,
        manifest: Mapping[str, list[str]] | None = None,
    ) -> str:
        """Build 3-tier Progressive Disclosure + Letta 3-Tier Memory prompt (0 JSON/log dumps)."""
        wp, eff_py = Path(work_dir).resolve(), (python_bin or sys.executable)
        mf = dict(manifest or {})
        tools_l = mf.get("tools") or [f"tools/{k}" for k in sorted(self.collect_active_files("tools"))]
        pols_l = mf.get("policies") or [f"policies/{k}" for k in sorted(self.collect_active_files("policies"))]
        env_l = mf.get("environment") or ["candidate_schema.json"]
        dp_files = mf.get("domain_pack") or []
        pack_idx = _extract_pack_tier1_line(wp / "domain_pack" / "PACK.md") if (wp / "domain_pack" / "PACK.md").is_file() else ""
        sections = [
            self.read_prompt_template(),
            (
                f"## Active Task & Oracle Contract\\n"
                f"- **Task ID**: `{task_spec.task_id}` (domain: `{task_spec.domain_id}`, track: `{task_spec.track}`)\\n"
                f"- **MCP Server (`open_world_oracle`)**: `get_task_spec()`, `get_budget_status()`, "
                f"`oracle_evaluate(candidate)` (STRICT HARD BUDGET: {int(max_calls)} calls total)\\n"
                f"- **Python Interpreter**: `{eff_py}` (with `numpy`/`scipy`)\\n"
                f"- **Wall-Clock Budget**: ~{int(timeout_sec)}s total; keep each local script <= 45s.\\n"
                f"- **Staged Environment Files**: {env_l}"
            ),
        ]
        # Letta Tier 1 Core Memory (RAM, strictly bounded) + 1-line Progressive Disclosure index
        core_lines = []
        if pack_idx:
            core_lines.append(f"- **Public Domain Pack**: {pack_idx} (files: {dp_files})")
        if tools_l:
            core_lines.append(f"- **Active `tools/`**: {tools_l}")
        if pols_l:
            core_lines.append(f"- **Active `policies/`**: {pols_l}")
        core_lines.append(
            "- **Archival / Recall Memory (0 resident tokens)**: load `domain_pack/assets/*.json` and "
            "`domain_pack/scripts/*.py` on demand in Python; raw traces & lineage live outside RAM."
        )
        sections.append("## Core Memory & Progressive Disclosure Index\\n" + "\\n".join(core_lines))
        thin = self.read_thin_mem()
        if thin:
            sections.append(f"## Thin-Mem (<= {MAX_THIN_MEM_CHARS} chars)\\n{thin}")
        extra = self.extra_prompt_guidance(task_spec, wp, max_calls).strip()
        if extra:
            sections.append(f"## Specialized Branch Guidance (`{self.branch_id}`)\\n{extra}")
        sections.append(f"## Task Specification (`instruction.md`)\\n{task_spec.instruction_md.strip()}")
        return "\\n\\n".join(s for s in sections if s.strip()) + "\\n"

    def solve(
        self, task_spec: HarborTaskSpec, *, work_dir: str | Path, max_calls: int = 10,
        timeout_sec: float = 900.0, codex_model: str = "gpt-6.2-sol", reasoning_effort: str = "high",
        runner_fn: Callable[..., Mapping[str, Any]] | None = None,
        codex_bin: str | None = None, python_bin: str | None = None,
    ) -> InnerSolveResult:
        wp, eff_py = Path(work_dir).resolve(), (python_bin or sys.executable)
        manifest = self.prepare_workspace(task_spec, wp)
        prompt = self.build_prompt(
            task_spec, wp, max_calls, timeout_sec=timeout_sec, python_bin=eff_py, manifest=manifest
        )
        if runner_fn is not None:
            raw = dict(runner_fn(
                harness=self, task_spec=task_spec, work_dir=wp, prompt=prompt,
                max_calls=max_calls, manifest=manifest,
            ))
        else:
            raw = run_codex_inner_solve(
                task_spec=task_spec, work_dir=wp, prompt=prompt, max_calls=max_calls,
                timeout_sec=timeout_sec, codex_model=codex_model, reasoning_effort=reasoning_effort,
                codex_bin=codex_bin, python_bin=eff_py,
            )
        raw.setdefault("task_id", task_spec.task_id)
        return self.post_process_trace(raw, wp)

    def post_process_trace(self, raw_result: Mapping[str, Any], work_dir: str | Path) -> InnerSolveResult:
        wp = Path(work_dir).resolve()
        ws_files = tuple(sorted(
            str(p.relative_to(wp)) for p in wp.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        )) if wp.is_dir() else ()
        oob = int(raw_result.get("oob_count", 0) or 0)
        passed = bool(raw_result.get("passed", False))
        err = raw_result.get("error")
        if oob > 0:
            passed, err = False, f"OOB_VIOLATION: oob_count={oob}"
        return InnerSolveResult(
            task_id=str(raw_result.get("task_id") or ""), branch_id=self.branch_id,
            passed=passed, calls_used=int(raw_result.get("calls_used", 0) or 0),
            first_pass_call=raw_result.get("first_pass_call"),
            best_min_margin=raw_result.get("best_min_margin"),
            best_primary_score=raw_result.get("best_primary_score"),
            best_candidate=raw_result.get("best_candidate"),
            best_report=dict(raw_result.get("best_report") or {}),
            oob_count=oob, shell_command_count=int(raw_result.get("shell_command_count", 0) or 0),
            wall_sec=float(raw_result.get("wall_sec", 0.0) or 0.0),
            timed_out=bool(raw_result.get("timed_out", False)),
            trajectory_jsonl=str(raw_result.get("trajectory_jsonl") or ""),
            mcp_ledger_jsonl=str(raw_result.get("mcp_ledger_jsonl") or ""),
            workspace_files=ws_files, error=str(err) if err else None,
            metadata=dict(raw_result.get("metadata") or {}),
        )
'''


def _summarize_oracle_ledger(ledger_text: str) -> dict[str, Any]:
    evals: list[dict[str, Any]] = []
    for raw in ledger_text.splitlines():
        s = raw.strip()
        if s.startswith("{"):
            try:
                rec = json.loads(s)
                if rec.get("event") == "eval":
                    evals.append(rec)
            except json.JSONDecodeError:
                pass
    passed_evals = [
        e for e in evals
        if bool((e.get("result") or {}).get("passed", False))
        and not (e.get("result") or {}).get("error")
    ]
    best_passed = len(passed_evals) > 0
    best_primary = best_margin = best_cand = None
    best_rep: dict[str, Any] = {}
    best_key: tuple[int, int, float, float] | None = None
    for e in (passed_evals if best_passed else evals):
        res = dict(e.get("result") or {})
        key = eval_rank_key(res)
        if best_key is None or key > best_key:
            best_key = key
            p, m = res.get("primary_score"), res.get("min_margin")
            best_primary = float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) else None
            best_margin = float(m) if isinstance(m, (int, float)) and not isinstance(m, bool) else None
            best_cand, best_rep = e.get("candidate"), res
    return {
        "calls_used": len(evals), "passed": best_passed,
        "first_pass_call": int(passed_evals[0]["call_index"]) if passed_evals else None,
        "best_primary_score": best_primary, "best_min_margin": best_margin,
        "best_candidate": best_cand, "best_report": best_rep,
    }


def run_codex_inner_solve(
    *, task_spec: HarborTaskSpec, work_dir: Path, prompt: str, max_calls: int = 10,
    timeout_sec: float = 900.0, codex_model: str = "gpt-6.2-sol", reasoning_effort: str = "high",
    codex_bin: str | None = None, python_bin: str | None = None,
) -> dict[str, Any]:
    """Execute real `codex exec` paired with tamper-proof `blackbox_mcp.py` (`OOB == 0`)."""
    eff_codex, eff_py = resolve_codex_bin(codex_bin), os.path.abspath(python_bin or sys.executable)
    oracle_source = extract_harbor_oracle_source(task_spec)
    mcp_script = Path(__file__).resolve().parents[1] / "generator" / "blackbox_mcp.py"
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="metron_inner_sealed_") as sealed_s:
        sealed = Path(sealed_s)
        task_file, ledger_file, out_msg = sealed / "task.json", sealed / "oracle_ledger.jsonl", sealed / "last_message.txt"
        task_file.write_text(json.dumps({
            "task_id": task_spec.task_id, "title": str(task_spec.metadata.get("title") or task_spec.task_id),
            "subdomain": task_spec.domain_id, "track": task_spec.track,
            "problem_statement": task_spec.instruction_md, "candidate_schema": task_spec.candidate_schema,
            "verifier_source": oracle_source,
        }, ensure_ascii=False), encoding="utf-8")
        v_timeout = max(30.0, float(getattr(task_spec, "verifier_timeout_sec", 60.0) or 60.0))
        mcp_args = [
            str(mcp_script), "--task-json", str(task_file), "--ledger", str(ledger_file),
            "--max-calls", str(int(max_calls)), "--verify-timeout-sec", str(v_timeout),
        ]
        cmd = [
            eff_codex, "exec", "--approve-for-me", "--skip-git-repo-check", "--ephemeral", "--trust",
            "-m", str(codex_model), "-c", f'model_reasoning_effort="{reasoning_effort}"',
            "-C", str(work_dir.resolve()), "--json", "-o", str(out_msg),
            "-c", f'mcp_servers.open_world_oracle.command="{eff_py}"',
            "-c", f"mcp_servers.open_world_oracle.args={json.dumps(mcp_args)}", prompt,
        ]
        env = default_codex_env()
        for k in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "TORCH_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
        ):
            env.setdefault(k, "2")

        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        timed_out, turn_done, err_msg = False, threading.Event(), None
        try:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1, env=env,
            )
        except Exception as exc:
            return {
                "passed": False, "calls_used": 0, "first_pass_call": None, "best_min_margin": None,
                "best_primary_score": None, "best_candidate": None, "best_report": {}, "oob_count": 0,
                "shell_command_count": 0, "wall_sec": round(time.monotonic() - t0, 2), "timed_out": False,
                "trajectory_jsonl": "", "mcp_ledger_jsonl": "", "error": f"codex_launch_error: {exc}",
            }

        def _drain(stream: Any, buf: list[str], watch_done: bool) -> None:
            for line in stream:
                buf.append(line)
                if watch_done and '"turn.completed"' in line:
                    try:
                        if json.loads(line.strip()).get("type") == "turn.completed":
                            turn_done.set()
                    except json.JSONDecodeError:
                        pass

        t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_lines, True), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_lines, False), daemon=True)
        t_out.start()
        t_err.start()
        deadline = t0 + max(15.0, float(timeout_sec))
        while proc.poll() is None:
            if turn_done.is_set() or time.monotonic() >= deadline:
                timed_out = not turn_done.is_set()
                try:
                    proc.wait(timeout=8.0 if turn_done.is_set() else 0.1)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                break
            time.sleep(0.25)
        t_out.join(timeout=3.0)
        t_err.join(timeout=3.0)

        traj_text = "".join(stdout_lines)
        ledger_text = ledger_file.read_text(encoding="utf-8") if ledger_file.is_file() else ""
        tel, summary = parse_codex_jsonl_events(traj_text), _summarize_oracle_ledger(ledger_text)
        if summary["calls_used"] == 0:
            err_msg = f"MCP_ZERO_CALLS_INFRA_ERROR: {''.join(stderr_lines).strip()[-280:] or '0 oracle calls'}"
        if summary["best_candidate"] is not None and not (work_dir / "candidate.json").is_file():
            (work_dir / "candidate.json").write_text(
                json.dumps(summary["best_candidate"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        return {
            **summary, "oob_count": int(tel["oob_count"]), "shell_command_count": int(tel["shell_command_count"]),
            "wall_sec": round(time.monotonic() - t0, 2), "timed_out": timed_out,
            "trajectory_jsonl": traj_text, "mcp_ledger_jsonl": ledger_text, "error": err_msg,
            "metadata": {"model": codex_model, "reasoning_effort": reasoning_effort, "max_calls": int(max_calls)},
        }


extract_harbor_verifier_source = extract_harbor_oracle_source
