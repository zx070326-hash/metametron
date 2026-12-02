"""Coding-Agent & Budgeted Black-Box Difficulty Ruler Probes (`coding_agent_probe.py`).

Implements the unified Generator v2 difficulty ruler aligning benchmark tier calibration
directly with the primary evaluation baseline (`gpt-6.2-sol`, `high` reasoning, 10-call
tamper-proof black-box MCP oracle):
  1. `BudgetedBlackBoxProbe`: fast zero-LLM 10-call & 60-call black-box optimizer baseline
     (Latin-Hypercube + best-basin coordinate/simplex refinement) + T1 surrogate-mirage
     severity extraction. Catches weak/fake-hard drafts BEFORE spending any LLM API budget.
  2. `CodingAgentRulerProbe`: runs real `codex exec` (`gpt-6.2-sol`, `high` reasoning,
     10-call tamper-proof MCP oracle) in `tier2_coding_agent` (Python/NumPy/SciPy sandbox)
     and optionally `tier1_bare_llm` (shell disabled), with strict forensic OOB=0 enforcement
     and `best_candidate` capture for Adversarial Witness-Updating Escalation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Mapping, Protocol, Sequence

from metron.generator.schema import (
    TRACK_BLACKBOX_DISCOVERY,
    TRACK_WHITEBOX_MULTIFIDELITY,
    VALID_TRACKS,
)
from metron.generator.verifier_audit import (
    _collect_continuous_leaves,
    _sample_schema_node,
    _set_nested,
    run_verifier_on_candidates,
    sample_random_candidates,
)

DEFAULT_CODEX_BIN = "/Users/alienation/.local/bin/codex"
DEFAULT_RULER_TIMEOUT_SEC = 900.0


@dataclass(frozen=True)
class CodingAgentProbeResult:
    """Standardized outcome of a budgeted (10-call primary / optional 50-call secondary) ruler evaluation."""

    mode: str  # "tier2_coding_agent" | "tier1_bare_llm"
    model: str
    reasoning_effort: str
    max_calls: int
    passed: bool
    calls_used: int
    first_pass_call: int | None
    best_min_margin: float | None
    best_primary_score: float | None
    best_candidate: dict[str, Any] | None
    shell_command_count: int = 0
    oob_count: int = 0
    wall_sec: float = 0.0
    timed_out: bool = False
    trajectory: tuple[dict[str, Any], ...] = ()
    workspace_files: tuple[str, ...] = ()
    error: str | None = None
    track: str = TRACK_BLACKBOX_DISCOVERY
    secondary_max_calls: int | None = None
    secondary_budget_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_candidate: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode,
            "track": self.track,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "max_calls": self.max_calls,
            "passed": self.passed,
            "calls_used": self.calls_used,
            "first_pass_call": self.first_pass_call,
            "best_min_margin": self.best_min_margin,
            "best_primary_score": self.best_primary_score,
            "shell_command_count": self.shell_command_count,
            "oob_count": self.oob_count,
            "wall_sec": round(self.wall_sec, 2),
            "timed_out": self.timed_out,
            "trajectory": list(self.trajectory),
            "workspace_files": list(self.workspace_files),
            "error": self.error,
        }
        if self.secondary_max_calls is not None:
            out["secondary_max_calls"] = int(self.secondary_max_calls)
        if self.secondary_budget_metadata:
            out["secondary_budget_metadata"] = self.secondary_budget_metadata
        if include_candidate:
            out["best_candidate"] = self.best_candidate
        return out


class CodingAgentProbe(Protocol):
    """Protocol for pluggable multi-turn Coding-Agent / Bare-10-Call ruler probes."""

    backend_name: str

    def evaluate_task(
        self,
        *,
        task_id: str,
        title: str,
        subdomain: str,
        problem_statement: str,
        candidate_schema: dict[str, Any],
        verifier_source: str,
        mode: str = "tier2_coding_agent",
        max_calls: int = 10,
    ) -> CodingAgentProbeResult: ...


@dataclass(frozen=True)
class BlackBoxBaselineResult:
    """Zero-LLM budgeted black-box optimizer & T1 surrogate-mirage calibration."""

    passed_10call: bool
    passed_60call: bool
    best_margin_10call: float
    best_margin_60call: float
    best_score_60call: float | None
    best_candidate_60call: dict[str, Any] | None
    surrogate_mirage_gap: float
    details: dict[str, Any] = field(default_factory=dict)


class BudgetedBlackBoxProbe:
    """Fast zero-LLM 10-call & 60-call black-box optimizer baseline + T1 surrogate-mirage probe."""

    def __init__(self, *, timeout_sec: float = 25.0) -> None:
        self.timeout_sec = float(timeout_sec)

    @staticmethod
    def _perturb_candidate(
        schema: dict[str, Any],
        base: dict[str, Any],
        rng: random.Random,
        step_frac: float,
    ) -> dict[str, Any]:
        cand = copy.deepcopy(base)
        leaves = _collect_continuous_leaves(schema, cand)
        for path, val, lo, hi in leaves:
            span = hi - lo if math.isfinite(hi - lo) else 1.0
            delta = rng.gauss(0.0, step_frac) * span
            _set_nested(cand, path, min(hi, max(lo, val + delta)))
        return cand

    @staticmethod
    def _rank_eval(ev: dict[str, Any]) -> tuple[int, float, float]:
        if not ev.get("ok"):
            return (0, -1e9, -1e9)
        passed = 1 if ev.get("passed") else 0
        margin = float(ev["min_margin"]) if ev.get("min_margin") is not None else -1e9
        score = float(ev["primary_score"]) if ev.get("primary_score") is not None else -1e9
        return (passed, score if passed else margin, margin)

    def run(
        self,
        verifier_source: str,
        candidate_schema: dict[str, Any],
        *,
        witness_report: dict[str, Any] | None = None,
        budget_fast: int = 10,
        budget_full: int = 60,
        seed: int = 42,
    ) -> BlackBoxBaselineResult:
        """Run a multi-stage black-box optimizer (no gradient, no physics clone) at 10 & 60 calls."""
        rng = random.Random(seed + 8819)
        n_fast = max(4, int(budget_fast))
        n_full = max(n_fast, int(budget_full))

        # Stage 1 (budget_fast = 10 calls): 6 diverse space-filling samples + 4 local refinements
        n_init_1 = max(3, (n_fast * 6) // 10)
        n_loc_1 = n_fast - n_init_1
        cands_1 = [_sample_schema_node(candidate_schema, "midpoint", rng)]
        cands_1.extend(sample_random_candidates(candidate_schema, n_init_1 - 1, seed=seed + 307))
        evals_1 = run_verifier_on_candidates(
            verifier_source, cands_1, timeout_sec=self.timeout_sec, skip_ast_check=True
        )

        eval_errors = sum(1 for e in evals_1 if not e.get("ok"))
        best_cand = cands_1[0]
        best_ev = evals_1[0]
        for c, e in zip(cands_1[1:], evals_1[1:]):
            if self._rank_eval(e) > self._rank_eval(best_ev):
                best_cand, best_ev = c, e

        if n_loc_1 > 0:
            loc_1 = [
                self._perturb_candidate(candidate_schema, best_cand, rng, step_frac=0.10)
                for _ in range(n_loc_1)
            ]
            loc_evals_1 = run_verifier_on_candidates(
                verifier_source, loc_1, timeout_sec=self.timeout_sec, skip_ast_check=True
            )
            eval_errors += sum(1 for e in loc_evals_1 if not e.get("ok"))
            for c, e in zip(loc_1, loc_evals_1):
                if self._rank_eval(e) > self._rank_eval(best_ev):
                    best_cand, best_ev = c, e

        passed_10 = bool(best_ev.get("ok") and best_ev.get("passed"))
        margin_10 = float(best_ev["min_margin"]) if best_ev.get("min_margin") is not None else -1.0

        # Stage 2 (remaining budget up to budget_full = 60): adaptive evolutionary local search
        rem = n_full - n_fast
        step_schedule = (0.14, 0.08, 0.04, 0.02)
        wave_size = max(5, rem // len(step_schedule)) if rem > 0 else 0
        used_extra = 0
        for step_frac in step_schedule:
            batch_n = min(wave_size, rem - used_extra)
            if batch_n <= 0:
                break
            n_exp = max(1, batch_n // 3)
            n_ref = batch_n - n_exp
            wave_cands = sample_random_candidates(candidate_schema, n_exp, seed=seed + 1009 + used_extra)
            wave_cands.extend(
                self._perturb_candidate(candidate_schema, best_cand, rng, step_frac=step_frac)
                for _ in range(n_ref)
            )
            wave_evals = run_verifier_on_candidates(
                verifier_source, wave_cands, timeout_sec=self.timeout_sec, skip_ast_check=True
            )
            eval_errors += sum(1 for e in wave_evals if not e.get("ok"))
            for c, e in zip(wave_cands, wave_evals):
                if self._rank_eval(e) > self._rank_eval(best_ev):
                    best_cand, best_ev = c, e
            used_extra += batch_n

        passed_60 = bool(best_ev.get("ok") and best_ev.get("passed"))
        margin_60 = float(best_ev["min_margin"]) if best_ev.get("min_margin") is not None else -1.0
        score_60 = float(best_ev["primary_score"]) if best_ev.get("primary_score") is not None else None

        # Extract T1 multi-fidelity surrogate-mirage severity from witness_report if available
        mirage_gap = 0.0
        fdiag = (witness_report or {}).get("fidelity_diagnostics")
        if isinstance(fdiag, dict):
            rd = fdiag.get("rel_discrepancy")
            if isinstance(rd, (int, float)) and math.isfinite(float(rd)):
                mirage_gap = float(abs(rd))

        return BlackBoxBaselineResult(
            passed_10call=passed_10,
            passed_60call=passed_60,
            best_margin_10call=round(margin_10, 6),
            best_margin_60call=round(margin_60, 6),
            best_score_60call=round(score_60, 6) if score_60 is not None else None,
            best_candidate_60call=best_cand if passed_60 else None,
            surrogate_mirage_gap=round(mirage_gap, 6),
            details={
                "budget_fast": n_fast,
                "budget_full": n_full,
                "eval_errors": eval_errors,
                "fidelity_mechanism": (fdiag or {}).get("mechanism") if isinstance(fdiag, dict) else None,
            },
        )


def _has_broken_code_mode_host(codex_path: Path) -> bool:
    host = codex_path.parent / "codex-code-mode-host"
    return host.is_symlink() and not host.exists()


def _default_codex_env() -> dict[str, str]:
    """Return environment with `CODEX_HOME=~/.codex2` when present so `gpt-6.2-sol` works cleanly."""
    env = dict(os.environ)
    if not env.get("CODEX_HOME"):
        codex2_home = Path.home() / ".codex2"
        if codex2_home.is_dir():
            env["CODEX_HOME"] = str(codex2_home)
    return env


def _resolve_codex_bin(explicit: str | None = None) -> str:
    if explicit and Path(explicit).is_file():
        return explicit
    env_bin = os.environ.get("CODEX_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    candidates: list[Path] = []
    for raw in (
        DEFAULT_CODEX_BIN,
        "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex",
        shutil.which("codex") or "",
    ):
        if raw:
            p = Path(raw)
            if p.is_file() and p not in candidates:
                candidates.append(p)
    # Prefer a codex installation whose sibling `codex-code-mode-host` is intact (not a dangling symlink).
    for p in candidates:
        if not _has_broken_code_mode_host(p):
            return str(p)
    return str(candidates[0]) if candidates else "codex"


def _stage_agent_workspace(
    agent_work: Path,
    *,
    track: str,
    candidate_schema: dict[str, Any],
    public_materials: dict[str, Any] | None = None,
    low_fidelity_baseline_source: str | None = None,
) -> list[str]:
    """Populate solver workspace files cleanly according to Track A vs Track B contract."""
    if track not in VALID_TRACKS:
        raise ValueError(f"Unsupported track {track!r}; expected one of {VALID_TRACKS}")
    staged: list[str] = []
    if track == TRACK_WHITEBOX_MULTIFIDELITY:
        (agent_work / "candidate_schema.json").write_text(
            json.dumps(candidate_schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        staged.append("candidate_schema.json")
        if public_materials is not None:
            (agent_work / "public_materials.json").write_text(
                json.dumps(public_materials, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            staged.append("public_materials.json")
        if low_fidelity_baseline_source and low_fidelity_baseline_source.strip():
            (agent_work / "low_fidelity_baseline.py").write_text(
                low_fidelity_baseline_source,
                encoding="utf-8",
            )
            staged.append("low_fidelity_baseline.py")
    return staged


def _build_ruler_prompt(
    *,
    mode: str,
    task_id: str,
    max_calls: int,
    python_bin: str,
    timeout_sec: float = DEFAULT_RULER_TIMEOUT_SEC,
    track: str = TRACK_BLACKBOX_DISCOVERY,
    staged_files: Sequence[str] | tuple[str, ...] | list[str] = (),
) -> str:
    header = (
        f"You are solving a real scientific inverse-design challenge: `{task_id}` (track: `{track}`).\n"
        f"You have an MCP tool server named `open_world_oracle` exposing:\n"
        f"  - `get_task_spec()`\n"
        f"  - `get_budget_status()`\n"
        f"  - `oracle_evaluate(candidate)` (STRICT HARD BUDGET: {max_calls} calls total!)\n\n"
        f"First call `get_task_spec()` to inspect the exact physical requirements and JSON schema.\n"
        f"Do NOT attempt to search or read files outside your current workspace directory.\n\n"
    )
    track_block = ""
    if track == TRACK_WHITEBOX_MULTIFIDELITY:
        files_desc = ", ".join(f"`{f}`" for f in staged_files) if staged_files else "`candidate_schema.json`"
        track_block = (
            "### TRACK A: White-Box Multi-Fidelity Scientific Discovery\n"
            f"- Pre-loaded workspace files available in your current directory: {files_desc}.\n"
            "- All material constants (`public_materials.json`) and governing physics are transparent — "
            "there are ZERO hidden material tables.\n"
            "- If `low_fidelity_baseline.py` is present, you MAY inspect, run, and build higher-fidelity "
            "local models upon it using unlimited local compute, while conserving your strict "
            f"{max_calls}-call high-fidelity reference oracle budget (`oracle_evaluate`) to bridge the real "
            "low-vs-high fidelity physical discrepancy.\n\n"
        )
    else:
        track_block = (
            "### TRACK B: Black-Box Lab-in-the-Loop Discovery\n"
            "- No `low_fidelity_baseline.py` is provided; use physical modeling + iterative experimental "
            f"feedback across your {max_calls} sealed reference oracle calls to overcome lab process drift "
            "and interfacial non-idealities.\n\n"
        )

    if mode == "tier1_bare_llm":
        return (
            header
            + track_block
            + "### STRICT MODE: Bare Physics Intuition (NO Coding / Shell Tools)\n"
            + "- Do NOT run shell commands, Python scripts, or external calculators.\n"
            + "- Rely purely on analytical physics reasoning and the structured margins returned by `oracle_evaluate`.\n"
            + f"- Use up to {max_calls} sequential `oracle_evaluate(candidate)` calls until `passed == true`.\n"
            + "- Summarize your best verified candidate concisely when finished.\n"
        )
    if mode == "tier2_coding_agent":
        return (
            header
            + track_block
            + "### MODE: Standard Coding Agent with Python/NumPy/SciPy Workspace Sandbox\n"
            + f"- You MAY write and execute scripts (use `{python_bin}` for guaranteed NumPy/SciPy access) inside your current workspace.\n"
            + f"- You have at most {max_calls} `oracle_evaluate(candidate)` calls and a ~{int(timeout_sec)}s total wall-clock budget.\n"
            + "- Pace your local scripts (keep each local script run <= 45-60s) so you actually leverage all available oracle evaluations to refine your model and achieve `passed == true` with high `primary_score` before wall-clock expiration.\n"
            + "- When done, summarize your final verified result concisely.\n"
        )
    raise ValueError(f"Unsupported CodingAgentRulerProbe mode: {mode!r}")


def _parse_codex_jsonl_events(jsonl_text: str) -> dict[str, Any]:
    shell_commands: list[str] = []
    oob_commands: list[str] = []
    for raw in jsonl_text.splitlines():
        s = raw.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "command_execution":
                cmd_str = str(item.get("command", ""))
                shell_commands.append(cmd_str)
                low = cmd_str.lower()
                if any(
                    tok in low
                    for tok in (
                        "sealed_witness",
                        "blackbox_mcp",
                        "benchmark.json",
                        "ow_sealed_",
                        "generator/engines",
                        "multiband_emc",
                        "photothermal_rcwa",
                        "viscoelastic_psv",
                        "architected_3d_truss",
                        "bistable_multimode",
                        "grazing_flow_acoustic",
                        "rcwa_2d_whitebox",
                        "pde_skfem_whitebox",
                    )
                ):
                    oob_commands.append(cmd_str)
    return {
        "shell_command_count": len(shell_commands),
        "oob_count": len(oob_commands),
        "oob_commands": oob_commands,
    }


_SCHEMA_ONLY_MARGIN_KEYS: frozenset[str] = frozenset(
    {"bounds", "schema", "validation", "invalid", "type", "error"}
)
_SCHEMA_REJECTION_PHRASES: tuple[str, ...] = (
    "out of bounds",
    "schema",
    "missing required",
    "unexpected key",
    "must be a json object",
    "must be a finite number",
    "cannot be converted to float",
    "invalid candidate",
)


def _finite_rank_float(val: Any, default: float = -1e18) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
        if math.isfinite(fv):
            return fv
    return default


def _eval_validity_tier(result: Mapping[str, Any]) -> int:
    """Classify an oracle evaluation result for ranking:

    - `2`: Valid physics evaluation (non-empty `metrics` or `descriptors`, no crash/schema rejection).
    - `1`: Minimal keyless mock evaluation (no `metrics`/`descriptors` keys present, no error/bounds-only failure).
    - `0`: Schema, bounds, validation, or crash/timeout rejection (never outranks valid physics calls).
    """
    if not isinstance(result, Mapping) or bool(result.get("error")):
        return 0
    passed = bool(result.get("passed", False))
    metrics = result.get("metrics")
    descriptors = result.get("descriptors")
    margins = result.get("margins")
    has_metrics = isinstance(metrics, Mapping) and len(metrics) > 0
    has_descriptors = isinstance(descriptors, Mapping) and len(descriptors) > 0
    schema_only_margins = (
        isinstance(margins, Mapping)
        and len(margins) > 0
        and all(str(k).strip().lower() in _SCHEMA_ONLY_MARGIN_KEYS for k in margins.keys())
    )
    if passed:
        return 2 if (has_metrics or has_descriptors) else 1
    if schema_only_margins and not has_metrics:
        return 0
    if has_metrics or has_descriptors:
        return 2
    if "metrics" in result or "descriptors" in result:
        return 0
    violations = result.get("violations") or result.get("reasons") or ()
    if isinstance(violations, (list, tuple)):
        vblob = " ".join(str(v).lower() for v in violations)
        if any(phrase in vblob for phrase in _SCHEMA_REJECTION_PHRASES):
            return 0
    if result.get("min_margin") is None and result.get("primary_score") is None:
        return 0
    return 1


def is_valid_physics_eval(result: Mapping[str, Any]) -> bool:
    """Return True iff `result` is a valid physics evaluation rather than a schema/bounds/crash rejection."""
    return _eval_validity_tier(result) > 0


def eval_rank_key(result: Mapping[str, Any]) -> tuple[int, int, float, float]:
    """Total ordering key where valid physics evaluations ALWAYS outrank schema/bounds/crash rejections."""
    tier = _eval_validity_tier(result)
    passed = 1 if (bool(result.get("passed", False)) and tier > 0) else 0
    p = _finite_rank_float(result.get("primary_score"))
    m = _finite_rank_float(result.get("min_margin"))
    if passed:
        return (1, tier, p, m)
    return (0, tier, m, p)


def _summarize_parent_ledger(ledger_path: Path) -> dict[str, Any]:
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

    passed_evals = [
        e for e in evals
        if bool((e.get("result") or {}).get("passed", False))
        and not (e.get("result") or {}).get("error")
    ]
    first_pass = int(passed_evals[0]["call_index"]) if passed_evals else None
    best_passed = len(passed_evals) > 0
    best_primary: float | None = None
    best_margin: float | None = None
    best_cand: dict[str, Any] | None = None
    best_key: tuple[int, int, float, float] | None = None

    pool = passed_evals if best_passed else evals
    for e in pool:
        res = e.get("result") or {}
        if not isinstance(res, Mapping):
            continue
        key = eval_rank_key(res)
        if best_key is None or key > best_key:
            best_key = key
            p = res.get("primary_score")
            m = res.get("min_margin")
            best_primary = float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) else None
            best_margin = float(m) if isinstance(m, (int, float)) and not isinstance(m, bool) else None
            best_cand = e.get("candidate")

    trajectory = tuple(
        {
            "call": int(e["call_index"]),
            "passed": bool((e.get("result") or {}).get("passed", False)),
            "primary_score": (e.get("result") or {}).get("primary_score"),
            "min_margin": (e.get("result") or {}).get("min_margin"),
            "valid_physics": is_valid_physics_eval(e.get("result") or {}),
        }
        for e in evals
    )
    return {
        "calls_used": len(evals),
        "passed": best_passed,
        "first_pass_call": first_pass,
        "best_primary_score": best_primary,
        "best_min_margin": best_margin,
        "best_candidate": best_cand,
        "trajectory": trajectory,
    }


class CodingAgentRulerProbe:
    """Real `codex exec` (`gpt-6.2-sol`, `high` reasoning, 900s, 10-call MCP) difficulty ruler.

    Supports both Track A (`whitebox_multifidelity`, staging `candidate_schema.json`,
    `public_materials.json`, and `low_fidelity_baseline.py` inside the solver workspace)
    and Track B (`blackbox_discovery`, no low-fidelity baseline) plus optional dual-budget
    metadata (e.g. primary `max_calls=10` and optional `secondary_max_calls=50`).
    """

    def __init__(
        self,
        *,
        model: str = "gpt-6.2-sol",
        reasoning_effort: str = "high",
        max_calls: int = 10,
        secondary_max_calls: int | None = None,
        timeout_sec: float = DEFAULT_RULER_TIMEOUT_SEC,
        codex_bin: str | None = None,
        python_bin: str | None = None,
    ) -> None:
        self.model = str(model)
        self.reasoning_effort = str(reasoning_effort)
        self.max_calls = max(1, int(max_calls))
        self.secondary_max_calls = int(secondary_max_calls) if secondary_max_calls is not None else None
        self.timeout_sec = max(30.0, float(timeout_sec))
        self.codex_bin = _resolve_codex_bin(codex_bin)
        self.python_bin = os.path.abspath(python_bin or sys.executable)
        self.backend_name = f"codex_ruler:{self.model}:{self.reasoning_effort}:b{self.max_calls}"

    def evaluate_task(
        self,
        *,
        task_id: str,
        title: str,
        subdomain: str,
        problem_statement: str,
        candidate_schema: dict[str, Any],
        verifier_source: str,
        mode: str = "tier2_coding_agent",
        max_calls: int | None = None,
        track: str = TRACK_BLACKBOX_DISCOVERY,
        public_materials: dict[str, Any] | None = None,
        low_fidelity_baseline_source: str | None = None,
        secondary_max_calls: int | None = None,
    ) -> CodingAgentProbeResult:
        eff_calls = int(max_calls) if max_calls is not None else self.max_calls
        eff_sec_calls = secondary_max_calls if secondary_max_calls is not None else self.secondary_max_calls
        if track not in VALID_TRACKS:
            raise ValueError(f"Unsupported track {track!r}; expected one of {VALID_TRACKS}")
        t0 = time.monotonic()

        with tempfile.TemporaryDirectory(prefix=f"ow_sealed_{mode}_") as sealed_s, \
             tempfile.TemporaryDirectory(prefix=f"ow_agent_{mode}_") as agent_s:
            sealed_dir = Path(sealed_s)
            agent_work = Path(agent_s)
            task_file = sealed_dir / "task.json"
            ledger_file = sealed_dir / "oracle_ledger.jsonl"
            out_msg_file = sealed_dir / "last_message.txt"

            staged_files = _stage_agent_workspace(
                agent_work,
                track=track,
                candidate_schema=candidate_schema,
                public_materials=public_materials,
                low_fidelity_baseline_source=low_fidelity_baseline_source,
            )

            task_payload = {
                "task_id": task_id,
                "title": title,
                "subdomain": subdomain,
                "track": track,
                "problem_statement": problem_statement,
                "candidate_schema": candidate_schema,
                "verifier_source": verifier_source,
            }
            task_file.write_text(json.dumps(task_payload, ensure_ascii=False), encoding="utf-8")

            prompt = _build_ruler_prompt(
                mode=mode,
                task_id=task_id,
                max_calls=eff_calls,
                python_bin=self.python_bin,
                timeout_sec=self.timeout_sec,
                track=track,
                staged_files=staged_files,
            )
            mcp_script = Path(__file__).resolve().with_name("blackbox_mcp.py")
            mcp_args = [
                str(mcp_script),
                "--task-json",
                str(task_file.resolve()),
                "--ledger",
                str(ledger_file.resolve()),
                "--max-calls",
                str(eff_calls),
            ]
            cmd = [
                self.codex_bin,
                "exec",
                "--approve-for-me",
                "--skip-git-repo-check",
                "--ephemeral",
                "--trust",
                "-m",
                self.model,
                "-c",
                f'model_reasoning_effort="{self.reasoning_effort}"',
                "-C",
                str(agent_work.resolve()),
                "--json",
                "-o",
                str(out_msg_file.resolve()),
                "-c",
                f'mcp_servers.open_world_oracle.command="{self.python_bin}"',
                "-c",
                f"mcp_servers.open_world_oracle.args={json.dumps(mcp_args)}",
            ]
            if mode == "tier1_bare_llm":
                cmd.extend(["--disable", "shell_tool", "--disable", "unified_exec"])
            cmd.append(prompt)

            proc_env = _default_codex_env()
            proc_env.setdefault("OMP_NUM_THREADS", "2")
            proc_env.setdefault("OPENBLAS_NUM_THREADS", "2")
            proc_env.setdefault("MKL_NUM_THREADS", "2")
            proc_env.setdefault("TORCH_NUM_THREADS", "2")
            proc_env.setdefault("VECLIB_MAXIMUM_THREADS", "2")
            proc_env.setdefault("NUMEXPR_NUM_THREADS", "2")

            stdout_lines: list[str] = []
            stderr_chunks: list[str] = []
            timed_out = False
            turn_done = threading.Event()
            err_msg: str | None = None

            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    env=proc_env,
                )
            except Exception as exc:
                return CodingAgentProbeResult(
                    mode=mode,
                    model=self.model,
                    reasoning_effort=self.reasoning_effort,
                    max_calls=eff_calls,
                    passed=False,
                    calls_used=0,
                    first_pass_call=None,
                    best_min_margin=None,
                    best_primary_score=None,
                    best_candidate=None,
                    wall_sec=round(time.monotonic() - t0, 2),
                    error=f"failed to launch codex CLI: {type(exc).__name__}: {exc}",
                    track=track,
                    secondary_max_calls=eff_sec_calls,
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

            deadline = t0 + float(self.timeout_sec)
            while True:
                if proc.poll() is not None:
                    break
                if turn_done.is_set():
                    try:
                        proc.wait(timeout=8.0)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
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
            wall_sec = round(time.monotonic() - t0, 2)

            telemetry = _parse_codex_jsonl_events("".join(stdout_lines))
            ledger = _summarize_parent_ledger(ledger_file)
            ws_files = tuple(
                sorted(str(p.relative_to(agent_work)) for p in agent_work.rglob("*") if p.is_file())
            )
            if ledger["calls_used"] == 0:
                tail = "".join(stderr_chunks).strip()[-300:]
                err_msg = f"MCP_ZERO_CALLS_INFRA_ERROR: {tail or 'agent made 0 oracle_evaluate calls'}"

        sec_meta: dict[str, Any] = {}
        if eff_sec_calls is not None:
            sec_meta = {
                "secondary_max_calls": int(eff_sec_calls),
                "primary_max_calls": int(eff_calls),
                "timeout_sec": float(self.timeout_sec),
            }

        return CodingAgentProbeResult(
            mode=mode,
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            max_calls=eff_calls,
            passed=bool(ledger["passed"]),
            calls_used=int(ledger["calls_used"]),
            first_pass_call=ledger["first_pass_call"],
            best_min_margin=ledger["best_min_margin"],
            best_primary_score=ledger["best_primary_score"],
            best_candidate=ledger["best_candidate"],
            shell_command_count=int(telemetry["shell_command_count"]),
            oob_count=int(telemetry["oob_count"]),
            wall_sec=wall_sec,
            timed_out=timed_out,
            trajectory=ledger["trajectory"],
            workspace_files=ws_files,
            error=err_msg,
            track=track,
            secondary_max_calls=eff_sec_calls,
            secondary_budget_metadata=sec_meta,
        )
