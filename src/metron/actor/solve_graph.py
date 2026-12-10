"""Direction 4 (Metron v5.2): Evolvable Solver Workflow Graph (`SolverGraph` DSL), TCB Validator,
Deterministic Multi-Phase Executor, and Phase-Level Bottleneck Attribution."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

VALID_STRATEGIES: tuple[str, ...] = (
    "coarse_explore",
    "sensitivity_screen",
    "local_refine",
    "boundary_check",
    "warm_start_probe",
    "custom",
)
TRANSITION_KINDS: tuple[str, ...] = (
    "early_stop",
    "next",
    "fallback",
    "budget_exhausted",
    "completed",
)
BOTTLENECK_KINDS: tuple[str, ...] = (
    "balanced_convergence",
    "phase_budget_starved",
    "coarse_missed_basin",
    "refine_diverged",
    "boundary_check_failed",
    "wall_clock_imbalance",
)
BOTTLENECK_TO_CASEBOOK_PROBLEM: dict[str, str] = {
    "balanced_convergence": "multiobjective_preference_gap",
    "phase_budget_starved": "multiobjective_preference_gap",
    "coarse_missed_basin": "calibration_writeoff",
    "refine_diverged": "physics_residual_gap",
    "boundary_check_failed": "taste_constraint_violation",
    "wall_clock_imbalance": "multiobjective_preference_gap",
}

MAX_PROMPT_LINES: int = 14
_PHASE_ID_RE = re.compile(r"^[a-z0-9_]+$")
_GRAPH_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
_STRATEGY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_TOOL_ENTRYPOINT_RE = re.compile(r"^tools/[A-Za-z0-9_.-]+\.py:[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_POLICY_IMPORTS = frozenset({
    "__future__",
    "collections.abc",
    "dataclasses",
    "math",
    "metron.actor.solve_graph",
    "typing",
})
_FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__", "open"})

_ISO_LOAD_DRIVER = r"""
import importlib.util, json, sys
from pathlib import Path
try:
    import resource
except ImportError:
    resource = None

req = json.loads(sys.stdin.read())
if resource is not None:
    for name, val in (("RLIMIT_CPU", 4), ("RLIMIT_FSIZE", 4 * 1024 * 1024)):
        cap = getattr(resource, name, None)
        if cap is not None:
            try:
                _, hard = resource.getrlimit(cap)
                th = val if hard == resource.RLIM_INFINITY else min(val, hard)
                resource.setrlimit(cap, (min(val, th), th))
            except (ValueError, OSError):
                pass

src_root = req.get("src_root")
if src_root and src_root not in sys.path:
    sys.path.insert(0, src_root)
mp = Path(req["module_path"])
spec = importlib.util.spec_from_file_location("_solve_graph_iso_" + mp.stem, str(mp))
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
raw = None
if callable(getattr(mod, "get_solve_graph", None)):
    raw = mod.get_solve_graph()
elif hasattr(mod, "SOLVE_GRAPH"):
    raw = getattr(mod, "SOLVE_GRAPH")
else:
    print("__SOLVE_GRAPH_JSON__:" + json.dumps({"ok": False, "error": "missing_solve_graph_symbol"}))
    sys.exit(0)
if hasattr(raw, "to_dict") and callable(raw.to_dict):
    raw = raw.to_dict()
if not isinstance(raw, dict):
    print("__SOLVE_GRAPH_JSON__:" + json.dumps({"ok": False, "error": f"invalid_solve_graph_type:{type(raw).__name__}"}))
else:
    print("__SOLVE_GRAPH_JSON__:" + json.dumps({"ok": True, "payload": raw}, ensure_ascii=False))
"""


def _coerce_strict_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{field_name} must be an int, got {type(val).__name__}")
    return int(val)


def _coerce_strict_float(val: Any, field_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {type(val).__name__}")
    return float(val)


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


@dataclass(frozen=True)
class SolvePhaseNode:
    """One declarative control-flow phase inside an evolvable `SolveGraphSpec`."""

    phase_id: str
    strategy: str
    max_calls_share: float
    max_wall_share: float
    early_stop_margin: float = 0.0
    advance_min_margin: float | None = None
    next_phase: str | None = None
    fallback_phase: str | None = None
    parallel_fanout: int = 1
    tool_entrypoint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SolvePhaseNode:
        if not isinstance(data, Mapping):
            raise ValueError("SolvePhaseNode payload must be a mapping")
        adv_raw = data.get("advance_min_margin")
        adv = None if adv_raw is None else _coerce_strict_float(adv_raw, "advance_min_margin")
        return cls(
            phase_id=str(data.get("phase_id") or "").strip(),
            strategy=str(data.get("strategy") or "custom").strip(),
            max_calls_share=_coerce_strict_float(data.get("max_calls_share", 0.0), "max_calls_share"),
            max_wall_share=_coerce_strict_float(data.get("max_wall_share", 0.0), "max_wall_share"),
            early_stop_margin=_coerce_strict_float(data.get("early_stop_margin", 0.0), "early_stop_margin"),
            advance_min_margin=adv,
            next_phase=_opt_str(data.get("next_phase")),
            fallback_phase=_opt_str(data.get("fallback_phase")),
            parallel_fanout=_coerce_strict_int(data.get("parallel_fanout", 1), "parallel_fanout"),
            tool_entrypoint=str(data.get("tool_entrypoint") or "").strip(),
        )


@dataclass(frozen=True)
class SolveGraphSpec:
    """Declarative multi-phase solver workflow graph (`policies/solve_graph.{json,py}`)."""

    graph_id: str
    entry_phase: str
    nodes: tuple[SolvePhaseNode, ...]
    max_transitions: int = 8
    description: str = ""

    def node_map(self) -> dict[str, SolvePhaseNode]:
        return {node.phase_id: node for node in self.nodes}

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "entry_phase": self.entry_phase,
            "nodes": [node.to_dict() for node in self.nodes],
            "max_transitions": self.max_transitions,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SolveGraphSpec:
        if not isinstance(data, Mapping):
            raise ValueError("SolveGraphSpec payload must be a mapping")
        raw_nodes = data.get("nodes")
        if not isinstance(raw_nodes, Sequence) or isinstance(raw_nodes, (str, bytes)):
            raise ValueError("SolveGraphSpec 'nodes' must be a sequence")
        parsed_nodes: list[SolvePhaseNode] = []
        for item in raw_nodes:
            if isinstance(item, SolvePhaseNode):
                parsed_nodes.append(item)
            elif isinstance(item, Mapping):
                parsed_nodes.append(SolvePhaseNode.from_dict(item))
            else:
                raise ValueError(f"Unsupported node entry type: {type(item).__name__}")
        return cls(
            graph_id=str(data.get("graph_id") or "").strip(),
            entry_phase=str(data.get("entry_phase") or "").strip(),
            nodes=tuple(parsed_nodes),
            max_transitions=_coerce_strict_int(data.get("max_transitions", 8), "max_transitions"),
            description=str(data.get("description") or "").strip(),
        )


DEFAULT_SOLVE_GRAPH: SolveGraphSpec = SolveGraphSpec(
    graph_id="default_scientific_4phase",
    entry_phase="coarse_explore",
    nodes=(
        SolvePhaseNode(
            phase_id="coarse_explore",
            strategy="coarse_explore",
            max_calls_share=0.35,
            max_wall_share=0.30,
            next_phase="sensitivity_screen",
            parallel_fanout=2,
        ),
        SolvePhaseNode(
            phase_id="sensitivity_screen",
            strategy="sensitivity_screen",
            max_calls_share=0.20,
            max_wall_share=0.20,
            next_phase="local_refine",
            fallback_phase="coarse_explore",
        ),
        SolvePhaseNode(
            phase_id="local_refine",
            strategy="local_refine",
            max_calls_share=0.30,
            max_wall_share=0.35,
            next_phase="boundary_check",
        ),
        SolvePhaseNode(
            phase_id="boundary_check",
            strategy="boundary_check",
            max_calls_share=0.15,
            max_wall_share=0.15,
            next_phase=None,
        ),
    ),
    max_transitions=8,
    description="Default 4-phase scientific search: coarse exploration -> sensitivity screen -> local refine -> boundary check.",
)


def validate_solve_graph(spec: SolveGraphSpec) -> tuple[bool, tuple[str, ...]]:
    """TCB validator enforcing structural, budget, fanout, and primary-DAG invariants."""
    errors: list[str] = []
    if not isinstance(spec, SolveGraphSpec):
        return False, ("invalid_spec_type",)
    if not _GRAPH_ID_RE.match(spec.graph_id) or ".." in spec.graph_id:
        errors.append(f"invalid_graph_id:{spec.graph_id!r}")
    if isinstance(spec.max_transitions, bool) or not isinstance(spec.max_transitions, int) or not (1 <= spec.max_transitions <= 12):
        errors.append(f"invalid_max_transitions:{spec.max_transitions!r}")
    if not spec.nodes:
        errors.append("empty_nodes")
        return False, tuple(errors)

    node_by_id: dict[str, SolvePhaseNode] = {}
    calls_sum = 0.0
    wall_sum = 0.0

    for idx, node in enumerate(spec.nodes):
        if not isinstance(node, SolvePhaseNode):
            errors.append(f"invalid_node_type_at:{idx}")
            continue
        pid = node.phase_id
        if not _PHASE_ID_RE.match(pid):
            errors.append(f"invalid_phase_id:{pid!r}")
        elif pid in node_by_id:
            errors.append(f"duplicate_phase_id:{pid}")
        else:
            node_by_id[pid] = node

        if not _STRATEGY_RE.match(node.strategy):
            errors.append(f"invalid_strategy:{pid}:{node.strategy!r}")

        if isinstance(node.max_calls_share, bool) or not math.isfinite(node.max_calls_share) or not (0.0 < node.max_calls_share <= 1.0):
            errors.append(f"invalid_max_calls_share:{pid}:{node.max_calls_share!r}")
        else:
            calls_sum += float(node.max_calls_share)

        if isinstance(node.max_wall_share, bool) or not math.isfinite(node.max_wall_share) or not (0.0 < node.max_wall_share <= 1.0):
            errors.append(f"invalid_max_wall_share:{pid}:{node.max_wall_share!r}")
        else:
            wall_sum += float(node.max_wall_share)

        if isinstance(node.early_stop_margin, bool) or not math.isfinite(node.early_stop_margin):
            errors.append(f"invalid_early_stop_margin:{pid}:{node.early_stop_margin!r}")

        if node.advance_min_margin is not None and (isinstance(node.advance_min_margin, bool) or not math.isfinite(node.advance_min_margin)):
            errors.append(f"invalid_advance_min_margin:{pid}:{node.advance_min_margin!r}")

        if isinstance(node.parallel_fanout, bool) or not isinstance(node.parallel_fanout, int) or not (1 <= node.parallel_fanout <= 4):
            errors.append(f"invalid_parallel_fanout:{pid}:{node.parallel_fanout!r}")

        if node.tool_entrypoint:
            if ".." in node.tool_entrypoint or not _TOOL_ENTRYPOINT_RE.match(node.tool_entrypoint):
                errors.append(f"invalid_tool_entrypoint:{pid}:{node.tool_entrypoint!r}")

    if spec.entry_phase not in node_by_id:
        errors.append(f"invalid_entry_phase:{spec.entry_phase!r}")

    if calls_sum > 1.0 + 1e-6:
        errors.append(f"calls_share_sum_exceeds_one:{calls_sum:.6f}")
    if wall_sum > 1.0 + 1e-6:
        errors.append(f"wall_share_sum_exceeds_one:{wall_sum:.6f}")

    for pid, node in node_by_id.items():
        if node.next_phase is not None and node.next_phase not in node_by_id:
            errors.append(f"unknown_next_phase:{pid}->{node.next_phase}")
        if node.fallback_phase is not None:
            if node.fallback_phase == pid:
                errors.append(f"fallback_self_loop:{pid}")
            elif node.fallback_phase not in node_by_id:
                errors.append(f"unknown_fallback_phase:{pid}->{node.fallback_phase}")

    # Primary `next_phase` chain must be strictly acyclic (DAG) across all nodes.
    color: dict[str, int] = {pid: 0 for pid in node_by_id}
    for start in node_by_id:
        if color[start] != 0:
            continue
        path: list[str] = []
        cur: str | None = start
        while cur is not None and cur in node_by_id:
            state = color[cur]
            if state == 1:
                cycle_start = path.index(cur)
                cycle_str = "->".join([*path[cycle_start:], cur])
                errors.append(f"next_phase_cycle:{cycle_str}")
                break
            if state == 2:
                break
            color[cur] = 1
            path.append(cur)
            cur = node_by_id[cur].next_phase
        for visited in path:
            color[visited] = 2

    return len(errors) == 0, tuple(errors)


def _audit_graph_py_ast(tree: ast.AST) -> list[str]:
    errs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _ALLOWED_POLICY_IMPORTS:
                    errs.append(f"forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level != 0:
                errs.append(f"forbidden_relative_import:{mod}")
            elif mod == "metron.actor" and all(a.name == "solve_graph" for a in node.names):
                continue
            elif mod not in _ALLOWED_POLICY_IMPORTS:
                errs.append(f"forbidden_import:{mod}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                errs.append(f"forbidden_call:{node.func.id}")
    return errs


def _extract_literal_graph_dict(tree: ast.Module) -> dict[str, Any] | None:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "SOLVE_GRAPH":
                    try:
                        val = ast.literal_eval(stmt.value)
                        if isinstance(val, dict):
                            return val
                    except Exception:
                        return None
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "SOLVE_GRAPH" and stmt.value is not None:
            try:
                val = ast.literal_eval(stmt.value)
                if isinstance(val, dict):
                    return val
            except Exception:
                return None
        elif isinstance(stmt, ast.FunctionDef) and stmt.name == "get_solve_graph" and not stmt.args.args:
            body = [s for s in stmt.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
            if len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None:
                try:
                    val = ast.literal_eval(body[0].value)
                    if isinstance(val, dict):
                        return val
                except Exception:
                    return None
    return None


def _load_graph_py_isolated(py_path: Path, *, timeout_sec: float = 5.0) -> tuple[dict[str, Any] | None, tuple[str, ...]]:
    src_root = str(Path(__file__).resolve().parents[2])
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if "PATH" in os.environ:
        env["PATH"] = os.environ["PATH"]
    req = {"module_path": str(py_path.resolve()), "src_root": src_root}
    with tempfile.TemporaryDirectory(prefix="metron_sg_iso_") as tmp_dir:
        proc = subprocess.Popen(
            [sys.executable, "-B", "-I", "-c", _ISO_LOAD_DRIVER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=tmp_dir,
            env=env,
        )
        try:
            out, err = proc.communicate(input=json.dumps(req), timeout=max(2.0, float(timeout_sec)))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return None, (f"solve_graph_load_timeout:{timeout_sec:.1f}s",)
    if proc.returncode != 0:
        detail = (err or out or "").strip().splitlines()
        tail = detail[-1][:160] if detail else f"rc={proc.returncode}"
        return None, (f"solve_graph_load_failed:{tail}",)
    for line in reversed((out or "").splitlines()):
        if line.startswith("__SOLVE_GRAPH_JSON__:"):
            parsed = json.loads(line[len("__SOLVE_GRAPH_JSON__:"):])
            if not parsed.get("ok"):
                return None, (str(parsed.get("error") or "solve_graph_load_error"),)
            payload = parsed.get("payload")
            if isinstance(payload, dict):
                return payload, ()
            return None, ("solve_graph_payload_not_dict",)
    return None, ("missing_isolated_graph_output",)


def load_solve_graph(branch_dir: Path | str) -> tuple[SolveGraphSpec, tuple[str, ...]]:
    """Safely load and validate `policies/solve_graph.{json,py}` from `branch_dir`, falling back to `DEFAULT_SOLVE_GRAPH`."""
    root = Path(branch_dir)
    json_path = root / "policies" / "solve_graph.json"
    py_path = root / "policies" / "solve_graph.py"

    if not json_path.is_file() and not py_path.is_file():
        return DEFAULT_SOLVE_GRAPH, ()

    payload: dict[str, Any] | None = None
    if json_path.is_file():
        try:
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return DEFAULT_SOLVE_GRAPH, (f"solve_graph_json_error:{exc}",)
        if not isinstance(loaded, dict):
            return DEFAULT_SOLVE_GRAPH, ("solve_graph_json_root_not_object",)
        payload = loaded
    else:
        try:
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_path))
        except (OSError, SyntaxError) as exc:
            return DEFAULT_SOLVE_GRAPH, (f"solve_graph_py_parse_error:{exc}",)
        ast_errs = _audit_graph_py_ast(tree)
        if ast_errs:
            return DEFAULT_SOLVE_GRAPH, tuple(ast_errs)
        payload = _extract_literal_graph_dict(tree)
        if payload is None:
            payload, load_errs = _load_graph_py_isolated(py_path)
            if load_errs or payload is None:
                return DEFAULT_SOLVE_GRAPH, load_errs or ("solve_graph_py_empty",)

    try:
        spec = SolveGraphSpec.from_dict(payload)
    except (TypeError, ValueError) as exc:
        return DEFAULT_SOLVE_GRAPH, (f"solve_graph_schema_error:{exc}",)

    ok, errs = validate_solve_graph(spec)
    if not ok:
        return DEFAULT_SOLVE_GRAPH, errs
    return spec, ()


@dataclass(frozen=True)
class PhaseTelemetry:
    """Deterministic per-phase execution telemetry emitted by `execute_solve_graph`."""

    phase_id: str
    strategy: str
    calls_used: int
    call_budget: int
    wall_sec: float
    passed: bool
    best_margin_before: float | None
    best_margin_after: float | None
    margin_gain: float
    transition: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhaseTelemetry:
        bm_b = data.get("best_margin_before")
        bm_a = data.get("best_margin_after")
        return cls(
            phase_id=str(data.get("phase_id") or ""),
            strategy=str(data.get("strategy") or ""),
            calls_used=int(data.get("calls_used", 0)),
            call_budget=int(data.get("call_budget", 0)),
            wall_sec=float(data.get("wall_sec", 0.0)),
            passed=bool(data.get("passed", False)),
            best_margin_before=None if bm_b is None else float(bm_b),
            best_margin_after=None if bm_a is None else float(bm_a),
            margin_gain=float(data.get("margin_gain", 0.0)),
            transition=str(data.get("transition") or "completed"),
        )


@dataclass(frozen=True)
class PhaseAttribution:
    """Phase-level control-flow bottleneck diagnosis for Outer-Harness graph surgery."""

    bottleneck_kind: str
    bottleneck_phase_id: str | None
    reason: str
    recommended_graph_edit: str
    casebook_problem: str
    phase_call_utilization: dict[str, float]
    phase_margin_gains: dict[str, float]
    total_calls: int
    max_calls: int
    passed: bool
    timed_out: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_coarse_phase(t: PhaseTelemetry) -> bool:
    return t.strategy in ("coarse_explore", "warm_start_probe") or "coarse" in t.phase_id


def _is_refine_phase(t: PhaseTelemetry) -> bool:
    return t.strategy == "local_refine" or "refine" in t.phase_id


def _is_boundary_phase(t: PhaseTelemetry) -> bool:
    return t.strategy == "boundary_check" or "boundary" in t.phase_id


def attribute_phase_bottleneck(
    graph: SolveGraphSpec,
    telemetry: Sequence[PhaseTelemetry],
    *,
    passed: bool,
    timed_out: bool,
    total_calls: int,
    max_calls: int,
) -> PhaseAttribution:
    """Classify multi-phase control-flow bottleneck and recommend targeted graph surgery."""
    node_map = graph.node_map()
    calls_by_phase: dict[str, int] = {}
    budget_by_phase: dict[str, int] = {}
    wall_by_phase: dict[str, float] = {}
    gain_by_phase: dict[str, float] = {}
    for entry in telemetry:
        pid = entry.phase_id
        calls_by_phase[pid] = calls_by_phase.get(pid, 0) + max(0, int(entry.calls_used))
        budget_by_phase[pid] = budget_by_phase.get(pid, 0) + max(0, int(entry.call_budget))
        wall_by_phase[pid] = wall_by_phase.get(pid, 0.0) + max(0.0, float(entry.wall_sec))
        gain_by_phase[pid] = gain_by_phase.get(pid, 0.0) + float(entry.margin_gain)

    utilization = {
        pid: round(calls_by_phase[pid] / max(1, budget_by_phase[pid]), 4)
        for pid in calls_by_phase
    }
    margin_gains = {pid: round(val, 6) for pid, val in gain_by_phase.items()}
    total_wall = sum(wall_by_phase.values())

    def _make(kind: str, phase_id: str | None, reason: str, edit: str) -> PhaseAttribution:
        return PhaseAttribution(
            bottleneck_kind=kind,
            bottleneck_phase_id=phase_id,
            reason=reason,
            recommended_graph_edit=edit,
            casebook_problem=BOTTLENECK_TO_CASEBOOK_PROBLEM[kind],
            phase_call_utilization=utilization,
            phase_margin_gains=margin_gains,
            total_calls=int(total_calls),
            max_calls=int(max_calls),
            passed=bool(passed),
            timed_out=bool(timed_out),
        )

    if passed:
        return _make(
            "balanced_convergence",
            None,
            f"Solver graph `{graph.graph_id}` converged within {total_calls}/{max_calls} calls across {len(telemetry)} phase runs.",
            "keep_current_graph",
        )

    # 1. Wall-clock timeout or severe single-phase wall overrun starving calls.
    wall_overrun_pid: str | None = None
    wall_overrun_delta = -1.0
    wall_max_share = 0.0
    if total_wall > 0.0 and wall_by_phase:
        for pid, w_sec in wall_by_phase.items():
            actual_share = w_sec / total_wall
            planned_share = node_map[pid].max_wall_share if pid in node_map else 0.25
            delta = actual_share - planned_share
            if (delta, w_sec) > (wall_overrun_delta, wall_by_phase.get(wall_overrun_pid or "", -1.0)):
                wall_overrun_delta = delta
                wall_overrun_pid = pid
                wall_max_share = actual_share

    severe_wall_skew = (
        not timed_out
        and total_wall > 0.0
        and wall_overrun_pid is not None
        and wall_max_share >= 0.75
        and wall_overrun_delta >= 0.35
        and int(total_calls) < int(max_calls)
        and bool(telemetry)
        and telemetry[-1].transition == "budget_exhausted"
    )
    if timed_out or severe_wall_skew:
        target_pid = wall_overrun_pid or (telemetry[-1].phase_id if telemetry else graph.entry_phase)
        return _make(
            "wall_clock_imbalance",
            target_pid,
            f"Wall-clock exhaustion/imbalance dominated by `{target_pid}` ({wall_by_phase.get(target_pid, 0.0):.2f}s / {total_wall:.2f}s total).",
            f"decrease_wall_share:{target_pid}(-0.10),enforce_wall_cap:{target_pid}",
        )

    if not telemetry or int(max_calls) <= 0:
        return _make(
            "phase_budget_starved",
            graph.entry_phase,
            f"No phase evaluations executed under max_calls={max_calls}.",
            f"increase_calls_share:{graph.entry_phase}(+0.10)",
        )

    # 2. Boundary check failed after reaching near-feasible / passing region or regressing.
    boundary_runs = [t for t in telemetry if _is_boundary_phase(t)]
    for b_run in reversed(boundary_runs):
        entered_near = b_run.best_margin_before is not None and b_run.best_margin_before >= -0.15
        regressed = b_run.margin_gain < -1e-9
        if not b_run.passed and (entered_near or regressed):
            return _make(
                "boundary_check_failed",
                b_run.phase_id,
                f"Phase `{b_run.phase_id}` failed robustness/boundary verification from margin {b_run.best_margin_before} to {b_run.best_margin_after}.",
                f"increase_calls_share:{b_run.phase_id}(+0.05),raise_upstream_early_stop_margin(+0.05)",
            )

    # 3. Local refinement explicitly regressed.
    refine_runs = [t for t in telemetry if _is_refine_phase(t)]
    regressed_refine = [
        r for r in refine_runs
        if r.margin_gain < -1e-9
        or (r.best_margin_before is not None and r.best_margin_after is not None and r.best_margin_after < r.best_margin_before - 1e-9)
    ]
    if regressed_refine:
        worst_r = min(regressed_refine, key=lambda r: r.margin_gain)
        fb = graph.entry_phase if graph.entry_phase != worst_r.phase_id else "coarse_explore"
        return _make(
            "refine_diverged",
            worst_r.phase_id,
            f"Refinement phase `{worst_r.phase_id}` diverged (margin_gain={worst_r.margin_gain:.4f}).",
            f"add_fallback:{worst_r.phase_id}->{fb},tighten_refine_step:{worst_r.phase_id}",
        )

    # 4. Budget starvation: cut off mid-graph or actively converging phase ran out of calls.
    executed_ids = {t.phase_id for t in telemetry}
    last_entry = telemetry[-1]
    starved_productive = [
        t for t in telemetry
        if t.margin_gain > 1e-6 and t.call_budget > 0 and t.calls_used >= t.call_budget
    ]
    if last_entry.transition == "budget_exhausted":
        unreached = [n.phase_id for n in graph.nodes if n.phase_id not in executed_ids]
        if starved_productive:
            starved_pid = max(starved_productive, key=lambda t: (t.margin_gain, t.calls_used)).phase_id
        elif unreached:
            starved_pid = unreached[0]
        else:
            starved_pid = last_entry.phase_id
        return _make(
            "phase_budget_starved",
            starved_pid,
            f"Graph stopped with `budget_exhausted` ({total_calls}/{max_calls} calls), starving `{starved_pid}`.",
            f"increase_calls_share:{starved_pid}(+0.10),rebalance_low_gain_phases(-0.10)",
        )
    if starved_productive and int(total_calls) >= int(max_calls):
        best_prod = max(starved_productive, key=lambda t: (t.margin_gain, t.calls_used))
        if _is_refine_phase(best_prod) or (best_prod.best_margin_after is not None and best_prod.best_margin_after >= -0.5):
            return _make(
                "phase_budget_starved",
                best_prod.phase_id,
                f"Phase `{best_prod.phase_id}` saturated its call budget ({best_prod.calls_used}/{best_prod.call_budget}) while gaining +{best_prod.margin_gain:.4f} margin.",
                f"increase_calls_share:{best_prod.phase_id}(+0.10),rebalance_low_gain_phases(-0.10)",
            )

    # 5. Local refinement stalled after entering a promising basin.
    stalled_refine = [
        r for r in refine_runs
        if r.best_margin_before is not None
        and r.best_margin_before >= -0.5
        and r.calls_used >= 1
        and r.margin_gain <= 1e-9
    ]
    if stalled_refine:
        stalled = max(stalled_refine, key=lambda r: r.calls_used)
        fb = graph.entry_phase if graph.entry_phase != stalled.phase_id else "coarse_explore"
        return _make(
            "refine_diverged",
            stalled.phase_id,
            f"Refinement phase `{stalled.phase_id}` stalled from promising margin {stalled.best_margin_before:.4f} across {stalled.calls_used} calls.",
            f"add_fallback:{stalled.phase_id}->{fb},adjust_refine_strategy:{stalled.phase_id}",
        )

    # 6. Coarse exploration failed to locate a feasible/promising basin.
    coarse_runs = [t for t in telemetry if _is_coarse_phase(t)]
    coarse_pid = coarse_runs[0].phase_id if coarse_runs else graph.entry_phase
    coarse_node = node_map.get(coarse_pid)
    if coarse_node is not None and coarse_node.parallel_fanout < 4:
        edit = f"increase_calls_share:{coarse_pid}(+0.10),increase_parallel_fanout:{coarse_pid}(+1)"
    else:
        edit = f"increase_calls_share:{coarse_pid}(+0.10),widen_coarse_search:{coarse_pid}"
    final_margin = last_entry.best_margin_after
    return _make(
        "coarse_missed_basin",
        coarse_pid,
        f"Coarse phase `{coarse_pid}` failed to locate a feasible basin (final best_margin={final_margin}).",
        edit,
    )


def _allocate_nominal_call_budgets(graph: SolveGraphSpec, max_calls: int) -> dict[str, int]:
    """Deterministic Hamilton (largest-remainder) integer budget allocation from `max_calls_share`."""
    if max_calls <= 0:
        return {node.phase_id: 0 for node in graph.nodes}
    total_share = sum(node.max_calls_share for node in graph.nodes)
    target = min(max_calls, max(1, int(round(max_calls * min(1.0, total_share)))))
    raw = [max_calls * node.max_calls_share for node in graph.nodes]
    floors = [int(math.floor(x)) for x in raw]
    allocated = sum(floors)
    budgets = list(floors)
    if allocated < target:
        order = sorted(
            range(len(graph.nodes)),
            key=lambda i: (-(raw[i] - floors[i]), -graph.nodes[i].max_calls_share, i),
        )
        for idx in order[: target - allocated]:
            budgets[idx] += 1
    elif allocated > target:
        order = sorted(
            range(len(graph.nodes)),
            key=lambda i: (raw[i] - floors[i], graph.nodes[i].max_calls_share, -i),
        )
        excess = allocated - target
        for idx in order:
            if excess <= 0:
                break
            if budgets[idx] > 0:
                budgets[idx] -= 1
                excess -= 1
    return {node.phase_id: budgets[i] for i, node in enumerate(graph.nodes)}


def _extract_phase_margin(res: Mapping[str, Any]) -> float | None:
    for key in ("min_margin", "best_min_margin"):
        val = res.get(key)
        if val is not None and not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
            return float(val)
    rep = res.get("report", res.get("best_report"))
    if isinstance(rep, Mapping):
        val = rep.get("min_margin")
        if val is not None and not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
            return float(val)
    return None


def _is_better_result(
    cand_passed: bool,
    cand_margin: float | None,
    best_passed: bool,
    best_margin: float | None,
) -> bool:
    if cand_passed and not best_passed:
        return True
    if not cand_passed and best_passed:
        return False
    if cand_margin is None:
        return False
    if best_margin is None:
        return True
    return cand_margin > best_margin


def execute_solve_graph(
    graph: SolveGraphSpec,
    *,
    max_calls: int,
    max_wall_sec: float,
    phase_runner: Callable[[SolvePhaseNode, int, float, Mapping[str, Any]], Mapping[str, Any]],
    initial_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically execute `graph` under hard oracle-call, wall-clock, and transition budgets."""
    ok, errors = validate_solve_graph(graph)
    if not ok:
        raise ValueError(f"Invalid SolveGraphSpec {graph.graph_id!r}: {'; '.join(errors)}")

    total_budget = max(0, int(max_calls))
    wall_limit = max(0.0, float(max_wall_sec))
    node_map = graph.node_map()
    nominal_budgets = _allocate_nominal_call_budgets(graph, total_budget)

    carry_state: dict[str, Any] = dict(initial_state or {})
    best_passed = bool(carry_state.get("passed", False))
    best_candidate: Any = carry_state.get("best_candidate")
    best_report: Any = carry_state.get("best_report")
    init_margin = carry_state.get("best_min_margin")
    best_min_margin: float | None = (
        float(init_margin)
        if init_margin is not None and not isinstance(init_margin, bool) and isinstance(init_margin, (int, float)) and math.isfinite(float(init_margin))
        else None
    )

    telemetry: list[PhaseTelemetry] = []
    total_calls = 0
    elapsed_wall = 0.0
    transitions_taken = 0
    timed_out = False
    current_phase_id: str | None = graph.entry_phase

    while current_phase_id is not None:
        remaining_calls = max(0, total_budget - total_calls)
        if remaining_calls <= 0:
            break
        if wall_limit > 0.0 and elapsed_wall >= wall_limit:
            timed_out = True
            break

        node = node_map[current_phase_id]
        call_budget = min(remaining_calls, max(1, nominal_budgets.get(node.phase_id, 1)))
        wall_remaining = max(0.0, wall_limit - elapsed_wall) if wall_limit > 0.0 else 0.0
        wall_budget = min(wall_remaining, wall_limit * node.max_wall_share) if wall_limit > 0.0 else 0.0

        phase_state = {
            **carry_state,
            "graph_id": graph.graph_id,
            "phase_id": node.phase_id,
            "strategy": node.strategy,
            "transition_index": transitions_taken,
            "calls_used_total": total_calls,
            "calls_remaining": remaining_calls,
            "wall_used_total": round(elapsed_wall, 6),
            "wall_remaining": round(wall_remaining, 6),
            "best_candidate": best_candidate,
            "best_report": best_report,
            "best_min_margin": best_min_margin,
            "passed": best_passed,
            "history": [t.to_dict() for t in telemetry],
        }

        margin_before = best_min_margin
        t0 = time.perf_counter()
        raw_res = phase_runner(node, call_budget, wall_budget, phase_state)
        actual_wall = max(0.0, time.perf_counter() - t0)
        res: Mapping[str, Any] = raw_res if isinstance(raw_res, Mapping) else {}

        sim_wall = res.get("wall_sec")
        if sim_wall is not None and not isinstance(sim_wall, bool) and isinstance(sim_wall, (int, float)) and math.isfinite(float(sim_wall)) and float(sim_wall) >= 0.0:
            phase_wall = float(sim_wall)
        else:
            phase_wall = actual_wall
        elapsed_wall += phase_wall

        raw_calls = res.get("calls_used", 0)
        phase_calls = max(0, int(raw_calls)) if not isinstance(raw_calls, bool) else 0
        total_calls += phase_calls
        remaining_after = max(0, total_budget - total_calls)

        phase_passed = bool(res.get("passed", False))
        phase_margin = _extract_phase_margin(res)
        phase_candidate = res.get("candidate", res.get("best_candidate"))
        phase_report = res.get("report", res.get("best_report"))

        if _is_better_result(phase_passed, phase_margin, best_passed, best_min_margin):
            best_passed = phase_passed
            if phase_margin is not None:
                best_min_margin = phase_margin
            if phase_candidate is not None:
                best_candidate = phase_candidate
            if phase_report is not None:
                best_report = phase_report
        else:
            if best_candidate is None and phase_candidate is not None:
                best_candidate = phase_candidate
            if best_report is None and phase_report is not None:
                best_report = phase_report

        updates = res.get("state_updates")
        if isinstance(updates, Mapping):
            carry_state.update(updates)

        margin_after = best_min_margin
        if margin_before is not None and margin_after is not None:
            margin_gain = round(margin_after - margin_before, 6)
        else:
            margin_gain = 0.0

        # Determine next control-flow transition deterministically.
        early_stop_hit = best_passed and (
            (margin_after is not None and margin_after >= node.early_stop_margin)
            or (margin_after is None and node.early_stop_margin <= 0.0)
        )
        wall_exhausted = wall_limit > 0.0 and elapsed_wall >= wall_limit

        next_phase_id: str | None = None
        if early_stop_hit:
            transition = "early_stop"
        else:
            should_fallback = node.fallback_phase is not None and (
                bool(res.get("request_fallback", False))
                or (
                    node.advance_min_margin is not None
                    and (margin_after is None or margin_after < node.advance_min_margin)
                )
            )
            if should_fallback:
                intended_target = node.fallback_phase
                intended_transition = "fallback"
            elif node.next_phase is not None:
                intended_target = node.next_phase
                intended_transition = "next"
            else:
                intended_target = None
                intended_transition = "completed"

            if wall_exhausted:
                timed_out = True
                transition = "completed" if (intended_target is None and best_passed) else "budget_exhausted"
            elif intended_target is None:
                transition = "completed"
            elif remaining_after <= 0 or transitions_taken >= graph.max_transitions:
                transition = "budget_exhausted"
            else:
                transition = intended_transition
                next_phase_id = intended_target
                transitions_taken += 1

        telemetry.append(
            PhaseTelemetry(
                phase_id=node.phase_id,
                strategy=node.strategy,
                calls_used=phase_calls,
                call_budget=call_budget,
                wall_sec=round(phase_wall, 6),
                passed=phase_passed,
                best_margin_before=margin_before,
                best_margin_after=margin_after,
                margin_gain=margin_gain,
                transition=transition,
            )
        )
        current_phase_id = next_phase_id

    attribution = attribute_phase_bottleneck(
        graph,
        telemetry,
        passed=best_passed,
        timed_out=timed_out,
        total_calls=total_calls,
        max_calls=total_budget,
    )
    return {
        "passed": best_passed,
        "best_candidate": best_candidate,
        "best_report": best_report,
        "best_min_margin": best_min_margin,
        "calls_used": total_calls,
        "phase_telemetry": [t.to_dict() for t in telemetry],
        "phase_attribution": attribution.to_dict(),
    }


def _ordered_nodes_for_prompt(spec: SolveGraphSpec) -> list[SolvePhaseNode]:
    node_map = spec.node_map()
    ordered: list[SolvePhaseNode] = []
    seen: set[str] = set()
    cur: str | None = spec.entry_phase
    while cur is not None and cur in node_map and cur not in seen:
        ordered.append(node_map[cur])
        seen.add(cur)
        cur = node_map[cur].next_phase
    for node in spec.nodes:
        if node.phase_id not in seen:
            ordered.append(node)
            seen.add(node.phase_id)
    return ordered


def render_solve_graph_prompt_section(spec: SolveGraphSpec) -> str:
    """Render a compact `<= 14`-line markdown summary for `BaseInnerHarness` prompts (zero bloat)."""
    ordered = _ordered_nodes_for_prompt(spec)
    lines: list[str] = [
        f"## Solver Workflow Graph (`{spec.graph_id}`, max_transitions={spec.max_transitions})",
        f"Entry: `{spec.entry_phase}`. Stop early once `passed` and `min_margin >= early_stop`.",
    ]
    max_node_lines = MAX_PROMPT_LINES - 3  # header + entry + closing rule = 3 lines
    overflow = len(ordered) > max_node_lines
    shown = ordered[: max_node_lines - 1] if overflow else ordered
    for idx, node in enumerate(shown, start=1):
        calls_pct = int(round(node.max_calls_share * 100))
        wall_pct = int(round(node.max_wall_share * 100))
        nxt = f"`{node.next_phase}`" if node.next_phase else "`done`"
        extras: list[str] = []
        if node.fallback_phase:
            adv = f" if margin<{node.advance_min_margin:g}" if node.advance_min_margin is not None else ""
            extras.append(f"fallback=`{node.fallback_phase}`{adv}")
        if node.tool_entrypoint:
            extras.append(f"tool=`{node.tool_entrypoint}`")
        tail = f" ({'; '.join(extras)})" if extras else ""
        lines.append(
            f"{idx}. `{node.phase_id}` [{node.strategy}]: calls={calls_pct}%, wall={wall_pct}%, "
            f"fanout={node.parallel_fanout}, early_stop>={node.early_stop_margin:g} -> {nxt}{tail}"
        )
    if overflow:
        lines.append(f"... (+{len(ordered) - len(shown)} additional phase(s) omitted for prompt budget)")
    lines.append("Rule: Respect per-phase call/wall shares; transition or fallback deterministically on margin thresholds.")
    return "\n".join(lines[:MAX_PROMPT_LINES])


__all__ = [
    "BOTTLENECK_KINDS",
    "BOTTLENECK_TO_CASEBOOK_PROBLEM",
    "DEFAULT_SOLVE_GRAPH",
    "MAX_PROMPT_LINES",
    "PhaseAttribution",
    "PhaseTelemetry",
    "SolveGraphSpec",
    "SolvePhaseNode",
    "TRANSITION_KINDS",
    "VALID_STRATEGIES",
    "attribute_phase_bottleneck",
    "execute_solve_graph",
    "load_solve_graph",
    "render_solve_graph_prompt_section",
    "validate_solve_graph",
]
