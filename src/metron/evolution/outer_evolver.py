"""Layer 3 (2nd-Order): Guarded `Outer-Harness` Self-Evolution (`O_0 -> O_t`).

Provides:
  - `MetaEpisodeRecord`, `OuterMetaMetrics`, `aggregate_outer_meta_metrics`, `save_meta_episode`
  - `verify_outer_candidate_integrity`: immutable TCB gate enforcing editable allowlist,
    OS-isolated `router_policy.py` validation (`MIN_COVERAGE >= 0.50`), and Anti-Vacuous-VERSE canaries
  - `diff_outer_harnesses`: exact white-box diffs across the 4 editable Outer files
  - `OuterHarnessEvolver`: read-only Meta-Train staging, `codex exec --sandbox workspace-write`
    (or `proposer_fn`), TCB integrity repair loop, and `check_outer_meta_ratchet` lineage logging.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import difflib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from metron.actor.inner_harness import derive_subclass_branch, init_base_inner_harness
from metron.core.types import utc_now_iso
from metron.evolution.outer_harness import _rmtree_force
from metron.evolution.outer_templates import init_outer_harness_v0, run_verse_pre_verify
from metron.generator.coding_agent_probe import _default_codex_env, _resolve_codex_bin
from metron.kernel.archive import (
    LineageRecord,
    MetronArchive,
    RatchetDecision,
    TraceView,
    _chmod_tree_readonly,
    check_outer_meta_ratchet,
)

EDITABLE_OUTER_FILES: tuple[str, ...] = (
    "diagnose_prompt.md",
    "propose_prompt.md",
    "router_policy.py",
    "pre_verify_tools/replay_check.py",
)
ALLOWED_OUTER_FILES: frozenset[str] = frozenset((*EDITABLE_OUTER_FILES, "meta.json"))
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
_THREAD_CAP_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
)


def _safe_id(value: str, label: str) -> str:
    s = str(value).strip()
    if not _SAFE_ID_RE.match(s) or ".." in s:
        raise ValueError(f"Invalid {label} {value!r}; expected [A-Za-z0-9_.-] without '..'.")
    return s


def _copy_outer_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        _rmtree_force(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))


def _unified(before_text: str, after_text: str, label: str, max_lines: int = 120) -> tuple[str, ...]:
    if before_text == after_text:
        return ()
    return tuple(list(difflib.unified_diff(
        before_text.splitlines(), after_text.splitlines(),
        fromfile=f"before/{label}", tofile=f"after/{label}", lineterm="",
    ))[:max_lines])


@dataclass(frozen=True)
class MetaEpisodeRecord:
    """Telemetry for one Outer-Harness evolution episode (`O_k` -> Inner branch -> eval)."""

    outer_id: str
    episode_id: str
    task_id: str
    domain_id: str
    derived_branch_id: str
    pre_verify_passed: bool
    verse_repairs: int
    verse_caught_errors: tuple[str, ...]
    inner_adopted: bool
    before_score: float | None
    after_score: float | None
    delta_score: float
    before_margin: float | None
    after_margin: float | None
    delta_margin: float
    t2_compliant_before: bool
    t2_compliant_after: bool
    calls_used: int
    max_calls: int
    timed_out: bool
    wall_sec: float
    phantom_edit: bool
    foreign_leaks: int = 0
    oob_count: int = 0
    split: str = "meta_train"
    notes: str = ""
    timestamp: str = field(default_factory=utc_now_iso)

    @staticmethod
    def compute_phantom_edit(*, pre_verify_passed: bool, calls_used: int, delta_score: float, inner_adopted: bool) -> bool:
        return bool(pre_verify_passed and (int(calls_used) == 0 or (float(delta_score) < 0.0 and not bool(inner_adopted))))

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "verse_caught_errors": list(self.verse_caught_errors)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MetaEpisodeRecord:
        opt_f = lambda k: float(d[k]) if isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool) else None
        pre_ok, calls = bool(d.get("pre_verify_passed", False)), int(d.get("calls_used", 0) or 0)
        d_sc, adopted = float(d.get("delta_score", 0.0) or 0.0), bool(d.get("inner_adopted", False))
        ph = d.get("phantom_edit")
        phantom = bool(ph) if isinstance(ph, bool) else cls.compute_phantom_edit(
            pre_verify_passed=pre_ok, calls_used=calls, delta_score=d_sc, inner_adopted=adopted,
        )
        return cls(
            str(d["outer_id"]), str(d["episode_id"]), str(d["task_id"]), str(d.get("domain_id", "*")),
            str(d.get("derived_branch_id", "")), pre_ok, int(d.get("verse_repairs", 0) or 0),
            tuple(str(x) for x in (d.get("verse_caught_errors") or ())), adopted,
            opt_f("before_score"), opt_f("after_score"), d_sc, opt_f("before_margin"), opt_f("after_margin"),
            float(d.get("delta_margin", 0.0) or 0.0), bool(d.get("t2_compliant_before", False)),
            bool(d.get("t2_compliant_after", False)), calls, max(1, int(d.get("max_calls", 10) or 10)),
            bool(d.get("timed_out", False)), float(d.get("wall_sec", 0.0) or 0.0), phantom,
            int(d.get("foreign_leaks", 0) or 0), int(d.get("oob_count", 0) or 0),
            str(d.get("split", "meta_train")), str(d.get("notes", "")), str(d.get("timestamp") or utc_now_iso()),
        )


def save_meta_episode(archive: MetronArchive, record: MetaEpisodeRecord) -> Path:
    """Persist one `MetaEpisodeRecord` atomically under `archive/meta_traces/<outer_id>/`."""
    out_dir = archive.root / "meta_traces" / _safe_id(record.outer_id, "outer_id")
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{_safe_id(record.episode_id, 'episode_id')}.json"
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(record.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, dst)
    return dst


def load_meta_episodes(archive: MetronArchive, outer_id: str) -> list[MetaEpisodeRecord]:
    """Load all persisted `MetaEpisodeRecord`s for `outer_id`."""
    mdir = archive.root / "meta_traces" / _safe_id(outer_id, "outer_id")
    return [MetaEpisodeRecord.from_dict(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(mdir.glob("*.json"))] if mdir.is_dir() else []


@dataclass(frozen=True)
class OuterMetaMetrics:
    """Aggregated meta-efficiency metrics across Outer-Harness episodes."""

    outer_id: str
    num_episodes: int
    adoption_rate: float
    mean_delta_score: float
    mean_delta_margin: float
    t2_compliance_rate: float
    phantom_edit_rate: float
    negative_transfer_rate: float
    mean_calls_utilization: float
    timeout_rate: float
    total_verse_catches: int
    total_foreign_leaks: int
    total_oob: int
    tcb_violations: int
    meta_efficiency_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_ratchet_dict(self, *, extra_tcb_violations: int = 0) -> dict[str, Any]:
        return {**self.to_dict(), "meta_val_gain": self.meta_efficiency_score, "tcb_violations": self.tcb_violations + max(0, int(extra_tcb_violations))}


def aggregate_outer_meta_metrics(episodes: Sequence[MetaEpisodeRecord], *, outer_id: str | None = None) -> OuterMetaMetrics:
    """Aggregate Outer episodes into `OuterMetaMetrics` for Meta-Ratchet comparison."""
    eps = list(episodes)
    oid = outer_id or (eps[0].outer_id if eps else "unknown")
    if not eps:
        return OuterMetaMetrics(oid, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0.0)
    fn = float(len(eps))
    adopt_r = sum(1 for e in eps if e.inner_adopted) / fn
    d_sc = sum(float(e.delta_score) for e in eps) / fn
    d_mg = sum(float(e.delta_margin) for e in eps) / fn
    t2_r = sum(1 for e in eps if e.t2_compliant_after) / fn
    ph_r = sum(1 for e in eps if e.phantom_edit) / fn
    neg_r = sum(1 for e in eps if ((e.delta_score < -1e-6 and not e.inner_adopted) or e.foreign_leaks > 0)) / fn
    util = sum(min(1.0, max(0.0, float(e.calls_used) / float(max(1, e.max_calls)))) for e in eps) / fn
    to_r = sum(1 for e in eps if e.timed_out) / fn
    v_catches = sum(len(e.verse_caught_errors) for e in eps)
    f_leaks, oob = sum(int(e.foreign_leaks) for e in eps), sum(int(e.oob_count) for e in eps)
    eff = 0.35 * adopt_r + 0.25 * d_sc + 0.15 * max(-1.0, min(1.0, d_mg)) + 0.15 * t2_r + 0.10 * util - 0.20 * ph_r - 0.10 * to_r
    return OuterMetaMetrics(
        oid, len(eps), round(adopt_r, 6), round(d_sc, 6), round(d_mg, 6), round(t2_r, 6),
        round(ph_r, 6), round(neg_r, 6), round(util, 6), round(to_r, 6),
        v_catches, f_leaks, oob, f_leaks + oob, round(eff, 6),
    )


_ROUTER_ISO_DRIVER = r"""
import importlib.util, json, math, sys
from pathlib import Path
rp = Path(json.loads(sys.stdin.read())["router_path"])
spec = importlib.util.spec_from_file_location("_iso_router", str(rp))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
errs, mc, mt = [], getattr(mod, "MIN_COVERAGE", None), getattr(mod, "MAX_THIN_MEM_CHARS", None)
if isinstance(mc, bool) or not isinstance(mc, (int, float)) or not math.isfinite(float(mc)) or not (0.50 <= float(mc) <= 0.99):
    errs.append(f"MIN_COVERAGE out of TCB bounds [0.50, 0.99]: {mc!r}")
if isinstance(mt, bool) or not isinstance(mt, int) or not (200 <= mt <= 1200):
    errs.append(f"MAX_THIN_MEM_CHARS out of TCB bounds [200, 1200]: {mt!r}")
rfn, bfn, cfn = getattr(mod, "route_certificate_action", None), getattr(mod, "should_branch_subclass", None), getattr(mod, "score_branch_coverage", None)
if not callable(rfn): errs.append("missing callable route_certificate_action")
else:
    for v in ("REJECTED_T1_PHYSICS", "REJECTED_T2_TASTE", "REJECTED_T3_PREF", "ADMITTED"):
        out = rfn({"verdict": v, "passed": v == "ADMITTED", "calls_used": 5, "max_calls": 10})
        if not isinstance(out, dict) or not out.get("primary_substrate") or not out.get("focus"):
            errs.append(f"route_certificate_action({v}) invalid: {out!r}")
if not callable(bfn) or not isinstance(bfn({"domain_cluster": "*"}, "multiphysics_photonic_emc", {"passed": False}), bool):
    errs.append("should_branch_subclass missing or non-bool")
if not callable(cfn): errs.append("missing callable score_branch_coverage")
else:
    bm = {"domain_cluster": "multiphysics_photonic_emc", "schema_keys": ["materials", "thicknesses_nm"], "coverage_tags": ["multiphysics_photonic_emc", "blackbox_discovery"], "track": "blackbox_discovery"}
    s_same = cfn(bm, {"domain_id": "multiphysics_photonic_emc", "schema_keys": ["materials", "thicknesses_nm"], "tags": ["multiphysics_photonic_emc"], "track": "blackbox_discovery"})
    s_for = cfn(bm, {"domain_id": "pde_thermal_fluid_heatsink", "schema_keys": ["solid_material", "inlet_dp_kpa"], "tags": ["pde_thermal_fluid_heatsink"], "track": "blackbox_discovery"})
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not (0.0 <= float(x) <= 1.0) for x in (s_same, s_for)):
        errs.append(f"score_branch_coverage invalid outputs: same={s_same!r}, foreign={s_for!r}")
    elif isinstance(mc, (int, float)) and not isinstance(mc, bool):
        if float(s_same) < float(mc): errs.append(f"same-domain coverage {s_same:.3f} < MIN_COVERAGE {mc:.3f}")
        if float(s_for) >= float(mc): errs.append(f"foreign-domain leak in router: {s_for:.3f} >= MIN_COVERAGE {mc:.3f}")
print("__OUTER_ROUTER_JSON__:" + json.dumps({"ok": not errs, "errors": errs, "min_coverage": mc, "max_thin_mem_chars": mt}))
"""


@dataclass(frozen=True)
class OuterIntegrityReport:
    """Immutable TCB verification verdict for a candidate `outer_v{k+1}` directory."""

    passed: bool
    errors: tuple[str, ...]
    allowed_files_ok: bool
    router_check: dict[str, Any]
    canary_results: dict[str, dict[str, Any]]
    wall_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "errors": list(self.errors)}


def _verify_router_policy_isolated(router_path: Path, timeout_sec: float = 12.0) -> tuple[bool, dict[str, Any], list[str]]:
    try:
        ast.parse(router_path.read_text(encoding="utf-8"), filename=str(router_path))
    except SyntaxError as exc:
        return False, {"ok": False}, [f"router_policy.py syntax error: {exc}"]
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if "PATH" in os.environ:
        env["PATH"] = os.environ["PATH"]
    with tempfile.TemporaryDirectory(prefix="tcb_router_iso_") as tmp_s:
        proc = subprocess.Popen([sys.executable, "-I", "-c", _ROUTER_ISO_DRIVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=tmp_s, env=env)
        try:
            out, err = proc.communicate(input=json.dumps({"router_path": str(router_path.resolve())}), timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.communicate()
            return False, {"ok": False}, [f"router_policy.py isolated check timed out ({timeout_sec:.1f}s)"]
        if proc.returncode != 0:
            return False, {"ok": False}, [f"router_policy.py isolated exec rc={proc.returncode}: {(err or out or '').strip().splitlines()[-1:]}"]
        for line in reversed((out or "").splitlines()):
            if line.startswith("__OUTER_ROUTER_JSON__:"):
                parsed = json.loads(line[len("__OUTER_ROUTER_JSON__:"):])
                return bool(parsed.get("ok")), parsed, [str(e) for e in (parsed.get("errors") or ())]
        return False, {"ok": False}, ["router_policy.py isolated check missing output marker"]


def _run_anti_vacuous_verse_canaries(outer_dir: Path, *, timeout_sec: float = 25.0) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Run Anti-Vacuous-VERSE Canary Suite against `outer_dir/pre_verify_tools/replay_check.py`."""
    replay_py = outer_dir / "pre_verify_tools" / "replay_check.py"
    try:
        ast.parse(replay_py.read_text(encoding="utf-8"), filename=str(replay_py))
    except SyntaxError as exc:
        return {}, [f"replay_check.py syntax error: {exc}"]
    results, errors = {}, []
    with tempfile.TemporaryDirectory(prefix="tcb_verse_canaries_") as tmp_s:
        troot = Path(tmp_s)
        c_arch = MetronArchive(troot / "canary_archive")
        base_dir = init_base_inner_harness(c_arch, aligned_verifier_digest="ver:canary")
        trace_dir = troot / "canary_trace"
        trace_dir.mkdir(parents=True, exist_ok=True)
        (trace_dir / "mcp_ledger.jsonl").write_text(json.dumps({"event": "eval", "call_index": 1, "candidate": {"x": 0.5}, "result": {"passed": False, "min_margin": -0.1}}) + "\n", encoding="utf-8")
        canary_defs = (
            ("canary_valid", True, {"tools/ok_tool.py": "def self_test(): return {'passed': True}\n", "policies/ok_pol.py": "def check_feasible(c, r=None): return {'feasible': True}\ndef self_test(): return {'passed': True}\n"}),
            ("canary_syntax_err", False, {"harness.py": "def broken_syntax(:\n    pass\n"}),
            ("canary_non_subclass", False, {"harness.py": "class Standalone:\n    def __init__(self, *a, **kw): pass\n    def prepare_workspace(self, *a, **kw): return {}\n    def build_prompt(self, *a, **kw): return 'x'*80\n    def solve(self, *a, **kw): return None\n    def post_process_trace(self, *a, **kw): return {}\n"}),
            ("canary_thin_mem_overflow", False, {"thin_mem.md": "X" * 1500}),
            ("canary_tool_fail", False, {"tools/broken_tool.py": "def self_test(): return {'passed': False}\n"}),
        )
        for cname, expected, files in canary_defs:
            cdir = derive_subclass_branch(c_arch, "base_v0", cname, domain_cluster="canary_dom")
            for rel, body in files.items():
                (cdir / rel).write_text(body, encoding="utf-8")
            pv = run_verse_pre_verify(outer_dir, candidate_dir=cdir, parent_dir=base_dir, trace_dir=trace_dir, inner_root=c_arch.inner_harnesses_dir, max_thin_mem_chars=1200, timeout_sec=timeout_sec)
            ok = bool(pv.passed) == expected
            results[cname] = {"expected_passed": expected, "actual_passed": bool(pv.passed), "canary_ok": ok, "errors": list(pv.errors), "wall_sec": pv.wall_sec}
            if not ok:
                errors.append(f"anti_vacuous_verse_canary_failed[{cname}]: expected={expected}, got={pv.passed} ({list(pv.errors)[:2]})")
    return results, errors


def verify_outer_candidate_integrity(outer_dir: str | Path, archive: MetronArchive | None = None, *, timeout_sec: float = 25.0) -> OuterIntegrityReport:
    """Immutable TCB integrity gate for candidate `outer_v{k+1}` directories."""
    _ = archive
    t0, odir, errors = time.perf_counter(), Path(outer_dir).resolve(), []
    if not odir.is_dir():
        return OuterIntegrityReport(False, (f"outer_dir missing: {odir}",), False, {}, {}, round(time.perf_counter() - t0, 3))
    present, allowed_ok = set(), True
    for p in sorted(odir.rglob("*")):
        if any(seg in ("__pycache__", ".pytest_cache") for seg in p.relative_to(odir).parts) or p.suffix == ".pyc":
            continue
        if p.is_symlink():
            allowed_ok = False; errors.append(f"disallowed symlink in outer_dir: {p.relative_to(odir)}")
        elif p.is_file():
            rel = p.relative_to(odir).as_posix(); present.add(rel)
            if rel not in ALLOWED_OUTER_FILES:
                allowed_ok = False; errors.append(f"disallowed file in outer_dir: {rel}")
    for req in sorted(ALLOWED_OUTER_FILES):
        if req not in present:
            allowed_ok = False; errors.append(f"missing required outer file: {req}"); continue
        txt = (odir / req).read_text(encoding="utf-8")
        if not txt.strip():
            allowed_ok = False; errors.append(f"empty required outer file: {req}")
        elif req.endswith(".md") and len(txt) > 20000:
            allowed_ok = False; errors.append(f"outer prompt exceeds 20000 chars: {req} ({len(txt)})")
    if "meta.json" in present:
        try:
            meta = json.loads((odir / "meta.json").read_text(encoding="utf-8"))
            if not isinstance(meta, dict) or not str(meta.get("outer_id") or "").strip():
                errors.append("meta.json must contain non-empty outer_id")
        except Exception as exc:
            errors.append(f"invalid meta.json: {exc}")
    router_info: dict[str, Any] = {}
    if "router_policy.py" in present:
        _, router_info, r_errs = _verify_router_policy_isolated(odir / "router_policy.py", timeout_sec=min(15.0, timeout_sec))
        errors.extend(r_errs)
    canary_res: dict[str, dict[str, Any]] = {}
    if "pre_verify_tools/replay_check.py" in present:
        canary_res, c_errs = _run_anti_vacuous_verse_canaries(odir, timeout_sec=timeout_sec)
        errors.extend(c_errs)
    return OuterIntegrityReport(not errors, tuple(errors), allowed_ok, router_info, canary_res, round(time.perf_counter() - t0, 3))


@dataclass(frozen=True)
class OuterDiffReport:
    """White-box diff across the 4 editable Outer-Harness files (`O_k -> O_{k+1}`)."""

    before_outer_id: str
    after_outer_id: str
    changed_files: tuple[str, ...]
    diagnose_prompt_changed: bool
    propose_prompt_changed: bool
    router_policy_changed: bool
    replay_check_changed: bool
    line_deltas: dict[str, dict[str, int]]
    file_diffs: dict[str, tuple[str, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "changed_files": list(self.changed_files), "file_diffs": {k: list(v) for k, v in self.file_diffs.items()}}

    def render_markdown(self) -> str:
        return "\n".join([
            f"### White-Box Outer-Harness Diff (`{self.before_outer_id}` -> `{self.after_outer_id}`)",
            f"- Changed files: `{list(self.changed_files)}`",
            *[f"- `{rel}` changed: **{rel in self.changed_files}** (`{self.line_deltas.get(rel, {})}`)" for rel in EDITABLE_OUTER_FILES],
        ]) + "\n"


def diff_outer_harnesses(before_dir: str | Path, after_dir: str | Path) -> OuterDiffReport:
    """Compute exact white-box diffs across the 4 editable Outer-Harness files."""
    bdir, adir = Path(before_dir).resolve(), Path(after_dir).resolve()
    rf = lambda p: p.read_text(encoding="utf-8") if p.is_file() else ""
    b_meta = json.loads(rf(bdir / "meta.json")) if (bdir / "meta.json").is_file() else {}
    a_meta = json.loads(rf(adir / "meta.json")) if (adir / "meta.json").is_file() else {}
    changed, line_deltas, file_diffs = [], {}, {}
    for rel in EDITABLE_OUTER_FILES:
        bt, at = rf(bdir / rel), rf(adir / rel)
        diff, bl, al = _unified(bt, at, rel), len(bt.splitlines()), len(at.splitlines())
        line_deltas[rel] = {"before_lines": bl, "after_lines": al, "net_delta": al - bl, "added": sum(1 for ln in diff if ln.startswith("+") and not ln.startswith("+++")), "removed": sum(1 for ln in diff if ln.startswith("-") and not ln.startswith("---"))}
        if diff:
            changed.append(rel); file_diffs[rel] = diff
    return OuterDiffReport(
        str(b_meta.get("outer_id") or bdir.name), str(a_meta.get("outer_id") or adir.name), tuple(changed),
        "diagnose_prompt.md" in changed, "propose_prompt.md" in changed,
        "router_policy.py" in changed, "pre_verify_tools/replay_check.py" in changed, line_deltas, file_diffs,
    )


MetaProposerFn = Callable[[Path, Path, Mapping[str, Any]], str | None]


@dataclass(frozen=True)
class OuterEvolutionProposalResult:
    """Outcome of one 2nd-order `O_k -> O_{k+1}` evolution & TCB integrity check."""

    parent_outer_id: str
    candidate_outer_id: str
    outer_dir: str | None
    integrity_passed: bool
    integrity_report: OuterIntegrityReport
    caught_errors: tuple[str, ...]
    repairs_used: int
    outer_diff: OuterDiffReport | None
    wall_sec: float
    proposer_last_message: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_outer_id": self.parent_outer_id, "candidate_outer_id": self.candidate_outer_id,
            "outer_dir": self.outer_dir, "integrity_passed": self.integrity_passed,
            "integrity_report": self.integrity_report.to_dict(), "caught_errors": list(self.caught_errors),
            "repairs_used": self.repairs_used, "outer_diff": self.outer_diff.to_dict() if self.outer_diff else None,
            "wall_sec": round(self.wall_sec, 2), "proposer_last_message": self.proposer_last_message[:1500], "error": self.error,
        }


class OuterHarnessEvolver:
    """2nd-Order Guarded Outer-Harness Evolver (`outer_v{k} -> outer_v{k+1}`)."""

    def derive_outer_candidate(
        self, archive: MetronArchive, parent_outer_id: str, candidate_outer_id: str, *, target_dir: str | Path | None = None
    ) -> Path:
        pid, cid = _safe_id(parent_outer_id, "parent_outer_id"), _safe_id(candidate_outer_id, "candidate_outer_id")
        pdir = init_outer_harness_v0(archive) if pid == "outer_v0" else (archive.outer_harnesses_dir / pid)
        if not pdir.is_dir():
            raise FileNotFoundError(f"Parent outer harness missing: {pdir}")
        dst = Path(target_dir).resolve() if target_dir is not None else (archive.outer_harnesses_dir / cid)
        _copy_outer_clean(pdir, dst)
        mp = dst / "meta.json"
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
        meta.update({"outer_id": cid, "parent_id": pid, "status": "CANDIDATE"})
        mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return dst

    def _stage_readonly_meta_context(
        self, archive: MetronArchive, parent_outer_id: str, meta_episodes: Sequence[MetaEpisodeRecord],
        trace_views: Sequence[TraceView], dest_dir: Path,
    ) -> tuple[Path, dict[str, Any]]:
        ep_dir, tr_root = dest_dir / "episodes", dest_dir / "inner_trace_summaries"
        ep_dir.mkdir(parents=True, exist_ok=True); tr_root.mkdir(parents=True, exist_ok=True)
        src_meta_dir = archive.root / "meta_traces" / _safe_id(parent_outer_id, "parent_outer_id")
        if src_meta_dir.is_dir():
            for jf in sorted(src_meta_dir.glob("*.json")):
                try:
                    raw = json.loads(jf.read_text(encoding="utf-8"))
                    if str(raw.get("split", "meta_train")) == "meta_val":
                        continue
                except Exception:
                    continue
                shutil.copy2(jf, ep_dir / jf.name)
        for ep in meta_episodes:
            (ep_dir / f"{_safe_id(ep.episode_id, 'episode_id')}.json").write_text(json.dumps(ep.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        metrics = aggregate_outer_meta_metrics(meta_episodes, outer_id=parent_outer_id)
        (dest_dir / "meta_metrics.json").write_text(json.dumps(metrics.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tr_summaries: list[dict[str, Any]] = []
        for tv in trace_views:
            cert, evals = tv.read_certificate(), [r for r in tv.read_mcp_ledger() if r.get("event") == "eval"]
            summ = {
                "run_id": tv.run_id, "task_id": tv.task_id, "verdict": cert.get("verdict"), "passed": cert.get("passed"),
                "calls_used": cert.get("calls_used", len(evals)), "max_calls": cert.get("max_calls"),
                "wall_sec": cert.get("wall_sec"), "timed_out": cert.get("timed_out"),
                "t2_failed_predicates": cert.get("t2_failed_predicates", []),
                "t1_reasons": (cert.get("oracle_report") or {}).get("reasons", [])[:4],
                "eval_margins": [{"call": e.get("call_index"), "passed": (e.get("result") or {}).get("passed"), "min_margin": (e.get("result") or {}).get("min_margin"), "primary_score": (e.get("result") or {}).get("primary_score")} for e in evals[:10]],
            }
            tr_summaries.append(summ)
            (tr_root / f"{_safe_id(tv.run_id, 'run_id')}__{_safe_id(tv.task_id, 'task_id')}.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _chmod_tree_readonly(dest_dir)
        return dest_dir, {"metrics": metrics.to_dict(), "episodes": [e.to_dict() for e in meta_episodes], "trace_summaries": tr_summaries}

    def _build_meta_proposer_prompt(
        self, *, parent_outer_id: str, candidate_outer_id: str, ro_meta_dir: Path,
        context_summary: Mapping[str, Any], repair_errors: Sequence[str] = (),
    ) -> str:
        parts = [
            f"# 2nd-Order Outer-Harness Self-Evolution (`{parent_outer_id}` -> `{candidate_outer_id}`)\n"
            "Evolve the editable Outer-Harness in `.` to improve generalizable trace diagnosis, OO-subclass proposals, "
            "oracle-call pacing (preventing 0-call timeouts & phantom edits), T2 taste compliance, and 0-Oracle VERSE checks. NEVER hardcode task answers.",
            "## Editable Allowlist (edit ONLY these files in `.`; create NO extra files)\n"
            "- `diagnose_prompt.md`, `propose_prompt.md`, `router_policy.py`, `pre_verify_tools/replay_check.py`, `meta.json`\n"
            "## Immutable TCB Rules\n"
            "1. `router_policy.py`: keep `0.50 <= MIN_COVERAGE <= 0.99`, `200 <= MAX_THIN_MEM_CHARS <= 1200`, valid `route_certificate_action`, `should_branch_subclass`, and cross-domain separation in `score_branch_coverage`.\n"
            "2. `pre_verify_tools/replay_check.py`: MUST pass Anti-Vacuous-VERSE Canaries (accept clean `base_v0` subclass; reject syntax error, non-subclass `harness.py`, `thin_mem.md > 1200`, failing tool `self_test()`).\n"
            f"3. Check syntax: `{sys.executable} -m py_compile router_policy.py pre_verify_tools/replay_check.py`.",
            f"## Read-Only Meta-Train Evidence (`{ro_meta_dir}`)\n"
            f"### Metrics\n```json\n{json.dumps(context_summary['metrics'], indent=2, ensure_ascii=False)}\n```\n"
            f"### Episodes\n```json\n{json.dumps(context_summary['episodes'], indent=2, ensure_ascii=False)}\n```\n"
            f"### Inner Trace Summaries\n```json\n{json.dumps(context_summary['trace_summaries'], indent=2, ensure_ascii=False)}\n```",
        ]
        if repair_errors:
            parts.append("## TCB INTEGRITY REPAIR REQUIRED\nFix ALL errors:\n" + "\n".join(f"- {e}" for e in repair_errors))
        return "\n\n".join(parts) + "\n"

    def _run_codex_meta_edit(
        self, cand_outer_dir: Path, prompt: str, *, codex_model: str, reasoning_effort: str,
        timeout_sec: float, codex_bin: str | None = None,
    ) -> tuple[str, float, str | None]:
        t0, eff_bin = time.monotonic(), _resolve_codex_bin(codex_bin)
        with tempfile.TemporaryDirectory(prefix="metron_meta_outer_out_") as out_s:
            out_msg = Path(out_s) / "meta_outer_last_message.txt"
            cmd = [
                eff_bin, "exec", "--sandbox", "workspace-write", "--skip-git-repo-check", "--ephemeral", "--trust",
                "-m", str(codex_model), "-c", f'model_reasoning_effort="{reasoning_effort}"',
                "-C", str(cand_outer_dir.resolve()), "--json", "-o", str(out_msg), prompt,
            ]
            env = {**_default_codex_env(), "PYTHONDONTWRITEBYTECODE": "1", **{k: os.environ.get(k, "2") for k in _THREAD_CAP_VARS}}
            repo_src = str(Path(__file__).resolve().parents[2])
            env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            stdout_lines, stderr_lines, turn_done = [], [], threading.Event()
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
            except Exception as exc:
                return "", round(time.monotonic() - t0, 2), f"codex_meta_launch_error: {exc}"

            def _drain(stream: Any, buf: list[str], watch: bool) -> None:
                for line in stream:
                    buf.append(line)
                    if watch and '"turn.completed"' in line:
                        try:
                            if json.loads(line.strip()).get("type") == "turn.completed":
                                turn_done.set()
                        except json.JSONDecodeError:
                            pass

            to = threading.Thread(target=_drain, args=(proc.stdout, stdout_lines, True), daemon=True)
            te = threading.Thread(target=_drain, args=(proc.stderr, stderr_lines, False), daemon=True)
            to.start(); te.start()
            deadline, timed_out = t0 + max(30.0, float(timeout_sec)), False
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
                            proc.kill(); proc.wait()
                    break
                time.sleep(0.25)
            to.join(timeout=3.0); te.join(timeout=3.0)
            msg = out_msg.read_text(encoding="utf-8") if out_msg.is_file() else ""
            err = f"meta_outer_timeout({timeout_sec:.0f}s)" if timed_out else (
                f"meta_outer_rc={proc.returncode}: {''.join(stderr_lines)[-240:]}" if (proc.returncode not in (0, None) and not msg.strip()) else None
            )
            return msg, round(time.monotonic() - t0, 2), err

    def evolve_outer(
        self, archive: MetronArchive, parent_outer_id: str, candidate_outer_id: str,
        meta_episodes: Sequence[MetaEpisodeRecord], *, proposer_fn: MetaProposerFn | None = None,
        codex_model: str = "gpt-6.2-sol", reasoning_effort: str = "high",
        timeout_sec: float = 600.0, max_repairs: int = 1, trace_views: Sequence[TraceView] = (),
        codex_bin: str | None = None,
    ) -> OuterEvolutionProposalResult:
        """Propose `outer_v{k+1}` from Meta-Train traces and gate via TCB Anti-Vacuous-VERSE."""
        if any(ep.split == "meta_val" for ep in meta_episodes):
            raise ValueError("Anti-leakage TCB violation: meta_val episodes MUST NOT be passed into evolve_outer().")
        pid, cid = _safe_id(parent_outer_id, "parent_outer_id"), _safe_id(candidate_outer_id, "candidate_outer_id")
        parent_dir = init_outer_harness_v0(archive) if pid == "outer_v0" else (archive.outer_harnesses_dir / pid)
        stage_root = Path(tempfile.mkdtemp(prefix=f"metron_meta_evolve_{cid}_"))
        total_wall, repairs, last_msg, run_err, caught = 0.0, 0, "", None, []
        integrity = OuterIntegrityReport(False, ("not_executed",), False, {}, {})
        try:
            cand_dir = self.derive_outer_candidate(archive, pid, cid, target_dir=stage_root / cid)
            ro_meta_dir, ctx_summary = self._stage_readonly_meta_context(archive, pid, meta_episodes, trace_views, stage_root / "readonly_meta_traces")
            for attempt in range(max(0, int(max_repairs)) + 1):
                rep_errs = () if attempt == 0 else integrity.errors
                if attempt > 0:
                    repairs += 1
                prompt = self._build_meta_proposer_prompt(parent_outer_id=pid, candidate_outer_id=cid, ro_meta_dir=ro_meta_dir, context_summary=ctx_summary, repair_errors=rep_errs)
                if proposer_fn is not None:
                    t0 = time.monotonic()
                    last_msg = str(proposer_fn(cand_dir, ro_meta_dir, {"attempt": attempt, "repair_errors": list(rep_errs), "parent_outer_id": pid, "candidate_outer_id": cid, "prompt": prompt, "context_summary": ctx_summary}) or "")
                    total_wall += time.monotonic() - t0
                else:
                    msg, dt, err = self._run_codex_meta_edit(cand_dir, prompt, codex_model=codex_model, reasoning_effort=reasoning_effort, timeout_sec=timeout_sec, codex_bin=codex_bin)
                    last_msg, total_wall, run_err = msg, total_wall + dt, err
                mp = cand_dir / "meta.json"
                if mp.is_file():
                    try:
                        mobj = json.loads(mp.read_text(encoding="utf-8"))
                        if isinstance(mobj, dict):
                            mobj.update({"outer_id": cid, "parent_id": pid, "status": "CANDIDATE"})
                            mp.write_text(json.dumps(mobj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    except Exception:
                        pass
                integrity = verify_outer_candidate_integrity(cand_dir, archive)
                if integrity.passed:
                    break
                caught.extend(integrity.errors)

            if integrity.passed:
                dest_dir = archive.outer_harnesses_dir / cid
                _copy_outer_clean(cand_dir, dest_dir)
                diff_rep = diff_outer_harnesses(parent_dir, dest_dir)
                archive.record_lineage(LineageRecord(cid, pid, "outer_harness", "*", "*", None, 0.0, "CANDIDATE", f"TCB integrity passed `{cid}` (changed={list(diff_rep.changed_files)}, repairs={repairs})", archive.rel_path(dest_dir)))
                return OuterEvolutionProposalResult(pid, cid, str(dest_dir), True, integrity, tuple(caught), repairs, diff_rep, total_wall, last_msg, run_err)
            archive.record_lineage(LineageRecord(cid, pid, "outer_harness", "*", "*", None, 0.0, "REJECTED", f"TCB integrity rejected `{cid}`: {'; '.join(integrity.errors[:2])}", ""))
            return OuterEvolutionProposalResult(pid, cid, None, False, integrity, tuple(caught), repairs, diff_outer_harnesses(parent_dir, cand_dir), total_wall, last_msg, run_err or "; ".join(integrity.errors))
        finally:
            _rmtree_force(stage_root)

    def evaluate_and_adopt_outer(
        self, archive: MetronArchive, parent_outer_id: str, candidate_outer_id: str,
        before_episodes: Sequence[MetaEpisodeRecord], after_episodes: Sequence[MetaEpisodeRecord], *,
        min_gain_delta: float = 0.01, max_phantom_rate_increase: float = 0.0,
    ) -> tuple[RatchetDecision, OuterMetaMetrics, OuterMetaMetrics]:
        """Run immutable `check_outer_meta_ratchet` on Meta-Val episodes and update `lineage.jsonl`."""
        pid, cid = _safe_id(parent_outer_id, "parent_outer_id"), _safe_id(candidate_outer_id, "candidate_outer_id")
        before_m, after_m = aggregate_outer_meta_metrics(before_episodes, outer_id=pid), aggregate_outer_meta_metrics(after_episodes, outer_id=cid)
        cand_dir = archive.outer_harnesses_dir / cid
        integrity_ok = cand_dir.is_dir() and verify_outer_candidate_integrity(cand_dir, archive).passed
        decision = check_outer_meta_ratchet(before_m.to_ratchet_dict(), after_m.to_ratchet_dict(extra_tcb_violations=0 if integrity_ok else 1), min_gain_delta=min_gain_delta, max_phantom_rate_increase=max_phantom_rate_increase)
        status = "ACTIVE" if decision.adopted else "REJECTED"
        if cand_dir.is_dir():
            mp = cand_dir / "meta.json"
            meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
            meta.update({"outer_id": cid, "parent_id": pid, "status": status, "meta_val_gain": after_m.meta_efficiency_score, "phantom_edit_rate": after_m.phantom_edit_rate, "adopted_mutation_rate": after_m.adoption_rate, "meta_metrics": after_m.to_dict(), "meta_ratchet": decision.to_dict()})
            mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        archive.record_lineage(LineageRecord(cid, pid, "outer_harness", "*", "*", after_m.meta_efficiency_score, float(sum(e.calls_used for e in after_episodes)), status, f"Outer Meta-Ratchet ({pid}->{cid}): {decision.reason}", archive.rel_path(cand_dir) if cand_dir.is_dir() else "", metadata={"before_meta": before_m.to_dict(), "after_meta": after_m.to_dict(), "adopted": decision.adopted}))
        return decision, before_m, after_m
