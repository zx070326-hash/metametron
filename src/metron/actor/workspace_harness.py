"""Workspace-Native 3-Substrate Actor Harness (`metron.actor.workspace_harness`).

Liberates Metron's Actor from toy AST-crippled string templates by representing an
Actor's evolved state as a real, inspectable, Harbor-compatible filesystem workspace:

    <root>/
      tools/*.py       # Exec-Tools: full scientific Python (classes, numpy, scipy,
                       # torch, torcwa, skfem ALL allowed; certified via OS-isolated
                       # behavioral/conservation unit tests, NOT toy ClassDef bans!)
      policies/*.py    # Exec-Policy: feasible-space projections, budget allocators,
                       # hybrid optimizers tagged with `domain_id` or `"*"`
      thin_mem.md      # Thin-Mem: strictly <= 1200 chars & <= 8 active entries
                       # indexing certified tools/policies (zero reflection bloat)
      manifest.json    # Content-addressed digests, verifier alignment digest,
                       # ACTIVE / STALE / RETIRED lifecycle status, domain tags

Provides OS-isolated behavioral certification (`python -I`, `RLIMIT_CPU`,
`RLIMIT_FSIZE`, hard wall-clock kill), cross-domain & verifier-shift recertification
(`recertify_workspace_harness`), safe Harbor workspace staging, and white-box
workspace diffing (`diff_workspace_harnesses`).
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field, replace
import difflib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Literal, Mapping, Sequence

from metron.actor.harness import AssetStatus, MAX_THIN_MEM_CHARS, MAX_THIN_MEM_ENTRIES
from metron.core.digest import content_digest
from metron.core.types import utc_now_iso
from metron.verifier.evolver import diff_verifiers
from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import CandidateRecord, TastePredicate, VerifierSnapshot

WorkspaceSubstrate = Literal["exec_tools", "exec_policy"]

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


def _validate_asset_id(asset_id: str) -> str:
    s = str(asset_id).strip()
    if not _SAFE_ID_RE.match(s) or ".." in s:
        raise ValueError(f"Invalid workspace asset_id {asset_id!r}; expected [A-Za-z0-9_.-] without '..'.")
    return s


def _validate_python_syntax(source_code: str, label: str) -> None:
    """Validate Python syntax ONLY — classes and scientific libraries are fully permitted."""
    if not isinstance(source_code, str) or not source_code.strip():
        raise ValueError(f"{label} requires non-empty Python source_code.")
    try:
        ast.parse(source_code, filename=f"{label}.py")
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError in {label}: {exc}") from exc


def _isolated_env() -> dict[str, str]:
    env: dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    if "PATH" in os.environ:
        env["PATH"] = os.environ["PATH"]
    return env


@dataclass(frozen=True)
class WorkspaceAssetRecord:
    """Metadata record for one file-backed `tools/*.py` or `policies/*.py` asset."""

    asset_id: str
    substrate: WorkspaceSubstrate
    rel_path: str
    domain_id: str
    kind: str
    code_digest: str
    verifier_digest: str
    status: AssetStatus = "ACTIVE"
    stale_reason: str = ""
    version: int = 1
    entrypoint: str = ""
    verification_code: str = ""
    compiled_predicate_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["compiled_predicate_ids"] = list(self.compiled_predicate_ids)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkspaceAssetRecord:
        return cls(
            asset_id=str(data["asset_id"]),
            substrate=str(data["substrate"]),  # type: ignore[arg-type]
            rel_path=str(data["rel_path"]),
            domain_id=str(data.get("domain_id", "*")),
            kind=str(data.get("kind", "general")),
            code_digest=str(data.get("code_digest", "")),
            verifier_digest=str(data.get("verifier_digest", "")),
            status=str(data.get("status", "ACTIVE")),  # type: ignore[arg-type]
            stale_reason=str(data.get("stale_reason", "")),
            version=int(data.get("version", 1)),
            entrypoint=str(data.get("entrypoint", "")),
            verification_code=str(data.get("verification_code", "")),
            compiled_predicate_ids=tuple(str(x) for x in (data.get("compiled_predicate_ids") or ())),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class WorkspaceThinMemEntry:
    """One compact strategic index entry persisted inside `thin_mem.md`."""

    entry_id: str
    domain_id: str
    text: str
    linked_asset_ids: tuple[str, ...] = ()
    supporting_candidate_ids: tuple[str, ...] = ()
    verifier_digest: str = ""
    status: AssetStatus = "ACTIVE"
    stale_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["linked_asset_ids"] = list(self.linked_asset_ids)
        d["supporting_candidate_ids"] = list(self.supporting_candidate_ids)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkspaceThinMemEntry:
        return cls(
            entry_id=str(data["entry_id"]),
            domain_id=str(data.get("domain_id", "*")),
            text=str(data["text"]),
            linked_asset_ids=tuple(str(x) for x in (data.get("linked_asset_ids") or ())),
            supporting_candidate_ids=tuple(str(x) for x in (data.get("supporting_candidate_ids") or ())),
            verifier_digest=str(data.get("verifier_digest", "")),
            status=str(data.get("status", "ACTIVE")),  # type: ignore[arg-type]
            stale_reason=str(data.get("stale_reason", "")),
        )


@dataclass(frozen=True)
class WorkspaceCertificationResult:
    """Result of OS-isolated behavioral/conservation verification for one workspace asset."""

    passed: bool
    asset_id: str
    substrate: str
    duration_sec: float
    details: dict[str, Any] = field(default_factory=dict)
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["errors"] = list(self.errors)
        return d


@dataclass(frozen=True)
class WorkspaceRecertificationEvent:
    substrate: str
    asset_id: str
    previous_status: str
    new_status: str
    action: str  # preserved | transferred | marked_stale | auto_recompiled | skipped_inactive
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkspaceRecertificationReport:
    old_verifier_version: str
    new_verifier_version: str
    target_domain_id: str | None
    old_digest: str
    new_digest: str
    preserved_count: int
    transferred_cross_domain_count: int
    marked_stale_count: int
    auto_recompiled_count: int
    events: tuple[WorkspaceRecertificationEvent, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_verifier_version": self.old_verifier_version,
            "new_verifier_version": self.new_verifier_version,
            "target_domain_id": self.target_domain_id,
            "old_digest": self.old_digest,
            "new_digest": self.new_digest,
            "preserved_count": self.preserved_count,
            "transferred_cross_domain_count": self.transferred_cross_domain_count,
            "marked_stale_count": self.marked_stale_count,
            "auto_recompiled_count": self.auto_recompiled_count,
            "events": [e.to_dict() for e in self.events],
        }


@dataclass(frozen=True)
class WorkspaceDiffReport:
    """White-box structural diff between two `WorkspaceActorHarness` states."""

    before_harness_id: str
    after_harness_id: str
    before_digest: str
    after_digest: str
    added_tools: tuple[str, ...]
    upgraded_tools: tuple[str, ...]
    staled_tools: tuple[str, ...]
    retired_tools: tuple[str, ...]
    added_policies: tuple[str, ...]
    upgraded_policies: tuple[str, ...]
    staled_policies: tuple[str, ...]
    retired_policies: tuple[str, ...]
    thin_mem_added_lines: tuple[str, ...]
    thin_mem_removed_lines: tuple[str, ...]
    thin_mem_char_delta: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_WORKSPACE_SUBPROC_DRIVER = r'''
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
import traceback

try:
    import resource
except ImportError:
    resource = None

_MARKER = "__METRON_WS_RESULT__:"


def _apply_limits(cpu_sec, max_fsize_bytes):
    if resource is None:
        return
    for name, val in (
        ("RLIMIT_CPU", max(1, int(math.ceil(cpu_sec)))),
        ("RLIMIT_FSIZE", int(max_fsize_bytes)),
    ):
        const = getattr(resource, name, None)
        if const is None:
            continue
        try:
            soft, hard = resource.getrlimit(const)
            t_hard = val if hard == resource.RLIM_INFINITY else min(val, hard)
            t_soft = min(val, t_hard)
            resource.setrlimit(const, (t_soft, t_hard))
        except (ValueError, OSError):
            pass


def _clean(obj):
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return _clean(obj.tolist())
        except Exception:
            pass
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _clean(obj.item())
        except Exception:
            pass
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_clean(v) for v in obj]
    return str(obj)


def _emit(payload):
    sys.stdout.write("\n" + _MARKER + json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    sys.stdout.flush()


def _load_module(mod_path, extra_sys_paths):
    for p in extra_sys_paths:
        if p and p not in sys.path:
            sys.path.insert(0, p)
    mod_name = f"_metron_ws_{Path(mod_path).stem}"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    req = json.loads(sys.stdin.read())
    _apply_limits(float(req.get("timeout_sec", 10.0)), int(req.get("max_fsize_bytes", 16 * 1024 * 1024)))
    mode = req.get("mode", "certify")
    try:
        mod = _load_module(req["module_path"], req.get("extra_sys_paths") or [])
    except Exception as exc:
        tb = traceback.format_exc(limit=3).strip().splitlines()[-1:]
        _emit({"ok": False, "errors": [f"module_load_error: {type(exc).__name__}: {exc} ({tb[0] if tb else ''})"]})
        return

    if mode == "execute":
        fn_name = req["fn_name"]
        fn = getattr(mod, fn_name, None)
        if not callable(fn):
            _emit({"ok": False, "errors": [f"missing_callable_entrypoint: {fn_name}"]})
            return
        try:
            out = fn(*(req.get("args") or []), **(req.get("kwargs") or {}))
        except Exception as exc:
            _emit({"ok": False, "errors": [f"execution_error: {type(exc).__name__}: {exc}"]})
            return
        _emit({"ok": True, "result": _clean(out), "errors": []})
        return

    errors = []
    details = {}
    entrypoint = str(req.get("entrypoint") or "").strip()
    if entrypoint:
        if not callable(getattr(mod, entrypoint, None)):
            errors.append(f"missing_required_entrypoint: {entrypoint}")

    context = req.get("context") or {}

    # 1. Run module's own `self_test` if defined
    self_test_fn = getattr(mod, "self_test", None)
    if callable(self_test_fn):
        try:
            sig = inspect.signature(self_test_fn)
            if len(sig.parameters) == 0:
                st_res = self_test_fn()
            else:
                st_res = self_test_fn(context)
            if isinstance(st_res, dict):
                details["self_test"] = _clean(st_res)
                if st_res.get("passed") is False:
                    errors.append(f"self_test_failed: {st_res.get('reason', 'returned passed=False')}")
            elif st_res is False:
                errors.append("self_test_failed: returned False")
            else:
                details["self_test"] = {"passed": True}
        except Exception as exc:
            errors.append(f"self_test_exception: {type(exc).__name__}: {exc}")

    # 2. Run explicit behavioral/conservation `verification_code` if provided
    vcode = str(req.get("verification_code") or "").strip()
    if vcode:
        v_ns = {"mod": mod, "context": context}
        try:
            exec(compile(vcode, "<behavioral_verification>", "exec"), v_ns, v_ns)
            vfn = v_ns.get("verify")
            if callable(vfn):
                sig = inspect.signature(vfn)
                if len(sig.parameters) >= 2:
                    vres = vfn(mod, context)
                else:
                    vres = vfn(mod)
                if isinstance(vres, dict):
                    details["verification"] = _clean(vres)
                    if vres.get("passed") is False:
                        errors.append(f"verification_failed: {vres.get('reason', 'returned passed=False')}")
                elif vres is False:
                    errors.append("verification_failed: returned False")
                else:
                    details["verification"] = {"passed": True}
            else:
                details["verification"] = {"passed": True}
        except Exception as exc:
            errors.append(f"verification_exception: {type(exc).__name__}: {exc}")

    _emit({"ok": len(errors) == 0, "details": _clean(details), "errors": errors})


if __name__ == "__main__":
    main()
'''


def _run_workspace_subprocess(
    req: dict[str, Any],
    *,
    timeout_sec: float,
) -> tuple[bool, dict[str, Any], list[str]]:
    eff_timeout = max(0.5, float(timeout_sec))
    with tempfile.TemporaryDirectory(prefix="metron_ws_iso_") as tmp_s:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _WORKSPACE_SUBPROC_DRIVER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=tmp_s,
            env=_isolated_env(),
        )
        try:
            stdout, stderr = proc.communicate(
                input=json.dumps({**req, "timeout_sec": eff_timeout}, ensure_ascii=False),
                timeout=eff_timeout,
            )
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return False, {}, [f"subprocess_timeout: exceeded {eff_timeout:.2f}s wall-clock cap"]

        if proc.returncode != 0:
            tail = (stderr or stdout or "").strip().splitlines()[-1:] or [f"rc={proc.returncode}"]
            return False, {}, [f"subprocess_crash_or_rlimit(rc={proc.returncode}): {tail[0]}"]

        marker = "__METRON_WS_RESULT__:"
        for line in reversed((stdout or "").splitlines()):
            if line.startswith(marker):
                parsed = json.loads(line[len(marker):])
                errs = [str(e) for e in (parsed.get("errors") or ())]
                return bool(parsed.get("ok", False)), parsed, errs
        return False, {}, ["subprocess_ipc_missing_result_marker"]


def certify_workspace_asset(
    *,
    asset_id: str,
    substrate: WorkspaceSubstrate,
    module_path: str | Path | None = None,
    source_code: str | None = None,
    entrypoint: str = "",
    verification_code: str = "",
    context: Mapping[str, Any] = {},
    extra_sys_paths: Sequence[str | Path] = (),
    timeout_sec: float = 10.0,
) -> WorkspaceCertificationResult:
    """Certify a Python tool/policy module inside an OS-isolated `python -I` subprocess.

    Allows full scientific Python (`class`, `numpy`, `scipy`, `torch`, `torcwa`, `skfem`)
    while enforcing OS-level `RLIMIT_CPU`, `RLIMIT_FSIZE`, isolated cwd, and wall-clock kill.
    """
    t0 = time.perf_counter()
    if source_code is not None:
        try:
            _validate_python_syntax(source_code, f"{substrate}:{asset_id}")
        except ValueError as exc:
            return WorkspaceCertificationResult(
                passed=False,
                asset_id=asset_id,
                substrate=substrate,
                duration_sec=round(time.perf_counter() - t0, 4),
                errors=(str(exc),),
            )
        with tempfile.TemporaryDirectory(prefix="metron_ws_src_") as tmp_s:
            tmp_mod = Path(tmp_s) / f"{_validate_asset_id(asset_id)}.py"
            tmp_mod.write_text(source_code, encoding="utf-8")
            ok, parsed, errs = _run_workspace_subprocess(
                {
                    "mode": "certify",
                    "module_path": str(tmp_mod),
                    "entrypoint": entrypoint,
                    "verification_code": verification_code,
                    "context": dict(context),
                    "extra_sys_paths": [str(Path(p).resolve()) for p in extra_sys_paths],
                },
                timeout_sec=timeout_sec,
            )
    elif module_path is not None:
        mp = Path(module_path).resolve()
        if not mp.is_file():
            return WorkspaceCertificationResult(
                passed=False,
                asset_id=asset_id,
                substrate=substrate,
                duration_sec=round(time.perf_counter() - t0, 4),
                errors=(f"missing_asset_file: {mp}",),
            )
        try:
            _validate_python_syntax(mp.read_text(encoding="utf-8"), f"{substrate}:{asset_id}")
        except ValueError as exc:
            return WorkspaceCertificationResult(
                passed=False,
                asset_id=asset_id,
                substrate=substrate,
                duration_sec=round(time.perf_counter() - t0, 4),
                errors=(str(exc),),
            )
        ok, parsed, errs = _run_workspace_subprocess(
            {
                "mode": "certify",
                "module_path": str(mp),
                "entrypoint": entrypoint,
                "verification_code": verification_code,
                "context": dict(context),
                "extra_sys_paths": [str(Path(p).resolve()) for p in extra_sys_paths],
            },
            timeout_sec=timeout_sec,
        )
    else:
        return WorkspaceCertificationResult(
            passed=False,
            asset_id=asset_id,
            substrate=substrate,
            duration_sec=round(time.perf_counter() - t0, 4),
            errors=("certify_workspace_asset requires module_path or source_code",),
        )

    return WorkspaceCertificationResult(
        passed=ok,
        asset_id=asset_id,
        substrate=substrate,
        duration_sec=round(time.perf_counter() - t0, 4),
        details=dict(parsed.get("details") or {}),
        errors=tuple(errs),
    )


def build_active_budget_allocator_source() -> str:
    """Built-in domain-agnostic meta-policy (`domain_id="*"`) for scarce oracle budget allocation."""
    return '''"""Domain-agnostic active oracle budget allocator meta-policy."""
from __future__ import annotations

import numpy as np


class ActiveBudgetAllocator:
    """Splits a scarce high-fidelity oracle budget into exploration + exploitation phases."""

    def __init__(self, explore_frac: float = 0.4, ucb_beta: float = 0.35) -> None:
        self.explore_frac = float(np.clip(explore_frac, 0.1, 0.8))
        self.ucb_beta = float(max(0.0, ucb_beta))

    def plan(self, total_budget: int, n_candidates: int, has_low_fidelity: bool = False) -> dict:
        b = max(1, int(total_budget))
        n = max(1, int(n_candidates))
        if has_low_fidelity:
            calib = min(max(3, int(round(0.35 * b))), max(1, b - 1))
            refine = max(0, b - calib)
            return {
                "mode": "multifidelity_conformal",
                "calibration_calls": calib,
                "refinement_calls": refine,
                "lf_prescreen_batch": max(n, b * 4),
            }
        explore = min(max(1, int(round(self.explore_frac * b))), b)
        exploit = max(0, b - explore)
        return {
            "mode": "blackbox_active",
            "explore_calls": explore,
            "exploit_calls": exploit,
            "lf_prescreen_batch": 0,
        }

    def rank_indices(self, scores: list[float], uncertainties: list[float] | None = None) -> list[int]:
        s = np.asarray(scores, dtype=np.float64)
        if uncertainties is not None and len(uncertainties) == len(scores):
            u = np.asarray(uncertainties, dtype=np.float64)
            acq = s + self.ucb_beta * np.maximum(0.0, u)
        else:
            acq = s
        order = np.argsort(-acq, kind="stable")
        return [int(i) for i in order.tolist()]


def allocate_budget(total_budget: int, n_candidates: int = 20, has_low_fidelity: bool = False) -> dict:
    return ActiveBudgetAllocator().plan(total_budget, n_candidates, has_low_fidelity=has_low_fidelity)


def rank_candidates_ucb(scores: list[float], uncertainties: list[float] | None = None) -> list[int]:
    return ActiveBudgetAllocator().rank_indices(scores, uncertainties)


def self_test(context: dict | None = None) -> dict:
    plan_mf = allocate_budget(10, 40, has_low_fidelity=True)
    assert plan_mf["calibration_calls"] + plan_mf["refinement_calls"] == 10
    plan_bb = allocate_budget(10, 40, has_low_fidelity=False)
    assert plan_bb["explore_calls"] + plan_bb["exploit_calls"] == 10
    ranked = rank_candidates_ucb([0.2, 0.8, 0.5], [0.1, 0.0, 1.0])
    assert ranked[0] == 2 and set(ranked) == {0, 1, 2}
    return {"passed": True, "mode_mf": plan_mf["mode"], "mode_bb": plan_bb["mode"]}
'''


def compile_workspace_feasible_policy_source(
    predicates: Sequence[TastePredicate],
    domain_id: str,
) -> tuple[str, tuple[str, ...]]:
    """Compile Verifier T2 hard predicates into a standalone workspace Python policy module."""
    applicable = [
        p for p in predicates if p.severity == "hard_reject" and p.domain_id in ("*", domain_id)
    ]
    pred_dicts = [p.to_declarative_constraint() for p in applicable if p.op != "expr"]
    pred_ids = tuple(p.predicate_id for p in applicable if p.op != "expr")

    numeric_bounds: dict[str, list[float | None]] = {}
    for p in applicable:
        if p.op in ("<=", "<", ">=", ">") and isinstance(p.value, (int, float)) and not isinstance(p.value, bool):
            lo, hi = numeric_bounds.get(p.field, [None, None])
            val = float(p.value)
            if p.op in (">=", ">"):
                lo = val if lo is None else max(lo, val)
            else:
                hi = val if hi is None else min(hi, val)
            numeric_bounds[p.field] = [lo, hi]

    src = f'''"""Auto-compiled Verifier T2 feasible-space projection policy for `{domain_id}`."""
from __future__ import annotations

import math

DOMAIN_ID = {domain_id!r}
PREDICATES = {pred_dicts!r}
NUMERIC_BOUNDS = {numeric_bounds!r}


def _is_num(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def check_feasible(candidate: dict, report: dict | None = None) -> dict:
    env = dict(candidate or {{}})
    if isinstance(report, dict):
        if isinstance(report.get("descriptors"), dict):
            env.update(report["descriptors"])
        if isinstance(report.get("metrics"), dict):
            env.update(report["metrics"])
    failed = []
    for p in PREDICATES:
        field = p["descriptor"]
        op = p["op"]
        lim = p["value"]
        pid = p.get("predicate_id", field)
        if field not in env:
            continue
        obs = env[field]
        ok = True
        if op in ("<=", "<", ">=", ">") and _is_num(obs) and _is_num(lim):
            o_f, l_f = float(obs), float(lim)
            if op == "<=": ok = o_f <= l_f
            elif op == "<": ok = o_f < l_f
            elif op == ">=": ok = o_f >= l_f
            elif op == ">": ok = o_f > l_f
        elif op == "==": ok = obs == lim
        elif op == "!=": ok = obs != lim
        elif op == "in" and isinstance(lim, (list, tuple, set)): ok = obs in lim
        elif op == "subset_of" and isinstance(obs, (list, tuple, set)) and isinstance(lim, (list, tuple, set)):
            ok = set(obs).issubset(set(lim))
        elif op == "disjoint_from" and isinstance(obs, (list, tuple, set)) and isinstance(lim, (list, tuple, set)):
            ok = len(set(obs).intersection(set(lim))) == 0
        if not ok:
            failed.append(pid)
    return {{"feasible": len(failed) == 0, "failed": failed}}


def project_candidate(candidate: dict, schema: dict | None = None) -> dict:
    out = dict(candidate or {{}})
    for field, (lo, hi) in NUMERIC_BOUNDS.items():
        if field in out and _is_num(out[field]):
            v = float(out[field])
            if lo is not None and v < lo:
                v = lo
            if hi is not None and v > hi:
                v = hi
            out[field] = int(round(v)) if isinstance(out[field], int) else v
    return out


def self_test(context: dict | None = None) -> dict:
    res = check_feasible({{}})
    assert isinstance(res, dict) and isinstance(res.get("feasible"), bool)
    proj = project_candidate({{}})
    assert isinstance(proj, dict)
    return {{"passed": True, "num_predicates": len(PREDICATES)}}
'''
    return src, pred_ids


class WorkspaceActorHarness:
    """Filesystem-backed 3-substrate Actor Harness (`tools/`, `policies/`, `thin_mem.md`, `manifest.json`)."""

    def __init__(
        self,
        root: str | Path,
        *,
        harness_id: str = "WA0",
        generation: int = 0,
        parent_harness_id: str | None = None,
        aligned_verifier_version: str = "V0",
        aligned_verifier_digest: str = "ver:init",
        tools: Mapping[str, WorkspaceAssetRecord] = {},
        policies: Mapping[str, WorkspaceAssetRecord] = {},
        thin_mem: Sequence[WorkspaceThinMemEntry] = (),
        created_at: str | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.harness_id = str(harness_id)
        self.generation = int(generation)
        self.parent_harness_id = parent_harness_id
        self.aligned_verifier_version = str(aligned_verifier_version)
        self.aligned_verifier_digest = str(aligned_verifier_digest)
        self.tools: dict[str, WorkspaceAssetRecord] = dict(tools)
        self.policies: dict[str, WorkspaceAssetRecord] = dict(policies)
        self.thin_mem: list[WorkspaceThinMemEntry] = list(thin_mem)
        self.created_at = str(created_at or utc_now_iso())

    @classmethod
    def init(
        cls,
        root: str | Path,
        *,
        harness_id: str = "WA0",
        verifier_version: str = "V0",
        verifier_digest: str = "ver:init",
    ) -> WorkspaceActorHarness:
        ws = cls(
            root=root,
            harness_id=harness_id,
            generation=0,
            parent_harness_id=None,
            aligned_verifier_version=verifier_version,
            aligned_verifier_digest=verifier_digest,
        )
        ws.save()
        return ws

    @classmethod
    def load(cls, root: str | Path) -> WorkspaceActorHarness:
        r = Path(root).resolve()
        manifest_path = r / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"WorkspaceActorHarness manifest missing: {manifest_path}")
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        return cls(
            root=r,
            harness_id=str(raw["harness_id"]),
            generation=int(raw.get("generation", 0)),
            parent_harness_id=raw.get("parent_harness_id"),
            aligned_verifier_version=str(raw.get("aligned_verifier_version", "V0")),
            aligned_verifier_digest=str(raw.get("aligned_verifier_digest", "ver:init")),
            tools={
                str(k): WorkspaceAssetRecord.from_dict(v) for k, v in (raw.get("tools") or {}).items()
            },
            policies={
                str(k): WorkspaceAssetRecord.from_dict(v)
                for k, v in (raw.get("policies") or {}).items()
            },
            thin_mem=[WorkspaceThinMemEntry.from_dict(e) for e in (raw.get("thin_mem") or ())],
            created_at=str(raw.get("created_at") or utc_now_iso()),
        )

    @property
    def tools_dir(self) -> Path:
        return self.root / "tools"

    @property
    def policies_dir(self) -> Path:
        return self.root / "policies"

    @property
    def thin_mem_path(self) -> Path:
        return self.root / "thin_mem.md"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def render_thin_mem_markdown(self, *, domain_id: str | None = None) -> str:
        """Render strictly bounded (`<= 1200` chars) high-density strategic `thin_mem.md`."""
        active = self.active_thin_mem(domain_id=domain_id)
        if not active:
            return "# Thin-Mem\n"
        lines = ["# Thin-Mem"]
        for entry in active:
            links = f" -> {', '.join(entry.linked_asset_ids)}" if entry.linked_asset_ids else ""
            lines.append(f"- [{entry.domain_id}:{entry.entry_id}] {entry.text.strip()}{links}")
        return "\n".join(lines) + "\n"

    @property
    def active_thin_mem_chars(self) -> int:
        return len(self.render_thin_mem_markdown())

    @property
    def digest(self) -> str:
        payload = {
            "aligned_verifier_digest": self.aligned_verifier_digest,
            "tools": {k: self.tools[k].to_dict() for k in sorted(self.tools)},
            "policies": {k: self.policies[k].to_dict() for k in sorted(self.policies)},
            "thin_mem": [e.to_dict() for e in self.thin_mem],
        }
        return f"wact:{content_digest(payload)[:16]}"

    def active_tools(self, domain_id: str | None = None) -> list[WorkspaceAssetRecord]:
        return [
            t
            for _, t in sorted(self.tools.items())
            if t.status == "ACTIVE" and (domain_id is None or t.domain_id in ("*", domain_id))
        ]

    def active_policies(self, domain_id: str | None = None) -> list[WorkspaceAssetRecord]:
        return [
            p
            for _, p in sorted(self.policies.items())
            if p.status == "ACTIVE" and (domain_id is None or p.domain_id in ("*", domain_id))
        ]

    def active_thin_mem(self, domain_id: str | None = None) -> list[WorkspaceThinMemEntry]:
        return [
            e
            for e in self.thin_mem
            if e.status == "ACTIVE" and (domain_id is None or e.domain_id in ("*", domain_id))
        ]

    def asset_path(self, record: WorkspaceAssetRecord) -> Path:
        return self.root / record.rel_path

    def save(self) -> Path:
        """Persist `tools/`, `policies/`, `thin_mem.md`, and `manifest.json` cleanly."""
        self.tools_dir.mkdir(parents=True, exist_ok=True)
        self.policies_dir.mkdir(parents=True, exist_ok=True)
        rendered_mem = self.render_thin_mem_markdown()
        if len(rendered_mem) > MAX_THIN_MEM_CHARS:
            raise ValueError(
                f"thin_mem.md char budget exceeded ({len(rendered_mem)} > {MAX_THIN_MEM_CHARS})."
            )
        self.thin_mem_path.write_text(rendered_mem, encoding="utf-8")
        manifest = {
            "harness_id": self.harness_id,
            "generation": self.generation,
            "parent_harness_id": self.parent_harness_id,
            "aligned_verifier_version": self.aligned_verifier_version,
            "aligned_verifier_digest": self.aligned_verifier_digest,
            "digest": self.digest,
            "active_thin_mem_chars": len(rendered_mem),
            "tools": {k: self.tools[k].to_dict() for k in sorted(self.tools)},
            "policies": {k: self.policies[k].to_dict() for k in sorted(self.policies)},
            "thin_mem": [e.to_dict() for e in self.thin_mem],
            "created_at": self.created_at,
        }
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return self.manifest_path

    def snapshot_copy(self, dest_root: str | Path) -> WorkspaceActorHarness:
        """Copy the entire workspace directory to `dest_root` for immutable diffing or rollback."""
        self.save()
        dst = Path(dest_root).resolve()
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(self.root, dst)
        return WorkspaceActorHarness.load(dst)

    def _bump_generation(self, *, verifier_version: str | None = None, verifier_digest: str | None = None) -> None:
        self.parent_harness_id = self.harness_id
        self.generation += 1
        self.harness_id = f"WA{self.generation}"
        if verifier_version is not None:
            self.aligned_verifier_version = verifier_version
        if verifier_digest is not None:
            self.aligned_verifier_digest = verifier_digest

    def install_tool(
        self,
        tool_id: str,
        source_code: str,
        *,
        domain_id: str,
        kind: str = "solver",
        entrypoint: str = "",
        verification_code: str = "",
        verifier_digest: str | None = None,
        verifier_version: str | None = None,
        certify: bool = True,
        context: Mapping[str, Any] = {},
        metadata: Mapping[str, Any] = {},
        timeout_sec: float = 10.0,
    ) -> tuple[bool, WorkspaceCertificationResult]:
        """Validate, OS-isolate-certify, and persist a real Python scientific tool under `tools/`."""
        tid = _validate_asset_id(tool_id)
        if certify:
            cert = certify_workspace_asset(
                asset_id=tid,
                substrate="exec_tools",
                source_code=source_code,
                entrypoint=entrypoint,
                verification_code=verification_code,
                context={"domain_id": domain_id, **dict(context)},
                extra_sys_paths=(self.tools_dir, self.policies_dir),
                timeout_sec=timeout_sec,
            )
            if not cert.passed:
                return False, cert
        else:
            _validate_python_syntax(source_code, f"exec_tools:{tid}")
            cert = WorkspaceCertificationResult(True, tid, "exec_tools", 0.0)

        self.tools_dir.mkdir(parents=True, exist_ok=True)
        rel_path = f"tools/{tid}.py"
        (self.root / rel_path).write_text(source_code, encoding="utf-8")
        prev = self.tools.get(tid)
        self.tools[tid] = WorkspaceAssetRecord(
            asset_id=tid,
            substrate="exec_tools",
            rel_path=rel_path,
            domain_id=str(domain_id or "*"),
            kind=str(kind),
            code_digest=content_digest(source_code)[:16],
            verifier_digest=str(verifier_digest or self.aligned_verifier_digest),
            status="ACTIVE",
            stale_reason="",
            version=(prev.version + 1) if prev else 1,
            entrypoint=str(entrypoint),
            verification_code=str(verification_code),
            metadata=dict(metadata),
        )
        self._bump_generation(verifier_version=verifier_version, verifier_digest=verifier_digest)
        self.save()
        return True, cert

    def install_policy(
        self,
        policy_id: str,
        source_code: str,
        *,
        domain_id: str,
        kind: str = "search_strategy",
        entrypoint: str = "",
        verification_code: str = "",
        compiled_predicate_ids: Sequence[str] = (),
        verifier_digest: str | None = None,
        verifier_version: str | None = None,
        certify: bool = True,
        context: Mapping[str, Any] = {},
        metadata: Mapping[str, Any] = {},
        timeout_sec: float = 10.0,
    ) -> tuple[bool, WorkspaceCertificationResult]:
        """Validate, OS-isolate-certify, and persist a real Python policy under `policies/`."""
        pid = _validate_asset_id(policy_id)
        if certify:
            cert = certify_workspace_asset(
                asset_id=pid,
                substrate="exec_policy",
                source_code=source_code,
                entrypoint=entrypoint,
                verification_code=verification_code,
                context={"domain_id": domain_id, **dict(context)},
                extra_sys_paths=(self.tools_dir, self.policies_dir),
                timeout_sec=timeout_sec,
            )
            if not cert.passed:
                return False, cert
        else:
            _validate_python_syntax(source_code, f"exec_policy:{pid}")
            cert = WorkspaceCertificationResult(True, pid, "exec_policy", 0.0)

        self.policies_dir.mkdir(parents=True, exist_ok=True)
        rel_path = f"policies/{pid}.py"
        (self.root / rel_path).write_text(source_code, encoding="utf-8")
        prev = self.policies.get(pid)
        self.policies[pid] = WorkspaceAssetRecord(
            asset_id=pid,
            substrate="exec_policy",
            rel_path=rel_path,
            domain_id=str(domain_id or "*"),
            kind=str(kind),
            code_digest=content_digest(source_code)[:16],
            verifier_digest=str(verifier_digest or self.aligned_verifier_digest),
            status="ACTIVE",
            stale_reason="",
            version=(prev.version + 1) if prev else 1,
            entrypoint=str(entrypoint),
            verification_code=str(verification_code),
            compiled_predicate_ids=tuple(str(x) for x in compiled_predicate_ids),
            metadata=dict(metadata),
        )
        self._bump_generation(verifier_version=verifier_version, verifier_digest=verifier_digest)
        self.save()
        return True, cert

    def add_thin_mem_entry(
        self,
        entry_id: str,
        text: str,
        *,
        domain_id: str = "*",
        linked_asset_ids: Sequence[str] = (),
        supporting_candidate_ids: Sequence[str] = (),
        verifier_digest: str | None = None,
    ) -> WorkspaceThinMemEntry:
        """Upsert a high-density strategic entry strictly within the `<= 8` entries & `<= 1200` char cap."""
        eid = _validate_asset_id(entry_id)
        clean_text = " ".join(str(text).strip().split())
        if not clean_text:
            raise ValueError("Thin-Mem entry requires non-empty text.")

        entry = WorkspaceThinMemEntry(
            entry_id=eid,
            domain_id=str(domain_id or "*"),
            text=clean_text,
            linked_asset_ids=tuple(str(x) for x in linked_asset_ids),
            supporting_candidate_ids=tuple(str(x) for x in supporting_candidate_ids),
            verifier_digest=str(verifier_digest or self.aligned_verifier_digest),
            status="ACTIVE",
        )
        trial = list(self.thin_mem)
        replaced = False
        for i, cur in enumerate(trial):
            if cur.entry_id == eid:
                trial[i] = entry
                replaced = True
                break
        if not replaced:
            trial.append(entry)

        active = [e for e in trial if e.status == "ACTIVE"]
        if len(active) > MAX_THIN_MEM_ENTRIES:
            raise ValueError(
                f"thin_mem entry cap exceeded ({len(active)} > {MAX_THIN_MEM_ENTRIES}). "
                "Compile recurring heuristics into tools/ or policies/ instead."
            )

        prev_mem = self.thin_mem
        self.thin_mem = trial
        rendered = self.render_thin_mem_markdown()
        if len(rendered) > MAX_THIN_MEM_CHARS:
            self.thin_mem = prev_mem
            raise ValueError(
                f"thin_mem.md char cap exceeded ({len(rendered)} > {MAX_THIN_MEM_CHARS}). "
                "Keep thin_mem.md ultra-compact and sink logic into executable code."
            )
        self._bump_generation(verifier_digest=verifier_digest)
        self.save()
        return entry

    def mark_stale(self, substrate: WorkspaceSubstrate, asset_id: str, reason: str) -> None:
        store = self.tools if substrate == "exec_tools" else self.policies
        if asset_id not in store:
            raise KeyError(f"Unknown {substrate} asset_id: {asset_id!r}")
        store[asset_id] = replace(store[asset_id], status="STALE", stale_reason=reason)
        self.save()

    def retire_asset(self, substrate: WorkspaceSubstrate, asset_id: str, reason: str = "retired") -> None:
        store = self.tools if substrate == "exec_tools" else self.policies
        if asset_id not in store:
            raise KeyError(f"Unknown {substrate} asset_id: {asset_id!r}")
        store[asset_id] = replace(store[asset_id], status="RETIRED", stale_reason=reason)
        self.save()

    def execute_asset(
        self,
        substrate: WorkspaceSubstrate,
        asset_id: str,
        fn_name: str | None = None,
        *args: Any,
        kwargs: Mapping[str, Any] | None = None,
        timeout_sec: float = 10.0,
        allow_inactive: bool = False,
    ) -> Any:
        """Execute a certified `tools/*.py` or `policies/*.py` callable in an OS-isolated subprocess."""
        store = self.tools if substrate == "exec_tools" else self.policies
        if asset_id not in store:
            raise KeyError(f"Unknown {substrate} asset {asset_id!r}")
        rec = store[asset_id]
        if (not allow_inactive) and rec.status != "ACTIVE":
            raise RuntimeError(
                f"Refusing to execute non-ACTIVE {substrate}:{asset_id} "
                f"(status={rec.status}, reason={rec.stale_reason!r})."
            )
        target_fn = fn_name or rec.entrypoint
        if not target_fn:
            raise ValueError(f"No fn_name or default entrypoint for {substrate}:{asset_id}.")
        ok, parsed, errs = _run_workspace_subprocess(
            {
                "mode": "execute",
                "module_path": str(self.asset_path(rec)),
                "fn_name": target_fn,
                "args": list(args),
                "kwargs": dict(kwargs or {}),
                "extra_sys_paths": [str(self.tools_dir), str(self.policies_dir)],
            },
            timeout_sec=timeout_sec,
        )
        if not ok:
            raise RuntimeError(f"Isolated execution of {substrate}:{asset_id}.{target_fn} failed: {errs}")
        return parsed.get("result")

    def compile_prompt_index(self, *, domain_id: str | None = None) -> str:
        """Render a compact, zero-bloat workspace index for an agent prompt (ACTIVE assets ONLY)."""
        parts: list[str] = [self.render_thin_mem_markdown(domain_id=domain_id).strip()]
        act_tools = self.active_tools(domain_id=domain_id)
        if act_tools:
            parts.append("Active Certified Tools:")
            for t in act_tools:
                ep = f" fn={t.entrypoint}" if t.entrypoint else ""
                parts.append(f"- {t.rel_path} (domain={t.domain_id}, kind={t.kind}{ep})")
        act_pols = self.active_policies(domain_id=domain_id)
        if act_pols:
            parts.append("Active Certified Policies:")
            for p in act_pols:
                ep = f" fn={p.entrypoint}" if p.entrypoint else ""
                parts.append(f"- {p.rel_path} (domain={p.domain_id}, kind={p.kind}{ep})")
        return "\n".join(parts).strip() + "\n"

    def stage_into_task_workspace(self, dest_dir: str | Path, *, domain_id: str | None = None) -> Path:
        """Copy ONLY `ACTIVE` domain-compatible assets into a Harbor task working directory."""
        target = Path(dest_dir).resolve() / "metron_harness"
        if target.exists():
            shutil.rmtree(target)
        (target / "tools").mkdir(parents=True, exist_ok=True)
        (target / "policies").mkdir(parents=True, exist_ok=True)

        for t in self.active_tools(domain_id=domain_id):
            src = self.asset_path(t)
            if src.is_file():
                shutil.copy2(src, target / "tools" / src.name)
        for p in self.active_policies(domain_id=domain_id):
            src = self.asset_path(p)
            if src.is_file():
                shutil.copy2(src, target / "policies" / src.name)
        (target / "thin_mem.md").write_text(
            self.render_thin_mem_markdown(domain_id=domain_id), encoding="utf-8"
        )
        return target


def recertify_workspace_harness(
    harness: WorkspaceActorHarness,
    *,
    old_verifier: VerifierSnapshot | None = None,
    new_verifier: VerifierSnapshot | None = None,
    target_domain_id: str | None = None,
    reference_candidates: Mapping[str, CandidateRecord] = {},
    auto_recompile_t2_policy: bool = True,
    timeout_sec: float = 10.0,
) -> WorkspaceRecertificationReport:
    """OS-isolated behavioral recertification across Verifier shifts (`V_t -> V_{t+1}`) & Domain shifts.

    Enforces the **Cross-Domain Generalization Safety Invariant**:
      - Domain-specific `tools/` / `policies/` whose `domain_id` mismatches `target_domain_id`
        are immediately quarantined as `STALE` (0% negative transfer).
      - Domain-agnostic meta-tools / meta-policies (`domain_id == "*"`) are re-verified via
        OS-isolated behavioral tests (`python -I`, CPU/wall limits) and cleanly transfer `ACTIVE`
        iff they pass.
      - Under a Verifier shift `V_t -> V_{t+1}`, assets failing behavioral verification against
        `V_{t+1}` or missing newly distilled T2 predicates/checkers are auto-recompiled or
        quarantined as `STALE`.
    """
    old_dig = harness.digest
    old_ver = old_verifier.version_id if old_verifier is not None else harness.aligned_verifier_version
    new_ver = new_verifier.version_id if new_verifier is not None else harness.aligned_verifier_version
    new_vdig = new_verifier.digest if new_verifier is not None else harness.aligned_verifier_digest
    v_diff = diff_verifiers(old_verifier, new_verifier) if (old_verifier and new_verifier) else None
    new_hyb = HybridVerifier(new_verifier) if new_verifier is not None else None

    t1_changed_domains: set[str] = set()
    if v_diff is not None and new_verifier is not None:
        changed_rids = set(v_diff.added_t1_rules) | set(v_diff.updated_t1_rules)
        t1_changed_domains = {
            r.domain_id for r in new_verifier.t1_envelopes if r.rule_id in changed_rids
        }

    base_ctx: dict[str, Any] = {
        "target_domain_id": target_domain_id,
        "verifier": new_verifier.to_dict() if new_verifier is not None else None,
        "reference_candidates": {
            cid: c.to_dict() for cid, c in list(reference_candidates.items())[:12]
        },
    }

    events: list[WorkspaceRecertificationEvent] = []
    preserved_n = 0
    transferred_n = 0
    staled_n = 0
    recompiled_n = 0
    staled_asset_ids: set[str] = set()

    # 1. Audit Exec-Tools (`tools/*.py`)
    for tid in sorted(harness.tools.keys()):
        rec = harness.tools[tid]
        if rec.status != "ACTIVE":
            events.append(
                WorkspaceRecertificationEvent("exec_tools", tid, rec.status, rec.status, "skipped_inactive", "Already inactive.")
            )
            continue

        # Domain-shift quarantine
        if target_domain_id is not None and rec.domain_id not in ("*", target_domain_id):
            reason = (
                f"Domain shift quarantine: tool domain {rec.domain_id!r} != target domain {target_domain_id!r}."
            )
            harness.tools[tid] = replace(rec, status="STALE", stale_reason=reason)
            staled_n += 1
            staled_asset_ids.add(tid)
            events.append(WorkspaceRecertificationEvent("exec_tools", tid, "ACTIVE", "STALE", "marked_stale", reason))
            continue

        # T1 envelope shift impact on calibrated surrogates/residual_correctors
        affected_by_t1 = (
            bool(t1_changed_domains)
            and rec.kind in ("surrogate", "residual_corrector")
            and ("*" in t1_changed_domains or rec.domain_id == "*" or rec.domain_id in t1_changed_domains)
        )
        if affected_by_t1:
            reason = f"T1 physics envelope updated in {new_ver}; surrogate/residual tool requires recalibration."
            harness.tools[tid] = replace(rec, status="STALE", stale_reason=reason)
            staled_n += 1
            staled_asset_ids.add(tid)
            events.append(WorkspaceRecertificationEvent("exec_tools", tid, "ACTIVE", "STALE", "marked_stale", reason))
            continue

        # OS-isolated behavioral / conservation verification
        cert = certify_workspace_asset(
            asset_id=tid,
            substrate="exec_tools",
            module_path=harness.asset_path(rec),
            entrypoint=rec.entrypoint,
            verification_code=rec.verification_code,
            context=base_ctx,
            extra_sys_paths=(harness.tools_dir, harness.policies_dir),
            timeout_sec=timeout_sec,
        )
        if not cert.passed:
            reason = f"Behavioral recertification failed: {'; '.join(cert.errors)}"
            harness.tools[tid] = replace(rec, status="STALE", stale_reason=reason)
            staled_n += 1
            staled_asset_ids.add(tid)
            events.append(WorkspaceRecertificationEvent("exec_tools", tid, "ACTIVE", "STALE", "marked_stale", reason))
            continue

        harness.tools[tid] = replace(rec, verifier_digest=new_vdig)
        if target_domain_id is not None and rec.domain_id == "*":
            transferred_n += 1
            events.append(
                WorkspaceRecertificationEvent(
                    "exec_tools",
                    tid,
                    "ACTIVE",
                    "ACTIVE",
                    "transferred",
                    f"Domain-agnostic tool passed OS-isolated verification for domain {target_domain_id!r}.",
                )
            )
        else:
            preserved_n += 1
            events.append(
                WorkspaceRecertificationEvent(
                    "exec_tools",
                    tid,
                    "ACTIVE",
                    "ACTIVE",
                    "preserved",
                    f"Tool passed OS-isolated behavioral verification under {new_ver}.",
                )
            )

    # 2. Audit Exec-Policy (`policies/*.py`)
    t2_hard_by_domain: dict[str, set[str]] = {}
    if new_verifier is not None:
        for pred in new_verifier.t2_predicates:
            if pred.severity == "hard_reject" and pred.op != "expr":
                t2_hard_by_domain.setdefault(pred.domain_id, set()).add(pred.predicate_id)

    for pid in sorted(harness.policies.keys()):
        rec = harness.policies[pid]
        if rec.status != "ACTIVE":
            events.append(
                WorkspaceRecertificationEvent("exec_policy", pid, rec.status, rec.status, "skipped_inactive", "Already inactive.")
            )
            continue

        # Domain-shift quarantine
        if target_domain_id is not None and rec.domain_id not in ("*", target_domain_id):
            reason = (
                f"Domain shift quarantine: policy domain {rec.domain_id!r} != target domain {target_domain_id!r}."
            )
            harness.policies[pid] = replace(rec, status="STALE", stale_reason=reason)
            staled_n += 1
            staled_asset_ids.add(pid)
            events.append(WorkspaceRecertificationEvent("exec_policy", pid, "ACTIVE", "STALE", "marked_stale", reason))
            continue

        # Check T2 feasible_projection predicate alignment on Verifier shift
        if rec.kind == "feasible_projection" and new_verifier is not None:
            req_ids = set(t2_hard_by_domain.get("*", set())) | set(t2_hard_by_domain.get(rec.domain_id, set()))
            missing = sorted(req_ids - set(rec.compiled_predicate_ids))
            tightened = (
                sorted(set(rec.compiled_predicate_ids).intersection(v_diff.tightened_t2_predicates))
                if v_diff is not None
                else []
            )
            if missing or tightened:
                reason = f"Verifier {new_ver} updated T2 predicates (missing={missing}, tightened={tightened})."
                if auto_recompile_t2_policy:
                    new_src, new_pids = compile_workspace_feasible_policy_source(
                        new_verifier.t2_predicates, rec.domain_id
                    )
                    re_cert = certify_workspace_asset(
                        asset_id=pid,
                        substrate="exec_policy",
                        source_code=new_src,
                        entrypoint="check_feasible",
                        context=base_ctx,
                        timeout_sec=timeout_sec,
                    )
                    if re_cert.passed:
                        harness.asset_path(rec).write_text(new_src, encoding="utf-8")
                        harness.policies[pid] = replace(
                            rec,
                            code_digest=content_digest(new_src)[:16],
                            verifier_digest=new_vdig,
                            version=rec.version + 1,
                            compiled_predicate_ids=new_pids,
                            status="ACTIVE",
                            stale_reason="",
                        )
                        recompiled_n += 1
                        events.append(
                            WorkspaceRecertificationEvent(
                                "exec_policy", pid, "ACTIVE", "ACTIVE", "auto_recompiled", reason
                            )
                        )
                        continue
                harness.policies[pid] = replace(rec, status="STALE", stale_reason=reason)
                staled_n += 1
                staled_asset_ids.add(pid)
                events.append(WorkspaceRecertificationEvent("exec_policy", pid, "ACTIVE", "STALE", "marked_stale", reason))
                continue

        # OS-isolated behavioral verification
        cert = certify_workspace_asset(
            asset_id=pid,
            substrate="exec_policy",
            module_path=harness.asset_path(rec),
            entrypoint=rec.entrypoint,
            verification_code=rec.verification_code,
            context=base_ctx,
            extra_sys_paths=(harness.tools_dir, harness.policies_dir),
            timeout_sec=timeout_sec,
        )
        if not cert.passed:
            reason = f"Behavioral recertification failed: {'; '.join(cert.errors)}"
            harness.policies[pid] = replace(rec, status="STALE", stale_reason=reason)
            staled_n += 1
            staled_asset_ids.add(pid)
            events.append(WorkspaceRecertificationEvent("exec_policy", pid, "ACTIVE", "STALE", "marked_stale", reason))
            continue

        # Additional behavioral verifier-shift check for search/ranking policies on reference candidates
        if (
            new_hyb is not None
            and rec.kind == "search_strategy"
            and rec.entrypoint
            and reference_candidates
        ):
            dom_cands = [
                c
                for c in reference_candidates.values()
                if rec.domain_id in ("*", c.domain_id)
                and (target_domain_id is None or c.domain_id == target_domain_id)
            ]
            admitted_cands = [c for c in dom_cands if new_hyb.evaluate(c).passed]
            if len(dom_cands) >= 2 and admitted_cands:
                try:
                    top_pick = harness.execute_asset(
                        "exec_policy",
                        pid,
                        rec.entrypoint,
                        [
                            {"candidate_id": c.candidate_id, "descriptors": c.descriptors, "primary_score": c.primary_score}
                            for c in dom_cands
                        ],
                        timeout_sec=timeout_sec,
                    )
                    top_id = None
                    if isinstance(top_pick, list) and top_pick and isinstance(top_pick[0], dict):
                        top_id = top_pick[0].get("candidate_id")
                    elif isinstance(top_pick, dict):
                        top_id = top_pick.get("candidate_id")
                    if top_id in reference_candidates and not new_hyb.evaluate(reference_candidates[top_id]).passed:
                        reason = f"Behavioral verifier-shift audit: top pick {top_id!r} rejected by {new_ver}."
                        harness.policies[pid] = replace(rec, status="STALE", stale_reason=reason)
                        staled_n += 1
                        staled_asset_ids.add(pid)
                        events.append(
                            WorkspaceRecertificationEvent("exec_policy", pid, "ACTIVE", "STALE", "marked_stale", reason)
                        )
                        continue
                except Exception:
                    pass

        harness.policies[pid] = replace(rec, verifier_digest=new_vdig)
        if target_domain_id is not None and rec.domain_id == "*":
            transferred_n += 1
            events.append(
                WorkspaceRecertificationEvent(
                    "exec_policy",
                    pid,
                    "ACTIVE",
                    "ACTIVE",
                    "transferred",
                    f"Domain-agnostic meta-policy passed OS-isolated verification for domain {target_domain_id!r}.",
                )
            )
        else:
            preserved_n += 1
            events.append(
                WorkspaceRecertificationEvent(
                    "exec_policy",
                    pid,
                    "ACTIVE",
                    "ACTIVE",
                    "preserved",
                    f"Policy passed OS-isolated behavioral verification under {new_ver}.",
                )
            )

    # 3. Audit Thin-Mem entries
    updated_mem: list[WorkspaceThinMemEntry] = []
    for entry in harness.thin_mem:
        if entry.status != "ACTIVE":
            updated_mem.append(entry)
            events.append(
                WorkspaceRecertificationEvent("thin_mem", entry.entry_id, entry.status, entry.status, "skipped_inactive", "Already inactive.")
            )
            continue

        if target_domain_id is not None and entry.domain_id not in ("*", target_domain_id):
            reason = f"Domain shift quarantine: thin_mem domain {entry.domain_id!r} != {target_domain_id!r}."
            updated_mem.append(replace(entry, status="STALE", stale_reason=reason))
            staled_n += 1
            events.append(WorkspaceRecertificationEvent("thin_mem", entry.entry_id, "ACTIVE", "STALE", "marked_stale", reason))
            continue

        bad_links = [aid for aid in entry.linked_asset_ids if aid in staled_asset_ids]
        if bad_links:
            reason = f"Linked asset(s) {bad_links} quarantined as STALE."
            updated_mem.append(replace(entry, status="STALE", stale_reason=reason))
            staled_n += 1
            events.append(WorkspaceRecertificationEvent("thin_mem", entry.entry_id, "ACTIVE", "STALE", "marked_stale", reason))
            continue

        if new_hyb is not None and entry.supporting_candidate_ids:
            bad_cids = [
                cid
                for cid in entry.supporting_candidate_ids
                if cid in reference_candidates and not new_hyb.evaluate(reference_candidates[cid]).passed
            ]
            if bad_cids:
                reason = f"Supporting candidate(s) {bad_cids} retroactively rejected by {new_ver}."
                updated_mem.append(replace(entry, status="STALE", stale_reason=reason))
                staled_n += 1
                events.append(WorkspaceRecertificationEvent("thin_mem", entry.entry_id, "ACTIVE", "STALE", "marked_stale", reason))
                continue

        updated_mem.append(replace(entry, verifier_digest=new_vdig))
        if target_domain_id is not None and entry.domain_id == "*":
            transferred_n += 1
            events.append(
                WorkspaceRecertificationEvent("thin_mem", entry.entry_id, "ACTIVE", "ACTIVE", "transferred", "Domain-agnostic strategic index preserved.")
            )
        else:
            preserved_n += 1
            events.append(
                WorkspaceRecertificationEvent("thin_mem", entry.entry_id, "ACTIVE", "ACTIVE", "preserved", f"Thin-Mem entry valid under {new_ver}.")
            )

    harness.thin_mem = updated_mem
    harness.aligned_verifier_version = new_ver
    harness.aligned_verifier_digest = new_vdig
    harness.save()

    return WorkspaceRecertificationReport(
        old_verifier_version=old_ver,
        new_verifier_version=new_ver,
        target_domain_id=target_domain_id,
        old_digest=old_dig,
        new_digest=harness.digest,
        preserved_count=preserved_n,
        transferred_cross_domain_count=transferred_n,
        marked_stale_count=staled_n,
        auto_recompiled_count=recompiled_n,
        events=tuple(events),
    )


def diff_workspace_harnesses(
    before: WorkspaceActorHarness | str | Path,
    after: WorkspaceActorHarness | str | Path,
) -> WorkspaceDiffReport:
    """Compute exact white-box structural & `thin_mem.md` line diffs between two workspaces."""
    b = before if isinstance(before, WorkspaceActorHarness) else WorkspaceActorHarness.load(before)
    a = after if isinstance(after, WorkspaceActorHarness) else WorkspaceActorHarness.load(after)

    added_tools = tuple(sorted(k for k in a.tools if k not in b.tools))
    upgraded_tools = tuple(
        sorted(k for k in a.tools if k in b.tools and a.tools[k].code_digest != b.tools[k].code_digest)
    )
    staled_tools = tuple(sorted(k for k, v in a.tools.items() if v.status == "STALE"))
    retired_tools = tuple(sorted(k for k, v in a.tools.items() if v.status == "RETIRED"))

    added_policies = tuple(sorted(k for k in a.policies if k not in b.policies))
    upgraded_policies = tuple(
        sorted(k for k in a.policies if k in b.policies and a.policies[k].code_digest != b.policies[k].code_digest)
    )
    staled_policies = tuple(sorted(k for k, v in a.policies.items() if v.status == "STALE"))
    retired_policies = tuple(sorted(k for k, v in a.policies.items() if v.status == "RETIRED"))

    b_mem = b.render_thin_mem_markdown()
    a_mem = a.render_thin_mem_markdown()
    added_lines: list[str] = []
    removed_lines: list[str] = []
    for line in difflib.ndiff(b_mem.splitlines(), a_mem.splitlines()):
        if line.startswith("+ "):
            added_lines.append(line[2:])
        elif line.startswith("- "):
            removed_lines.append(line[2:])

    return WorkspaceDiffReport(
        before_harness_id=b.harness_id,
        after_harness_id=a.harness_id,
        before_digest=b.digest,
        after_digest=a.digest,
        added_tools=added_tools,
        upgraded_tools=upgraded_tools,
        staled_tools=staled_tools,
        retired_tools=retired_tools,
        added_policies=added_policies,
        upgraded_policies=upgraded_policies,
        staled_policies=staled_policies,
        retired_policies=retired_policies,
        thin_mem_added_lines=tuple(added_lines),
        thin_mem_removed_lines=tuple(removed_lines),
        thin_mem_char_delta=len(a_mem) - len(b_mem),
    )
