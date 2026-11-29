"""Domain-agnostic Self-Forged Tool Metrology & Qualification Engine (Zone C).

Upgraded v0.4 -> v0.6:
- Content-addressed immutable materialization of SQLite `source_code` into read-only (`0444`)
  `.tool_cache/<safe_tool_digest>.py` with SHA-256 verification before every launch; never
  executes mutable on-disk `entrypoint_path` (kills TOCTOU tampering and enables cross-task reuse).
- All AI-forged code executes inside hermetic, privilege-stripped persistent worker subprocesses
  (`sandbox.ToolWorkerPool`) keyed strictly by `(tool_digest, callable_name, grad_callable_name)`.
- Zone-C calibration sovereignty: secret-salted deterministic Tier 0 & Tier 1 seed derivation,
  floor `n_cal` & ceiling `max_allowed_error` enforcement, required non-empty `validity_envelope`
  keys, multi-metric calibration over primary + all shared secondary metrics, reference
  `postflight_faults` guarding, budget guard enforcement, rollback enforcement, and live
  `REVOKED_OUT_OF_ENVELOPE` revocation support.
- v0.6 Incremental Delta-Envelope Calibration (`expand_envelope` & `qualify_tool(..., incremental=True)`):
  eliminates envelope lock-in by calibrating strictly on the newly expanded delta strip
  (`new_envelope \\ old_envelope`) with `n_delta >= 2` floor while preserving parent certs intact.
- v0.6 Full-Spectrum `ToolKind` Metrology Dispatch:
  - `FORWARD_SOLVER` / `DIFFERENTIABLE_SOLVER`: domain Tier 0 axioms/limits/FD-grad + Tier 1.
  - `SURROGATE`: Tier 0 determinism/finiteness/sensitivity/uncertainty checks + Tier 1
    held-out calibration with Axis-C empirical 95% uncertainty coverage gating.
  - `OPTIMIZER` / `COMPILER`: Tier 0 determinism + 100% hard-feasibility preservation +
    envelope compliance + Tier 1 non-regression & Reference Oracle postflight verification.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from metron.core.digest import canonical_json, content_digest, sha256_bytes
from metron.core.journal import JournalStore
from metron.core.sandbox import ToolExecutionError, ToolWorkerPool
from metron.core.spi import DomainPack
from metron.core.types import (
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    AssessmentRole,
    CanonicalCandidate,
    Consequence,
    CostVector,
    EvidenceSource,
    Exactness,
    Fault,
    GenerationStamp,
    OracleEvaluation,
    QualificationCertificate,
    QualificationStatus,
    Spec,
    ToolKind,
    ToolRecord,
)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _safe_mean(vals: list[float]) -> tuple[float | None, bool]:
    """Return `(mean, finite_ok)` without allowing non-finite overflow into certificates."""
    if not vals:
        return 0.0, True
    total = 0.0
    for v in vals:
        if not math.isfinite(v):
            return None, False
        total += v
        if not math.isfinite(total):
            return None, False
    out = total / len(vals)
    if not math.isfinite(out):
        return None, False
    return out, True


def _safe_mean_sq(vals: list[float]) -> tuple[float | None, bool]:
    """Return `(mean(v**2), finite_ok)` guarding against float64 squaring overflow."""
    if not vals:
        return 0.0, True
    total = 0.0
    for v in vals:
        if not math.isfinite(v) or abs(v) > 1e150:
            return None, False
        sq = v * v
        if not math.isfinite(sq):
            return None, False
        total += sq
        if not math.isfinite(total):
            return None, False
    out = total / len(vals)
    if not math.isfinite(out):
        return None, False
    return out, True


def _is_bounds_pair_candidate(bounds: Any) -> bool:
    return isinstance(bounds, (list, tuple)) and len(bounds) == 2


def _validate_bounds_pair(key: str, bounds: Any) -> None:
    if (
        not isinstance(bounds, (list, tuple))
        or len(bounds) != 2
        or not _is_finite_number(bounds[0])
        or not _is_finite_number(bounds[1])
    ):
        raise ValueError(
            f"validity_envelope['{key}'] must be a finite numeric [lo, hi] pair, got {bounds!r}."
        )
    lo, hi = float(bounds[0]), float(bounds[1])
    if lo > hi:
        raise ValueError(
            f"validity_envelope['{key}'] must satisfy lo <= hi, got [{lo}, {hi}]."
        )


def _validate_envelope_superset(
    old_env: dict[str, Any],
    new_env: dict[str, Any],
    required_keys: tuple[str, ...] = (),
) -> list[str]:
    """Validate that `new_env` is a strict superset of `old_env` (no shrinkage, >= 1 expanded bound)."""
    if not isinstance(old_env, dict) or not old_env:
        raise ValueError("old_validity_envelope must be a non-empty dict.")
    if not isinstance(new_env, dict) or not new_env:
        raise ValueError("new_validity_envelope must be a non-empty dict.")

    for key in required_keys:
        if key not in old_env:
            raise ValueError(f"old_validity_envelope is missing required key '{key}'.")
        if key not in new_env:
            raise ValueError(f"new_validity_envelope is missing required key '{key}'.")
        _validate_bounds_pair(key, old_env[key])
        _validate_bounds_pair(key, new_env[key])

    old_numeric_keys: set[str] = set()
    for key, bounds in old_env.items():
        if key in required_keys or _is_bounds_pair_candidate(bounds):
            _validate_bounds_pair(key, bounds)
            old_numeric_keys.add(key)

    new_numeric_keys: set[str] = set()
    for key, bounds in new_env.items():
        if key in required_keys or _is_bounds_pair_candidate(bounds):
            _validate_bounds_pair(key, bounds)
            new_numeric_keys.add(key)

    missing_in_new = sorted(old_numeric_keys - new_numeric_keys)
    if missing_in_new:
        raise ValueError(
            f"new_validity_envelope is missing bound keys present in parent envelope: {missing_in_new}."
        )
    extra_in_new = sorted(new_numeric_keys - old_numeric_keys)
    if extra_in_new:
        raise ValueError(
            f"new_validity_envelope introduces new restricting bound keys not in parent envelope: {extra_in_new}."
        )

    expanded_keys: list[str] = []
    for key in sorted(old_numeric_keys):
        old_lo, old_hi = float(old_env[key][0]), float(old_env[key][1])
        new_lo, new_hi = float(new_env[key][0]), float(new_env[key][1])
        if new_lo > old_lo or new_hi < old_hi:
            raise ValueError(
                f"Envelope shrinkage is not allowed on key '{key}': "
                f"old=[{old_lo}, {old_hi}], new=[{new_lo}, {new_hi}]."
            )
        if new_lo < old_lo or new_hi > old_hi:
            expanded_keys.append(key)

    if not expanded_keys:
        raise ValueError(
            "new_validity_envelope must strictly expand at least one bound of parent validity_envelope."
        )
    return expanded_keys


def _extract_uncertainty(
    tool_out: dict[str, Any], primary_key: str | None
) -> tuple[str | None, Any]:
    """Return `(key, value)` for the highest-priority uncertainty field if present in `tool_out`."""
    candidates: list[str] = []
    if primary_key:
        candidates.append(f"{primary_key}_std")
    candidates.extend(("pred_std", "uncertainty", "std"))
    for key in candidates:
        if key in tool_out:
            return key, tool_out[key]
    return None, None


def _extract_emitted_candidate(tool_out: Any) -> dict[str, Any]:
    """Extract canonicalizable candidate dict from OPTIMIZER/COMPILER output."""
    if not isinstance(tool_out, dict):
        raise ValueError(
            f"Optimizer/compiler tool must return a dict, got {type(tool_out).__name__}."
        )
    if "candidate" in tool_out:
        cand = tool_out["candidate"]
        if not isinstance(cand, dict):
            raise ValueError(
                f"Optimizer/compiler output['candidate'] must be a dict, got {type(cand).__name__}."
            )
        return cand
    return tool_out


class QualificationEngine:
    """Zone C metrology engine qualifying and invoking AI-forged tools in hermetic workers."""

    def __init__(
        self,
        journal: JournalStore,
        domain_pack: DomainPack,
        tool_timeout_sec: float = 10.0,
    ) -> None:
        self.journal = journal
        self.pack = domain_pack
        self.zone_c_digest = domain_pack.compute_zone_c_digest()
        self.tool_timeout_sec = float(tool_timeout_sec)
        self._pool = ToolWorkerPool()
        self._temp_cache_dir: tempfile.TemporaryDirectory[str] | None = None

    def close(self) -> None:
        self._pool.close_all()
        if self._temp_cache_dir is not None:
            self._temp_cache_dir.cleanup()
            self._temp_cache_dir = None

    def _tool_cache_dir(self) -> Path:
        db_path = getattr(self.journal, "db_path", None)
        if db_path is None or str(db_path) == ":memory:":
            if self._temp_cache_dir is None:
                self._temp_cache_dir = tempfile.TemporaryDirectory(prefix="metron_tool_cache_")
            return Path(self._temp_cache_dir.name).resolve()
        cache_dir = Path(db_path).resolve().parent / ".tool_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    def materialized_tool_path(self, tool_digest: str) -> Path:
        """Materialize immutable SQLite `source_code` to a verified read-only (`0444`) file."""
        _tool, source_code = self.journal.get_tool(tool_digest)
        source_bytes = source_code.encode("utf-8")
        expected_sha256 = sha256_bytes(source_bytes)
        safe_digest = re.sub(r"[^A-Za-z0-9_.-]", "_", tool_digest)
        cache_dir = self._tool_cache_dir()
        target = cache_dir / f"{safe_digest}.py"

        if target.is_file():
            try:
                existing_bytes = target.read_bytes()
                if sha256_bytes(existing_bytes) == expected_sha256:
                    if (target.stat().st_mode & 0o222) != 0:
                        os.chmod(target, 0o444)
                    return target.resolve()
            except OSError:
                pass

        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=str(cache_dir), prefix=f".{safe_digest}.", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(tmp_fd, "wb") as fh:
                fh.write(source_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp_path, 0o444)
            try:
                os.replace(tmp_path, target)
            except PermissionError:
                if target.exists():
                    os.chmod(target, 0o600)
                os.replace(tmp_path, target)
                os.chmod(target, 0o444)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return target.resolve()

    def _validate_validity_envelope(self, validity_envelope: dict[str, Any]) -> None:
        if not isinstance(validity_envelope, dict) or len(validity_envelope) == 0:
            raise ValueError(
                "validity_envelope must be a non-empty dict of {descriptor_key: [lo, hi]} bounds."
            )
        required_keys = tuple(self.pack.required_envelope_keys())
        missing = [k for k in required_keys if k not in validity_envelope]
        if missing:
            raise ValueError(
                f"validity_envelope for DomainPack '{self.pack.pack_id}' is missing required "
                f"keys {missing} (required: {list(required_keys)})."
            )
        for key in required_keys:
            _validate_bounds_pair(key, validity_envelope[key])
        for key, bounds in validity_envelope.items():
            if key in required_keys:
                continue
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                _validate_bounds_pair(key, bounds)

    def _check_envelope_strict(
        self, descriptors: dict[str, Any], validity_envelope: dict[str, Any]
    ) -> tuple[bool, tuple[str, ...]]:
        """Zone-C strict envelope check rejecting missing or non-finite (NaN/Inf) descriptors."""
        violations: list[str] = []
        for key, bounds in validity_envelope.items():
            if not _is_bounds_pair_candidate(bounds):
                continue
            val = descriptors.get(key)
            if val is None:
                violations.append(f"missing_descriptor:{key}")
            elif not _is_finite_number(val):
                violations.append(f"non_finite_descriptor:{key}={val!r}")
            else:
                lo, hi = float(bounds[0]), float(bounds[1])
                fv = float(val)
                if fv < lo - 1e-12 or fv > hi + 1e-12:
                    violations.append(f"{key}={fv:.6g}_outside_[{lo:.6g},{hi:.6g}]")
        pack_chk = self.pack.check_envelope(descriptors, validity_envelope)
        for v in pack_chk.violations:
            if v not in violations:
                violations.append(v)
        return (len(violations) == 0 and pack_chk.in_envelope), tuple(violations)

    def register_tool(
        self,
        *,
        name: str,
        version: str,
        kind: ToolKind,
        entrypoint_path: str | Path,
        callable_name: str,
        validity_envelope: dict[str, Any],
        generation: GenerationStamp,
        description: str = "",
        parent_tool_digest: str | None = None,
    ) -> ToolRecord:
        self._validate_validity_envelope(validity_envelope)

        path = Path(entrypoint_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Tool source file missing: {path}")
        source_bytes = path.read_bytes()
        source_code = source_bytes.decode("utf-8")

        tool_digest = content_digest(
            {
                "name": name,
                "version": version,
                "domain_pack_id": self.pack.pack_id,
                "kind": kind.value,
                "callable_name": callable_name,
                "validity_envelope": validity_envelope,
                "source_sha256": sha256_bytes(source_bytes),
            },
            prefix="tool",
        )
        record = ToolRecord(
            tool_digest=tool_digest,
            name=name,
            version=version,
            domain_pack_id=self.pack.pack_id,
            kind=kind,
            entrypoint_path=str(path),
            callable_name=callable_name,
            validity_envelope=validity_envelope,
            generation=generation,
            description=description,
            parent_tool_digest=parent_tool_digest,
        )
        self.journal.put_tool(record, source_code=source_code)
        return record

    def _sandboxed_callables(
        self, tool: ToolRecord, grad_callable_name: str | None = None
    ) -> tuple[Any, Any | None]:
        mat_path = self.materialized_tool_path(tool.tool_digest)
        timeout = self.tool_timeout_sec
        worker = self._pool.get_worker(
            mat_path,
            tool.callable_name,
            grad_callable_name,
            tool_digest=tool.tool_digest,
            timeout_sec=timeout,
        )

        def _call(payload: dict[str, Any], objectives: dict[str, Any]) -> Any:
            return worker.call(payload, objectives, mode="call", timeout_sec=timeout)

        grad_fn = None
        if worker.has_grad:

            def _grad(payload: dict[str, Any], objectives: dict[str, Any]) -> Any:
                return worker.call(payload, objectives, mode="grad", timeout_sec=timeout)

            grad_fn = _grad

        return _call, grad_fn

    def _derive_zone_c_seed(
        self, tool: ToolRecord, spec: Spec, *, purpose: str = "tier1"
    ) -> int:
        get_salt = getattr(
            self.journal,
            "get_or_create_zone_c_salt",
            lambda: f"fallback:{self.zone_c_digest}",
        )
        salt = str(get_salt())
        if purpose == "tier1":
            seed_material = (
                f"{salt}|{self.zone_c_digest}|{spec.spec_digest}|"
                f"{canonical_json(tool.validity_envelope)}"
            )
        else:
            seed_material = (
                f"{salt}|{self.zone_c_digest}|{spec.spec_digest}|"
                f"{tool.tool_digest}|{purpose}"
            )
        return int.from_bytes(
            hashlib.sha256(seed_material.encode("utf-8")).digest()[:4], "big"
        ) & 0x7FFFFFFF

    def _eval_reference_cached(
        self,
        cand: CanonicalCandidate,
        spec: Spec,
        budget_guard: Callable[[int], None] | None,
    ) -> tuple[dict[str, float], float, int, list[dict[str, Any]]]:
        """Evaluate candidate on Reference Oracle using content-addressed cache & budget_guard."""
        cache_key = content_digest(
            {
                "candidate_digest": cand.candidate_digest,
                "spec_digest": spec.spec_digest,
                "fidelity_tier": "reference",
                "zone_c_digest": self.zone_c_digest,
            },
            prefix="cache",
        )
        cached = self.journal.get_cached_eval(cache_key)
        if cached is not None:
            ref_metrics = {k: float(v) for k, v in cached["metrics"].items()}
            cached_sec = cached.get("compute_sec")
            sec = float(cached_sec) if _is_finite_number(cached_sec) else 0.0005
            ref_exact_faults = [
                {"code": f.get("code", ""), "message": f.get("message", "")}
                for f in cached.get("postflight_faults", [])
                if f.get("exactness") == Exactness.EXACT.value
            ]
            return ref_metrics, sec, 0, ref_exact_faults

        if budget_guard is not None:
            budget_guard(1)
        ref_eval = self.pack.evaluate_reference(cand, spec, fidelity_tier="reference")
        calls = max(1, ref_eval.cost.oracle_calls)
        self.journal.put_cached_eval(
            cache_key,
            {
                "metrics": ref_eval.metrics,
                "compute_sec": float(ref_eval.cost.compute_sec),
                "postflight_faults": [
                    {
                        "code": f.code,
                        "stage": f.stage,
                        "exactness": f.exactness.value,
                        "consequence": f.consequence.value,
                        "message": f.message,
                        "evidence": f.evidence,
                    }
                    for f in ref_eval.postflight_faults
                ],
            },
        )
        ref_exact_faults = [
            {"code": f.code, "message": f.message}
            for f in ref_eval.postflight_faults
            if f.exactness == Exactness.EXACT
        ]
        return ref_eval.metrics, float(ref_eval.cost.compute_sec), calls, ref_exact_faults

    def _run_surrogate_tier0(
        self,
        *,
        fn: Callable[[dict[str, Any], dict[str, Any]], Any],
        tool: ToolRecord,
        spec: Spec,
        tier0_seed: int,
    ) -> tuple[bool, dict[str, dict[str, Any]], list[Fault], float]:
        """Tier 0 metrology for ToolKind.SURROGATE: determinism, finiteness, sensitivity, uncertainty."""
        t0 = time.perf_counter()
        checks: dict[str, dict[str, Any]] = {}
        faults: list[Fault] = []

        t0_cands = self.pack.sample_calibration_candidates(
            tool.validity_envelope, spec, n_points=3, seed=tier0_seed
        )
        if not t0_cands:
            raise ValueError("DomainPack returned zero candidates for SURROGATE Tier 0.")

        primary_key = spec.objectives.get("primary", {}).get("name")
        outputs: list[dict[str, Any]] = []
        primary_vals: list[float] = []

        # Invoke twice on first candidate to verify strict determinism (max_diff <= 1e-12).
        out0_a = fn(t0_cands[0].canonical_payload, spec.objectives)
        out0_b = fn(t0_cands[0].canonical_payload, spec.objectives)
        if not isinstance(out0_a, dict) or not isinstance(out0_b, dict):
            checks["surrogate_determinism"] = {
                "passed": False,
                "error": f"Non-dict surrogate output: {type(out0_a).__name__}, {type(out0_b).__name__}",
            }
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0_surrogate",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message="SURROGATE tool returned non-dict output during Tier 0.",
                )
            )
            return False, checks, faults, time.perf_counter() - t0

        det_diffs: dict[str, float] = {}
        det_ok = True
        numeric_keys_a = {
            k for k, v in out0_a.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        numeric_keys_b = {
            k for k, v in out0_b.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if numeric_keys_a != numeric_keys_b:
            det_ok = False
        for k in sorted(numeric_keys_a & numeric_keys_b):
            va, vb = float(out0_a[k]), float(out0_b[k])
            if not (math.isfinite(va) and math.isfinite(vb)):
                det_ok = False
                det_diffs[k] = float("inf")
            else:
                diff = abs(va - vb)
                det_diffs[k] = diff
                if diff > 1e-12:
                    det_ok = False
        max_det_diff = max(det_diffs.values()) if det_diffs else 0.0
        checks["surrogate_determinism"] = {
            "passed": det_ok,
            "max_diff": max_det_diff if math.isfinite(max_det_diff) else None,
            "tol": 1e-12,
        }
        if not det_ok:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0_surrogate",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"SURROGATE tool failed Tier 0 determinism check (max_diff={max_det_diff:.3e} > 1e-12).",
                    evidence=checks["surrogate_determinism"],
                )
            )

        outputs.append(out0_a)
        for cand in t0_cands[1:]:
            out_i = fn(cand.canonical_payload, spec.objectives)
            if not isinstance(out_i, dict):
                checks["surrogate_finite_outputs"] = {
                    "passed": False,
                    "error": f"Non-dict surrogate output: {type(out_i).__name__}",
                }
                faults.append(
                    Fault(
                        code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                        stage="tier0_surrogate",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SIZE,
                        message="SURROGATE tool returned non-dict output during Tier 0.",
                    )
                )
                return False, checks, faults, time.perf_counter() - t0
            outputs.append(out_i)

        # Verify finite numeric primary metric across all k candidates.
        finite_ok = True
        finite_errors: list[str] = []
        eff_primary = primary_key
        if eff_primary is None and outputs:
            for k, v in outputs[0].items():
                if _is_finite_number(v):
                    eff_primary = k
                    break
        for idx, out_i in enumerate(outputs):
            if eff_primary is None or eff_primary not in out_i:
                finite_ok = False
                finite_errors.append(f"candidate_{idx}:missing_primary:{eff_primary}")
            elif not _is_finite_number(out_i[eff_primary]):
                finite_ok = False
                finite_errors.append(f"candidate_{idx}:non_finite_primary:{out_i[eff_primary]!r}")
            else:
                primary_vals.append(float(out_i[eff_primary]))

        checks["surrogate_finite_outputs"] = {
            "passed": finite_ok,
            "primary_key": eff_primary,
            "n_checked": len(outputs),
            "errors": finite_errors,
        }
        if not finite_ok:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0_surrogate",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"SURROGATE failed Tier 0 finite primary output check: {finite_errors}",
                    evidence=checks["surrogate_finite_outputs"],
                )
            )

        # Verify non-constant output sensitivity across distinct interior inputs.
        n_distinct_inputs = len({c.candidate_digest for c in t0_cands})
        if finite_ok and len(primary_vals) >= 2 and n_distinct_inputs >= 2:
            mean_v = sum(primary_vals) / len(primary_vals)
            pred_std = math.sqrt(
                sum((v - mean_v) ** 2 for v in primary_vals) / len(primary_vals)
            )
            sens_ok = pred_std > 0.0 and (max(primary_vals) - min(primary_vals) > 0.0)
        elif not finite_ok:
            pred_std = 0.0
            sens_ok = False
        else:
            pred_std = 0.0
            sens_ok = True

        checks["surrogate_output_sensitivity"] = {
            "passed": sens_ok,
            "n_distinct_inputs": n_distinct_inputs,
            "output_std": pred_std,
        }
        if not sens_ok and finite_ok:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0_surrogate",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"SURROGATE produced constant output (std={pred_std:.3e}) across "
                        f"{n_distinct_inputs} distinct interior candidates."
                    ),
                    evidence=checks["surrogate_output_sensitivity"],
                )
            )

        # Verify optional uncertainty output is finite and >= 0.0 whenever returned.
        unc_ok = True
        unc_errors: list[str] = []
        unc_keys_seen: list[str] = []
        for idx, out_i in enumerate(outputs):
            ukey, uval = _extract_uncertainty(out_i, eff_primary)
            if ukey is None:
                continue
            unc_keys_seen.append(ukey)
            if not _is_finite_number(uval) or float(uval) < 0.0:
                unc_ok = False
                unc_errors.append(f"candidate_{idx}:{ukey}={uval!r}")
        checks["surrogate_uncertainty_valid"] = {
            "passed": unc_ok,
            "uncertainty_keys": sorted(set(unc_keys_seen)),
            "errors": unc_errors,
        }
        if not unc_ok:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0_surrogate",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"SURROGATE emitted invalid (negative or non-finite) uncertainty: {unc_errors}",
                    evidence=checks["surrogate_uncertainty_valid"],
                )
            )

        elapsed = time.perf_counter() - t0
        return len(faults) == 0, checks, faults, elapsed

    def _run_optimizer_tier0(
        self,
        *,
        fn: Callable[[dict[str, Any], dict[str, Any]], Any],
        tool: ToolRecord,
        spec: Spec,
        tier0_seed: int,
    ) -> tuple[bool, dict[str, dict[str, Any]], list[Fault], float]:
        """Tier 0 metrology for ToolKind.OPTIMIZER / ToolKind.COMPILER:
        1. Determinism on seed 0 (`candidate_digest` identical across two runs).
        2. 100% hard-feasibility preservation (`canonicalize` + `check_hard_feasibility` == 0 EXACT faults).
        3. 100% envelope compliance (`check_envelope(emitted.descriptors, tool.validity_envelope).in_envelope`).
        """
        t0 = time.perf_counter()
        checks: dict[str, dict[str, Any]] = {}
        faults: list[Fault] = []

        seed_cands = self.pack.sample_calibration_candidates(
            tool.validity_envelope, spec, n_points=3, seed=tier0_seed
        )
        if not seed_cands:
            raise ValueError(f"DomainPack returned zero seed candidates for {tool.kind.value} Tier 0.")

        # 1. Determinism check on seed 0
        raw0_a = _extract_emitted_candidate(fn(seed_cands[0].canonical_payload, spec.objectives))
        raw0_b = _extract_emitted_candidate(fn(seed_cands[0].canonical_payload, spec.objectives))
        emitted0_a = self.pack.canonicalize(raw0_a, spec)
        emitted0_b = self.pack.canonicalize(raw0_b, spec)
        det_ok = emitted0_a.candidate_digest == emitted0_b.candidate_digest
        checks["determinism"] = {
            "passed": det_ok,
            "digest_run1": emitted0_a.candidate_digest,
            "digest_run2": emitted0_b.candidate_digest,
        }
        if not det_ok:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage=f"tier0_{tool.kind.value}",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"{tool.kind.value} failed Tier 0 determinism: "
                        f"run1={emitted0_a.candidate_digest} != run2={emitted0_b.candidate_digest}."
                    ),
                    evidence=checks["determinism"],
                )
            )

        emitted_list: list[CanonicalCandidate] = [emitted0_a]
        for sc in seed_cands[1:]:
            raw_i = _extract_emitted_candidate(fn(sc.canonical_payload, spec.objectives))
            emitted_list.append(self.pack.canonicalize(raw_i, spec))

        # 2. 100% Hard-Feasibility Preservation
        feas_failures: list[dict[str, Any]] = []
        for idx, em in enumerate(emitted_list):
            hard_faults = list(em.feasibility_faults)
            extra_hard = self.pack.check_hard_feasibility(em, spec)
            seen_fm = {(f.code, f.message) for f in hard_faults}
            for ef in extra_hard:
                if (ef.code, ef.message) not in seen_fm:
                    hard_faults.append(ef)
                    seen_fm.add((ef.code, ef.message))
            exact_hard = [f for f in hard_faults if f.exactness == Exactness.EXACT]
            if exact_hard:
                feas_failures.append(
                    {
                        "seed_index": idx,
                        "emitted_digest": em.candidate_digest,
                        "faults": [{"code": f.code, "message": f.message} for f in exact_hard],
                    }
                )
        feas_ok = len(feas_failures) == 0
        checks["hard_feasibility_preservation"] = {
            "passed": feas_ok,
            "n_checked": len(emitted_list),
            "n_infeasible": len(feas_failures),
            "failures": feas_failures,
        }
        if not feas_ok:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage=f"tier0_{tool.kind.value}",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"{tool.kind.value} emitted infeasible candidate(s) with EXACT faults on "
                        f"{len(feas_failures)} of {len(emitted_list)} Tier 0 seeds."
                    ),
                    evidence=checks["hard_feasibility_preservation"],
                )
            )

        # 3. 100% Envelope Compliance (Zone-C strict: rejects NaN/Inf/missing numeric descriptors)
        env_failures: list[dict[str, Any]] = []
        for idx, em in enumerate(emitted_list):
            in_env, env_violations = self._check_envelope_strict(
                em.descriptors, tool.validity_envelope
            )
            if not in_env:
                env_failures.append(
                    {
                        "seed_index": idx,
                        "emitted_digest": em.candidate_digest,
                        "violations": list(env_violations),
                    }
                )
        env_ok = len(env_failures) == 0
        checks["envelope_compliance"] = {
            "passed": env_ok,
            "n_checked": len(emitted_list),
            "n_out_of_envelope": len(env_failures),
            "failures": env_failures,
        }
        if not env_ok:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage=f"tier0_{tool.kind.value}",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"{tool.kind.value} emitted out-of-envelope candidate(s) on "
                        f"{len(env_failures)} of {len(emitted_list)} Tier 0 seeds."
                    ),
                    evidence=checks["envelope_compliance"],
                )
            )

        elapsed = time.perf_counter() - t0
        return len(faults) == 0, checks, faults, elapsed

    def expand_envelope(
        self,
        *,
        parent_tool_digest: str,
        new_validity_envelope: dict[str, Any],
        spec: Spec,
        n_delta: int = 3,
        max_allowed_error: float = 0.05,
        grad_callable_name: str | None = None,
        budget_guard: Callable[[int], None] | None = None,
        allow_custom_seed: bool = False,
        seed: int = 20261126,
        generation: GenerationStamp | None = None,
        version: str | None = None,
    ) -> tuple[ToolRecord, QualificationCertificate]:
        """Expand a TIER1_CALIBRATED tool's validity_envelope via incremental delta-strip calibration.

        Registers a child ToolRecord using the parent's immutable SQLite `source_code`
        (works even if the original disk file was deleted) and calibrates ONLY on the
        newly expanded strip `new_validity_envelope \\ parent_cert.validity_envelope`.
        Parent tool and parent certificate remain completely intact regardless of outcome.
        """
        parent_tool, parent_source_code = self.journal.get_tool(parent_tool_digest)
        if parent_tool.domain_pack_id != self.pack.pack_id:
            raise ValueError(
                f"Parent tool '{parent_tool_digest}' belongs to DomainPack "
                f"'{parent_tool.domain_pack_id}', not '{self.pack.pack_id}'."
            )
        if getattr(self.journal, "is_tool_rolled_back", lambda _d: False)(parent_tool_digest):
            raise ValueError(
                f"Parent tool '{parent_tool.name}:{parent_tool.version}' ({parent_tool_digest}) "
                "has been rolled back and cannot have its envelope expanded."
            )
        parent_cert = self.journal.get_latest_certificate(
            parent_tool_digest, zone_c_digest=self.zone_c_digest
        )
        if parent_cert is None or parent_cert.status != QualificationStatus.TIER1_CALIBRATED:
            status_str = parent_cert.status.value if parent_cert is not None else "UNQUALIFIED"
            raise ValueError(
                f"Parent tool '{parent_tool_digest}' must have a TIER1_CALIBRATED certificate "
                f"under current zone_c_digest '{self.zone_c_digest}' (got '{status_str}')."
            )

        self._validate_validity_envelope(new_validity_envelope)
        _validate_envelope_superset(
            parent_cert.validity_envelope,
            new_validity_envelope,
            required_keys=tuple(self.pack.required_envelope_keys()),
        )

        # Pre-validate delta calibration policy before persisting child ToolRecord.
        effective_min_delta = max(
            2, int(spec.budget_limits.get("min_delta_calibration_points", 2))
        )
        effective_max_err_ceil = min(
            0.25,
            float(spec.budget_limits.get("max_calibration_error_ceiling", 0.25)),
        )
        if int(n_delta) < effective_min_delta:
            raise ValueError(
                f"Incremental delta calibration requires n_delta >= {effective_min_delta} "
                f"(got n_delta={n_delta})."
            )
        if (
            not _is_finite_number(max_allowed_error)
            or float(max_allowed_error) <= 0.0
            or float(max_allowed_error) > effective_max_err_ceil
        ):
            raise ValueError(
                f"Tier 1 max_allowed_error must satisfy 0 < max_allowed_error <= "
                f"{effective_max_err_ceil} (got max_allowed_error={max_allowed_error})."
            )
        if grad_callable_name is not None and parent_tool.kind != ToolKind.DIFFERENTIABLE_SOLVER:
            raise ValueError(
                f"grad_callable_name='{grad_callable_name}' was provided, but parent tool "
                f"has kind='{parent_tool.kind.value}'."
            )

        source_bytes = parent_source_code.encode("utf-8")
        source_sha256 = sha256_bytes(source_bytes)
        env_tag = content_digest(new_validity_envelope)[:8]
        child_version = version if version is not None else f"{parent_tool.version}+env-{env_tag}"
        child_digest = content_digest(
            {
                "name": parent_tool.name,
                "version": child_version,
                "domain_pack_id": self.pack.pack_id,
                "kind": parent_tool.kind.value,
                "callable_name": parent_tool.callable_name,
                "validity_envelope": new_validity_envelope,
                "source_sha256": source_sha256,
            },
            prefix="tool",
        )

        try:
            existing_child, existing_src = self.journal.get_tool(child_digest)
            if sha256_bytes(existing_src.encode("utf-8")) != source_sha256:
                raise ValueError(
                    f"Existing child tool '{child_digest}' source SHA-256 differs from parent."
                )
            child_record = existing_child
        except KeyError:
            child_gen = generation or GenerationStamp(
                generation_id=f"expand-{env_tag}",
                session_id=parent_tool.generation.session_id,
                parent_digest=parent_tool_digest,
            )
            child_record = ToolRecord(
                tool_digest=child_digest,
                name=parent_tool.name,
                version=child_version,
                domain_pack_id=self.pack.pack_id,
                kind=parent_tool.kind,
                entrypoint_path=parent_tool.entrypoint_path,
                callable_name=parent_tool.callable_name,
                validity_envelope=new_validity_envelope,
                generation=child_gen,
                description=(
                    parent_tool.description
                    or f"Envelope expansion of {parent_tool.name}:{parent_tool.version}"
                ),
                parent_tool_digest=parent_tool_digest,
            )
            self.journal.put_tool(child_record, source_code=parent_source_code)

        cert = self.qualify_tool(
            tool_digest=child_record.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=n_delta,
            max_allowed_error=max_allowed_error,
            seed=seed,
            grad_callable_name=grad_callable_name,
            budget_guard=budget_guard,
            allow_custom_seed=allow_custom_seed,
            incremental=True,
        )
        return child_record, cert

    def qualify_tool(
        self,
        *,
        tool_digest: str,
        spec: Spec,
        run_tier1: bool = True,
        n_cal: int = 8,
        max_allowed_error: float = 0.05,
        seed: int = 20261126,
        grad_callable_name: str | None = None,
        budget_guard: Callable[[int], None] | None = None,
        allow_custom_seed: bool = False,
        min_n_cal_floor: int = 4,
        max_error_ceiling: float = 0.25,
        incremental: bool = False,
    ) -> QualificationCertificate:
        """Run Zone C Tier 0 and optional Tier 1 qualification, dispatching by `tool.kind`.

        When `incremental=True`, verifies that `tool` shares byte-identical SQLite `source_code`
        with a `TIER1_CALIBRATED` parent under `self.zone_c_digest` and strictly expands the
        parent's `validity_envelope`, then runs delta-strip calibration with `min_delta >= 2`
        and combines `max(parent_cert.max_error, delta_max_err)`.
        """
        tool, source_code = self.journal.get_tool(tool_digest)
        if tool.domain_pack_id != self.pack.pack_id:
            raise ValueError(
                f"Tool '{tool_digest}' belongs to DomainPack '{tool.domain_pack_id}', "
                f"not '{self.pack.pack_id}'."
            )
        # Never silently skip gradient verification if the caller explicitly passed grad_callable_name!
        if grad_callable_name is not None and tool.kind != ToolKind.DIFFERENTIABLE_SOLVER:
            raise ValueError(
                f"grad_callable_name='{grad_callable_name}' was provided, but tool '{tool.name}:{tool.version}' "
                f"was registered with kind='{tool.kind.value}'. Register with kind='differentiable_solver' "
                "to run Tier 0 finite-difference gradient qualification, or omit grad_callable_name."
            )

        # ---- Incremental delta-envelope preconditions ----
        parent_tool: ToolRecord | None = None
        parent_cert: QualificationCertificate | None = None
        expanded_keys: list[str] = []
        if incremental:
            if not run_tier1:
                raise ValueError("Incremental delta-envelope calibration requires run_tier1=True.")
            if not tool.parent_tool_digest:
                raise ValueError(
                    f"Tool '{tool_digest}' cannot use incremental=True without parent_tool_digest."
                )
            parent_tool, parent_source = self.journal.get_tool(tool.parent_tool_digest)
            if parent_tool.domain_pack_id != self.pack.pack_id:
                raise ValueError(
                    f"Parent tool '{parent_tool.tool_digest}' belongs to DomainPack "
                    f"'{parent_tool.domain_pack_id}', not '{self.pack.pack_id}'."
                )
            if parent_tool.kind != tool.kind or parent_tool.callable_name != tool.callable_name:
                raise ValueError(
                    f"Incremental qualification requires identical kind and callable_name to parent "
                    f"(parent=({parent_tool.kind.value}, {parent_tool.callable_name}), "
                    f"child=({tool.kind.value}, {tool.callable_name}))."
                )
            if sha256_bytes(source_code.encode("utf-8")) != sha256_bytes(
                parent_source.encode("utf-8")
            ):
                raise ValueError(
                    f"Tool '{tool_digest}' source_code SHA-256 does not match parent "
                    f"'{parent_tool.tool_digest}'; incremental delta calibration is refused."
                )
            if getattr(self.journal, "is_tool_rolled_back", lambda _d: False)(
                parent_tool.tool_digest
            ):
                raise ValueError(
                    f"Parent tool '{parent_tool.tool_digest}' has been rolled back; "
                    "incremental calibration is refused."
                )
            parent_cert = self.journal.get_latest_certificate(
                parent_tool.tool_digest, zone_c_digest=self.zone_c_digest
            )
            if parent_cert is None or parent_cert.status != QualificationStatus.TIER1_CALIBRATED:
                status_str = parent_cert.status.value if parent_cert is not None else "UNQUALIFIED"
                raise ValueError(
                    f"Parent tool '{parent_tool.tool_digest}' must be TIER1_CALIBRATED under "
                    f"zone_c_digest '{self.zone_c_digest}' for incremental=True (got '{status_str}')."
                )
            self._validate_validity_envelope(tool.validity_envelope)
            expanded_keys = _validate_envelope_superset(
                parent_cert.validity_envelope,
                tool.validity_envelope,
                required_keys=tuple(self.pack.required_envelope_keys()),
            )

        # ---- Zone-C calibration policy enforcement ----
        if incremental:
            effective_min_n_cal = max(
                2,
                int(spec.budget_limits.get("min_delta_calibration_points", 2)),
            )
        else:
            effective_min_n_cal = max(
                int(min_n_cal_floor),
                int(spec.budget_limits.get("min_calibration_points", min_n_cal_floor)),
            )
        effective_max_err_ceil = min(
            float(max_error_ceiling),
            float(spec.budget_limits.get("max_calibration_error_ceiling", max_error_ceiling)),
        )
        if run_tier1:
            if int(n_cal) < effective_min_n_cal:
                raise ValueError(
                    f"Tier 1 calibration requires n_cal >= {effective_min_n_cal} "
                    f"(got n_cal={n_cal})."
                )
            if (
                not _is_finite_number(max_allowed_error)
                or float(max_allowed_error) <= 0.0
                or float(max_allowed_error) > effective_max_err_ceil
            ):
                raise ValueError(
                    f"Tier 1 max_allowed_error must satisfy 0 < max_allowed_error <= "
                    f"{effective_max_err_ceil} (got max_allowed_error={max_allowed_error})."
                )

        # ---- Tier 0: Dispatch by ToolKind ----
        tier0_seed = (
            int(seed)
            if allow_custom_seed
            else self._derive_zone_c_seed(tool, spec, purpose="tier0")
        )
        t0_wall = time.perf_counter()

        is_solver = tool.kind in (ToolKind.FORWARD_SOLVER, ToolKind.DIFFERENTIABLE_SOLVER)
        is_surrogate = tool.kind == ToolKind.SURROGATE
        is_opt_or_comp = tool.kind in (ToolKind.OPTIMIZER, ToolKind.COMPILER)

        tier0_checks: dict[str, dict[str, Any]]
        tier0_faults: list[Fault]
        tier0_passed: bool
        tier0_compute: float

        if is_solver:
            run_tier0_sig = inspect.signature(self.pack.run_tier0)
            pack_accepts_seed = "seed" in run_tier0_sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in run_tier0_sig.parameters.values()
            )
            tier0_seed_mode = (
                "legacy_unseeded"
                if not pack_accepts_seed
                else ("custom_seed" if allow_custom_seed else "zone_c_salted")
            )
        else:
            pack_accepts_seed = True
            tier0_seed_mode = "custom_seed" if allow_custom_seed else "zone_c_salted"

        fn: Any = None
        grad_fn: Any = None
        try:
            fn, grad_fn = self._sandboxed_callables(tool, grad_callable_name)
            if incremental and is_solver and grad_callable_name is None and parent_cert is not None:
                # Byte-identical solver source under identical zone_c_digest: inherit verified Tier 0.
                inherited = {
                    k: v
                    for k, v in parent_cert.tier0_checks.items()
                    if k not in ("tier1_calibration", "delta_calibration", "uncertainty_calibration")
                }
                inherited["incremental_tier0_inherited"] = {
                    "passed": True,
                    "parent_tool_digest": parent_tool.tool_digest if parent_tool else None,
                    "parent_certificate_id": parent_cert.certificate_id,
                }
                tier0_passed = True
                tier0_checks = inherited
                tier0_faults = []
                tier0_compute = time.perf_counter() - t0_wall
            elif is_solver:
                if pack_accepts_seed:
                    tier0 = self.pack.run_tier0(fn, tool.kind, grad_fn, seed=tier0_seed)
                else:
                    tier0 = self.pack.run_tier0(fn, tool.kind, grad_fn)
                tier0_faults = list(tier0.faults)
                tier0_passed = tier0.passed
                tier0_checks = dict(tier0.checks)
                tier0_compute = tier0.compute_sec
            elif is_surrogate:
                tier0_passed, tier0_checks, tier0_faults, tier0_compute = (
                    self._run_surrogate_tier0(
                        fn=fn, tool=tool, spec=spec, tier0_seed=tier0_seed
                    )
                )
            elif is_opt_or_comp:
                tier0_passed, tier0_checks, tier0_faults, tier0_compute = (
                    self._run_optimizer_tier0(
                        fn=fn, tool=tool, spec=spec, tier0_seed=tier0_seed
                    )
                )
            else:  # pragma: no cover - exhaustive over ToolKind
                raise ValueError(f"Unsupported ToolKind: {tool.kind!r}")
        except (ToolExecutionError, Exception) as exc:
            tier0_passed = False
            tier0_checks = {"sandbox_execution": {"passed": False, "error": str(exc)}}
            tier0_compute = time.perf_counter() - t0_wall
            tier0_faults = [
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0_sandbox",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"AI-forged tool crashed, violated sandbox policy, or timed out during Tier 0: {exc}",
                )
            ]

        tier0_checks["tier0_meta"] = {
            "passed": bool(tier0_passed),
            "tier0_seed_mode": tier0_seed_mode,
            "pack_accepts_seed": pack_accepts_seed,
            "dispatch_kind": tool.kind.value,
        }

        if not tier0_passed and not any(
            f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in tier0_faults
        ):
            tier0_faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message="Tool failed Tier 0 axiomatic/analytical/gradient qualification.",
                    evidence={"checks": tier0_checks},
                )
            )

        if not tier0_passed:
            wall = time.perf_counter() - t0_wall
            cal_cost = CostVector(
                wall_sec=wall,
                forge_and_qual_compute_sec=tier0_compute,
            )
            cert_id = content_digest(
                {
                    "tool_digest": tool_digest,
                    "zone_c_digest": self.zone_c_digest,
                    "status": QualificationStatus.REJECTED_TIER0.value,
                    "checks": tier0_checks,
                },
                prefix="cert",
            )
            cert = QualificationCertificate(
                certificate_id=cert_id,
                tool_digest=tool_digest,
                zone_c_digest=self.zone_c_digest,
                domain_pack_id=self.pack.pack_id,
                status=QualificationStatus.REJECTED_TIER0,
                validity_envelope=tool.validity_envelope,
                tier0_checks=tier0_checks,
                calibration_cost=cal_cost,
                faults=tuple(tier0_faults),
            )
            self.journal.put_certificate(cert)
            return cert

        if not run_tier1:
            wall = time.perf_counter() - t0_wall
            cal_cost = CostVector(wall_sec=wall, forge_and_qual_compute_sec=tier0_compute)
            cert_id = content_digest(
                {
                    "tool_digest": tool_digest,
                    "zone_c_digest": self.zone_c_digest,
                    "status": QualificationStatus.TIER0_AXIOM_PASSED.value,
                    "checks": tier0_checks,
                },
                prefix="cert",
            )
            cert = QualificationCertificate(
                certificate_id=cert_id,
                tool_digest=tool_digest,
                zone_c_digest=self.zone_c_digest,
                domain_pack_id=self.pack.pack_id,
                status=QualificationStatus.TIER0_AXIOM_PASSED,
                validity_envelope=tool.validity_envelope,
                tier0_checks=tier0_checks,
                calibration_cost=cal_cost,
                faults=tuple(tier0_faults),
            )
            self.journal.put_certificate(cert)
            return cert

        # ---- Tier 1: Sample calibration points (full envelope OR delta strip) ----
        if incremental:
            assert parent_cert is not None and parent_tool is not None
            effective_seed = (
                int(seed)
                if allow_custom_seed
                else self._derive_zone_c_seed(tool, spec, purpose="tier1_delta")
            )
            cal_candidates = self.pack.sample_delta_envelope_candidates(
                parent_cert.validity_envelope,
                tool.validity_envelope,
                spec,
                n_points=n_cal,
                seed=effective_seed,
            )
            n_strip_points: int | None = sum(
                1
                for c in cal_candidates
                if self._check_envelope_strict(c.descriptors, tool.validity_envelope)[0]
                and not self._check_envelope_strict(
                    c.descriptors, parent_cert.validity_envelope
                )[0]
            )
        else:
            effective_seed = (
                int(seed)
                if allow_custom_seed
                else self._derive_zone_c_seed(tool, spec, purpose="tier1")
            )
            cal_candidates = self.pack.sample_calibration_candidates(
                tool.validity_envelope, spec, n_points=n_cal, seed=effective_seed
            )
            n_strip_points = None

        if not cal_candidates:
            raise ValueError("DomainPack returned zero calibration candidates for Tier 1.")

        if is_opt_or_comp:
            return self._run_optimizer_tier1(
                tool=tool,
                fn=fn,
                spec=spec,
                cal_candidates=cal_candidates,
                effective_seed=effective_seed,
                effective_min_n_cal=effective_min_n_cal,
                max_allowed_error=max_allowed_error,
                budget_guard=budget_guard,
                tier0_checks=tier0_checks,
                tier0_faults=tier0_faults,
                tier0_compute=tier0_compute,
                t0_wall=t0_wall,
                incremental=incremental,
                parent_tool=parent_tool,
                parent_cert=parent_cert,
                expanded_keys=expanded_keys,
                n_strip_points=n_strip_points,
            )

        # ---- Tier 1: Paired Cross-Calibration for FORWARD_SOLVER / DIFFERENTIABLE_SOLVER / SURROGATE ----
        primary_key = spec.objectives.get("primary", {}).get("name")
        abs_errors: list[float] = []
        primary_abs_errors: list[float] = []
        signed_errors: list[float] = []
        secondary_per_key_max: dict[str, float] = {}
        invalid_ref_points: list[dict[str, Any]] = []
        tool_exec_failures: list[dict[str, Any]] = []
        tool_sec_total = 0.0
        ref_sec_total = 0.0
        ref_calls = 0
        tier1_faults = list(tier0_faults)

        # Axis C Uncertainty Calibration accumulators (for ToolKind.SURROGATE)
        unc_covered_count = 0
        unc_overclaims: list[float] = []
        unc_underclaims: list[float] = []
        unc_stds: list[float] = []
        unc_rel_stds: list[float] = []
        unc_abs_resids: list[float] = []
        unc_overflow = False
        unc_key_used: str | None = None

        for cand in cal_candidates:
            t_tool = time.perf_counter()
            try:
                tool_out = fn(cand.canonical_payload, spec.objectives)
            except (ToolExecutionError, Exception) as exc:
                tool_sec_total += time.perf_counter() - t_tool
                tool_exec_failures.append(
                    {"candidate_digest": cand.candidate_digest, "error": str(exc)}
                )
                continue
            tool_sec_total += time.perf_counter() - t_tool

            if not isinstance(tool_out, dict):
                tool_exec_failures.append(
                    {
                        "candidate_digest": cand.candidate_digest,
                        "error": f"Tool returned non-dict output: {type(tool_out).__name__}",
                    }
                )
                continue

            ref_metrics, ref_sec, calls_added, ref_exact_faults = self._eval_reference_cached(
                cand, spec, budget_guard
            )
            ref_calls += calls_added
            ref_sec_total += ref_sec

            # Never calibrate silently against a reference point that emitted EXACT postflight faults.
            if ref_exact_faults:
                invalid_ref_points.append(
                    {"candidate_digest": cand.candidate_digest, "faults": ref_exact_faults}
                )
                continue

            try:
                primary_abs_err, signed_err = self.pack.metric_error(tool_out, ref_metrics, spec)
                primary_abs_err = float(primary_abs_err)
                signed_err = float(signed_err)
            except Exception as exc:
                tool_exec_failures.append(
                    {"candidate_digest": cand.candidate_digest, "error": f"metric_error failed: {exc}"}
                )
                continue

            if not (math.isfinite(primary_abs_err) and math.isfinite(signed_err)):
                tool_exec_failures.append(
                    {
                        "candidate_digest": cand.candidate_digest,
                        "error": "Non-finite primary metric error during Tier 1 calibration.",
                    }
                )
                continue

            # Surrogate Axis-C uncertainty extraction (staged until secondary metrics also succeed).
            pt_unc: tuple[str, float, float, float, float, float, bool, bool] | None = None
            if is_surrogate:
                ukey, uval = _extract_uncertainty(tool_out, primary_key)
                if ukey is not None:
                    if not _is_finite_number(uval) or float(uval) < 0.0:
                        tool_exec_failures.append(
                            {
                                "candidate_digest": cand.candidate_digest,
                                "error": f"Invalid surrogate uncertainty '{ukey}': {uval!r}",
                            }
                        )
                        continue
                    eff_pkey = primary_key
                    if eff_pkey is None:
                        for k in tool_out:
                            if k in ref_metrics and _is_finite_number(tool_out[k]) and _is_finite_number(ref_metrics[k]):
                                eff_pkey = k
                                break
                    if (
                        eff_pkey is not None
                        and eff_pkey in tool_out
                        and eff_pkey in ref_metrics
                        and _is_finite_number(tool_out[eff_pkey])
                        and _is_finite_number(ref_metrics[eff_pkey])
                    ):
                        std_i = float(uval)
                        ref_i = float(ref_metrics[eff_pkey])
                        resid_i = abs(ref_i - float(tool_out[eff_pkey]))
                        band_95 = 1.96 * std_i
                        rel_std_i = std_i / max(abs(ref_i), 1e-12)
                        pt_overflow = not (
                            math.isfinite(band_95)
                            and math.isfinite(rel_std_i)
                            and math.isfinite(resid_i)
                        )
                        if pt_overflow:
                            covered_i = False
                            over_i = 0.0
                            under_i = float("inf")
                        else:
                            covered_i = resid_i <= band_95 + 1e-12
                            over_i = max(0.0, resid_i - band_95)
                            under_i = max(0.0, band_95 - resid_i)
                        pt_unc = (
                            ukey,
                            std_i,
                            rel_std_i,
                            resid_i,
                            over_i,
                            under_i,
                            covered_i,
                            pt_overflow,
                        )

            # Multi-metric calibration: check every shared numeric metric in both tool_out and ref_metrics.
            sec_max_this_pt = 0.0
            non_finite_sec = False
            for key, tv in tool_out.items():
                if key == primary_key or key not in ref_metrics:
                    continue
                rv = ref_metrics[key]
                if isinstance(tv, bool) or isinstance(rv, bool):
                    continue
                if not isinstance(tv, (int, float)) or not isinstance(rv, (int, float)):
                    continue
                tf, rf = float(tv), float(rv)
                if not (math.isfinite(tf) and math.isfinite(rf)):
                    non_finite_sec = True
                    tool_exec_failures.append(
                        {
                            "candidate_digest": cand.candidate_digest,
                            "error": f"Non-finite secondary metric '{key}' during Tier 1 calibration.",
                        }
                    )
                    break
                rel_err = abs(tf - rf) / max(abs(rf), 1e-12)
                if rel_err > sec_max_this_pt:
                    sec_max_this_pt = rel_err
                if rel_err > secondary_per_key_max.get(key, 0.0):
                    secondary_per_key_max[key] = rel_err

            if non_finite_sec:
                continue

            combined_err = max(primary_abs_err, sec_max_this_pt)
            abs_errors.append(combined_err)
            primary_abs_errors.append(primary_abs_err)
            signed_errors.append(signed_err)

            if pt_unc is not None:
                ukey, std_i, rel_std_i, resid_i, over_i, under_i, covered_i, pt_overflow = pt_unc
                if covered_i:
                    unc_covered_count += 1
                if pt_overflow:
                    unc_overflow = True
                unc_overclaims.append(over_i)
                unc_underclaims.append(under_i)
                unc_stds.append(std_i)
                unc_rel_stds.append(rel_std_i)
                unc_abs_resids.append(resid_i)
                if unc_key_used is None:
                    unc_key_used = ukey

        secondary_max_err = max(secondary_per_key_max.values()) if secondary_per_key_max else 0.0
        if abs_errors:
            abs_sorted = sorted(abs_errors)
            delta_max_err: float | None = abs_sorted[-1]
            primary_max_err: float | None = max(primary_abs_errors)
            q95_idx = min(len(abs_sorted) - 1, int(0.95 * (len(abs_sorted) - 1)))
            q95_err: float | None = abs_sorted[q95_idx]
            signed_bias: float | None = sum(signed_errors) / len(signed_errors)
        else:
            delta_max_err = None
            primary_max_err = None
            q95_err = None
            signed_bias = None

        parent_max_err: float | None = None
        if incremental and parent_cert is not None:
            parent_max_err = (
                float(parent_cert.max_error) if parent_cert.max_error is not None else 0.0
            )
            max_err: float | None = (
                max(parent_max_err, delta_max_err) if delta_max_err is not None else None
            )
        else:
            max_err = delta_max_err

        speedup = ref_sec_total / max(tool_sec_total, 1e-9)

        # Axis C Uncertainty Calibration evaluation (SURROGATE):
        # Enforces completeness (no selective omission), 95% coverage (>= 0.65 for n >= 6),
        # sharpness / anti-vacuous-inflation (bounded relative std), and finite overflow safety.
        unc_passed = True
        uncertainty_cal: dict[str, Any] | None = None
        if is_surrogate and unc_stds:
            n_unc = len(unc_stds)
            n_valid = len(abs_errors)
            emp_cov_95 = unc_covered_count / n_unc
            mse_overclaim, over_ok = _safe_mean_sq(unc_overclaims)
            mse_underclaim, under_ok = _safe_mean_sq(unc_underclaims)
            mean_pred_std, mean_std_ok = _safe_mean(unc_stds)
            mean_abs_resid, mean_resid_ok = _safe_mean(unc_abs_resids)
            mean_rel_std, mean_rel_ok = _safe_mean(unc_rel_stds)
            finite_rel_stds = [r for r in unc_rel_stds if math.isfinite(r)]
            max_rel_ok = len(finite_rel_stds) == n_unc
            max_rel_std: float | None = max(finite_rel_stds) if max_rel_ok and finite_rel_stds else None

            max_allowed_mean_rel_std = max(4.0 * float(max_allowed_error), 0.25)
            max_allowed_max_rel_std = max(10.0 * float(max_allowed_error), 1.0)

            completeness_passed = n_unc == n_valid
            coverage_gate_enforced = n_valid >= 6
            coverage_passed = (not coverage_gate_enforced) or (emp_cov_95 >= 0.65)
            sharpness_passed = (
                mean_rel_std is not None
                and max_rel_std is not None
                and mean_rel_std <= max_allowed_mean_rel_std
                and max_rel_std <= max_allowed_max_rel_std
            )
            unc_finite_ok = (
                (not unc_overflow)
                and over_ok
                and under_ok
                and mean_std_ok
                and mean_resid_ok
                and mean_rel_ok
                and max_rel_ok
            )
            unc_passed = (
                completeness_passed
                and coverage_passed
                and sharpness_passed
                and unc_finite_ok
            )
            uncertainty_cal = {
                "passed": unc_passed,
                "uncertainty_key": unc_key_used,
                "n_valid_points": n_valid,
                "n_uncertainty_points": n_unc,
                "completeness_passed": completeness_passed,
                "empirical_coverage_95": emp_cov_95,
                "min_required_coverage_95": 0.65,
                "coverage_gate_enforced": coverage_gate_enforced,
                "coverage_passed": coverage_passed,
                "mean_rel_std": mean_rel_std,
                "max_rel_std": max_rel_std,
                "max_allowed_mean_rel_std": max_allowed_mean_rel_std,
                "max_allowed_max_rel_std": max_allowed_max_rel_std,
                "sharpness_passed": sharpness_passed,
                "finite_ok": unc_finite_ok,
                "mse_overclaim": mse_overclaim,
                "mse_underclaim": mse_underclaim,
                "mean_pred_std": mean_pred_std,
                "mean_abs_residual": mean_abs_resid,
            }
            if not unc_passed:
                reasons: list[str] = []
                if not completeness_passed:
                    reasons.append(
                        f"selective uncertainty omission ({n_unc}/{n_valid} valid points)"
                    )
                if not coverage_passed:
                    reasons.append(
                        f"empirical 95% coverage {emp_cov_95:.3f} < 0.65 across {n_unc} points"
                    )
                if not sharpness_passed:
                    reasons.append(
                        f"vacuous/inflated uncertainty (mean_rel_std={mean_rel_std}, "
                        f"max_rel_std={max_rel_std}; limits mean<={max_allowed_mean_rel_std:.4g}, "
                        f"max<={max_allowed_max_rel_std:.4g})"
                    )
                if not unc_finite_ok:
                    reasons.append("uncertainty metric overflowed float64 bounds")
                tier1_faults.append(
                    Fault(
                        code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                        stage="tier1_uncertainty_calibration",
                        exactness=Exactness.DERIVED,
                        consequence=Consequence.UNVERIFIABLE,
                        message=(
                            "SURROGATE Axis-C uncertainty calibration failed: "
                            + "; ".join(reasons)
                            + "."
                        ),
                        evidence=uncertainty_cal,
                    )
                )

        if incremental and (n_strip_points is None or n_strip_points < effective_min_n_cal):
            tier1_faults.append(
                Fault(
                    code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    stage="tier1_delta_strip",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.UNVERIFIABLE,
                    message=(
                        f"Incremental delta-envelope calibration sampled only {n_strip_points or 0} "
                        f"strict delta-strip candidate(s) (minimum required: {effective_min_n_cal})."
                    ),
                    evidence={
                        "n_strip_points": n_strip_points,
                        "required_min_strip_points": effective_min_n_cal,
                        "expanded_keys": expanded_keys,
                    },
                )
            )

        if invalid_ref_points:
            tier1_faults.append(
                Fault(
                    code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    stage="tier1_reference_postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.UNVERIFIABLE,
                    message=(
                        f"{len(invalid_ref_points)} of {len(cal_candidates)} Tier 1 reference "
                        "calibration points emitted EXACT postflight faults and were excluded."
                    ),
                    evidence={
                        "invalid_ref_points": invalid_ref_points,
                        "valid_calibration_points": len(abs_errors),
                        "required_min_points": effective_min_n_cal,
                    },
                )
            )

        if tool_exec_failures:
            tier1_faults.append(
                Fault(
                    code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    stage="tier1_tool_execution",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.UNVERIFIABLE,
                    message=(
                        f"AI-forged tool failed on {len(tool_exec_failures)} of "
                        f"{len(cal_candidates)} Tier 1 calibration points."
                    ),
                    evidence={"tool_exec_failures": tool_exec_failures},
                )
            )

        if len(abs_errors) < effective_min_n_cal:
            tier1_faults.append(
                Fault(
                    code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    stage="tier1_insufficient_valid_points",
                    exactness=Exactness.DERIVED,
                    consequence=Consequence.UNVERIFIABLE,
                    message=(
                        f"Only {len(abs_errors)} valid Tier 1 calibration points completed "
                        f"(minimum required: {effective_min_n_cal})."
                    ),
                    evidence={
                        "valid_calibration_points": len(abs_errors),
                        "required_min_points": effective_min_n_cal,
                        "secondary_max_abs_rel_error": secondary_max_err,
                    },
                )
            )

        if max_err is not None and max_err > max_allowed_error:
            tier1_faults.append(
                Fault(
                    code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    stage="tier1_delta" if incremental else "tier1",
                    exactness=Exactness.DERIVED,
                    consequence=Consequence.UNVERIFIABLE,
                    message=(
                        f"Tier 1 calibration max relative error {max_err:.4g} "
                        f"(primary={primary_max_err:.4g}, secondary={secondary_max_err:.4g}) "
                        f"exceeds max_allowed_error {max_allowed_error:.4g}."
                    ),
                    evidence={
                        "max_error": max_err,
                        "delta_max_error": delta_max_err,
                        "parent_max_error": parent_max_err,
                        "primary_max_error": primary_max_err,
                        "secondary_max_abs_rel_error": secondary_max_err,
                        "secondary_metric_errors": secondary_per_key_max,
                        "q95_error": q95_err,
                        "signed_bias": signed_bias,
                    },
                )
            )

        tier1_passed = (
            len(abs_errors) >= effective_min_n_cal
            and max_err is not None
            and max_err <= max_allowed_error
            and len(invalid_ref_points) == 0
            and len(tool_exec_failures) == 0
            and unc_passed
            and (
                not incremental
                or (n_strip_points is not None and n_strip_points >= effective_min_n_cal)
            )
        )
        status = (
            QualificationStatus.TIER1_CALIBRATED
            if tier1_passed
            else QualificationStatus.TIER0_AXIOM_PASSED
        )

        checks_with_cal = dict(tier0_checks)
        tier1_report: dict[str, Any] = {
            "passed": tier1_passed,
            "dispatch_kind": tool.kind.value,
            "effective_seed": effective_seed,
            "n_requested": len(cal_candidates),
            "n_valid_points": len(abs_errors),
            "n_invalid_ref_points": len(invalid_ref_points),
            "n_tool_failures": len(tool_exec_failures),
            "primary_max_error": primary_max_err,
            "secondary_max_abs_rel_error": secondary_max_err,
            "secondary_metric_errors": secondary_per_key_max,
            "max_abs_error": max_err,
        }
        if uncertainty_cal is not None:
            tier1_report["uncertainty_calibration"] = uncertainty_cal
            checks_with_cal["uncertainty_calibration"] = uncertainty_cal
        if incremental and parent_cert is not None and parent_tool is not None:
            delta_report = {
                "passed": tier1_passed,
                "incremental": True,
                "parent_tool_digest": parent_tool.tool_digest,
                "parent_certificate_id": parent_cert.certificate_id,
                "expanded_keys": expanded_keys,
                "n_delta_points": len(abs_errors),
                "n_strip_points": n_strip_points,
                "parent_n_calibration_points": parent_cert.n_calibration_points,
                "parent_max_error": parent_max_err,
                "delta_max_error": delta_max_err,
                "combined_max_error": max_err,
            }
            tier1_report["incremental"] = True
            tier1_report["n_strip_points"] = n_strip_points
            tier1_report["delta_max_error"] = delta_max_err
            tier1_report["parent_max_error"] = parent_max_err
            checks_with_cal["delta_calibration"] = delta_report

        checks_with_cal["tier1_calibration"] = tier1_report

        total_n_cal_pts = (
            (parent_cert.n_calibration_points + len(abs_errors))
            if (incremental and parent_cert is not None and tier1_passed)
            else len(abs_errors)
        )

        wall = time.perf_counter() - t0_wall
        cal_cost = CostVector(
            oracle_calls=ref_calls,
            compute_sec=tier0_compute + tool_sec_total + ref_sec_total,
            wall_sec=wall,
            forge_and_qual_oracle_calls=ref_calls,
            forge_and_qual_compute_sec=tier0_compute + tool_sec_total + ref_sec_total,
        )
        cert_id = content_digest(
            {
                "tool_digest": tool_digest,
                "zone_c_digest": self.zone_c_digest,
                "status": status.value,
                "incremental": incremental,
                "parent_tool_digest": parent_tool.tool_digest if parent_tool else None,
                "n_cal": len(abs_errors),
                "n_strip_points": n_strip_points,
                "n_invalid_ref": len(invalid_ref_points),
                "max_error": round(max_err, 12) if max_err is not None else None,
                "secondary_max_abs_rel_error": round(secondary_max_err, 12),
                "unc_passed": unc_passed,
                "seed": effective_seed,
            },
            prefix="cert",
        )
        cert = QualificationCertificate(
            certificate_id=cert_id,
            tool_digest=tool_digest,
            zone_c_digest=self.zone_c_digest,
            domain_pack_id=self.pack.pack_id,
            status=status,
            validity_envelope=tool.validity_envelope,
            tier0_checks=checks_with_cal,
            n_calibration_points=total_n_cal_pts,
            max_error=max_err,
            q95_error=q95_err,
            signed_bias=signed_bias,
            speedup=speedup,
            calibration_cost=cal_cost,
            faults=tuple(tier1_faults),
        )
        self.journal.put_certificate(cert)
        return cert

    def _run_optimizer_tier1(
        self,
        *,
        tool: ToolRecord,
        fn: Callable[[dict[str, Any], dict[str, Any]], Any],
        spec: Spec,
        cal_candidates: list[CanonicalCandidate],
        effective_seed: int,
        effective_min_n_cal: int,
        max_allowed_error: float,
        budget_guard: Callable[[int], None] | None,
        tier0_checks: dict[str, dict[str, Any]],
        tier0_faults: list[Fault],
        tier0_compute: float,
        t0_wall: float,
        incremental: bool,
        parent_tool: ToolRecord | None,
        parent_cert: QualificationCertificate | None,
        expanded_keys: list[str],
        n_strip_points: int | None,
    ) -> QualificationCertificate:
        """Tier 1 metrology for ToolKind.OPTIMIZER and ToolKind.COMPILER.

        Verifies zero Reference Oracle EXACT faults on emitted candidates, hard-feasibility
        & envelope compliance, non-regression (`mean_oriented_improvement >= -1e-9`), and no
        catastrophic per-seed degradation exceeding `max_allowed_error`.
        """
        primary_cfg = spec.objectives.get("primary", {})
        primary_key = primary_cfg.get("name")
        direction = str(primary_cfg.get("direction", "lower")).lower()
        higher_is_better = direction in ("higher", "maximize", "max")

        improvements: list[float] = []
        degradations: list[float] = []
        invalid_ref_points: list[dict[str, Any]] = []
        emitted_ref_faults: list[dict[str, Any]] = []
        tool_exec_failures: list[dict[str, Any]] = []
        tool_sec_total = 0.0
        ref_sec_total = 0.0
        ref_calls = 0
        tier1_faults = list(tier0_faults)

        for seed_cand in cal_candidates:
            t_tool = time.perf_counter()
            try:
                raw_out = _extract_emitted_candidate(
                    fn(seed_cand.canonical_payload, spec.objectives)
                )
            except (ToolExecutionError, Exception) as exc:
                tool_sec_total += time.perf_counter() - t_tool
                tool_exec_failures.append(
                    {"seed_digest": seed_cand.candidate_digest, "error": str(exc)}
                )
                continue
            tool_sec_total += time.perf_counter() - t_tool

            try:
                emitted_cand = self.pack.canonicalize(raw_out, spec)
            except Exception as exc:
                tool_exec_failures.append(
                    {
                        "seed_digest": seed_cand.candidate_digest,
                        "error": f"canonicalize failed: {exc}",
                    }
                )
                continue

            hard_faults = [
                f
                for f in [*emitted_cand.feasibility_faults, *self.pack.check_hard_feasibility(emitted_cand, spec)]
                if f.exactness == Exactness.EXACT
            ]
            if hard_faults:
                tool_exec_failures.append(
                    {
                        "seed_digest": seed_cand.candidate_digest,
                        "emitted_digest": emitted_cand.candidate_digest,
                        "error": f"Emitted infeasible candidate: {hard_faults[0].code}: {hard_faults[0].message}",
                    }
                )
                continue

            in_env, env_violations = self._check_envelope_strict(
                emitted_cand.descriptors, tool.validity_envelope
            )
            if not in_env:
                tool_exec_failures.append(
                    {
                        "seed_digest": seed_cand.candidate_digest,
                        "emitted_digest": emitted_cand.candidate_digest,
                        "error": f"Emitted out-of-envelope candidate: {list(env_violations)}",
                    }
                )
                continue

            seed_metrics, seed_sec, seed_calls, seed_exact_faults = self._eval_reference_cached(
                seed_cand, spec, budget_guard
            )
            ref_calls += seed_calls
            ref_sec_total += seed_sec
            if seed_exact_faults:
                invalid_ref_points.append(
                    {"candidate_digest": seed_cand.candidate_digest, "faults": seed_exact_faults}
                )
                continue

            emit_metrics, emit_sec, emit_calls, emit_exact_faults = self._eval_reference_cached(
                emitted_cand, spec, budget_guard
            )
            ref_calls += emit_calls
            ref_sec_total += emit_sec
            if emit_exact_faults:
                emitted_ref_faults.append(
                    {
                        "seed_digest": seed_cand.candidate_digest,
                        "emitted_digest": emitted_cand.candidate_digest,
                        "faults": emit_exact_faults,
                    }
                )
                continue

            eff_pkey = primary_key
            if eff_pkey is None:
                for k in seed_metrics:
                    if k in emit_metrics and _is_finite_number(seed_metrics[k]) and _is_finite_number(emit_metrics[k]):
                        eff_pkey = k
                        break

            if (
                eff_pkey is None
                or eff_pkey not in seed_metrics
                or eff_pkey not in emit_metrics
                or not _is_finite_number(seed_metrics[eff_pkey])
                or not _is_finite_number(emit_metrics[eff_pkey])
            ):
                tool_exec_failures.append(
                    {
                        "seed_digest": seed_cand.candidate_digest,
                        "error": f"Missing or non-finite primary metric '{eff_pkey}' in reference metrics.",
                    }
                )
                continue

            v_seed = float(seed_metrics[eff_pkey])
            v_emit = float(emit_metrics[eff_pkey])
            denom = max(abs(v_seed), 1e-12)
            imp = (v_emit - v_seed) / denom if higher_is_better else (v_seed - v_emit) / denom
            deg = max(0.0, -imp)
            improvements.append(imp)
            degradations.append(deg)

        if improvements:
            mean_imp: float | None = sum(improvements) / len(improvements)
            frac_improved: float | None = (
                sum(1 for imp in improvements if imp > 1e-12) / len(improvements)
            )
            deg_sorted = sorted(degradations)
            delta_max_deg: float | None = deg_sorted[-1]
            q95_idx = min(len(deg_sorted) - 1, int(0.95 * (len(deg_sorted) - 1)))
            q95_deg: float | None = deg_sorted[q95_idx]
        else:
            mean_imp = None
            frac_improved = None
            delta_max_deg = None
            q95_deg = None

        parent_max_err: float | None = None
        if incremental and parent_cert is not None:
            parent_max_err = (
                float(parent_cert.max_error) if parent_cert.max_error is not None else 0.0
            )
            max_err: float | None = (
                max(parent_max_err, delta_max_deg) if delta_max_deg is not None else None
            )
        else:
            max_err = delta_max_deg

        speedup = ref_sec_total / max(tool_sec_total, 1e-9)

        if incremental and (n_strip_points is None or n_strip_points < effective_min_n_cal):
            tier1_faults.append(
                Fault(
                    code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    stage="tier1_delta_strip",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.UNVERIFIABLE,
                    message=(
                        f"Incremental delta-envelope calibration sampled only {n_strip_points or 0} "
                        f"strict delta-strip candidate(s) (minimum required: {effective_min_n_cal})."
                    ),
                    evidence={
                        "n_strip_points": n_strip_points,
                        "required_min_strip_points": effective_min_n_cal,
                        "expanded_keys": expanded_keys,
                    },
                )
            )

        if invalid_ref_points:
            tier1_faults.append(
                Fault(
                    code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    stage="tier1_reference_postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.UNVERIFIABLE,
                    message=(
                        f"{len(invalid_ref_points)} of {len(cal_candidates)} seed candidates "
                        "emitted Reference Oracle EXACT postflight faults."
                    ),
                    evidence={"invalid_ref_points": invalid_ref_points},
                )
            )

        if emitted_ref_faults:
            tier1_faults.append(
                Fault(
                    code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    stage=f"tier1_{tool.kind.value}_postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"{tool.kind.value} emitted candidate(s) that triggered Reference Oracle "
                        f"EXACT postflight faults on {len(emitted_ref_faults)} seed(s)."
                    ),
                    evidence={"emitted_ref_faults": emitted_ref_faults},
                )
            )

        if tool_exec_failures:
            tier1_faults.append(
                Fault(
                    code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    stage="tier1_tool_execution",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.UNVERIFIABLE,
                    message=(
                        f"{tool.kind.value} failed on {len(tool_exec_failures)} of "
                        f"{len(cal_candidates)} Tier 1 seed candidates."
                    ),
                    evidence={"tool_exec_failures": tool_exec_failures},
                )
            )

        if len(improvements) < effective_min_n_cal:
            tier1_faults.append(
                Fault(
                    code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    stage="tier1_insufficient_valid_points",
                    exactness=Exactness.DERIVED,
                    consequence=Consequence.UNVERIFIABLE,
                    message=(
                        f"Only {len(improvements)} valid Tier 1 evaluations completed "
                        f"(minimum required: {effective_min_n_cal})."
                    ),
                    evidence={
                        "valid_calibration_points": len(improvements),
                        "required_min_points": effective_min_n_cal,
                    },
                )
            )

        if mean_imp is not None and mean_imp < -1e-9:
            tier1_faults.append(
                Fault(
                    code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    stage=f"tier1_{tool.kind.value}_regression",
                    exactness=Exactness.DERIVED,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"{tool.kind.value} degraded mean oriented objective "
                        f"(mean_improvement={mean_imp:.4g} < 0)."
                    ),
                    evidence={
                        "mean_improvement": mean_imp,
                        "fraction_improved": frac_improved,
                        "max_degradation": delta_max_deg,
                    },
                )
            )

        if max_err is not None and max_err > max_allowed_error:
            tier1_faults.append(
                Fault(
                    code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    stage=f"tier1_{tool.kind.value}_degradation",
                    exactness=Exactness.DERIVED,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"{tool.kind.value} worst-case relative degradation {max_err:.4g} "
                        f"exceeds max_allowed_error {max_allowed_error:.4g}."
                    ),
                    evidence={
                        "max_degradation": max_err,
                        "delta_max_degradation": delta_max_deg,
                        "parent_max_error": parent_max_err,
                        "mean_improvement": mean_imp,
                    },
                )
            )

        tier1_passed = (
            len(improvements) >= effective_min_n_cal
            and len(invalid_ref_points) == 0
            and len(emitted_ref_faults) == 0
            and len(tool_exec_failures) == 0
            and mean_imp is not None
            and mean_imp >= -1e-9
            and max_err is not None
            and max_err <= max_allowed_error
            and (
                not incremental
                or (n_strip_points is not None and n_strip_points >= effective_min_n_cal)
            )
        )
        status = (
            QualificationStatus.TIER1_CALIBRATED
            if tier1_passed
            else QualificationStatus.TIER0_AXIOM_PASSED
        )

        checks_with_cal = dict(tier0_checks)
        tier1_report: dict[str, Any] = {
            "passed": tier1_passed,
            "dispatch_kind": tool.kind.value,
            "effective_seed": effective_seed,
            "n_requested": len(cal_candidates),
            "n_valid_points": len(improvements),
            "n_invalid_ref_points": len(invalid_ref_points),
            "n_emitted_ref_faults": len(emitted_ref_faults),
            "n_tool_failures": len(tool_exec_failures),
            "mean_improvement": mean_imp,
            "fraction_improved": frac_improved,
            "max_degradation": delta_max_deg,
            "max_abs_error": max_err,
            "speedup": speedup,
        }
        if incremental and parent_cert is not None and parent_tool is not None:
            delta_report = {
                "passed": tier1_passed,
                "incremental": True,
                "parent_tool_digest": parent_tool.tool_digest,
                "parent_certificate_id": parent_cert.certificate_id,
                "expanded_keys": expanded_keys,
                "n_delta_points": len(improvements),
                "n_strip_points": n_strip_points,
                "parent_n_calibration_points": parent_cert.n_calibration_points,
                "parent_max_error": parent_max_err,
                "delta_max_error": delta_max_deg,
                "combined_max_error": max_err,
            }
            tier1_report["incremental"] = True
            tier1_report["n_strip_points"] = n_strip_points
            checks_with_cal["delta_calibration"] = delta_report
        checks_with_cal["tier1_calibration"] = tier1_report

        total_n_cal_pts = (
            (parent_cert.n_calibration_points + len(improvements))
            if (incremental and parent_cert is not None and tier1_passed)
            else len(improvements)
        )

        wall = time.perf_counter() - t0_wall
        cal_cost = CostVector(
            oracle_calls=ref_calls,
            compute_sec=tier0_compute + tool_sec_total + ref_sec_total,
            wall_sec=wall,
            forge_and_qual_oracle_calls=ref_calls,
            forge_and_qual_compute_sec=tier0_compute + tool_sec_total + ref_sec_total,
        )
        cert_id = content_digest(
            {
                "tool_digest": tool.tool_digest,
                "zone_c_digest": self.zone_c_digest,
                "status": status.value,
                "dispatch_kind": tool.kind.value,
                "incremental": incremental,
                "parent_tool_digest": parent_tool.tool_digest if parent_tool else None,
                "n_cal": len(improvements),
                "n_strip_points": n_strip_points,
                "mean_improvement": round(mean_imp, 12) if mean_imp is not None else None,
                "max_error": round(max_err, 12) if max_err is not None else None,
                "seed": effective_seed,
            },
            prefix="cert",
        )
        cert = QualificationCertificate(
            certificate_id=cert_id,
            tool_digest=tool.tool_digest,
            zone_c_digest=self.zone_c_digest,
            domain_pack_id=self.pack.pack_id,
            status=status,
            validity_envelope=tool.validity_envelope,
            tier0_checks=checks_with_cal,
            n_calibration_points=total_n_cal_pts,
            max_error=max_err,
            q95_error=q95_deg,
            signed_bias=mean_imp,
            speedup=speedup,
            calibration_cost=cal_cost,
            faults=tuple(tier1_faults),
        )
        self.journal.put_certificate(cert)
        return cert

    def invoke_tool(
        self,
        *,
        tool_digest: str,
        candidate: CanonicalCandidate,
        spec: Spec,
        assessment_role: AssessmentRole,
        auto_revoke_on_ooe: bool = False,
    ) -> OracleEvaluation:
        """Invoke an AI-forged tool in its hermetic worker with rollback, certificate & envelope checks."""
        tool, _ = self.journal.get_tool(tool_digest)
        if getattr(self.journal, "is_tool_rolled_back", lambda _d: False)(tool_digest):
            raise ValueError(
                f"Tool '{tool.name}:{tool.version}' ({tool_digest}) has been rolled back "
                "and cannot be invoked."
            )

        cert = self.journal.get_latest_certificate(
            tool_digest, zone_c_digest=self.zone_c_digest
        )
        faults: list[Fault] = list(candidate.feasibility_faults)
        error_band: float | None = None

        if cert is None or cert.status != QualificationStatus.TIER1_CALIBRATED:
            status_str = cert.status.value if cert is not None else QualificationStatus.UNQUALIFIED.value
            faults.append(
                Fault(
                    code=CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
                    stage="dispatch",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.UNVERIFIABLE,
                    message=(
                        f"Tool '{tool.name}:{tool.version}' lacks a valid TIER1_CALIBRATED "
                        f"certificate under current zone_c_digest '{self.zone_c_digest}' "
                        f"(current status: {status_str})."
                    ),
                    evidence={"tool_digest": tool_digest, "status": status_str},
                )
            )
        else:
            in_env, env_violations = self._check_envelope_strict(
                candidate.descriptors, cert.validity_envelope
            )
            if not in_env:
                ooe_fault = Fault(
                    code=CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
                    stage="dispatch",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.UNVERIFIABLE,
                    message=(
                        f"Candidate '{candidate.candidate_digest}' drifted outside tool "
                        f"validity_envelope: {list(env_violations)}"
                    ),
                    evidence={
                        "tool_digest": tool_digest,
                        "violations": list(env_violations),
                        "revoked_status": (
                            QualificationStatus.REVOKED_OUT_OF_ENVELOPE.value
                            if auto_revoke_on_ooe
                            else None
                        ),
                    },
                )
                faults.append(ooe_fault)
                if auto_revoke_on_ooe:
                    rev_cert_id = content_digest(
                        {
                            "tool_digest": tool_digest,
                            "zone_c_digest": self.zone_c_digest,
                            "status": QualificationStatus.REVOKED_OUT_OF_ENVELOPE.value,
                            "candidate_digest": candidate.candidate_digest,
                            "violations": list(env_violations),
                            "parent_certificate_id": cert.certificate_id,
                        },
                        prefix="cert",
                    )
                    rev_cert = QualificationCertificate(
                        certificate_id=rev_cert_id,
                        tool_digest=tool_digest,
                        zone_c_digest=self.zone_c_digest,
                        domain_pack_id=self.pack.pack_id,
                        status=QualificationStatus.REVOKED_OUT_OF_ENVELOPE,
                        validity_envelope=cert.validity_envelope,
                        tier0_checks=cert.tier0_checks,
                        n_calibration_points=cert.n_calibration_points,
                        max_error=cert.max_error,
                        q95_error=cert.q95_error,
                        signed_bias=cert.signed_bias,
                        speedup=cert.speedup,
                        calibration_cost=cert.calibration_cost,
                        faults=tuple([*cert.faults, ooe_fault]),
                    )
                    self.journal.put_certificate(rev_cert)
            else:
                error_band = cert.max_error

        fn, _ = self._sandboxed_callables(tool)
        t0 = time.perf_counter()
        raw_out = fn(candidate.canonical_payload, spec.objectives)
        elapsed = time.perf_counter() - t0
        metrics = {
            k: float(v)
            for k, v in raw_out.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }

        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=f"qualified_tool:{tool.name}:{tool.version}",
            metrics=metrics,
            evidence_source=EvidenceSource.QUALIFIED_TOOL,
            postflight_faults=tuple(faults),
            cost=CostVector(oracle_calls=0, compute_sec=elapsed, wall_sec=elapsed),
            tool_digest=tool_digest,
            error_band=error_band,
        )
