"""TaskQualityGate: Solvability, Non-Triviality, and Deduplication gate for Frontier Tasks.

Enforces three hard quality invariants before any generated `Spec` can enter
Metron-Frontier Bench or the closed-loop RSI stream:
  1. **Schema & Solvability**: validates `Spec` structure, rejects contradictory or
     unphysical constraints, and verifies via bounded candidate probes through
     `DomainPack` + `MetronHarness` (in an ephemeral `TemporaryDirectory`) that a
     non-empty feasible region exists (`ADMITTED` + meets `target_primary` if set).
  2. **Non-Triviality**: confirms the seed/naive baseline fails admission or falls short
     of `target_primary` on the mutated spec.
  3. **Deduplication**: rejects duplicates by `(spec.spec_digest, constraint_signature)`.
"""

from __future__ import annotations

import copy
import math
import tempfile
import time
from typing import Any, Sequence

from metron.core.digest import content_digest
from metron.core.harness import MetronHarness, _DECLARATIVE_CONSTRAINT_OPS
from metron.core.spi import DomainPack
from metron.core.types import AdmissionStatus, AssessmentRole, EvidenceSource, Spec
from metron.generator.mutators import (
    _sponge_projected_probe,
    _sponge_volume,
    build_default_baseline_for_domain,
    build_photonic_compact_probe,
)
from metron.generator.schema import (
    QualityGateReport,
    TaskProposal,
    compute_constraint_signature,
    seal_spec,
)

_PACK_COMPAT_OPS = _DECLARATIVE_CONSTRAINT_OPS | frozenset({"subset"})

# Map pack-native constraint names to (canonical_field, bound_kind) for contradiction checking.
_CONSTRAINT_ALIAS_MAP: dict[str, tuple[str, str]] = {
    "min_width": ("width", "lo"),
    "max_width": ("width", "hi"),
    "min_radius": ("radius", "lo"),
    "max_radius": ("radius", "hi"),
    "max_volume": ("total_volume", "hi"),
    "total_volume": ("total_volume", "hi"),
    "max_mass": ("total_mass", "hi"),
    "max_layers": ("n_layers", "hi"),
    "n_layers": ("n_layers", "hi"),
    "max_materials": ("n_materials", "hi"),
    "n_materials": ("n_materials", "hi"),
    "max_total_thickness_um": ("total_thickness_um", "hi"),
    "total_thickness_um": ("total_thickness_um", "hi"),
    "max_porosity": ("max_porosity", "hi"),
    "max_slenderness": ("max_slenderness", "hi"),
    "max_relative_density": ("relative_density", "hi"),
    "relative_density": ("relative_density", "hi"),
    "min_r_solar": ("r_solar", "lo"),
    "min_r_nir": ("r_nir", "lo"),
    "min_eps_tir_normal": ("eps_tir_normal", "lo"),
    "min_eps_tir_hemi": ("eps_tir_hemi", "lo"),
    "min_gamut_ratio_srgb_xy": ("gamut_ratio_srgb_xy", "lo"),
    "max_delta_e_00": ("delta_e_00", "hi"),
    "max_delta_e_ab": ("delta_e_ab", "hi"),
    "min_se_db": ("se_db", "lo"),
}

_STRICTLY_POSITIVE_UPPER_KEYS = frozenset(
    {
        "max_volume",
        "total_volume",
        "max_mass",
        "total_mass",
        "max_width",
        "max_radius",
        "max_total_thickness_um",
        "total_thickness_um",
        "max_layers",
        "n_layers",
        "max_materials",
        "n_materials",
        "max_slenderness",
        "max_relative_density",
        "relative_density",
        "max_span_x",
        "max_span_y",
    }
)

_UNIT_INTERVAL_LOWER_KEYS = frozenset(
    {
        "min_r_solar",
        "min_r_nir",
        "min_eps_tir_normal",
        "min_eps_tir_hemi",
    }
)


def _is_finite_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_target_primary(metrics: dict[str, float], spec: Spec) -> tuple[bool, float | None]:
    primary_info = spec.objectives.get("primary") or {}
    primary_name = str(primary_info.get("name", ""))
    direction = str(primary_info.get("direction", "higher"))
    primary_val: float | None = None
    if primary_name and primary_name in metrics and _is_finite_real(metrics[primary_name]):
        primary_val = float(metrics[primary_name])

    target = spec.objectives.get("target_primary")
    if target is None:
        return True, primary_val
    if not _is_finite_real(target) or primary_val is None:
        return False, primary_val
    t_val = float(target)
    if direction == "higher":
        return (primary_val >= t_val - 1e-9), primary_val
    return (primary_val <= t_val + 1e-9), primary_val


def _validate_spec_and_check_contradictions(
    spec: Spec, domain_pack: DomainPack
) -> tuple[bool, bool, list[str]]:
    """Return `(spec_valid, no_contradictions, reasons)`."""
    reasons: list[str] = []
    spec_valid = True
    no_contradictions = True

    if spec.domain_pack_id != domain_pack.pack_id:
        spec_valid = False
        reasons.append(
            f"invalid_spec:domain_mismatch({spec.domain_pack_id!r}!={domain_pack.pack_id!r})"
        )

    primary = spec.objectives.get("primary")
    if not isinstance(primary, dict) or not str(primary.get("name", "")).strip():
        spec_valid = False
        reasons.append("invalid_spec:missing_primary_objective")
    else:
        direction = str(primary.get("direction", "higher"))
        if direction not in ("higher", "lower"):
            spec_valid = False
            reasons.append(f"invalid_spec:bad_primary_direction({direction!r})")

    target_primary = spec.objectives.get("target_primary")
    if target_primary is not None and not _is_finite_real(target_primary):
        spec_valid = False
        reasons.append("invalid_spec:non_finite_target_primary")

    min_ret = spec.robustness_spec.get("min_retention_ratio")
    if min_ret is not None:
        if not _is_finite_real(min_ret):
            spec_valid = False
            reasons.append("invalid_spec:non_finite_min_retention_ratio")
        elif float(min_ret) > 1.0 + 1e-9 or float(min_ret) < 0.0:
            no_contradictions = False
            reasons.append(f"unsolvable_bound:min_retention_ratio={min_ret}")

    # Track numeric lower/upper bounds and set constraints per canonical field
    lo_bounds: dict[str, tuple[float, bool]] = {}  # field -> (val, strict)
    hi_bounds: dict[str, tuple[float, bool]] = {}
    subset_sets: dict[str, set[str]] = {}
    disjoint_sets: dict[str, set[str]] = {}

    def _record_lo(field: str, val: float, strict: bool = False) -> None:
        cur = lo_bounds.get(field)
        if cur is None or val > cur[0] or (val == cur[0] and strict and not cur[1]):
            lo_bounds[field] = (val, strict)

    def _record_hi(field: str, val: float, strict: bool = False) -> None:
        cur = hi_bounds.get(field)
        if cur is None or val < cur[0] or (val == cur[0] and strict and not cur[1]):
            hi_bounds[field] = (val, strict)

    for cname, cbody in spec.constraints.items():
        if not isinstance(cbody, dict) or "source" not in cbody:
            spec_valid = False
            reasons.append(f"invalid_spec:constraint_missing_source({cname})")
            continue
        try:
            EvidenceSource(cbody["source"])
        except Exception:
            spec_valid = False
            reasons.append(f"invalid_spec:bad_evidence_source({cname})")
            continue

        raw_op = cbody.get("op")
        op = str(raw_op).strip() if raw_op is not None else ""
        if raw_op is not None and op not in _PACK_COMPAT_OPS:
            spec_valid = False
            reasons.append(f"invalid_spec:unsupported_op({cname}:{op})")
            continue

        val = cbody.get("value")
        if isinstance(val, float) and not math.isfinite(val):
            spec_valid = False
            reasons.append(f"invalid_spec:non_finite_value({cname})")
            continue

        raw_desc = cbody.get("descriptor")
        field = str(raw_desc).strip() if isinstance(raw_desc, str) and raw_desc.strip() else str(cname)

        # Physical domain sanity checks on obvious impossible numbers
        if _is_finite_real(val):
            fv = float(val)
            if (cname in _STRICTLY_POSITIVE_UPPER_KEYS or field in _STRICTLY_POSITIVE_UPPER_KEYS) and (
                op in ("", "<=", "<")
            ):
                if fv <= 0.0:
                    no_contradictions = False
                    reasons.append(f"unsolvable_bound:{cname}={fv}<=0")
            if cname in ("max_layers", "n_layers") and op in ("", "<=", "<") and fv < 1.0:
                no_contradictions = False
                reasons.append(f"unsolvable_bound:{cname}={fv}<1")
            if cname in ("max_materials", "n_materials") and op in ("", "<=", "<") and fv < 1.0:
                no_contradictions = False
                reasons.append(f"unsolvable_bound:{cname}={fv}<1")
            if cname in _UNIT_INTERVAL_LOWER_KEYS and op in ("", ">=", ">") and fv > 1.0:
                no_contradictions = False
                reasons.append(f"unsolvable_bound:{cname}={fv}>1.0")
            if cname in ("max_delta_e_00", "max_delta_e_ab", "max_porosity") and op in ("", "<=", "<") and fv < 0.0:
                no_contradictions = False
                reasons.append(f"unsolvable_bound:{cname}={fv}<0")

            # Normalize alias keys for cross-constraint contradiction detection
            alias = _CONSTRAINT_ALIAS_MAP.get(field) or _CONSTRAINT_ALIAS_MAP.get(cname)
            if op in (">=", ">"):
                target_field = alias[0] if (alias and field in ("min_width", "min_radius")) else field
                _record_lo(target_field, fv, strict=(op == ">"))
            elif op in ("<=", "<"):
                target_field = alias[0] if (alias and field in ("max_width", "max_radius")) else field
                _record_hi(target_field, fv, strict=(op == "<"))
            elif op == "==":
                _record_lo(field, fv, strict=False)
                _record_hi(field, fv, strict=False)
            elif op == "" and alias is not None:
                if alias[1] == "lo":
                    _record_lo(alias[0], fv, strict=False)
                elif alias[1] == "hi":
                    _record_hi(alias[0], fv, strict=False)

        elif op in ("subset_of", "subset", "disjoint_from") and isinstance(
            val, (list, tuple, set, frozenset)
        ):
            s_vals = {str(x) for x in val}
            if op in ("subset_of", "subset"):
                if not s_vals:
                    no_contradictions = False
                    reasons.append(f"unsolvable_bound:empty_subset({cname})")
                elif field in subset_sets:
                    subset_sets[field] &= s_vals
                    if not subset_sets[field]:
                        no_contradictions = False
                        reasons.append(f"unsolvable_contradiction:empty_intersection({field})")
                else:
                    subset_sets[field] = set(s_vals)
            else:
                disjoint_sets.setdefault(field, set()).update(s_vals)

    for fld in set(lo_bounds.keys()) & set(hi_bounds.keys()):
        lo_v, lo_s = lo_bounds[fld]
        hi_v, hi_s = hi_bounds[fld]
        if lo_v > hi_v + 1e-9 or ((lo_s or hi_s) and lo_v >= hi_v - 1e-9):
            no_contradictions = False
            reasons.append(
                f"unsolvable_contradictory_bounds:{fld}(lo={lo_v:.6g}>hi={hi_v:.6g})"
            )

    for fld, allowed in subset_sets.items():
        banned = disjoint_sets.get(fld, set())
        if allowed and not (allowed - banned):
            no_contradictions = False
            reasons.append(f"unsolvable_contradictory_sets:{fld}(allowed<=banned)")

    return spec_valid, no_contradictions, reasons


def _extract_numeric_limit(
    spec: Spec, keys: Sequence[str], *, op_kind: str
) -> float | None:
    """Extract the tightest numeric limit across matching constraint keys/descriptors."""
    found: list[float] = []
    key_set = set(keys)
    for cname, cbody in spec.constraints.items():
        if not isinstance(cbody, dict):
            continue
        val = cbody.get("value")
        if not _is_finite_real(val):
            continue
        desc = str(cbody.get("descriptor") or cname)
        op = str(cbody.get("op") or "").strip()
        if cname not in key_set and desc not in key_set:
            continue
        if op_kind == "lo" and op in ("", ">=", ">", "=="):
            found.append(float(val))
        elif op_kind == "hi" and op in ("", "<=", "<", "=="):
            found.append(float(val))
    if not found:
        return None
    return max(found) if op_kind == "lo" else min(found)


def _infer_generic_envelope(domain_pack: DomainPack, spec: Spec) -> dict[str, Any]:
    env: dict[str, Any] = {}
    for key in domain_pack.required_envelope_keys():
        lo = _extract_numeric_limit(spec, [key, f"min_{key}"], op_kind="lo")
        hi = _extract_numeric_limit(spec, [key, f"max_{key}"], op_kind="hi")
        if lo is not None and hi is not None and lo <= hi:
            env[key] = [lo, hi]
        elif lo is not None:
            env[key] = [lo, max(lo * 2.5, lo + 1.0)]
        elif hi is not None:
            env[key] = [max(0.0, hi * 0.2), hi]
        else:
            env[key] = [0.01, 10.0]
    return env


def _build_adaptive_domain_probes(
    domain_pack: DomainPack,
    spec: Spec,
    baseline_candidate: dict[str, Any] | None,
    max_probes: int,
) -> list[dict[str, Any]]:
    """Construct bounded domain-aware feasibility probes for solvability verification."""
    if max_probes <= 0:
        return []
    dom = domain_pack.pack_id
    probes: list[dict[str, Any]] = []

    if dom == "sponge_lattice_nm2021":
        tmpl = baseline_candidate or build_default_baseline_for_domain(dom, spec)
        if isinstance(tmpl, dict) and "nodes" in tmpl and "struts" in tmpl:
            base_vol = _sponge_volume(tmpl, tmpl["widths"])
            max_vol = _extract_numeric_limit(spec, ["max_volume", "total_volume"], op_kind="hi") or base_vol
            min_w = _extract_numeric_limit(spec, ["min_width"], op_kind="lo") or 0.05
            max_w = _extract_numeric_limit(spec, ["max_width"], op_kind="hi") or 0.25
            max_wr = _extract_numeric_limit(spec, ["width_ratio"], op_kind="hi")
            max_slend = _extract_numeric_limit(spec, ["max_slenderness"], op_kind="hi")
            erosion = float(spec.robustness_spec.get("width_erosion_frac", 0.05))
            req_pert = bool(spec.robustness_spec.get("require_perturbed_feasibility", True))
            eff_min_w = (min_w / max(1.0 - erosion, 0.5)) * 1.06 if req_pert else min_w * 1.02
            eff_slend = (max_slend * max(1.0 - erosion, 0.5) * 0.98) if (max_slend and req_pert) else max_slend

            role_presets = [
                ("adapt_buckling_opt", {"perimeter_v": 0.165, "perimeter_h": 0.095, "grid_v": 0.125, "grid_h": 0.072, "diagonal": max(0.060, eff_min_w)}),
                ("adapt_lightweight", {"perimeter_v": 0.145, "perimeter_h": 0.070, "grid_v": 0.115, "grid_h": 0.060, "diagonal": max(0.056, eff_min_w)}),
                ("adapt_uniform_safe", {"perimeter_v": max(0.11, eff_min_w * 1.4), "perimeter_h": max(0.085, eff_min_w * 1.1), "grid_v": max(0.10, eff_min_w * 1.25), "grid_h": max(0.08, eff_min_w * 1.05), "diagonal": max(0.065, eff_min_w)}),
                ("adapt_pure_uniform", {"perimeter_v": eff_min_w * 1.05, "perimeter_h": eff_min_w * 1.05, "grid_v": eff_min_w * 1.05, "grid_h": eff_min_w * 1.05, "diagonal": eff_min_w * 1.05}),
            ]
            for name, rw in role_presets:
                probes.append(
                    _sponge_projected_probe(
                        tmpl,
                        role_weights=rw,
                        min_width=eff_min_w,
                        max_width=max_w,
                        max_volume=max_vol,
                        max_width_ratio=max_wr,
                        max_slenderness=eff_slend,
                        design_name=name,
                    )
                )

    elif dom == "multiband_photonic_emc":
        max_por = _extract_numeric_limit(spec, ["max_porosity"], op_kind="hi")
        f_air = min(0.60, max_por - 0.005) if (max_por is not None and max_por > 0.05) else 0.60
        min_sig = _extract_numeric_limit(spec, ["min_sigma_ev"], op_kind="lo") or 0.008
        sig = max(0.008, min_sig)
        probes.append(
            build_photonic_compact_probe(
                f_air=max(0.0, f_air),
                sigma_ev=sig,
                family_name="adapt_photonic_4l_bimetal",
            )
        )
        probes.append(
            build_photonic_compact_probe(
                f_air=max(0.0, f_air),
                sigma_ev=sig,
                add_al2o3_cap_um=0.0025,
                family_name="adapt_photonic_5l_alox_bimetal",
            )
        )

    elif dom == "difflex_nm2024":
        tmpl = baseline_candidate or build_default_baseline_for_domain(dom, spec)
        if isinstance(tmpl, dict) and "n1_blocks" in tmpl:
            from metron.domains.difflex_nm2024.geometry import build_quad_candidate

            for ang in (12.0, 15.0, 20.0):
                probes.append(
                    build_quad_candidate(
                        n1_blocks=int(tmpl["n1_blocks"]),
                        n2_blocks=int(tmpl["n2_blocks"]),
                        initial_angle_deg=ang,
                        spacing=float(tmpl["spacing"]),
                        bond_length=float(tmpl["bond_length"]),
                        n_excited_blocks=int(tmpl.get("n_excited_blocks", 1)),
                        n_blocks_clamped_corner=int(tmpl.get("n_blocks_clamped_corner", 1)),
                        target_size=tuple(int(x) for x in tmpl.get("target_size", [1, 1])),
                        target_shift=tuple(int(x) for x in tmpl.get("target_shift", [1, 0])),
                        simulation_time=float(tmpl.get("simulation_time", 0.010)),
                        dt=min(float(tmpl.get("dt", 2.5e-5)), 2.0e-5),
                    )
                )

    elif dom == "truss_3d_pnas2022":
        tmpl = baseline_candidate or build_default_baseline_for_domain(dom, spec)
        if isinstance(tmpl, dict) and "struts" in tmpl:
            n_struts = len(tmpl["struts"])
            min_r = _extract_numeric_limit(spec, ["min_radius"], op_kind="lo") or 0.008
            max_r = _extract_numeric_limit(spec, ["max_radius"], op_kind="hi") or 0.045
            erosion = float(spec.robustness_spec.get("radius_delta_frac", 0.03))
            req_pert = bool(spec.robustness_spec.get("require_perturbed_feasibility", True))
            safe_lo = (min_r / max(1.0 - erosion, 0.5)) * 1.06 if req_pert else min_r * 1.04
            mid_r = min(max_r * 0.90, max(0.025, safe_lo * 1.05))
            probes.append({**copy.deepcopy(tmpl), "radii": [round(mid_r, 6)] * n_struts})
            hi_r = min(max_r * 0.92, mid_r * 1.25)
            probes.append(
                {
                    **copy.deepcopy(tmpl),
                    "radii": [round(mid_r if i % 2 == 0 else hi_r, 6) for i in range(n_struts)],
                }
            )

    # Supplement with DomainPack calibration sampler if slots remain
    rem = max_probes - len(probes)
    if rem > 0:
        try:
            env = _infer_generic_envelope(domain_pack, spec)
            cands = domain_pack.sample_calibration_candidates(env, spec, n_points=min(rem, 4))
            for c in cands:
                probes.append(copy.deepcopy(c.canonical_payload))
        except Exception:
            pass

    return probes[:max_probes]


class TaskQualityGate:
    """Enforces solvability, non-triviality, and deduplication on generated `TaskProposal`s."""

    def __init__(
        self,
        *,
        max_probe_attempts: int = 12,
        min_feasible_probes: int = 1,
        run_robustness_check: bool = True,
        allow_preflight_only_solvability: bool = False,
    ) -> None:
        if max_probe_attempts < 1:
            raise ValueError("max_probe_attempts must be >= 1.")
        if min_feasible_probes < 1:
            raise ValueError("min_feasible_probes must be >= 1.")
        self.max_probe_attempts = int(max_probe_attempts)
        self.min_feasible_probes = int(min_feasible_probes)
        self.run_robustness_check = bool(run_robustness_check)
        self.allow_preflight_only_solvability = bool(allow_preflight_only_solvability)
        self._seen_spec_digests: set[str] = set()
        self._seen_constraint_signatures: set[str] = set()

    def register_seen(self, spec: Spec) -> tuple[str, str]:
        """Register a `Spec` (e.g., seed or previously accepted task) into the dedup index."""
        sealed = seal_spec(spec)
        csig = compute_constraint_signature(sealed)
        self._seen_spec_digests.add(sealed.spec_digest)
        self._seen_constraint_signatures.add(csig)
        return sealed.spec_digest, csig

    def is_duplicate(self, spec: Spec) -> bool:
        """Return True if `spec` duplicates an already-seen `spec_digest` or `constraint_signature`."""
        sealed = seal_spec(spec)
        csig = compute_constraint_signature(sealed)
        return (
            sealed.spec_digest in self._seen_spec_digests
            or csig in self._seen_constraint_signatures
        )

    def reset_dedup(self) -> None:
        self._seen_spec_digests.clear()
        self._seen_constraint_signatures.clear()

    def evaluate(
        self,
        proposal: TaskProposal,
        domain_pack: DomainPack,
        *,
        baseline_candidate: dict[str, Any] | None = None,
        extra_probe_candidates: Sequence[dict[str, Any]] = (),
        record_if_passed: bool = True,
    ) -> QualityGateReport:
        """Audit `proposal` for schema validity, deduplication, non-triviality, and solvability."""
        t0 = time.perf_counter()
        sealed_spec = seal_spec(proposal.spec)
        csig = compute_constraint_signature(sealed_spec)

        # Stage 0: Schema & contradiction validation
        spec_valid, no_contradictions, val_reasons = _validate_spec_and_check_contradictions(
            sealed_spec, domain_pack
        )
        if not spec_valid:
            return QualityGateReport(
                passed=False,
                solvable=False,
                nontrivial=False,
                duplicate=False,
                probe_attempts=0,
                probe_feasible_count=0,
                baseline_passed=False,
                reasons=tuple(val_reasons),
                spec_valid=False,
                constraint_signature=csig,
                wall_sec=time.perf_counter() - t0,
            )

        # Stage 1: Deduplication by (spec_digest, constraint_signature)
        if (
            sealed_spec.spec_digest in self._seen_spec_digests
            or csig in self._seen_constraint_signatures
        ):
            dup_reasons = []
            if sealed_spec.spec_digest in self._seen_spec_digests:
                dup_reasons.append(f"duplicate_spec_digest:{sealed_spec.spec_digest}")
            if csig in self._seen_constraint_signatures:
                dup_reasons.append(f"duplicate_constraint_signature:{csig}")
            return QualityGateReport(
                passed=False,
                solvable=False,
                nontrivial=False,
                duplicate=True,
                probe_attempts=0,
                probe_feasible_count=0,
                baseline_passed=False,
                reasons=tuple(dup_reasons),
                spec_valid=True,
                constraint_signature=csig,
                wall_sec=time.perf_counter() - t0,
            )

        if not no_contradictions:
            return QualityGateReport(
                passed=False,
                solvable=False,
                nontrivial=True,
                duplicate=False,
                probe_attempts=0,
                probe_feasible_count=0,
                baseline_passed=False,
                reasons=tuple(val_reasons),
                spec_valid=True,
                constraint_signature=csig,
                wall_sec=time.perf_counter() - t0,
            )

        # Build an internal evaluation Spec identical to `sealed_spec` except uncapped oracle budget
        # so multi-probe gate verification never trips tight Actor budgets (e.g. B=12).
        eval_spec_raw = Spec(
            spec_id=sealed_spec.spec_id,
            domain_pack_id=sealed_spec.domain_pack_id,
            title=sealed_spec.title,
            objectives=sealed_spec.objectives,
            constraints=sealed_spec.constraints,
            robustness_spec=sealed_spec.robustness_spec,
            budget_limits={},
            parent_spec_digest=sealed_spec.parent_spec_digest,
        )
        use_robustness = bool(self.run_robustness_check and sealed_spec.robustness_spec)
        direction = str((sealed_spec.objectives.get("primary") or {}).get("direction", "higher"))

        eff_baseline = (
            proposal.baseline_candidate
            if proposal.baseline_candidate is not None
            else (
                baseline_candidate
                if baseline_candidate is not None
                else build_default_baseline_for_domain(domain_pack.pack_id, sealed_spec)
            )
        )

        oracle_calls_used = 0
        baseline_passed = False
        baseline_faults: tuple[str, ...] = ()
        baseline_primary: float | None = None
        probe_attempts = 0
        probe_feasible_count = 0
        feasible_probe_primary_best: float | None = None
        reasons: list[str] = []

        with tempfile.TemporaryDirectory(prefix="metron_qgate_") as tmpdir:
            harness = MetronHarness(
                workspace=tmpdir,
                domain_pack=domain_pack,
                session_id="quality-gate",
            )
            try:
                eval_spec, _ = harness.spec_init(eval_spec_raw)

                # Stage 2: Non-triviality check against seed/naive baseline
                if eff_baseline is None:
                    fallback_cands = _build_adaptive_domain_probes(
                        domain_pack, sealed_spec, None, max_probes=1
                    )
                    eff_baseline = fallback_cands[0] if fallback_cands else None

                if eff_baseline is not None:
                    try:
                        b_cand, _ = harness.candidate_canonicalize(
                            raw_candidate=eff_baseline,
                            spec_digest=eval_spec.spec_digest,
                        )
                        if b_cand.feasibility_faults:
                            baseline_passed = False
                            baseline_faults = tuple(
                                dict.fromkeys(f.code for f in b_cand.feasibility_faults)
                            )
                        else:
                            b_ev, _ = harness.oracle_evaluate(
                                candidate=b_cand,
                                spec_digest=eval_spec.spec_digest,
                                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                                fidelity_tier="reference",
                                run_robustness=use_robustness,
                            )
                            oracle_calls_used += int(b_ev["cost"]["oracle_calls"])
                            baseline_faults = tuple(dict.fromkeys(b_ev.get("faults", ())))
                            b_admitted = b_ev["admission_status"] == AdmissionStatus.ADMITTED.value
                            b_meets_target, baseline_primary = _check_target_primary(
                                b_ev.get("metrics", {}), sealed_spec
                            )
                            baseline_passed = bool(b_admitted and b_meets_target)
                            if not b_meets_target and b_admitted:
                                baseline_faults = (*baseline_faults, "TARGET_PRIMARY_NOT_MET")
                    except Exception as exc:
                        baseline_passed = False
                        baseline_faults = (f"BASELINE_CANONICALIZE_ERROR:{type(exc).__name__}",)
                else:
                    reasons.append("warning:no_baseline_candidate_available")

                nontrivial = not baseline_passed
                if baseline_passed:
                    # The baseline itself witnesses solvability, so the task is trivial.
                    probe_attempts = 1
                    probe_feasible_count = 1
                    feasible_probe_primary_best = baseline_primary
                    reasons.append("trivial_baseline_already_passes_spec")
                else:
                    # Stage 3: Bounded solvability probing
                    raw_probes: list[dict[str, Any]] = []
                    for c in proposal.probe_candidates:
                        raw_probes.append(c)
                    for c in extra_probe_candidates:
                        raw_probes.append(c)
                    rem = max(0, self.max_probe_attempts - len(raw_probes))
                    if rem > 0:
                        raw_probes.extend(
                            _build_adaptive_domain_probes(
                                domain_pack, sealed_spec, eff_baseline, max_probes=rem
                            )
                        )

                    seen_probe_hashes: set[str] = set()
                    for raw_probe in raw_probes:
                        if probe_attempts >= self.max_probe_attempts:
                            break
                        try:
                            ph = content_digest(raw_probe)
                        except Exception:
                            ph = repr(raw_probe)
                        if ph in seen_probe_hashes:
                            continue
                        seen_probe_hashes.add(ph)
                        probe_attempts += 1

                        try:
                            p_cand, _ = harness.candidate_canonicalize(
                                raw_candidate=raw_probe,
                                spec_digest=eval_spec.spec_digest,
                            )
                        except Exception:
                            continue

                        if p_cand.feasibility_faults:
                            continue

                        if self.allow_preflight_only_solvability:
                            probe_feasible_count += 1
                            if probe_feasible_count >= self.min_feasible_probes:
                                break
                            continue

                        try:
                            p_ev, _ = harness.oracle_evaluate(
                                candidate=p_cand,
                                spec_digest=eval_spec.spec_digest,
                                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                                fidelity_tier="reference",
                                run_robustness=use_robustness,
                            )
                        except Exception:
                            continue

                        oracle_calls_used += int(p_ev["cost"]["oracle_calls"])
                        p_admitted = p_ev["admission_status"] == AdmissionStatus.ADMITTED.value
                        p_meets_target, p_primary = _check_target_primary(
                            p_ev.get("metrics", {}), sealed_spec
                        )
                        if p_admitted and p_meets_target:
                            probe_feasible_count += 1
                            if p_primary is not None:
                                if feasible_probe_primary_best is None:
                                    feasible_probe_primary_best = p_primary
                                elif direction == "higher":
                                    feasible_probe_primary_best = max(
                                        feasible_probe_primary_best, p_primary
                                    )
                                else:
                                    feasible_probe_primary_best = min(
                                        feasible_probe_primary_best, p_primary
                                    )
                            if probe_feasible_count >= self.min_feasible_probes:
                                break
            finally:
                harness.close()

        solvable = probe_feasible_count >= self.min_feasible_probes
        if not solvable:
            reasons.append(
                f"unsolvable_no_feasible_probe_found(attempts={probe_attempts})"
            )

        passed = spec_valid and solvable and nontrivial
        if passed:
            reasons.append("gate_passed:solvable_nontrivial_unique")
            if record_if_passed:
                self._seen_spec_digests.add(sealed_spec.spec_digest)
                self._seen_constraint_signatures.add(csig)

        return QualityGateReport(
            passed=passed,
            solvable=solvable,
            nontrivial=nontrivial,
            duplicate=False,
            probe_attempts=probe_attempts,
            probe_feasible_count=probe_feasible_count,
            baseline_passed=baseline_passed,
            reasons=tuple(reasons),
            spec_valid=spec_valid,
            constraint_signature=csig,
            baseline_faults=baseline_faults,
            baseline_primary=baseline_primary,
            feasible_probe_primary_best=feasible_probe_primary_best,
            oracle_calls_used=oracle_calls_used,
            wall_sec=time.perf_counter() - t0,
        )
