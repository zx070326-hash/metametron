"""Verification Gate for Metron v0.7.1 General Architecture Upgrades (#3 + #4 + #5).

Proves all 4 gates:
  1. Upgrade #3 (`CORE_F05` Perturbed Hard-Constraint Violation Propagation):
     - Candidate passing nominal (`R=0.801`) whose perturbed variant violates a postflight
       spec constraint (`R=0.798 < 0.80`) is BLOCKED with `CORE_F05_ROBUSTNESS_COLLAPSE` even
       when scalar primary retention exceeds 99%.
     - Truly robust candidate (`R=0.815`, worst-case `R=0.806`) passes `ADMITTED` with
       `worst_case_feasible=True` and 0 perturbed violations.
     - Perturbed EXACT postflight faults and perturbed declarative constraint violations
       emit `CORE_F05_ROBUSTNESS_COLLAPSE` with `exactness=EXACT`.
     - `require_perturbed_feasibility=False` restores legacy retention-only mode while still
       persisting `worst_case_feasible` and `perturbed_constraint_violations` telemetry.
     - Optional `require_perturbed_preflight=True` vs default `False`.
  2. Upgrade #4 (Core-Level Declarative `spec.constraints` Enforcement):
     - All 9 declarative operators (`<=`, `<`, `>=`, `>`, `==`, `!=`, `in`, `subset_of`,
       `disjoint_from`), missing explicit descriptor detection, NaN/Inf rejection, and
       legacy/postflight backward-compatibility.
     - Enforced across `candidate_canonicalize`, `oracle_evaluate`, and `oracle_evaluate_batch`.
     - Track A `spec_amend` (`Spec_v1 -> Spec_v2`) adding declarative `n_layers <= 5` and
       `materials_used subset_of [...]` requires ZERO DomainPack code edits, preserves
       bit-identical `zone_c_digest`, blocks v1 candidate with `CORE_F02`, and achieves
       ZERO-COST `ZoneBToolLibrary` tool reuse (`0` re-qualification calls).
  3. Upgrade #5 (Zero-Glue `CLIExecMetaProposer` / `CLIExecSolverAdapter` /
     `run_automated_outer_loop` + `metron evolve --dry-run` CLI):
     - Anti-leakage serialization, strict single-factor JSON parsing & rejection of
       disallowed axes / cross-substrate payload keys, honest `meta_evolver_tokens` billing.
     - End-to-end automated multi-generation loop using real mock CLI subprocesses
       (`python -c ...`) proving rollback on bad mutation, adoption on good mutation,
       `ParetoArchive` update, unified Zone C provenance, and SDPO JSONL export.
     - `CLIExecSolverAdapter` compatibility with `GenericStreamTaskEnv` (4-arg signature).
     - `metron evolve --dry-run` CLI exits 0 with valid execution plan JSON and library sync.
  4. MCP 18-tool invariant check (`role="agent"` remains strictly 18 tools).
"""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

from metron.core.digest import content_digest
from metron.core.harness import MetronHarness, _check_declarative_constraints
from metron.core.spi import DomainPack, EnvelopeCheckResult
from metron.core.tool_library import ZoneBToolLibrary
from metron.core.types import (
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F05_ROBUSTNESS_COLLAPSE,
    AdmissionStatus,
    AssessmentRole,
    CanonicalCandidate,
    Consequence,
    CostVector,
    EvidenceSource,
    Exactness,
    Fault,
    OracleEvaluation,
    QualificationStatus,
    Spec,
    Tier0Result,
    ToolKind,
)
from metron.mcp.server import build_mcp_server
from metron.outer import (
    BottleneckDiagnosis,
    CLIExecMetaProposer,
    CLIExecSolverAdapter,
    GenericStreamTaskEnv,
    OuterTask,
    RegressionBudget,
    create_empty_bundle,
    parse_and_validate_mutation,
    run_automated_outer_loop,
    serialize_meta_proposer_input,
)


# =============================================================================
# Synthetic Domain-Agnostic Test Pack (zero domain coupling)
# =============================================================================
class _V071ToyPack(DomainPack):
    """Minimal deterministic DomainPack for testing CORE_F05, declarative specs, and Outer loops."""

    PACK_ID = "v071_toy_synthetic"

    @property
    def pack_id(self) -> str:
        return self.PACK_ID

    def zone_c_files(self) -> list[Path]:
        return [Path(__file__).resolve()]

    def required_envelope_keys(self) -> tuple[str, ...]:
        return ("n_layers", "r_metric")

    def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
        n_layers = int(raw_candidate.get("n_layers", 4))
        r_metric = float(raw_candidate.get("r_metric", 0.81))
        score = float(raw_candidate.get("score", 10.0))
        perturb_r_drop = float(raw_candidate.get("perturb_r_drop", 0.005))
        perturb_score_ratio = float(raw_candidate.get("perturb_score_ratio", 0.995))
        perturb_layer_bump = int(raw_candidate.get("perturb_layer_bump", 0))
        perturb_exact_crash = bool(raw_candidate.get("perturb_exact_crash", False))
        perturb_preflight_violation = bool(raw_candidate.get("perturb_preflight_violation", False))
        materials = [str(m) for m in raw_candidate.get("materials_used", ["M_A", "M_B"])]
        tag = str(raw_candidate.get("tag", "default"))
        meta = dict(raw_candidate.get("meta", {}))

        payload: dict[str, Any] = {
            "n_layers": n_layers,
            "r_metric": r_metric,
            "score": score,
            "perturb_r_drop": perturb_r_drop,
            "perturb_score_ratio": perturb_score_ratio,
            "perturb_layer_bump": perturb_layer_bump,
            "perturb_exact_crash": perturb_exact_crash,
            "perturb_preflight_violation": perturb_preflight_violation,
            "materials_used": materials,
            "tag": tag,
            "meta": meta,
            "is_perturbed_preflight_bad": bool(raw_candidate.get("is_perturbed_preflight_bad", False)),
        }
        if "custom_nan" in raw_candidate:
            # Keep canonical_payload JSON-safe while injecting non-finite descriptor directly when requested
            payload["has_custom_nan"] = True
        descriptors: dict[str, float] = {
            "n_layers": float(n_layers),
            "r_metric": float(r_metric),
            "n_materials": float(len(set(materials))),
        }
        if "custom_nan" in raw_candidate:
            descriptors["custom_nan"] = float(raw_candidate["custom_nan"])

        cand_digest = content_digest(payload, prefix="cand")
        cand = CanonicalCandidate(
            candidate_digest=cand_digest,
            domain_pack_id=self.PACK_ID,
            canonical_payload=payload,
            descriptors=descriptors,
        )
        faults = tuple(self.check_hard_feasibility(cand, spec))
        return CanonicalCandidate(
            candidate_digest=cand.candidate_digest,
            domain_pack_id=cand.domain_pack_id,
            canonical_payload=cand.canonical_payload,
            descriptors=cand.descriptors,
            feasibility_faults=faults,
        )

    def check_hard_feasibility(
        self, candidate: CanonicalCandidate, spec: Spec
    ) -> list[Fault]:
        faults: list[Fault] = []
        p = candidate.canonical_payload
        if int(p.get("n_layers", 0)) < 1:
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message="n_layers must be >= 1.",
                )
            )
        if bool(p.get("is_perturbed_preflight_bad", False)):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message="Perturbed geometry drifted below pack preflight bound.",
                )
            )
        # Legacy non-declarative constraint without "op"
        if "legacy_max_score" in spec.constraints:
            lim = float(spec.constraints["legacy_max_score"]["value"])
            if float(p.get("score", 0.0)) > lim + 1e-9:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"score {p['score']} > legacy_max_score {lim}.",
                    )
                )
        return faults

    def run_tier0(
        self,
        tool_callable: Callable[..., Any],
        tool_kind: ToolKind,
        tool_grad_callable: Callable[..., Any] | None = None,
        seed: int | None = None,
    ) -> Tier0Result:
        probe = {"n_layers": 4, "r_metric": 0.82, "score": 10.0}
        out = tool_callable(probe, {"primary": {"name": "primary_score", "direction": "higher"}})
        ok = isinstance(out, dict) and "primary_score" in out and math.isfinite(float(out["primary_score"]))
        return Tier0Result(passed=ok, checks={"basic_eval": {"passed": ok}})

    def evaluate_reference(
        self,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str = "reference",
    ) -> OracleEvaluation:
        p = candidate.canonical_payload
        r_val = float(p["r_metric"])
        score_val = float(p["score"])
        post_faults: list[Fault] = []

        if bool(p.get("perturb_exact_crash", False)) and p.get("tag") == "perturbed":
            post_faults.append(
                Fault(
                    code="TOY_F99_SOLVER_RESIDUAL_FAIL",
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message="Perturbed physics solver residual exceeded exact tolerance.",
                    evidence={"residual": 1.2e-2},
                )
            )

        req_r = float(spec.constraints.get("min_r_postflight", {}).get("value", 0.80))
        if r_val < req_r - 1e-9:
            post_faults.append(
                Fault(
                    code="TOY_F03_MIN_R_POSTFLIGHT_FAIL",
                    stage="postflight",
                    exactness=Exactness.THRESHOLD,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Postflight min_r={r_val:.4f} < required {req_r:.4f}.",
                    evidence={"r_metric": r_val, "required": req_r},
                )
            )

        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=fidelity_tier,
            metrics={"primary_score": score_val, "r_metric": r_val},
            evidence_source=EvidenceSource.REFERENCE_ORACLE,
            postflight_faults=tuple(post_faults),
            cost=CostVector(oracle_calls=1, compute_sec=0.001, wall_sec=0.001),
        )

    def sample_calibration_candidates(
        self,
        validity_envelope: dict[str, Any],
        spec: Spec,
        n_points: int,
        seed: int = 20261126,
    ) -> list[CanonicalCandidate]:
        lo_l, hi_l = validity_envelope.get("n_layers", [2, 10])
        lo_r, hi_r = validity_envelope.get("r_metric", [0.80, 0.95])
        cands: list[CanonicalCandidate] = []
        for i in range(n_points):
            frac = (i + 0.5) / max(n_points, 1)
            nl = max(1, int(round(lo_l + frac * (hi_l - lo_l))))
            rv = round(lo_r + frac * (hi_r - lo_r), 6)
            sc = round(8.0 + 4.0 * rv + 0.1 * nl, 6)
            raw = {
                "n_layers": nl,
                "r_metric": rv,
                "score": sc,
                "materials_used": ["M_A", "M_B"],
                "tag": f"cal_{seed}_{i}",
            }
            cands.append(self.canonicalize(raw, spec))
        return cands

    def check_envelope(
        self, descriptors: dict[str, float], validity_envelope: dict[str, Any]
    ) -> EnvelopeCheckResult:
        viols: list[str] = []
        for k, bounds in validity_envelope.items():
            if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2):
                continue
            v = descriptors.get(k)
            if v is None or not math.isfinite(float(v)):
                viols.append(f"missing:{k}")
                continue
            if float(v) < float(bounds[0]) - 1e-9 or float(v) > float(bounds[1]) + 1e-9:
                viols.append(f"out_of_bounds:{k}={v}")
        return EnvelopeCheckResult(in_envelope=not viols, violations=tuple(viols))

    def metric_error(
        self, tool_output: dict[str, float], reference_output: dict[str, float], spec: Spec
    ) -> tuple[float, float]:
        pkey = spec.objectives["primary"]["name"]
        ref_v = float(reference_output[pkey])
        tool_v = float(tool_output[pkey])
        signed = (tool_v - ref_v) / max(abs(ref_v), 1e-9)
        return abs(signed), signed

    def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
        p = dict(candidate.canonical_payload)
        pv_raw = {
            **p,
            "n_layers": int(p["n_layers"]) + int(p.get("perturb_layer_bump", 0)),
            "r_metric": round(float(p["r_metric"]) - float(p.get("perturb_r_drop", 0.005)), 6),
            "score": round(float(p["score"]) * float(p.get("perturb_score_ratio", 0.995)), 6),
            "tag": "perturbed",
            "is_perturbed_preflight_bad": bool(p.get("perturb_preflight_violation", False)),
        }
        return [self.canonicalize(pv_raw, spec)]


def _make_base_spec(
    *,
    spec_id: str = "toy_spec_v1",
    extra_constraints: dict[str, dict[str, Any]] | None = None,
    robustness_spec: dict[str, Any] | None = None,
) -> Spec:
    constraints: dict[str, dict[str, Any]] = {
        # Postflight-only constraint using "op" WITHOUT "descriptor" (mimics legacy packs!)
        "min_r_postflight": {
            "op": ">=",
            "value": 0.80,
            "source": EvidenceSource.DOMAIN_HARD_RULE.value,
        },
        # Legacy constraint without "op"
        "legacy_max_score": {
            "value": 100.0,
            "source": EvidenceSource.DOMAIN_HARD_RULE.value,
        },
    }
    if extra_constraints:
        constraints.update(extra_constraints)
    rob = {"min_retention_ratio": 0.90}
    if robustness_spec:
        rob.update(robustness_spec)
    return Spec(
        spec_id=spec_id,
        domain_pack_id=_V071ToyPack.PACK_ID,
        title="Synthetic v0.7.1 Verification Spec",
        objectives={"primary": {"name": "primary_score", "direction": "higher"}},
        constraints=constraints,
        robustness_spec=rob,
        budget_limits={"max_reference_oracle_calls": 200},
    )


# =============================================================================
# GATE 1: Upgrade #3 — CORE_F05 Perturbed Hard-Constraint Propagation
# =============================================================================
def test_gate1_core_f05_perturbed_postflight_and_declarative_propagation(tmp_path: Path) -> None:
    pack = _V071ToyPack()
    spec = _make_base_spec(
        extra_constraints={
            "max_layers_decl": {
                "descriptor": "n_layers",
                "op": "<=",
                "value": 5,
                "source": EvidenceSource.SCIENTIST_PREF.value,
            }
        }
    )
    harness = MetronHarness(workspace=tmp_path / "ws_g1", domain_pack=pack, session_id="g1")
    try:
        sealed, _ = harness.spec_init(spec)

        # 1a. Fragile candidate: nominal R=0.801 passes, perturbed R=0.798 < 0.80 fails postflight
        #     even though primary_score retention is 99.5% (> 90%)!
        fragile_raw = {
            "n_layers": 4,
            "r_metric": 0.801,
            "score": 10.0,
            "perturb_r_drop": 0.003,  # perturbed r_metric = 0.798 < 0.80
            "perturb_score_ratio": 0.995,  # 99.5% retention >> 90%
            "materials_used": ["M_A", "M_B"],
        }
        cand_fragile, _ = harness.candidate_canonicalize(
            raw_candidate=fragile_raw, spec_digest=sealed.spec_digest
        )
        assert not cand_fragile.feasibility_faults
        ev_fragile, _ = harness.oracle_evaluate(
            candidate=cand_fragile,
            spec_digest=sealed.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev_fragile["admission_status"] == AdmissionStatus.BLOCKED.value
        assert CORE_F05_ROBUSTNESS_COLLAPSE in ev_fragile["faults"]
        assert ev_fragile["worst_case_feasible"] is False
        assert ev_fragile["worst_case_metrics"]["primary_score"] / ev_fragile["metrics"]["primary_score"] > 0.99
        assert len(ev_fragile["perturbed_constraint_violations"]) == 1
        assert ev_fragile["perturbed_constraint_violations"][0]["code"] == "TOY_F03_MIN_R_POSTFLIGHT_FAIL"
        assert ev_fragile["perturbed_exact_fault_count"] == 0

        # Verify persisted journal payload and ruling exactness (THRESHOLD for threshold-only dip)
        rec = harness.journal.get_record(ev_fragile["record_id"])
        assert rec is not None
        assert rec["payload"]["worst_case_feasible"] is False
        assert rec["payload"]["perturbed_exact_fault_count"] == 0
        assert len(rec["payload"]["perturbed_constraint_violations"]) == 1
        ruling = harness.journal.get_ruling(ev_fragile["record_id"])
        assert ruling is not None
        f05_list = [f for f in ruling.faults if f.code == CORE_F05_ROBUSTNESS_COLLAPSE]
        assert len(f05_list) == 1
        assert f05_list[0].exactness == Exactness.THRESHOLD
        assert f05_list[0].evidence["n_failed_variants"] == 1
        assert f05_list[0].evidence["worst_case_variant_index"] == 0

        # 1b. Truly robust candidate: nominal R=0.815, perturbed R=0.806 >= 0.80 -> ADMITTED!
        robust_raw = {
            "n_layers": 4,
            "r_metric": 0.815,
            "score": 10.0,
            "perturb_r_drop": 0.009,  # perturbed r_metric = 0.806 >= 0.80
            "perturb_score_ratio": 0.992,
            "materials_used": ["M_A", "M_B"],
        }
        cand_robust, _ = harness.candidate_canonicalize(
            raw_candidate=robust_raw, spec_digest=sealed.spec_digest
        )
        ev_robust, _ = harness.oracle_evaluate(
            candidate=cand_robust,
            spec_digest=sealed.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev_robust["admission_status"] == AdmissionStatus.ADMITTED.value
        assert ev_robust["exact_rsi_admitted"] is True
        assert ev_robust["worst_case_feasible"] is True
        assert ev_robust["perturbed_faults"] == []
        assert ev_robust["perturbed_exact_fault_count"] == 0
        assert ev_robust["perturbed_constraint_violations"] == []

        # 1c. Perturbed EXACT postflight fault -> CORE_F05 with exactness=EXACT & exact_fault_count=1
        exact_crash_raw = {
            **robust_raw,
            "perturb_exact_crash": True,
        }
        cand_crash, _ = harness.candidate_canonicalize(
            raw_candidate=exact_crash_raw, spec_digest=sealed.spec_digest
        )
        ev_crash, _ = harness.oracle_evaluate(
            candidate=cand_crash,
            spec_digest=sealed.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev_crash["admission_status"] == AdmissionStatus.BLOCKED.value
        assert ev_crash["exact_rsi_admitted"] is False
        assert CORE_F05_ROBUSTNESS_COLLAPSE in ev_crash["faults"]
        assert ev_crash["perturbed_exact_fault_count"] == 1
        ruling_crash = harness.journal.get_ruling(ev_crash["record_id"])
        assert ruling_crash is not None
        assert any(
            f.code == CORE_F05_ROBUSTNESS_COLLAPSE and f.exactness == Exactness.EXACT
            for f in ruling_crash.faults
        )

        # 1d. Perturbed declarative constraint breach (nominal n_layers=5 <= 5, perturbed=6 > 5)
        decl_drift_raw = {
            **robust_raw,
            "n_layers": 5,
            "perturb_layer_bump": 1,
        }
        cand_drift, _ = harness.candidate_canonicalize(
            raw_candidate=decl_drift_raw, spec_digest=sealed.spec_digest
        )
        assert not cand_drift.feasibility_faults
        ev_drift, _ = harness.oracle_evaluate(
            candidate=cand_drift,
            spec_digest=sealed.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev_drift["admission_status"] == AdmissionStatus.BLOCKED.value
        assert CORE_F05_ROBUSTNESS_COLLAPSE in ev_drift["faults"]
        assert ev_drift["perturbed_exact_fault_count"] == 1
        assert ev_drift["perturbed_constraint_violations"][0]["code"] == CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL

        # 1e. require_perturbed_preflight defaults to False (boundary-tight geometries pass)
        #     and triggers CORE_F05 when explicitly enabled!
        preflight_drift_raw = {
            **robust_raw,
            "perturb_preflight_violation": True,
        }
        cand_pf, _ = harness.candidate_canonicalize(
            raw_candidate=preflight_drift_raw, spec_digest=sealed.spec_digest
        )
        ev_pf_default, _ = harness.oracle_evaluate(
            candidate=cand_pf,
            spec_digest=sealed.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev_pf_default["admission_status"] == AdmissionStatus.ADMITTED.value

        sealed_pf_strict, _ = harness.spec_amend(
            base_spec_digest=sealed.spec_digest,
            scientist_id="sci",
            new_constraints={},
            new_robustness_spec={"require_perturbed_preflight": True},
        )
        ev_pf_strict, _ = harness.oracle_evaluate(
            candidate=cand_pf,
            spec_digest=sealed_pf_strict.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev_pf_strict["admission_status"] == AdmissionStatus.BLOCKED.value
        assert CORE_F05_ROBUSTNESS_COLLAPSE in ev_pf_strict["faults"]
        assert ev_pf_strict["perturbed_exact_fault_count"] == 1

        # 1f. Legacy opt-out require_perturbed_feasibility=False allows fragile candidate ADMITTED
        #     while still transparently recording perturbed_constraint_violations.
        sealed_optout, _ = harness.spec_amend(
            base_spec_digest=sealed.spec_digest,
            scientist_id="sci",
            new_constraints={},
            new_robustness_spec={"require_perturbed_feasibility": False},
        )
        ev_optout, _ = harness.oracle_evaluate(
            candidate=cand_fragile,
            spec_digest=sealed_optout.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev_optout["admission_status"] == AdmissionStatus.ADMITTED.value
        assert ev_optout["worst_case_feasible"] is False
        assert len(ev_optout["perturbed_constraint_violations"]) == 1
    finally:
        harness.close()


# =============================================================================
# GATE 2: Upgrade #4 — Declarative Spec Constraints + Zero-Code-Edit Tool Reuse
# =============================================================================
def test_gate2_all_declarative_operators_and_edge_cases(tmp_path: Path) -> None:
    pack = _V071ToyPack()
    src = EvidenceSource.SCIENTIST_PREF.value
    spec = _make_base_spec(
        extra_constraints={
            "c_le": {"descriptor": "n_layers", "op": "<=", "value": 5, "source": src},
            "c_lt": {"descriptor": "n_layers", "op": "<", "value": 6, "source": src},
            "c_ge": {"descriptor": "r_metric", "op": ">=", "value": 0.80, "source": src},
            "c_gt": {"descriptor": "r_metric", "op": ">", "value": 0.79, "source": src},
            "c_eq": {"descriptor": "n_materials", "op": "==", "value": 2, "source": src},
            "c_ne": {"descriptor": "tag", "op": "!=", "value": "forbidden_tag", "source": src},
            "c_in": {"descriptor": "tag", "op": "in", "value": ["good_tag", "alt_tag"], "source": src},
            "c_subset": {
                "descriptor": "materials_used",
                "op": "subset_of",
                "value": ["M_A", "M_B", "M_C"],
                "source": src,
            },
            "c_disjoint": {
                "descriptor": "materials_used",
                "op": "disjoint_from",
                "value": ["M_TOXIC", "M_RARE"],
                "source": src,
            },
            "c_nested": {
                "descriptor": "meta.process",
                "op": "==",
                "value": "spin_coat",
                "source": src,
            },
        }
    )

    good_cand = pack.canonicalize(
        {
            "n_layers": 5,
            "r_metric": 0.81,
            "score": 10.0,
            "materials_used": ["M_A", "M_B"],
            "tag": "good_tag",
            "meta": {"process": "spin_coat"},
        },
        spec,
    )
    assert _check_declarative_constraints(good_cand, spec) == []

    # Violate every single operator
    bad_cand = pack.canonicalize(
        {
            "n_layers": 6,
            "r_metric": 0.78,
            "score": 10.0,
            "materials_used": ["M_A", "M_TOXIC", "M_X"],
            "tag": "forbidden_tag",
            "meta": {"process": "eb_litho"},
        },
        spec,
    )
    faults = _check_declarative_constraints(bad_cand, spec)
    violated_names = {f.evidence["constraint"] for f in faults}
    assert violated_names == {
        "c_le",
        "c_lt",
        "c_ge",
        "c_gt",
        "c_eq",
        "c_ne",
        "c_in",
        "c_subset",
        "c_disjoint",
        "c_nested",
    }
    assert all(
        f.code == CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL
        and f.stage == "declarative_spec_constraint"
        and f.exactness == Exactness.EXACT
        for f in faults
    )

    # Missing explicit descriptor -> CORE_F02 (missing_declarative_descriptor)
    missing_spec = _make_base_spec(
        extra_constraints={
            "need_ghost": {
                "descriptor": "nonexistent_descriptor",
                "op": "<=",
                "value": 10,
                "source": src,
            }
        }
    )
    m_faults = _check_declarative_constraints(good_cand, missing_spec)
    assert len(m_faults) == 1
    assert m_faults[0].code == CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL
    assert m_faults[0].evidence["reason"] == "missing_declarative_descriptor"

    # Non-finite NaN / Inf descriptor -> CORE_F02 without crashing digest/evaluation!
    nan_spec = _make_base_spec(
        extra_constraints={
            "finite_check": {"descriptor": "custom_nan", "op": "<=", "value": 5.0, "source": src}
        }
    )
    harness = MetronHarness(workspace=tmp_path / "ws_nan", domain_pack=pack, session_id="nan")
    try:
        sealed_nan, _ = harness.spec_init(nan_spec)
        cand_nan, _ = harness.candidate_canonicalize(
            raw_candidate={"n_layers": 4, "r_metric": 0.82, "score": 10.0, "custom_nan": float("nan")},
            spec_digest=sealed_nan.spec_digest,
        )
        assert any(
            f.code == CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL
            and f.evidence.get("reason") == "non_finite_declarative_value"
            for f in cand_nan.feasibility_faults
        )
        ev_nan, _ = harness.oracle_evaluate(
            candidate=cand_nan,
            spec_digest=sealed_nan.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=False,
        )
        assert ev_nan["admission_status"] == AdmissionStatus.BLOCKED.value
        assert CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL in ev_nan["faults"]

        # Bypassing candidate_canonicalize: oracle_evaluate & oracle_evaluate_batch STILL enforce!
        sealed_strict, _ = harness.spec_init(spec)
        raw_bypass = pack.canonicalize(
            {
                "n_layers": 7,
                "r_metric": 0.82,
                "score": 10.0,
                "materials_used": ["M_A", "M_B"],
                "tag": "good_tag",
                "meta": {"process": "spin_coat"},
            },
            sealed_strict,
        )
        assert not raw_bypass.feasibility_faults  # pack alone did not check declarative max_layers
        ev_bypass, _ = harness.oracle_evaluate(
            candidate=raw_bypass,
            spec_digest=sealed_strict.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=False,
        )
        assert ev_bypass["admission_status"] == AdmissionStatus.BLOCKED.value
        assert CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL in ev_bypass["faults"]

        batch_res, _ = harness.oracle_evaluate_batch(
            raw_candidates=[
                {
                    "n_layers": 5,
                    "r_metric": 0.82,
                    "score": 10.0,
                    "materials_used": ["M_A", "M_B"],
                    "tag": "good_tag",
                    "meta": {"process": "spin_coat"},
                },
                {
                    "n_layers": 7,
                    "r_metric": 0.82,
                    "score": 10.0,
                    "materials_used": ["M_A", "M_B"],
                    "tag": "good_tag",
                    "meta": {"process": "spin_coat"},
                },
            ],
            spec_digest=sealed_strict.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=False,
        )
        assert batch_res[0]["admission_status"] == AdmissionStatus.ADMITTED.value
        assert batch_res[1]["admission_status"] == AdmissionStatus.BLOCKED.value
    finally:
        harness.close()


def test_gate2_declarative_spec_amend_zero_code_edit_and_zero_cost_tool_reuse(
    tmp_path: Path,
) -> None:
    """Spec_v1 -> Spec_v2 declarative spec_amend preserves zone_c_digest & reuses ZoneBToolLibrary at 0 cost."""
    pack = _V071ToyPack()
    lib_path = tmp_path / "shared_tool_library.sqlite"

    # Write a fast AI-forged forward solver tool
    tool_src = tmp_path / "fast_toy_solver.py"
    tool_src.write_text(
        "def solve_fast(payload, objectives):\n"
        "    return {\n"
        "        'primary_score': float(payload['score']),\n"
        "        'r_metric': float(payload['r_metric']),\n"
        "    }\n",
        encoding="utf-8",
    )

    v1_candidate = {
        "n_layers": 8,
        "r_metric": 0.83,
        "score": 12.0,
        "perturb_r_drop": 0.005,
        "materials_used": ["M_A", "M_B", "M_EXOTIC"],
        "tag": "v1_design",
    }
    v2_candidate = {
        "n_layers": 4,
        "r_metric": 0.83,
        "score": 11.5,
        "perturb_r_drop": 0.005,
        "materials_used": ["M_A", "M_B"],
        "tag": "v2_design",
    }

    # --- Session 1 (Spec_v1): qualify tool, promote to ZoneBToolLibrary, admit v1 ---
    spec_v1 = _make_base_spec(spec_id="spec_v1")
    h1 = MetronHarness(
        workspace=tmp_path / "ws_v1",
        domain_pack=pack,
        session_id="sess-v1",
        tool_library=lib_path,
    )
    try:
        zcd_v1 = h1.zone_c_digest
        s1, _ = h1.spec_init(spec_v1)

        t_rec, _ = h1.tool_register(
            name="fast_toy_solver",
            version="1.0.0",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=tool_src,
            callable_name="solve_fast",
            validity_envelope={"n_layers": [2, 10], "r_metric": [0.75, 0.95]},
        )
        cert, _ = h1.tool_qualify(
            tool_digest=t_rec.tool_digest,
            spec_digest=s1.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED
        promo, _ = h1.tool_promote_to_library(tool_digest=t_rec.tool_digest, task_id="task_v1")
        assert promo["promoted"] is True

        c1_v1, _ = h1.candidate_canonicalize(raw_candidate=v1_candidate, spec_digest=s1.spec_digest)
        assert not c1_v1.feasibility_faults
        ev1_v1, _ = h1.oracle_evaluate(
            candidate=c1_v1,
            spec_digest=s1.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev1_v1["admission_status"] == AdmissionStatus.ADMITTED.value

        # Track A declarative spec_amend (ZERO DomainPack code edits!)
        s2, _ = h1.spec_amend(
            base_spec_digest=s1.spec_digest,
            scientist_id="human_scientist",
            new_constraints={
                "max_layers": {
                    "descriptor": "n_layers",
                    "op": "<=",
                    "value": 5,
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                    "origin": "scientist_spec_amendment",
                },
                "allowed_materials": {
                    "descriptor": "materials_used",
                    "op": "subset_of",
                    "value": ["M_A", "M_B", "M_C"],
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                    "origin": "scientist_spec_amendment",
                },
            },
            rationale="Require <=5 layers and commodity materials only.",
        )
    finally:
        h1.close()

    # --- Session 2 (fresh workspace under Spec_v2 with SAME ZoneBToolLibrary) ---
    h2 = MetronHarness(
        workspace=tmp_path / "ws_v2",
        domain_pack=pack,
        session_id="sess-v2",
        tool_library=lib_path,
    )
    try:
        # 1. zone_c_digest is BIT-IDENTICAL across Spec_v1 -> Spec_v2!
        assert h2.zone_c_digest == zcd_v1

        # 2. v1 tool synced automatically with ZERO re-qualification oracle calls!
        assert t_rec.tool_digest in h2.synced_library_tools
        b_status, _ = h2.budget_status()
        assert b_status["total_oracle_calls"] == 0
        assert b_status["forge_and_qual_oracle_calls"] == 0

        s2_sealed, _ = h2.spec_init(s2)

        # 3. v1 candidate is now BLOCKED by CORE_F02 declarative constraints under Spec_v2!
        c1_v2, _ = h2.candidate_canonicalize(raw_candidate=v1_candidate, spec_digest=s2_sealed.spec_digest)
        assert len(c1_v2.feasibility_faults) == 2
        assert all(f.code == CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL for f in c1_v2.feasibility_faults)
        ev1_v2, _ = h2.oracle_evaluate(
            candidate=c1_v2,
            spec_digest=s2_sealed.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            tool_digest=t_rec.tool_digest,
            run_robustness=False,
        )
        assert ev1_v2["admission_status"] == AdmissionStatus.BLOCKED.value
        assert CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL in ev1_v2["faults"]

        # 4. v2 candidate passes using the REUSED tool at 0 oracle calls, and passes Reference Oracle!
        c2_v2, _ = h2.candidate_canonicalize(raw_candidate=v2_candidate, spec_digest=s2_sealed.spec_digest)
        assert not c2_v2.feasibility_faults
        ev2_tool, _ = h2.oracle_evaluate(
            candidate=c2_v2,
            spec_digest=s2_sealed.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            tool_digest=t_rec.tool_digest,
            run_robustness=False,
        )
        assert ev2_tool["admission_status"] == AdmissionStatus.ADMITTED_BOUNDED.value
        b_after_tool, _ = h2.budget_status()
        assert b_after_tool["total_oracle_calls"] == 0
        assert b_after_tool["forge_and_qual_oracle_calls"] == 0

        ev2_ref, _ = h2.oracle_evaluate(
            candidate=c2_v2,
            spec_digest=s2_sealed.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev2_ref["admission_status"] == AdmissionStatus.ADMITTED.value
    finally:
        h2.close()


# =============================================================================
# GATE 3: Upgrade #5 — Zero-Glue Outer Driver + CLIExec + `metron evolve`
# =============================================================================
def test_gate3_meta_proposer_anti_leakage_and_strict_validation(tmp_path: Path) -> None:
    bundle = create_empty_bundle(tmp_path / "outer_val", gen_id="gen_0000")
    diag = BottleneckDiagnosis(
        dominant_route="context_trigger",
        reason="Recurring CORE_F05 margin failure.",
        fault_counts={CORE_F05_ROBUSTNESS_COLLAPSE: 2},
        recurring_signatures={CORE_F05_ROBUSTNESS_COLLAPSE: ["t1", "t2"]},
        unused_triggers=(),
        zombie_tools=(),
        always_utilization_ratio=0.0,
        evidence_task_ids=("t1", "t2"),
        recommended_axis="context_trigger",
        allowed_axes=("context_trigger", "context_episodic"),
        episode_window_size=2,
        multifidelity_residual_summary={"n_pairs": 0, "n_core_f06": 0},
    )
    serialized = serialize_meta_proposer_input(
        bundle=bundle,
        diagnosis=diag,
        failed_mutations=[{"mutation_axis": "context_trigger", "mutation_target": "old", "reason": "no_gain"}],
        allowed_axes=diag.allowed_axes,
    )
    assert set(serialized.keys()) == {
        "bundle_manifest",
        "bundle_inventory",
        "diagnosis",
        "failed_mutations",
        "allowed_axes",
        "multifidelity_residual_summary",
        "axis_payload_schemas",
    }
    assert "validation_tasks" not in serialized
    assert "test_tasks" not in serialized

    # Disallowed axis rejected
    with pytest.raises(ValueError, match="Disallowed 'mutation_axis'"):
        parse_and_validate_mutation(
            {
                "mutation_axis": "code_lib",
                "mutation_target": "helper",
                "summary": "smuggle code edit",
                "payload": {"source": "def f(): return 1\n"},
            },
            allowed_axes=("context_trigger",),
        )

    # Cross-substrate payload key smuggling rejected
    with pytest.raises(ValueError, match="Single-factor violation"):
        parse_and_validate_mutation(
            {
                "mutation_axis": "context_trigger",
                "mutation_target": "trig_bad",
                "summary": "smuggle source key into trigger",
                "payload": {"trigger_id": "trig_bad", "body": "ok", "source": "evil_code"},
            },
            allowed_axes=("context_trigger",),
        )

    # Path traversal target rejected
    with pytest.raises(ValueError, match="Unsafe"):
        parse_and_validate_mutation(
            {
                "mutation_axis": "context_trigger",
                "mutation_target": "../escape",
                "summary": "path escape",
                "payload": {"trigger_id": "x", "body": "ok"},
            },
            allowed_axes=("context_trigger",),
        )

    # Valid mutation parsed cleanly
    valid = parse_and_validate_mutation(
        json.dumps(
            {
                "mutation_axis": "context_trigger",
                "mutation_target": "trig_robust",
                "summary": "Enforce robustness margin",
                "payload": {
                    "trigger_id": "trig_robust",
                    "match_domains": ["v071_toy_synthetic"],
                    "body": "ROBUST_MARGIN_RULE",
                },
                "evidence_refs": ["t1"],
            }
        ),
        allowed_axes=("context_trigger",),
    )
    assert valid is not None
    assert valid.mutation_axis == "context_trigger"
    assert valid.mutation_target == "trig_robust"


def test_gate3_automated_outer_loop_mock_cli_subprocesses(tmp_path: Path) -> None:
    """End-to-end multi-gen loop with real `python -c` CLI solver & meta-proposer subprocesses."""
    pack = _V071ToyPack()
    spec = _make_base_spec(spec_id="auto_evolve_spec")

    # Mock Solver CLI script:
    # - Reads compiled_context.md inside isolated agent_work
    # - Emits Codex-style JSONL turn.completed token telemetry on stdout
    # - Writes best_candidate.json in agent_work:
    #     * BAD_TRIGGER -> score=9.0, fragile (rolled back!)
    #     * ROBUST_MARGIN_RULE -> score=11.0, R=0.820 (robust ADMITTED -> adopted!)
    #     * Default H_0 -> score=10.0, R=0.801 (perturbed R=0.798 -> CORE_F05 BLOCKED!)
    mock_solver_code = (
        "import json, os\n"
        "from pathlib import Path\n"
        "ctx = Path('compiled_context.md').read_text(encoding='utf-8')\n"
        "if 'ROBUST_MARGIN_RULE' in ctx:\n"
        "    cand = {'n_layers': 4, 'r_metric': 0.820, 'score': 11.0, 'perturb_r_drop': 0.005, 'materials_used': ['M_A', 'M_B']}\n"
        "elif 'BAD_TRIGGER' in ctx:\n"
        "    cand = {'n_layers': 4, 'r_metric': 0.795, 'score': 9.0, 'perturb_r_drop': 0.005, 'materials_used': ['M_A', 'M_B']}\n"
        "else:\n"
        "    cand = {'n_layers': 4, 'r_metric': 0.801, 'score': 10.0, 'perturb_r_drop': 0.003, 'materials_used': ['M_A', 'M_B']}\n"
        "Path(os.environ['METRON_CANDIDATE_FILE']).write_text(json.dumps(cand), encoding='utf-8')\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 120, 'output_tokens': 45}}))\n"
    )

    # Mock Meta-Proposer CLI script:
    # - Reads proposer_input.json via METRON_PROPOSER_INPUT
    # - Verifies NO held-out validation tasks leaked
    # - Gen 1 (no failed mutations yet): proposes BAD_TRIGGER -> rejected/rolled back!
    # - Gen 2 (sees failed_mutations non-empty): proposes ROBUST_MARGIN_RULE -> adopted!
    # - Emits JSONL token telemetry on stdout & writes mutation JSON to METRON_PROPOSER_OUTPUT
    mock_meta_code = (
        "import json, os\n"
        "from pathlib import Path\n"
        "inp = json.loads(Path(os.environ['METRON_PROPOSER_INPUT']).read_text(encoding='utf-8'))\n"
        "assert 'validation_tasks' not in inp\n"
        "allowed = inp['allowed_axes']\n"
        "failed = inp['failed_mutations']\n"
        "axis = 'context_trigger' if 'context_trigger' in allowed else allowed[0]\n"
        "if not failed:\n"
        "    mut = {\n"
        "        'mutation_axis': axis,\n"
        "        'mutation_target': 'trig_bad_attempt',\n"
        "        'summary': 'Bad trigger attempt that should roll back',\n"
        "        'payload': {'trigger_id': 'trig_bad_attempt', 'match_domains': ['v071_toy_synthetic'], 'body': 'BAD_TRIGGER'},\n"
        "        'evidence_refs': ['auto_evolve_spec_train'],\n"
        "    }\n"
        "else:\n"
        "    mut = {\n"
        "        'mutation_axis': axis,\n"
        "        'mutation_target': 'trig_robust_margin',\n"
        "        'summary': 'Add safety margin rule avoiding CORE_F05 perturbation dip',\n"
        "        'payload': {'trigger_id': 'trig_robust_margin', 'match_domains': ['v071_toy_synthetic'], 'body': 'ROBUST_MARGIN_RULE'},\n"
        "        'evidence_refs': ['auto_evolve_spec_train'],\n"
        "    }\n"
        "Path(os.environ['METRON_PROPOSER_OUTPUT']).write_text(json.dumps(mut), encoding='utf-8')\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 200, 'output_tokens': 80}}))\n"
    )

    solver = CLIExecSolverAdapter(
        cmd_template=[sys.executable, "-c", mock_solver_code],
        timeout_sec=30.0,
    )
    proposer = CLIExecMetaProposer(
        cmd_template=[sys.executable, "-c", mock_meta_code],
        timeout_sec=30.0,
        log_dir=tmp_path / "meta_logs",
    )

    summary = run_automated_outer_loop(
        domain_pack=pack,
        spec=spec,
        workspace_dir=tmp_path / "outer_ws",
        proposer=proposer,
        solver_fn=solver,
        max_generations=4,
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
        run_robustness=True,
    )

    # Gen 1 rejected (rolled back), Gen 2 adopted (robust!), Gen 3 healthy stop!
    assert summary["adopted_count"] == 1
    assert summary["rejected_count"] == 1
    assert summary["final_bundle_digest"] != summary["initial_bundle_digest"]
    assert summary["steps"][0]["adopted"] is False
    assert summary["steps"][0]["mutation_target"] == "trig_bad_attempt"
    assert summary["steps"][1]["adopted"] is True
    assert summary["steps"][1]["mutation_target"] == "trig_robust_margin"
    assert summary["steps"][1]["val_pass_rate"] == pytest.approx(1.0)
    assert summary["steps"][1]["val_mean_score"] == pytest.approx(11.0)
    assert summary["steps"][2]["reason"] == "healthy_no_bottleneck"
    assert summary["generations_run"] == 3

    # ParetoArchive, Zone C journal provenance, SDPO JSONL, and honest token billing
    assert len(summary["pareto_frontier"]) >= 1
    assert Path(summary["pareto_archive_path"]).is_file()
    assert Path(summary["journal_path"]).is_file()
    assert Path(summary["sdpo_export_path"]).is_file()
    assert summary["provenance_count"] >= 4
    assert summary["sdpo_records_written"] >= 3
    assert summary["total_cost"]["input_tokens"] > 0
    assert summary["total_cost"]["output_tokens"] > 0
    assert summary["total_cost"]["meta_evolver_tokens"] == 2 * (200 + 80)


def test_gate3_cli_solver_adapter_compatible_with_generic_stream_env(tmp_path: Path) -> None:
    """Verify CLIExecSolverAdapter works seamlessly with 4-arg GenericStreamTaskEnv too."""
    mock_stream_solver = (
        "import json\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 50, 'output_tokens': 25}}))\n"
        "print(json.dumps({'answer': 42}))\n"
    )
    adapter = CLIExecSolverAdapter(
        cmd_template=[sys.executable, "-c", mock_stream_solver],
        timeout_sec=20.0,
    )
    env = GenericStreamTaskEnv(
        verifier_fn=lambda task, out: (
            out.get("answer") == 42,
            1.0 if out.get("answer") == 42 else 0.0,
            (),
            {"checked": True},
        ),
        solver_fn=adapter,
    )
    bundle = create_empty_bundle(tmp_path / "stream_outer", gen_id="gen_0000")
    task = OuterTask(task_id="stream_t1", domain="generic", prompt="Return 42.")
    outcome = env.run_episode(task, bundle, tmp_path / "ep_stream")
    assert outcome.passed is True
    assert outcome.primary_score == pytest.approx(1.0)
    assert outcome.cost.input_tokens == 50
    assert outcome.cost.output_tokens == 25


def test_gate3_cli_metron_evolve_dry_run_with_tool_library_sync(tmp_path: Path) -> None:
    """Verify `metron evolve --dry-run` validates Spec, DomainPack, ToolLibrary sync, and H_0 init."""
    from metron.domains.structural_truss_2d import StructuralTruss2DPack

    pack = StructuralTruss2DPack()
    lib_path = tmp_path / "shared_truss_lib.sqlite"
    spec_dict = {
        "spec_id": "truss_cli_dry_run_v1",
        "domain_pack_id": pack.pack_id,
        "title": "CLI Dry-Run Test Spec",
        "objectives": {"primary": {"name": "compliance", "direction": "lower"}},
        "constraints": {
            "max_mass": {"value": 100.0, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
        "robustness_spec": {"min_retention_ratio": 0.9},
        "budget_limits": {"max_reference_oracle_calls": 20},
    }
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(spec_dict, indent=2), encoding="utf-8")

    # Pre-populate ZoneBToolLibrary with a verified standalone 2D truss solver (no metron import!)
    seed_tool = tmp_path / "truss_dummy_tool.py"
    seed_tool.write_text(
        "import math\n"
        "import numpy as np\n"
        "def solve_fast(payload, objectives):\n"
        "    nodes = np.asarray(payload['nodes'], dtype=float)\n"
        "    bars = payload['bars']\n"
        "    areas = [float(a) for a in payload['areas']]\n"
        "    E = float(payload.get('youngs_modulus', 200e9))\n"
        "    rho = float(payload.get('density', 7850.0))\n"
        "    ndof = 2 * len(nodes)\n"
        "    K = np.zeros((ndof, ndof), dtype=float)\n"
        "    vol = 0.0\n"
        "    for (i, j), a in zip(bars, areas):\n"
        "        dx = nodes[j, 0] - nodes[i, 0]\n"
        "        dy = nodes[j, 1] - nodes[i, 1]\n"
        "        L = math.hypot(dx, dy)\n"
        "        vol += a * L\n"
        "        c, s = dx / L, dy / L\n"
        "        k = (E * a / L) * np.array([\n"
        "            [ c*c,  c*s, -c*c, -c*s],\n"
        "            [ c*s,  s*s, -c*s, -s*s],\n"
        "            [-c*c, -c*s,  c*c,  c*s],\n"
        "            [-c*s, -s*s,  c*s,  s*s],\n"
        "        ])\n"
        "        dofs = [2*i, 2*i+1, 2*j, 2*j+1]\n"
        "        for r_i, ri in enumerate(dofs):\n"
        "            for c_i, ci in enumerate(dofs):\n"
        "                K[ri, ci] += k[r_i, c_i]\n"
        "    f = np.zeros(ndof, dtype=float)\n"
        "    for n, fx, fy in payload['loads']:\n"
        "        f[2*int(n)] += float(fx)\n"
        "        f[2*int(n)+1] += float(fy)\n"
        "    fixed = set(int(d) for d in payload['fixed_dofs'])\n"
        "    free = [d for d in range(ndof) if d not in fixed]\n"
        "    u = np.zeros(ndof, dtype=float)\n"
        "    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])\n"
        "    comp = float(f @ u)\n"
        "    mass = rho * vol\n"
        "    return {\n"
        "        'compliance': comp,\n"
        "        'total_volume': vol,\n"
        "        'total_mass': mass,\n"
        "    }\n",
        encoding="utf-8",
    )
    h_seed = MetronHarness(
        workspace=tmp_path / "seed_ws",
        domain_pack=pack,
        session_id="seed",
        tool_library=lib_path,
    )
    try:
        s_seed, _ = h_seed.spec_init(
            Spec(
                spec_id=spec_dict["spec_id"],
                domain_pack_id=pack.pack_id,
                title=spec_dict["title"],
                objectives=spec_dict["objectives"],
                constraints=spec_dict["constraints"],
                robustness_spec=spec_dict["robustness_spec"],
                budget_limits=spec_dict["budget_limits"],
            )
        )
        t_rec, _ = h_seed.tool_register(
            name="fast_truss_solver",
            version="1.0.0",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=seed_tool,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 2e-3], "max_area": [2e-5, 2e-3]},
        )
        cert, _ = h_seed.tool_qualify(
            tool_digest=t_rec.tool_digest,
            spec_digest=s_seed.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED
        h_seed.tool_promote_to_library(tool_digest=t_rec.tool_digest, task_id="seed_task")
    finally:
        h_seed.close()

    ws_out = tmp_path / "evolve_cli_ws"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "metron.cli",
            "evolve",
            "--domain",
            pack.pack_id,
            "--spec",
            str(spec_file),
            "--workspace",
            str(ws_out),
            "--tool-library",
            str(lib_path),
            "--generations",
            "4",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    plan = json.loads(proc.stdout)
    assert plan["ok"] is True
    assert plan["dry_run"] is True
    assert plan["domain_pack_id"] == pack.pack_id
    assert plan["zone_c_digest"] == pack.compute_zone_c_digest()
    assert plan["spec_id"] == "truss_cli_dry_run_v1"
    assert t_rec.tool_digest in plan["synced_library_tools"]
    assert plan["initial_bundle"]["gen_id"] == "gen_0000"
    assert plan["initial_bundle"]["integrity_ok"] is True
    assert plan["execution_plan"]["generations"] == 4
    assert Path(plan["initial_bundle"]["bundle_dir"]).is_dir()


# =============================================================================
# GATE 4: MCP 18-Tool Invariant Guard
# =============================================================================
def test_gate4_agent_mcp_remains_strictly_18_tools(tmp_path: Path) -> None:
    pack = _V071ToyPack()
    server, harness = build_mcp_server(
        workspace=tmp_path / "ws_mcp",
        domain_pack=pack,
        session_id="mcp-count",
        role="agent",
    )
    try:
        tools = asyncio.run(server.list_tools())
        assert len(tools) == 18, f"Expected strictly 18 agent MCP tools, got {len(tools)}: {[t.name for t in tools]}"
    finally:
        harness.close()
