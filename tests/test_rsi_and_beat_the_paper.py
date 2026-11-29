"""Tests for Bounded RSI contract, Scientist 3-track checkpoints, and Beat-the-Paper 5 rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from metron.core.harness import MetronHarness
from metron.core.rsi import PairedOutcome
from metron.core.scientist import PaperBaselineAnchor
from metron.core.types import (
    AssessmentRole,
    CostVector,
    EvidenceSource,
    Spec,
    ToolKind,
)
from metron.domains.structural_truss_2d import StructuralTruss2DPack
from tests.test_self_tooling_and_qualification import VALID_ADJOINT_SOLVER


def _spec() -> Spec:
    return Spec(
        spec_id="spec-rsi-01",
        domain_pack_id=StructuralTruss2DPack.PACK_ID,
        title="RSI and Beat-the-Paper test",
        objectives={"primary": {"name": "compliance", "direction": "lower"}},
        constraints={
            "max_volume": {"value": 0.05, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "min_area": {"value": 2e-5, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
        robustness_spec={
            "area_thinning_frac": 0.05,
            "load_tilt_deg": 5.0,
            "nodal_imperfection_m": 0.005,
            "min_retention_ratio": 0.70,
        },
    )


def _truss(areas: list[float]) -> dict:
    return {
        "nodes": [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        "bars": [[0, 2], [1, 3], [0, 3], [1, 2], [2, 3]],
        "areas": areas,
        "fixed_dofs": [0, 1, 2, 3],
        "loads": [[2, 0.0, -5000.0]],
        "youngs_modulus": 200e9,
        "yield_stress": 250e6,
        "density": 7850.0,
    }


def test_rsi_qualification_gate_and_full_amortization(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    try:
        spec, spec_trace_id = h.spec_init(_spec())

        # Register tool but DO NOT qualify -> RSI proposal MUST fail Qualification-Before-Benchmark!
        tool_path = tmp_path / "adj.py"
        tool_path.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")
        tool, _ = h.tool_register(
            name="adjoint_opt",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=tool_path,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )

        # Fake trace id rejected
        with pytest.raises(ValueError, match="not found in Episodic Trace"):
            h.rsi_propose_revision(
                problem_event_id="trace-999999",
                base_ref="baseline-bo",
                candidate_ref=tool.tool_digest,
                candidate_is_tool_digest=True,
                declared_scope={"domain": "2d_truss"},
                task_ids=["t1"],
            )

        # Unqualified tool rejected
        with pytest.raises(ValueError, match="Qualification-Before-Benchmark"):
            h.rsi_propose_revision(
                problem_event_id=spec_trace_id,
                base_ref="baseline-bo",
                candidate_ref=tool.tool_digest,
                candidate_is_tool_digest=True,
                declared_scope={"domain": "2d_truss"},
                task_ids=["t1"],
            )

        # Now qualify tool (6 calibration calls)
        h.tool_qualify(
            tool_digest=tool.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=1e-3,
        )

        prop, _ = h.rsi_propose_revision(
            problem_event_id=spec_trace_id,
            base_ref="baseline-bo",
            candidate_ref=tool.tool_digest,
            candidate_is_tool_digest=True,
            declared_scope={"domain": "2d_truss", "max_bars": 20},
            task_ids=["task-A"],
            min_oracle_cost_reduction=0.5,
        )

        c_base, _ = h.candidate_canonicalize(
            raw_candidate=_truss([1e-4] * 5), spec_digest=spec.spec_digest
        )
        c_better, _ = h.candidate_canonicalize(
            raw_candidate=_truss([1.5e-4, 1.5e-4, 1.2e-4, 1.2e-4, 0.8e-4]),
            spec_digest=spec.spec_digest,
        )
        ev_base, _ = h.oracle_evaluate(
            candidate=c_base,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        ev_cand, _ = h.oracle_evaluate(
            candidate=c_better,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )

        outcome = PairedOutcome(
            trial_id="p1",
            task_id="task-A",
            base_record_id=ev_base["record_id"],
            candidate_record_id=ev_cand["record_id"],
            base_cost=CostVector(oracle_calls=40, compute_sec=2.0),
            candidate_cost=CostVector(oracle_calls=4, compute_sec=0.2),
            base_primary=ev_base["metrics"]["compliance"],
            candidate_primary=ev_cand["metrics"]["compliance"],
            higher_is_better=False,
        )
        res, _ = h.rsi_resolve_revision(
            revision_id=prop["revision_id"],
            disposition="adopt",
            paired_outcomes=[outcome],
            notes="Adjoint solver cut reference calls from 40 to 4 with better compliance.",
        )
        assert res["disposition"] == "adopt"
        assert res["upfront_forge_and_qual_oracle_calls"] == 6
        assert res["marginal_oracle_saved"] == 36
        assert res["net_oracle_saved_including_qual"] == 30
        assert res["amortization_break_even_tasks"] == 1

        # Rollback requires counterevidence
        with pytest.raises(ValueError, match="counterevidence_ref"):
            h.rsi_resolve_revision(
                revision_id=prop["revision_id"],
                disposition="rollback",
                paired_outcomes=[],
            )
        rb, _ = h.rsi_resolve_revision(
            revision_id=prop["revision_id"],
            disposition="rollback",
            paired_outcomes=[],
            counterevidence_ref=ev_base["record_id"],
            notes="Reverted after new buckling regime failure.",
        )
        assert rb["disposition"] == "rollback"
    finally:
        h.close()


def test_scientist_checkpoints_and_beat_the_paper_five_rules(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    try:
        spec, _ = h.spec_init(_spec())

        # Track A: Spec Amendment creates new digest
        amended, _ = h.spec_amend(
            base_spec_digest=spec.spec_digest,
            scientist_id="prof-chen",
            new_constraints={"min_area": {"value": 4e-5, "source": EvidenceSource.SCIENTIST_PREF.value}},
            rationale="Require thicker struts for fatigue life.",
        )
        assert amended.spec_digest != spec.spec_digest
        assert amended.parent_spec_digest == spec.spec_digest

        # Paper original & candidate evaluations with Tier 2 robustness
        c_paper, _ = h.candidate_canonicalize(
            raw_candidate=_truss([1e-4, 1e-4, 1e-4, 1e-4, 1e-4]), spec_digest=amended.spec_digest
        )
        c_ai, _ = h.candidate_canonicalize(
            raw_candidate=_truss([1.3e-4, 1.3e-4, 1.2e-4, 1.2e-4, 0.8e-4]),
            spec_digest=amended.spec_digest,
        )
        ev_p, _ = h.oracle_evaluate(
            candidate=c_paper,
            spec_digest=amended.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        ev_ai, _ = h.oracle_evaluate(
            candidate=c_ai,
            spec_digest=amended.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )

        # Track B: Diagnostic critique stays locked in diagnostic regime
        crit, _ = h.scientist_checkpoint(
            mode="diagnostic_critique",
            scientist_id="prof-chen",
            target_record_id=ev_ai["record_id"],
            critique_text="Check diagonal strut buckling under off-axis shear.",
        )
        assert crit["assessment_role"] == "diagnostic"

        # Track C: Blind review strips source tags
        packet, _ = h.scientist_checkpoint(
            mode="create_blind_packet",
            items=[
                {
                    "candidate_digest": c_paper.candidate_digest,
                    "oracle_metrics": ev_p["metrics"],
                    "worst_case_metrics": ev_p["worst_case_metrics"],
                    "source_tag": "paper_original",
                },
                {
                    "candidate_digest": c_ai.candidate_digest,
                    "oracle_metrics": ev_ai["metrics"],
                    "worst_case_metrics": ev_ai["worst_case_metrics"],
                    "source_tag": "ai_adjoint_v2",
                },
            ],
        )
        assert all("source_tag" not in card for card in packet["blind_cards"])

        # Beat-the-Paper Rule 1: fails if Reproduction Calibration Gate failed!
        bad_anchor = PaperBaselineAnchor(
            paper_id="nature-2025-demo",
            task_kind="paper_original",
            reported_primary=ev_p["metrics"]["compliance"] * 0.5,  # 100% mismatch!
            oracle_reproduced_primary=ev_p["metrics"]["compliance"],
            reproduction_tol_rel=0.05,
            oracle_secondary={"max_stress_ratio": ev_p["metrics"]["max_stress_ratio"]},
            oracle_worst_case_primary=ev_p["worst_case_metrics"]["compliance"],
            zone_c_digest=h.zone_c_digest,
        )
        res_bad, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_ai["record_id"],
            candidate_primary=ev_ai["metrics"]["compliance"],
            candidate_secondary={"max_stress_ratio": ev_ai["metrics"]["max_stress_ratio"]},
            candidate_worst_case_primary=ev_ai["worst_case_metrics"]["compliance"],
            anchor=bad_anchor,
            track="Track_S",
            higher_is_better=False,
            secondary_directions={"max_stress_ratio": "lower"},
        )
        assert res_bad["passed"] is False
        assert any("rule1_reproduction_gate_failed" in r for r in res_bad["blocking_reasons"])

        # Beat-the-Paper passes when all 5 rules hold!
        good_anchor = PaperBaselineAnchor(
            paper_id="nature-2025-demo",
            task_kind="paper_original",
            reported_primary=ev_p["metrics"]["compliance"] * 1.01,
            oracle_reproduced_primary=ev_p["metrics"]["compliance"],
            reproduction_tol_rel=0.05,
            oracle_secondary={"max_stress_ratio": ev_p["metrics"]["max_stress_ratio"]},
            oracle_worst_case_primary=ev_p["worst_case_metrics"]["compliance"],
            zone_c_digest=h.zone_c_digest,
        )
        res_ok, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_ai["record_id"],
            anchor=good_anchor,
            track="Track_S",
            higher_is_better=False,
            secondary_directions={"max_stress_ratio": "lower"},
        )
        assert res_ok["passed"] is True
        assert res_ok["claim_scope"] == "reduced_order_reference_beat"
        assert res_ok["generalization_scope"] == "same_oracle_dry_lab_design_beat_only"

        # P1 Anti-Forgery: passing a forged metric conflicting with the immutable journal record MUST fail!
        res_forged, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_ai["record_id"],
            candidate_primary=1e-9,  # Forged fake compliance!
            anchor=good_anchor,
            track="Track_S",
            higher_is_better=False,
            secondary_directions={"max_stress_ratio": "lower"},
        )
        assert res_forged["passed"] is False
        assert "p1_caller_primary_mismatch_with_journal" in res_forged["blocking_reasons"]
    finally:
        h.close()
