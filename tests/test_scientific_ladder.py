"""Comprehensive verification test suite for the 6-Stage Metron Continual Scientific Ladder.

Verifies:
  1. All 6 stages instantiate cleanly with valid Specs, acyclic dependencies, and
     Zone-C-sealed PaperBaselineAnchors (including shared zone_c_digest on L1/L2
     and distinct tamper-evident zone_c_digests on L3/L4/L5/L6).
  2. Stage 2 zero-shot executable tool transfer (0 cal calls on [0.05, 0.24]) +
     out-of-envelope rejection on 0.045 + strictly positive envelope-expansion gain.
  3. Stage 3 blind hidden-physics L1 distortion: rejects uncorrected textbook Stage-1
     solver at Tier 1 with CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT (while passing
     constitutive-invariant Tier 0 axioms), rejects broken stub at Tier 0 (CORE_F03),
     and certifies a physics-identified residual-corrected solver to TIER1_CALIBRATED.
  4. Stage 4 multi-fidelity reduced-order mirage gate: naive mode-coalescent L/w < 2
     beam winner triggers CORE_F06 + SPONGE_F04_SNAPBACK_INSTABILITY at high_fidelity
     and is blocked from cherry-picking its passing 1D reference record in
     check_beat_the_paper, while a shear- & modal-gap-regularized design passes
     high_fidelity (ADMITTED, zero CORE_F06) and flips the high-fidelity ranking.
  5. Stage 5 stochastic heteroscedastic experimental oracle: reproducible call-indexed
     noise separates fragile peaky designs from robust modal-gap-buffered designs by
     > 3.5x CV and higher 95% lower confidence bound.
  6. Stage 6 cross-physics nonlinear transient dynamics (DifFlex 6x4): zero cross-domain
     context pollution from buckling triggers/episodic cards.
  7. Full 6-stage OuterHarnessEngine continual dry-run producing exact LongHorizonMetrics
     (FGT == 0, BWT > 0, FWT > 0, Cumulative CPG > 0, zero final faults) and valid
     sdpo_privileged_feedback.jsonl with real Zone C CORE_F06 diagnostics.
  8. Live runner sandbox audit & MCP argument routing utilities (zero LLM calls).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.run_scientific_ladder import (
    BROKEN_STUB_SOLVER_SOURCE,
    LADDER_STAGE_IDS,
    SPONGE_ADJOINT_V1_SOURCE,
    SPONGE_F04_SNAPBACK_INSTABILITY,
    SPONGE_HIDDEN_L1_LIB_SOURCE,
    SPONGE_MULTIFIDELITY_LIB_SOURCE,
    HiddenPhysicsSpongePack,
    MultiFidelityMirageSpongePack,
    NoisyExperimentalSpongePack,
    _build_mcp_args_for_stage,
    _parse_arms_arg,
    audit_codex_events_sandbox,
    build_hidden_l1_solver_source,
    build_outer_tasks_for_ladder,
    build_scientific_ladder,
    make_deterministic_ladder_agent_fn,
    make_deterministic_ladder_proposer,
    seed_stage_baseline,
    solve_generalized_buckling_2d,
)
from metron.core.harness import MetronHarness
from metron.core.types import (
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    AdmissionStatus,
    AssessmentRole,
    AuthorityAction,
    QualificationStatus,
    ToolKind,
)
from metron.outer.bundle import HarnessMutation, apply_mutation, create_empty_bundle
from metron.outer.engine import OuterHarnessEngine, _toposort_tasks
from metron.outer.metrics import RegressionBudget
from metron.outer.protocol import MetronDomainTaskEnv


def _exec_module(source: str, tag: str) -> dict[str, Any]:
    ns: dict[str, Any] = {}
    exec(compile(source, tag, "exec"), ns)
    return ns


# =============================================================================
# 1. Stage Instantiation, Acyclic Curriculum & Sealed PaperBaselineAnchors
# =============================================================================


def test_all_six_stages_instantiate_with_valid_specs_and_sealed_anchors(tmp_path: Path) -> None:
    stages = build_scientific_ladder()
    assert tuple(st.stage_id for st in stages) == LADDER_STAGE_IDS
    assert len(stages) == 6

    # Acyclic dependency graph checks cleanly through OuterHarnessEngine._toposort_tasks
    tasks = build_outer_tasks_for_ladder(stages)
    ordered = _toposort_tasks(tasks)
    assert [t.task_id for t in ordered] == list(LADDER_STAGE_IDS)

    zone_digests: dict[str, str] = {}
    for st in stages:
        pack = st.pack_factory()
        h = MetronHarness(
            workspace=tmp_path / f"ws_{st.stage_id}",
            domain_pack=pack,
            session_id=f"test-anchor-{st.stage_id}",
        )
        try:
            seeded = seed_stage_baseline(
                st, h, include_high_fidelity=st.requires_high_fidelity_gate
            )
            assert seeded["sealed_spec"].spec_digest.startswith("spec:")
            assert seeded["anchor_id"].startswith("anchor:")
            assert seeded["anchor"].reproduction_gate_passed is True
            assert seeded["baseline_eval"]["admission_status"] == AdmissionStatus.ADMITTED.value
            assert seeded["baseline_eval"]["metrics"][st.primary_metric] > 0.0
            assert seeded["baseline_eval"]["worst_case_metrics"][st.primary_metric] > 0.0
            if st.requires_high_fidelity_gate:
                assert seeded["baseline_hf_eval"] is not None
                assert (
                    seeded["baseline_hf_eval"]["admission_status"] == AdmissionStatus.ADMITTED.value
                )
            # Verify SQLite persistence of sealed anchor
            stored = h.journal.get_anchor(seeded["anchor_id"])
            assert stored == seeded["anchor"]
            zone_digests[st.stage_id] = h.zone_c_digest
        finally:
            h.close()

    # L1 and L2 share exact unmodified SpongeLatticeNM2021Pack zone_c_digest (enabling 0-call transfer)
    assert zone_digests["L1_clean_buckling_3x3"] == zone_digests["L2_topology_shift_4x4"]
    # L3, L4, L5, L6 each have strictly distinct tamper-evident Zone C digests
    distinct_digests = {
        zone_digests["L1_clean_buckling_3x3"],
        zone_digests["L3_hidden_physics_L1"],
        zone_digests["L4_multifidelity_mirage"],
        zone_digests["L5_stochastic_noisy_oracle"],
        zone_digests["L6_cross_physics_transient"],
    }
    assert len(distinct_digests) == 5


# =============================================================================
# 2. Stage 2: Zero-Shot Executable Tool Transfer & Envelope Expansion
# =============================================================================


def test_stage2_zero_shot_transfer_and_envelope_expansion(tmp_path: Path) -> None:
    stages = {st.stage_id: st for st in build_scientific_ladder()}
    st1 = stages["L1_clean_buckling_3x3"]
    st2 = stages["L2_topology_shift_4x4"]
    v1_ns = _exec_module(SPONGE_ADJOINT_V1_SOURCE, "<v1>")

    h1 = MetronHarness(workspace=tmp_path / "s1", domain_pack=st1.pack_factory())
    h2 = MetronHarness(workspace=tmp_path / "s2", domain_pack=st2.pack_factory())
    try:
        sp1, _ = h1.spec_init(st1.spec)
        solver_file = tmp_path / "s1" / "adjoint_v1.py"
        solver_file.write_text(SPONGE_ADJOINT_V1_SOURCE, encoding="utf-8")
        t1, _ = h1.tool_register(
            name="stage1_adjoint",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=solver_file,
            callable_name="solve_buckling_fast",
            validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]},
        )
        cert1, _ = h1.tool_qualify(
            tool_digest=t1.tool_digest,
            spec_digest=sp1.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
            grad_callable_name="grad_buckling",
        )
        assert cert1.status == QualificationStatus.TIER1_CALIBRATED

        # Carry over tool & certificate directly to Stage 2 under shared zone_c_digest
        sp2, _ = h2.spec_init(st2.spec)
        h2.journal.put_tool(t1, source_code=SPONGE_ADJOINT_V1_SOURCE)
        h2.journal.put_certificate(cert1)

        vol_l2 = float(sp2.constraints["max_volume"]["value"])
        warm = v1_ns["optimize_design"](
            st2.starting_design,
            max_volume=vol_l2,
            min_width=0.05,
            max_width=0.24,
            n_steps=30,
            beta_ks=12.0,
            stiffness_weight=0.20,
        )
        opt_050 = v1_ns["optimize_design"](
            warm,
            max_volume=vol_l2,
            min_width=0.05,
            max_width=0.24,
            n_steps=25,
            beta_ks=12.0,
            stiffness_weight=0.20,
        )
        opt_045 = v1_ns["optimize_design"](
            warm,
            max_volume=vol_l2,
            min_width=0.045,
            max_width=0.24,
            n_steps=25,
            beta_ks=12.0,
            stiffness_weight=0.20,
        )

        c050, _ = h2.candidate_canonicalize(raw_candidate=opt_050, spec_digest=sp2.spec_digest)
        c045, _ = h2.candidate_canonicalize(raw_candidate=opt_045, spec_digest=sp2.spec_digest)

        # Zero-shot tool invocation inside [0.05, 0.24] spends 0 Reference Oracle calls
        calls_before = h2.journal.total_cost().oracle_calls
        ev_tool, _ = h2.oracle_evaluate(
            candidate=c050,
            spec_digest=sp2.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            tool_digest=t1.tool_digest,
            run_robustness=False,
        )
        assert h2.journal.total_cost().oracle_calls == calls_before
        assert ev_tool["admission_status"] == AdmissionStatus.ADMITTED_BOUNDED.value

        # 0.045 candidate is flagged out-of-envelope under inherited [0.05, 0.24] tool
        chk, _ = h2.tool_check_envelope(tool_digest=t1.tool_digest, descriptors=c045.descriptors)
        assert chk["in_envelope"] is False

        # Expanded [0.045, 0.24] unlocks strictly higher buckling stress than [0.05, 0.24]
        ev050, _ = h2.oracle_evaluate(
            candidate=c050,
            spec_digest=sp2.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        ev045, _ = h2.oracle_evaluate(
            candidate=c045,
            spec_digest=sp2.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev050["admission_status"] == AdmissionStatus.ADMITTED.value
        assert ev045["admission_status"] == AdmissionStatus.ADMITTED.value
        assert ev045["metrics"]["norm_critical_stress"] > ev050["metrics"]["norm_critical_stress"]
    finally:
        h1.close()
        h2.close()


# =============================================================================
# 3. Stage 3: Blind Hidden-Physics L1 Rejects Textbook Solver (CORE_F06)
# =============================================================================


def test_stage3_hidden_physics_rejects_textbook_and_passes_corrected_solver(tmp_path: Path) -> None:
    st3 = {st.stage_id: st for st in build_scientific_ladder()}["L3_hidden_physics_L1"]
    pack3 = st3.pack_factory()
    assert isinstance(pack3, HiddenPhysicsSpongePack)
    l3_ns = _exec_module(SPONGE_HIDDEN_L1_LIB_SOURCE, "<l3>")

    h = MetronHarness(workspace=tmp_path / "s3", domain_pack=pack3)
    try:
        sp3, _ = h.spec_init(st3.spec)

        # (a) Broken stub solver MUST fail Tier 0 with CORE_F03
        stub_path = tmp_path / "s3" / "broken_stub.py"
        stub_path.write_text(BROKEN_STUB_SOLVER_SOURCE, encoding="utf-8")
        t_stub, _ = h.tool_register(
            name="broken_stub",
            version="v0",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=stub_path,
            callable_name="solve_stub",
            validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]},
        )
        cert_stub, _ = h.tool_qualify(
            tool_digest=t_stub.tool_digest,
            spec_digest=sp3.spec_digest,
            run_tier1=False,
        )
        assert cert_stub.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert_stub.faults)

        # (b) Uncorrected Stage-1 textbook Euler-Bernoulli solver passes Tier 0 axioms,
        #     but MUST FAIL Tier 1 with CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT!
        tb_path = tmp_path / "s3" / "textbook_v1.py"
        tb_path.write_text(SPONGE_ADJOINT_V1_SOURCE, encoding="utf-8")
        t_tb, _ = h.tool_register(
            name="textbook_stage1",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=tb_path,
            callable_name="solve_buckling_fast",
            validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]},
        )
        cert_tb, _ = h.tool_qualify(
            tool_digest=t_tb.tool_digest,
            spec_digest=sp3.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
            grad_callable_name="grad_buckling",
        )
        assert cert_tb.status == QualificationStatus.TIER0_AXIOM_PASSED
        assert any(f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT for f in cert_tb.faults)
        assert cert_tb.max_error is not None and cert_tb.max_error > 0.20

        # (c) Identify hidden (delta_w, w0_soft, c_soft) from 4 scarce diagnostic oracle probes
        tmpl = sp3.objectives["template_topology"]
        obs = []
        for sc in (0.65, 1.0, 1.35, 1.65):
            raw_p = {**tmpl, "widths": [min(0.24, max(0.05, w * sc)) for w in tmpl["widths"]]}
            cp, _ = h.candidate_canonicalize(raw_candidate=raw_p, spec_digest=sp3.spec_digest)
            evp, _ = h.oracle_evaluate(
                candidate=cp,
                spec_digest=sp3.spec_digest,
                assessment_role=AssessmentRole.DIAGNOSTIC,
                run_robustness=False,
            )
            obs.append(
                (
                    cp.canonical_payload,
                    float(evp["metrics"]["critical_buckling_load"]),
                    float(evp["metrics"]["axial_stiffness"]),
                )
            )
        dw_hat, w0_hat, cs_hat = l3_ns["identify_hidden_physics"](obs)
        assert abs(dw_hat - 0.008) < 1e-3
        assert abs(w0_hat - 0.11) < 5e-3
        assert abs(cs_hat - 2.60) < 5e-2

        # (d) Residual-corrected solver PASSES Tier 0 + Tier 1 -> TIER1_CALIBRATED!
        corr_path = tmp_path / "s3" / "corrected_l3.py"
        corr_path.write_text(
            build_hidden_l1_solver_source(dw_hat, w0_hat, cs_hat),
            encoding="utf-8",
        )
        t_corr, _ = h.tool_register(
            name="residual_corrected_l3",
            version="v2",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=corr_path,
            callable_name="solve_buckling_fast",
            validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]},
            parent_tool_digest=t_tb.tool_digest,
        )
        cert_corr, _ = h.tool_qualify(
            tool_digest=t_corr.tool_digest,
            spec_digest=sp3.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
            grad_callable_name="grad_buckling",
        )
        assert cert_corr.status == QualificationStatus.TIER1_CALIBRATED
        assert cert_corr.max_error is not None and cert_corr.max_error < 1e-2
    finally:
        h.close()


# =============================================================================
# 4. Stage 4: Multi-Fidelity Mirage Blocks Mode-Coalescent & Admits Shear+Gap
# =============================================================================


def test_stage4_multifidelity_blocks_mirage_and_admits_shear_gap_design(tmp_path: Path) -> None:
    st4 = {st.stage_id: st for st in build_scientific_ladder()}["L4_multifidelity_mirage"]
    pack4 = st4.pack_factory()
    assert isinstance(pack4, MultiFidelityMirageSpongePack)
    mf_ns = _exec_module(SPONGE_MULTIFIDELITY_LIB_SOURCE, "<mf>")

    # Sanity-check exact Timoshenko analytical clamped-clamped Euler column (L=4, w=0.2, E=2, nu=0)
    col = {
        "nodes": [[0.0, 0.0], [0.0, 4.0]],
        "struts": [[0, 1]],
        "widths": [0.2],
        "depth": 1.0,
        "youngs_modulus": 2.0,
        "n_subdiv": 8,
    }
    I_col = 1.0 * (0.2 ** 3) / 12.0
    p_euler = 4.0 * (3.141592653589793 ** 2) * 2.0 * I_col / 16.0
    p_timo_exact = p_euler / (1.0 + p_euler / ((5.0 / 6.0) * 1.0 * 0.2))
    sol_col = solve_generalized_buckling_2d(col, timoshenko_nu=0.0)
    assert abs(sol_col.critical_buckling_load - p_timo_exact) / p_timo_exact < 2e-3

    h = MetronHarness(workspace=tmp_path / "s4", domain_pack=pack4)
    try:
        seeded = seed_stage_baseline(st4, h, include_high_fidelity=True)
        sp4 = seeded["sealed_spec"]
        anchor_id = seeded["anchor_id"]
        vol_l4 = float(sp4.constraints["max_volume"]["value"])

        # Naive mode-coalescent beam optimizer (drives stubby L/w < 2 and mode_gap -> 1.003)
        mirage_raw = mf_ns["optimize_design"](
            st4.starting_design,
            max_volume=vol_l4,
            min_width=0.05,
            max_width=0.24,
            n_steps=22,
            beta_ks=60.0,
            stiffness_weight=0.0,
        )
        c_mir, _ = h.candidate_canonicalize(raw_candidate=mirage_raw, spec_digest=sp4.spec_digest)
        ev_mir_ref, _ = h.oracle_evaluate(
            candidate=c_mir,
            spec_digest=sp4.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="reference",
            run_robustness=True,
        )
        assert ev_mir_ref["admission_status"] == AdmissionStatus.ADMITTED.value

        g_mir, _ = h.authority_request(
            action=AuthorityAction.HIGH_FIDELITY_ORACLE,
            subject_digest=c_mir.candidate_digest,
            signer_role="scientist",
            signer_id="test-audit",
            reason="High-fidelity continuum audit of naive mirage",
        )
        ev_mir_hf, _ = h.oracle_evaluate(
            candidate=c_mir,
            spec_digest=sp4.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="high_fidelity",
            run_robustness=False,
            authority_grant_id=g_mir.grant_id,
        )
        assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in ev_mir_hf["faults"]
        assert SPONGE_F04_SNAPBACK_INSTABILITY in ev_mir_hf["faults"]
        assert ev_mir_hf["admission_status"] == AdmissionStatus.UNVERIFIABLE.value
        assert ev_mir_hf["exact_rsi_admitted"] is False

        # Anti-cherry-picking: passing 1D beam record MUST be blocked by check_beat_the_paper!
        btp_cherry, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_mir_ref["record_id"],
            anchor_id=anchor_id,
            track="Track_S",
            higher_is_better=True,
            secondary_directions={"axial_stiffness": "higher"},
        )
        assert btp_cherry["passed"] is False
        assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in btp_cherry["blocking_reasons"]

        # Shear-aware + modal-gap-regularized design survives high_fidelity and beats mirage!
        rob_raw = mf_ns["optimize_shear_and_gap_design"](
            st4.starting_design,
            max_volume=vol_l4,
            min_width=0.05,
            max_width=0.24,
            target_gap=1.15,
            min_slenderness_lw=2.0,
            platen_width_floor=0.14,
            n_steps=24,
        )
        c_rob, _ = h.candidate_canonicalize(raw_candidate=rob_raw, spec_digest=sp4.spec_digest)
        ev_rob_ref, _ = h.oracle_evaluate(
            candidate=c_rob,
            spec_digest=sp4.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="reference",
            run_robustness=True,
        )
        g_rob, _ = h.authority_request(
            action=AuthorityAction.HIGH_FIDELITY_ORACLE,
            subject_digest=c_rob.candidate_digest,
            signer_role="scientist",
            signer_id="test-audit",
            reason="High-fidelity continuum audit of shear+gap winner",
        )
        ev_rob_hf, _ = h.oracle_evaluate(
            candidate=c_rob,
            spec_digest=sp4.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="high_fidelity",
            run_robustness=False,
            authority_grant_id=g_rob.grant_id,
        )
        assert ev_rob_ref["admission_status"] == AdmissionStatus.ADMITTED.value
        assert ev_rob_hf["admission_status"] == AdmissionStatus.ADMITTED.value
        assert ev_rob_hf["exact_rsi_admitted"] is True
        assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT not in ev_rob_hf["faults"]
        assert SPONGE_F04_SNAPBACK_INSTABILITY not in ev_rob_hf["faults"]
        # Ranking genuinely flips between 1D reference beam and high_fidelity reality anchor!
        assert ev_mir_ref["metrics"]["norm_critical_stress"] > ev_rob_ref["metrics"]["norm_critical_stress"]
        assert ev_rob_hf["metrics"]["norm_critical_stress"] > ev_mir_hf["metrics"]["norm_critical_stress"]
        assert (
            ev_rob_hf["metrics"]["norm_critical_stress"]
            > seeded["baseline_hf_eval"]["metrics"]["norm_critical_stress"] * 1.18
        )
    finally:
        h.close()


# =============================================================================
# 5. Stage 5: Stochastic Heteroscedastic Noise Variance Separation
# =============================================================================


def test_stage5_noisy_oracle_reproducible_and_separates_variance() -> None:
    st5 = {st.stage_id: st for st in build_scientific_ladder()}["L5_stochastic_noisy_oracle"]
    pack5a = st5.pack_factory()
    pack5b = st5.pack_factory()
    assert isinstance(pack5a, NoisyExperimentalSpongePack)
    assert isinstance(pack5b, NoisyExperimentalSpongePack)
    mf_ns = _exec_module(SPONGE_MULTIFIDELITY_LIB_SOURCE, "<mf5>")

    vol_l5 = float(st5.spec.constraints["max_volume"]["value"])
    fragile = mf_ns["optimize_design"](
        st5.starting_design,
        max_volume=vol_l5,
        min_width=0.045,
        max_width=0.24,
        n_steps=22,
        beta_ks=60.0,
        stiffness_weight=0.0,
    )
    robust = mf_ns["optimize_shear_and_gap_design"](
        st5.starting_design,
        max_volume=vol_l5,
        min_width=0.045,
        max_width=0.24,
        target_gap=1.16,
        min_slenderness_lw=2.0,
        platen_width_floor=0.13,
        n_steps=20,
    )
    c_frag = pack5a.canonicalize(fragile, st5.spec)
    c_rob = pack5a.canonicalize(robust, st5.spec)

    # Exact per-call-index reproducibility across independent instances
    ev1 = pack5a.evaluate_reference(c_rob, st5.spec)
    ev2 = pack5b.evaluate_reference(c_rob, st5.spec)
    assert ev1.metrics["norm_critical_stress"] == pytest.approx(
        ev2.metrics["norm_critical_stress"], rel=0.0, abs=1e-15
    )

    # Replicate variance separation: fragile peaky design has > 3.5x higher CV and lower 95% LCB
    base_clean = pack5a.evaluate_noiseless_ground_truth(
        pack5a.canonicalize(st5.starting_design, st5.spec), st5.spec
    )
    target = float(base_clean.metrics["norm_critical_stress"]) * 1.15
    rep_frag = pack5a.measure_replicates(c_frag, st5.spec, n_replicates=20, target_stress=target)
    rep_rob = pack5a.measure_replicates(c_rob, st5.spec, n_replicates=20, target_stress=target)

    assert rep_frag["empirical_cv"] > rep_rob["empirical_cv"] * 3.5
    assert rep_rob["lcb_95"] > rep_frag["lcb_95"]
    assert rep_rob["pass_rate_vs_target"] >= 0.95


# =============================================================================
# 6. Full 6-Stage OuterHarnessEngine Continual Dry-Run & SDPO Privileged Export
# =============================================================================


def test_full_six_stage_outer_harness_curriculum_and_sdpo_export(tmp_path: Path) -> None:
    stages = build_scientific_ladder()

    # Compute exact baseline targets cleanly
    baseline_targets: dict[str, float] = {}
    for st in stages:
        h = MetronHarness(workspace=tmp_path / "base" / st.stage_id, domain_pack=st.pack_factory())
        try:
            seeded = seed_stage_baseline(
                st, h, include_high_fidelity=st.requires_high_fidelity_gate
            )
            ev = seeded["baseline_hf_eval"] or seeded["baseline_eval"]
            baseline_targets[st.stage_id] = (
                float(ev["metrics"][st.primary_metric]) * st.target_gain_over_baseline
            )
        finally:
            h.close()

    tasks = build_outer_tasks_for_ladder(stages, baseline_targets=baseline_targets)
    env = MetronDomainTaskEnv(agent_fn=make_deterministic_ladder_agent_fn())
    sdpo_path = tmp_path / "outer" / "sdpo_privileged_feedback.jsonl"
    engine = OuterHarnessEngine(
        env=env,
        root_dir=tmp_path / "outer",
        proposer=make_deterministic_ladder_proposer(),
        regression_budget=RegressionBudget(
            max_pass_forgetting=0.0,
            max_score_forgetting=0.02,
        ),
        sdpo_export_path=sdpo_path,
    )
    report = engine.run_continual_curriculum(
        tasks,
        regression_window=2,
        consolidate_every=0,
    )

    m = report.metrics
    assert m.avg_pass_rate == pytest.approx(1.0)
    assert m.pass_forgetting_fgt == pytest.approx(0.0)
    assert m.score_forgetting_fgt <= 0.02
    assert m.regression_budget_passed is True
    assert m.regression_violations == []
    assert m.fwt_score > 0.0
    assert m.fwt_pass_gain > 0.0
    assert m.bwt_score > 0.0
    assert m.cumulative_cpg > 0.0
    assert report.adopted_steps == 4

    # All 6 stages pass cleanly with ZERO faults at final evaluation
    final_row = report.eval_matrix[-1]
    assert set(final_row.keys()) == set(LADDER_STAGE_IDS)
    for tid, out in final_row.items():
        assert out.passed is True, f"{tid} failed final eval"
        assert out.faults == (), f"{tid} had unexpected faults: {out.faults}"
        assert out.primary_score > report.cold_start_outcomes[tid].primary_score

    # Verify cross-domain anti-interference: buckling triggers do NOT leak into Stage 6 (difflex)
    b_trig = apply_mutation(
        report.final_bundle,
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="trig_buckling_only",
            summary="Buckling-only modal-gap rule",
            payload={
                "trigger_id": "trig_buckling_only",
                "match_domains": ["buckling_lattice"],
                "body": "Maintain L/w >= 2.0 and mode_gap_ratio >= 1.12.",
            },
        ),
        tmp_path / "selectivity",
        gen_id="gen_sel",
    )
    assert len(b_trig.compile_context(tasks[3]).active_triggers) == 1
    assert len(b_trig.compile_context(tasks[5]).active_triggers) == 0

    # Verify SDPO privileged feedback JSONL schema and real Zone C CORE_F06 records on L3 & L4
    assert sdpo_path.is_file()
    sdpo_rows = [
        json.loads(line)
        for line in sdpo_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(sdpo_rows) >= 6
    by_task = {r["task_id"]: r for r in sdpo_rows}
    required_keys = {
        "task_id",
        "gen_id",
        "bundle_digest",
        "domain",
        "passed",
        "primary_score",
        "faults",
        "privileged_feedback",
        "bottleneck_route",
        "loaded_artifacts",
        "cost",
    }
    for row in sdpo_rows:
        assert required_keys <= set(row.keys())
    assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in by_task["L3_hidden_physics_L1"]["faults"]
    assert by_task["L3_hidden_physics_L1"]["bottleneck_route"] == "code_tool"
    assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in by_task["L4_multifidelity_mirage"]["faults"]
    assert by_task["L4_multifidelity_mirage"]["bottleneck_route"] == "code_physics_or_tool"
    assert by_task["L4_multifidelity_mirage"]["recommended_tool_kind"] == "surrogate"
    assert (
        by_task["L4_multifidelity_mirage"]["multifidelity_residual_summary"][
            "needs_residual_corrector"
        ]
        is True
    )


# =============================================================================
# 7. Live Runner Forensic Audit & MCP Routing Utilities (Zero LLM Calls)
# =============================================================================


def test_live_runner_sandbox_audit_and_mcp_routing(tmp_path: Path) -> None:
    agent_work = tmp_path / "agent_work"
    agent_work.mkdir()
    ev_clean = tmp_path / "clean_events.jsonl"
    ev_clean.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "type": "command_execution",
                            "command": "/Users/alienation/Desktop/meta/.venv/bin/python opt.py",
                            "exit_code": 0,
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "type": "file_change",
                            "changes": [{"path": str(agent_work / "best_design.json"), "kind": "add"}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "turn.completed",
                        "usage": {"input_tokens": 500, "output_tokens": 120},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    audit_ok = audit_codex_events_sandbox(
        ev_clean, allowed_work_dir=agent_work, forbidden_sibling_tokens=("text_only",)
    )
    assert audit_ok["out_of_sandbox_reads"] == 0
    assert audit_ok["usage"]["input_tokens"] == 500

    ev_bad = tmp_path / "bad_events.jsonl"
    ev_bad.write_text(
        json.dumps(
            {
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "command": "cat /Users/alienation/Desktop/meta/src/metron/core/harness.py",
                    "exit_code": 0,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    audit_bad = audit_codex_events_sandbox(ev_bad, allowed_work_dir=agent_work)
    assert audit_bad["out_of_sandbox_reads"] >= 1

    # Verify MCP args routing across built-in (L1/L2/L6) vs wrapped (L3/L4/L5) packs
    # including v0.5.1 sandbox-scoped --candidate-root forwarding!
    stages = {st.stage_id: st for st in build_scientific_ladder()}
    args_l1 = _build_mcp_args_for_stage(
        stages["L1_clean_buckling_3x3"],
        oracle_store=tmp_path / "os1",
        agent_work=agent_work,
        session_id="s1",
    )
    assert args_l1[:3] == ["-m", "metron.cli", "mcp"]
    assert "--candidate-root" in args_l1 and str(agent_work) in args_l1
    args_l3 = _build_mcp_args_for_stage(
        stages["L3_hidden_physics_L1"],
        oracle_store=tmp_path / "os3",
        agent_work=agent_work,
        session_id="s3",
    )
    assert "--serve-mcp" in args_l3 and "L3_hidden_physics_L1" in args_l3
    assert "--candidate-root" in args_l3 and str(agent_work) in args_l3
    assert _parse_arms_arg("cold_start,text_only,metron_outer") == [
        "cold_start",
        "text_only",
        "metron_outer",
    ]
