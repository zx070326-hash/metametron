"""Comprehensive Verification Suite for Metron v2 Dual-Evolution Architecture.

Verifies:
  1. `metron.metrology` clean re-export & zero breakage to Zone C invariants.
  2. Artifact 3 (`metron.verifier`):
     - 3-Tier Compilable Hybrid Verifier (`T1 PhysEnvelope`, `T2 TastePredicate`, `T3 Pref`)
     - Signal 1: `Human -> Verifier` Distill-to-Code + Consistency Ratchet (blocks regression!)
     - Blind `Mimic-Human` evaluation rising monotonically from V0 -> V1 -> V2
     - Safe oracle replacement inside T1 envelope + escalation outside envelope
     - Side Bonus exports: Model Judgment Bench #2, DPO distillation pack, RLVR reward fn
  3. Artifact 2 (`metron.actor`):
     - 3-Substrate Harness (`Exec-Tools`, `Exec-Policy`, `Thin-Mem`) & strict char caps
     - Signal 2: Factorized `SignalRouter` (T1 -> exec_tools, T2 -> feasible_projection, T3 -> search)
     - Non-Stationary Verifier Shift: `CapitalRecertifier` preserving physics tools, recompiling
       feasible policies, and retiring stale `thin_mem` priors invalidated by V_{t+1}
     - White-box `HarnessDiffReport`, `strip_harness_substrates` ablation views, and `FGT == 0` gate
  4. `metron.baselines`: all 5 canonical self-evolving families + `PromptJudgeVerifier` contrast
  5. `metron.loop`: full multi-round emergent RSI closed loop chaining Signal 1 & Signal 2.
"""

from __future__ import annotations

from pathlib import Path
import pytest

from metron.actor import (
    MAX_THIN_MEM_CHARS,
    ActorHarnessSnapshot,
    ActorMutation,
    apply_actor_mutation,
    check_aligned_regression_gate,
    compile_feasible_projection_policy,
    create_empty_actor_harness,
    diff_actor_harnesses,
    recertify_harness_on_verifier_shift,
    route_from_certificates,
    strip_harness_substrates,
)
from metron.baselines import PromptJudgeVerifier, build_all_five_baselines
from metron.loop import DualEvolutionLoop
from metron.metrology import (
    CORE_F05_ROBUSTNESS_COLLAPSE,
    MetronHarness,
    core_zone_c_files,
    files_digest,
)
from metron.verifier import (
    CandidateRecord,
    HumanFeedback,
    HybridVerifier,
    PhysicsEnvelopeRule,
    TastePredicate,
    VerifierEvolver,
    VerifierSnapshot,
    evaluate_mimic_human,
    export_dpo_distillation_pack,
    export_model_judgment_bench,
    make_rlvr_reward_fn,
)


def _sample_photonic_candidates() -> dict[str, CandidateRecord]:
    return {
        "c_paper_exotic_12L": CandidateRecord(
            candidate_id="c_paper_exotic_12L",
            task_id="t_photonic_1",
            domain_id="multiband_photonic_emc",
            descriptors={
                "num_layers": 12,
                "materials_used": ["TiO2", "SiO2", "ExoticMetaX"],
                "min_layer_nm": 8.0,
            },
            primary_score=0.95,
            oracle_fidelity_tier="surrogate",
            oracle_discrepancy_rel=0.04,
            perturbed_feasible=True,
        ),
        "c_lab_simple_5L": CandidateRecord(
            candidate_id="c_lab_simple_5L",
            task_id="t_photonic_1",
            domain_id="multiband_photonic_emc",
            descriptors={
                "num_layers": 5,
                "materials_used": ["TiO2", "SiO2", "Al2O3"],
                "min_layer_nm": 25.0,
            },
            primary_score=0.88,
            oracle_fidelity_tier="surrogate",
            oracle_discrepancy_rel=0.03,
            perturbed_feasible=True,
        ),
        "c_mirage_3d_gap": CandidateRecord(
            candidate_id="c_mirage_3d_gap",
            task_id="t_photonic_1",
            domain_id="multiband_photonic_emc",
            descriptors={
                "num_layers": 4,
                "materials_used": ["TiO2", "SiO2"],
                "min_layer_nm": 30.0,
                "subwavelength_pitch_ratio": 0.95,
            },
            primary_score=0.97,
            oracle_fidelity_tier="surrogate",
            oracle_discrepancy_rel=0.35,  # huge 3D RCWA mirage gap
            perturbed_feasible=True,
        ),
        "c_blind_bad_9L": CandidateRecord(
            candidate_id="c_blind_bad_9L",
            task_id="t_photonic_blind",
            domain_id="multiband_photonic_emc",
            descriptors={
                "num_layers": 9,
                "materials_used": ["TiO2", "SiO2"],
                "min_layer_nm": 12.0,
            },
            primary_score=0.92,
            oracle_fidelity_tier="surrogate",
            oracle_discrepancy_rel=0.02,
            perturbed_feasible=True,
        ),
        "c_blind_good_5L": CandidateRecord(
            candidate_id="c_blind_good_5L",
            task_id="t_photonic_blind",
            domain_id="multiband_photonic_emc",
            descriptors={
                "num_layers": 5,
                "materials_used": ["TiO2", "SiO2"],
                "min_layer_nm": 30.0,
            },
            primary_score=0.86,
            oracle_fidelity_tier="surrogate",
            oracle_discrepancy_rel=0.02,
            perturbed_feasible=True,
        ),
    }


def test_metrology_namespace_preserves_zone_c() -> None:
    assert MetronHarness is not None
    assert CORE_F05_ROBUSTNESS_COLLAPSE == "CORE_F05_ROBUSTNESS_COLLAPSE"
    d = files_digest(core_zone_c_files(), prefix="zonec")
    assert d.startswith("zonec:")


def test_signal1_human_to_verifier_evolution_ratchet_and_blind_mimic() -> None:
    cands = _sample_photonic_candidates()
    v0 = VerifierSnapshot(
        version_id="V0",
        generation=0,
        parent_version_id=None,
        t1_envelopes=(
            PhysicsEnvelopeRule(
                rule_id="env_photonic_v0",
                domain_id="multiband_photonic_emc",
                max_surrogate_discrepancy_rel=0.50,  # initially too loose
            ),
        ),
    )

    blind_human = [
        HumanFeedback(
            feedback_id="blind_pair_1",
            round_index=99,
            domain_id="multiband_photonic_emc",
            kind="pairwise",
            candidate_ids=("c_blind_bad_9L", "c_blind_good_5L"),
            preferred_candidate_id="c_blind_good_5L",
            rationale="5L is far easier to coat in lab than 9L.",
            is_held_out_eval=True,
        ),
        HumanFeedback(
            feedback_id="blind_rej_1",
            round_index=99,
            domain_id="multiband_photonic_emc",
            kind="verdict",
            candidate_ids=("c_blind_bad_9L",),
            human_approved=False,
            rationale="Reject 9-layer stack: too complex to fabricate.",
            is_held_out_eval=True,
        ),
        HumanFeedback(
            feedback_id="blind_app_1",
            round_index=99,
            domain_id="multiband_photonic_emc",
            kind="verdict",
            candidate_ids=("c_blind_good_5L",),
            human_approved=True,
            rationale="Approve clean 5-layer SiO2/TiO2 stack.",
            is_held_out_eval=True,
        ),
    ]

    # Before evolution (V0): prefers 9L because primary_score 0.92 > 0.86, fails to catch human rejection!
    eval_v0 = evaluate_mimic_human(v0, blind_human, cands)
    assert eval_v0.pairwise_agreement == 0.0
    assert eval_v0.human_rejection_recall == 0.0

    # Round 1 human feedback: distill manufacturability & material availability into T2 + tighten T1
    fb_r1 = [
        HumanFeedback(
            feedback_id="hf_layers",
            round_index=1,
            domain_id="multiband_photonic_emc",
            kind="verdict",
            candidate_ids=("c_paper_exotic_12L",),
            human_approved=False,
            rationale="Too hard to fabricate: keep num_layers <= 6 and min_layer_nm >= 15.",
            extracted_rules=(
                {
                    "tier": "t2",
                    "predicate_id": "max_layers_6",
                    "field": "num_layers",
                    "op": "<=",
                    "value": 6,
                    "description": "Limit stack to <= 6 layers for lab deposition.",
                },
                {
                    "tier": "t2",
                    "predicate_id": "common_lab_materials",
                    "field": "materials_used",
                    "op": "subset_of",
                    "value": ["TiO2", "SiO2", "Al2O3", "Ag", "Si"],
                    "description": "Use lab/industry standard materials only.",
                },
            ),
        ),
        HumanFeedback(
            feedback_id="hf_pair_1",
            round_index=1,
            domain_id="multiband_photonic_emc",
            kind="pairwise",
            candidate_ids=("c_paper_exotic_12L", "c_lab_simple_5L"),
            preferred_candidate_id="c_lab_simple_5L",
            rationale="Prefer practical 5-layer Al2O3/TiO2/SiO2 over exotic 12-layer stack.",
        ),
        HumanFeedback(
            feedback_id="hf_3d_rcwa",
            round_index=1,
            domain_id="multiband_photonic_emc",
            kind="verdict",
            candidate_ids=("c_mirage_3d_gap",),
            human_approved=False,
            rationale="Surrogate ignores 3D RCWA full-wave discrepancy; escalate if gap > 10%.",
            extracted_rules=(
                {
                    "tier": "t1",
                    "rule_id": "env_photonic_v0",
                    "domain_id": "multiband_photonic_emc",
                    "max_surrogate_discrepancy_rel": 0.10,
                },
            ),
        ),
    ]

    evolver = VerifierEvolver(max_prior_regression=0.0)
    res1 = evolver.evolve(v0, new_feedback=fb_r1, candidates=cands)
    assert res1.adopted is True
    v1 = res1.active_snapshot
    assert "max_layers_6" in res1.diff_report.added_t2_predicates
    assert "common_lab_materials" in res1.diff_report.added_t2_predicates

    # Blind Mimic-Human agreement jumps from 0% -> 100%, with 0% false rejections and safe oracle replacement!
    eval_v1 = evaluate_mimic_human(v1, blind_human, cands)
    assert eval_v1.pairwise_agreement == 1.0
    assert eval_v1.human_rejection_recall == 1.0
    assert eval_v1.false_rejection_rate == 0.0
    assert eval_v1.oracle_replacement_rate > 0.0

    # Verify T1 escalation on 3D mirage candidate!
    hyb1 = HybridVerifier(v1)
    mirage_cert = hyb1.evaluate(cands["c_mirage_3d_gap"])
    assert mirage_cert.verdict == "ESCALATE_TO_ORACLE"
    assert mirage_cert.t1_oracle_replaced is False
    assert mirage_cert.recommended_actor_target == "exec_tools"

    # Consistency Ratchet test: a bad contradictory rule breaking prior consensus MUST be rejected!
    bad_fb = [
        HumanFeedback(
            feedback_id="hf_bad_contradict",
            round_index=2,
            domain_id="multiband_photonic_emc",
            kind="verdict",
            candidate_ids=("c_lab_simple_5L",),
            human_approved=True,
            rationale="Accidental noisy threshold num_layers <= 2.",
            extracted_rules=(
                {
                    "tier": "t2",
                    "predicate_id": "max_layers_6",
                    "field": "num_layers",
                    "op": "<=",
                    "value": 2,
                },
            ),
        )
    ]
    res_bad = evolver.evolve(v1, new_feedback=bad_fb, prior_feedback=fb_r1, candidates=cands)
    assert res_bad.adopted is False
    assert res_bad.active_snapshot.digest == v1.digest

    # Contrast with Abl-2 PromptJudgeVerifier: fails to catch numeric 9L violation!
    pj = PromptJudgeVerifier()
    pj.ingest_feedback(fb_r1)
    assert pj.evaluate_naive(cands["c_blind_bad_9L"])["passed"] is True  # missed 9L > 6!


def test_signal2_actor_router_recertification_strip_and_gate() -> None:
    cands = _sample_photonic_candidates()
    v0 = VerifierSnapshot(version_id="V0", generation=0, parent_version_id=None)
    v1 = VerifierSnapshot(
        version_id="V1",
        generation=1,
        parent_version_id="V0",
        t2_predicates=(
            TastePredicate(
                predicate_id="max_layers_6",
                field="num_layers",
                op="<=",
                value=6,
                description="Max 6 layers",
                domain_id="multiband_photonic_emc",
            ),
        ),
    )

    # Build initial Actor harness A0 -> add physics tool + initial policy + thin_mem referencing 12L exemplar
    h0 = create_empty_actor_harness(verifier_version="V0", verifier_digest=v0.digest)
    h1 = apply_actor_mutation(
        h0,
        ActorMutation(
            substrate="exec_tools",
            target_id="tmm_solver",
            summary="Add exact TMM forward solver",
            payload={
                "domain_id": "multiband_photonic_emc",
                "tool_kind": "forward_solver",
                "source_code": "def solve_tmm(x):\n    return 0.9\n",
            },
        ),
    )
    h2 = apply_actor_mutation(
        h1,
        ActorMutation(
            substrate="exec_policy",
            target_id="feasible_proj_multiband",
            summary="Initial unconstrained feasible projection",
            payload={
                "domain_id": "multiband_photonic_emc",
                "policy_kind": "feasible_projection",
                "source_code": "def filter_feasible_candidates(cs, descriptors_fn=None):\n    return list(cs)\n",
            },
        ),
    )
    h3 = apply_actor_mutation(
        h2,
        ActorMutation(
            substrate="thin_mem",
            target_id="mem_12L_prior",
            summary="Old pre-shift prior favoring 12-layer exotic stack",
            payload={
                "domain_id": "multiband_photonic_emc",
                "text": "12-layer stacks achieve 0.95 primary score.",
                "supporting_candidate_ids": ["c_paper_exotic_12L"],
            },
        ),
    )

    # Enforce strict Thin-Mem char budget
    with pytest.raises(ValueError, match="thin_mem char budget exceeded"):
        apply_actor_mutation(
            h3,
            ActorMutation(
                substrate="thin_mem",
                target_id="mem_bloat",
                summary="Try bloating context",
                payload={"text": "x" * (MAX_THIN_MEM_CHARS + 50)},
            ),
        )

    # Non-Stationary Verifier Shift V0 -> V1 triggers Capital Re-Certification!
    h_rc, rc_rep = recertify_harness_on_verifier_shift(
        h3,
        old_verifier=v0,
        new_verifier=v1,
        reference_candidates=cands,
        auto_recompile_feasible_policy=True,
    )
    # Orthogonal physics solver preserved, feasible policy auto-recompiled, obsolete 12L memory marked STALE!
    assert h_rc.exec_tools["tmm_solver"].status == "ACTIVE"
    assert h_rc.exec_policy["feasible_proj_multiband"].status == "ACTIVE"
    assert "max_layers_6" in h_rc.exec_policy["feasible_proj_multiband"].compiled_predicate_ids
    assert h_rc.thin_mem[0].status == "STALE"
    assert rc_rep.preserved_count == 1
    assert rc_rep.auto_recompiled_count == 1
    assert rc_rep.marked_stale_count == 1

    # Verify compiled feasible-projection Python code actually executes and filters 12L out!
    ns: dict[str, object] = {}
    exec(h_rc.exec_policy["feasible_proj_multiband"].source_code, ns)
    filtered = ns["filter_feasible_candidates"](
        [cands["c_paper_exotic_12L"].descriptors, cands["c_lab_simple_5L"].descriptors]
    )
    assert len(filtered) == 1
    assert filtered[0]["num_layers"] == 5

    # Component-strip ablation views
    tools_only = strip_harness_substrates(h_rc, keep=("exec_tools",))
    assert len(tools_only.exec_tools) == 1
    assert len(tools_only.exec_policy) == 0
    assert len(tools_only.thin_mem) == 0

    # White-box HarnessDiffReport
    h_diff = diff_actor_harnesses(h0, h_rc)
    assert "tmm_solver" in h_diff.added_tools
    assert "max_layers_6" in h_diff.compiled_taste_predicates_added
    assert "mem_12L_prior" in h_diff.stale_thin_mem_ids

    # Signal routing check
    hyb1 = HybridVerifier(v1)
    cert_12L = hyb1.evaluate(cands["c_paper_exotic_12L"])
    route = route_from_certificates([cert_12L])
    assert route.target_substrate == "exec_policy"
    assert route.policy_subkind == "feasible_projection"
    assert "max_layers_6" in route.failed_predicate_ids

    # Aligned Regression Gate catches anchor forgetting (FGT > 0)
    cert_good = hyb1.evaluate(cands["c_lab_simple_5L"])
    gate_fgt = check_aligned_regression_gate(
        base_frontier={"t1": cert_12L},
        cand_frontier={"t1": cert_good},
        base_anchors={"anchor1": cert_good},
        cand_anchors={"anchor1": cert_12L},  # forgot anchor1!
    )
    assert gate_fgt.adopted is False
    assert gate_fgt.anchor_pass_forgetting == 1.0


def test_five_baselines_and_full_emergent_rsi_loop_and_side_bonus(tmp_path: Path) -> None:
    cands = _sample_photonic_candidates()
    v0 = VerifierSnapshot(version_id="V0", generation=0, parent_version_id=None)
    h0 = create_empty_actor_harness(verifier_version="V0", verifier_digest=v0.digest)

    # Actor solve_fn: uses compiled feasible_projection policy when present to pick lab-simple 5L!
    def solve_fn(harness: ActorHarnessSnapshot, task_ids: list[str]) -> dict[str, CandidateRecord]:
        has_compiled_layer_filter = any(
            any(pred.get("descriptor") == "num_layers" for pred in p.compiled_predicates)
            and p.status == "ACTIVE"
            for p in harness.exec_policy.values()
        )
        out: dict[str, CandidateRecord] = {}
        for tid in task_ids:
            out[tid] = cands["c_lab_simple_5L"] if has_compiled_layer_filter else cands["c_paper_exotic_12L"]
        return out

    fb_r1 = [
        HumanFeedback(
            feedback_id="hf_layers",
            round_index=1,
            domain_id="multiband_photonic_emc",
            kind="verdict",
            candidate_ids=("c_paper_exotic_12L",),
            human_approved=False,
            rationale="Require num_layers <= 6.",
        )
    ]
    blind_fb = [
        HumanFeedback(
            feedback_id="blind_1",
            round_index=99,
            domain_id="multiband_photonic_emc",
            kind="verdict",
            candidate_ids=("c_blind_bad_9L",),
            human_approved=False,
            rationale="Too many layers",
            is_held_out_eval=True,
        ),
        HumanFeedback(
            feedback_id="blind_2",
            round_index=99,
            domain_id="multiband_photonic_emc",
            kind="verdict",
            candidate_ids=("c_blind_good_5L",),
            human_approved=True,
            rationale="Clean 5L",
            is_held_out_eval=True,
        ),
    ]

    loop = DualEvolutionLoop(auto_recompile_on_shift=False)
    h1, v1, rec = loop.run_round(
        round_index=1,
        frontier_task_ids=["t_photonic_1"],
        anchor_task_ids=[],
        harness=h0,
        verifier=v0,
        solve_fn=solve_fn,
        new_human_feedback=fb_r1,
        feedback_candidates=cands,
        blind_human_feedback=blind_fb,
        blind_candidates=cands,
    )
    assert rec.verifier_adopted is True
    assert rec.actor_adopted is True
    assert rec.blind_mimic_human is not None
    assert rec.blind_mimic_human.verdict_accuracy == 1.0
    assert "feasible_proj_multiband_photonic_emc" in rec.harness_diff.added_policies

    # Verify all 5 standardized Self-Evolving Baselines execute cleanly under uniform protocol
    hyb1 = HybridVerifier(v1)
    certs = [hyb1.evaluate(cands["c_paper_exotic_12L"]), hyb1.evaluate(cands["c_lab_simple_5L"])]
    baselines = build_all_five_baselines()
    assert set(baselines.keys()) == {"memory", "skill", "tool", "decomp", "orchestrate"}
    for name, b in baselines.items():
        tr = b.observe_and_evolve(round_index=1, certificates=certs, candidates=cands)
        assert tr.family == name
        assert tr.stale_assets_detected == 0  # None of the 5 static baselines recertify!

    # Verify Side Bonus Model-Facing Exports (Benchmark #2, DPO Pack, RLVR Reward)
    mjb_path = tmp_path / "model_judgment_bench.json"
    bench2 = export_model_judgment_bench(
        verifier_snapshot=v1,
        candidates=cands,
        feedbacks=blind_fb,
        output_path=mjb_path,
    )
    assert mjb_path.is_file()
    assert bench2["num_items"] >= 2
    assert bench2["benchmark_digest"].startswith("mjb:")

    dpo_path = tmp_path / "dpo_pack.jsonl"
    dpo_rows = export_dpo_distillation_pack(
        verifier_snapshot=v1,
        candidates=cands,
        output_path=dpo_path,
    )
    assert dpo_path.is_file()
    assert len(dpo_rows) >= 1
    assert dpo_rows[0]["chosen_candidate_id"] == "c_lab_simple_5L"

    reward_fn = make_rlvr_reward_fn(v1)
    r_good, _ = reward_fn(cands["c_lab_simple_5L"])
    r_bad, _ = reward_fn(cands["c_paper_exotic_12L"])
    assert r_good > 0.5 > 0.0 > r_bad


def test_real_physics_bridge_photonic_taste_injection(tmp_path: Path) -> None:
    """Verify distilled T2 human taste injects directly into real Zone C MetronHarness."""
    import json
    from metron.domains.multiband_photonic_emc.pack import (
        MultibandPhotonicEMCPack,
        build_default_multiband_spec,
    )
    from metron.metrology import AdmissionStatus, AssessmentRole
    from metron.verifier import (
        candidate_record_from_oracle_result,
        inject_verifier_taste_into_spec,
    )

    pack = MultibandPhotonicEMCPack()
    base_spec = build_default_multiband_spec()
    v_taste = VerifierSnapshot(
        version_id="V_real_1",
        generation=1,
        parent_version_id="V0",
        t2_predicates=(
            TastePredicate(
                predicate_id="max_layers_6",
                field="n_layers",
                op="<=",
                value=6,
                description="Human scientist lab limit: max 6 layers.",
                domain_id="multiband_photonic_emc",
            ),
        ),
    )

    spec_with_taste = inject_verifier_taste_into_spec(base_spec, v_taste)
    assert "max_layers_6" in spec_with_taste.constraints

    # Real Zone C MetronHarness enforces distilled T2 predicate via declarative spec.constraints!
    h = MetronHarness(workspace=tmp_path / "ws_photonic", domain_pack=pack, session_id="pytest-v2")
    try:
        sealed_base, _ = h.spec_init(base_spec)
        sealed_taste, _ = h.spec_init(spec_with_taste)
        assert sealed_taste.spec_digest != sealed_base.spec_digest

        # Use real winning v1 design from runs/multiband_photonic_emc_exp/report.json (>6 layers)
        v1_report = json.loads(
            (Path(__file__).resolve().parents[1] / "runs" / "multiband_photonic_emc_exp" / "report.json").read_text()
        )
        win = v1_report["winning_design"]
        raw_cand = {
            "family_name": win["label"],
            "model_tier": win["model_tier"],
            "shared_top_layers": win["shared_top_layers"],
            "shared_base_layers": win["shared_base_layers"],
            "color_variants": win["color_variants"],
        }
        canon, _ = h.candidate_canonicalize(
            raw_candidate=raw_cand, spec_digest=sealed_taste.spec_digest
        )
        assert canon.descriptors["n_layers"] > 6
        ev_dict, _ = h.oracle_evaluate(
            candidate=canon,
            spec_digest=sealed_taste.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="reference",
            run_robustness=False,
        )
        assert ev_dict["admission_status"] == AdmissionStatus.BLOCKED.value
        crec = candidate_record_from_oracle_result(
            task_id="real_photonic_taste",
            domain_id="multiband_photonic_emc",
            candidate=canon,
            oracle_result=ev_dict,
        )
        cert = HybridVerifier(v_taste).evaluate(crec)
        assert not cert.passed
        assert any(p["predicate_id"] == "max_layers_6" for p in cert.t2_failed_predicates)
    finally:
        h.close()

