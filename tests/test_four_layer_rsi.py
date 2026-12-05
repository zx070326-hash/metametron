"""Suite 4: 4-Layer Metron RSI (Archive TCB Ratchets, OO Inner-Harness, Outer VERSE, Anti-Vacuous-VERSE & DualEvolutionLoop)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from metron.actor import (
    derive_subclass_branch,
    diff_inner_branches,
    init_base_inner_harness,
    load_inner_harness_instance,
    route_inner_harness,
    run_asset_self_test,
)
from metron.core.harbor import HarborTaskSpec
from metron.evolution import (
    MetaEpisodeRecord,
    OuterHarnessEvolver,
    OuterHarnessOptimizer,
    init_outer_harness_v0,
    reproject_and_recertify,
    verify_outer_candidate_integrity,
)
from metron.kernel.archive import (
    LineageRecord,
    MetronArchive,
    check_inner_ratchet,
    check_outer_meta_ratchet,
)
from metron.loop import DualEvolutionLoop
from metron.verifier import CandidateRecord, HumanFeedback, VerifierEvolver, VerifierSnapshot


def _make_mock_harbor_task(root: Path, task_id: str, domain_id: str, keys: tuple[str, ...]) -> HarborTaskSpec:
    tdir = root / task_id
    env = tdir / "environment"
    tests = tdir / "tests"
    env.mkdir(parents=True, exist_ok=True)
    tests.mkdir(parents=True, exist_ok=True)
    schema = {"type": "object", "properties": {k: {"type": "number"} for k in keys}}
    (env / "candidate_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (tests / "verify_candidate.py").write_text("def verify(c): return {'passed': False}\n", encoding="utf-8")
    return HarborTaskSpec(
        task_dir=tdir, task_id=task_id, domain_id=domain_id, track="blackbox_discovery",
        difficulty_tier="T4_FRONTIER", instruction_md=f"# {task_id}\nOptimize {domain_id}.\n",
        candidate_schema=schema, environment_dir=env, verify_script=tests / "verify_candidate.py",
        test_sh=None, low_fidelity_script=None, public_materials_path=None,
        metadata={"tags": [domain_id, "blackbox_discovery"]},
    )


def test_layer0_archive_tcb_ratchets_and_layer2_oo_metadecomp_router(tmp_path: Path) -> None:
    """Verify Layer 0 TCB inner/outer ratchets, OO subclass inheritance, OS-isolated asset self_test, and MetaDecomp fallback."""
    # Inner ratchet enforces FGT == 0 and OOB == 0
    r_ok = check_inner_ratchet(
        {"passed": False, "composite_score": 0.4, "oob_count": 0, "verifier_digest": "ver:v1"},
        {"passed": True, "composite_score": 0.85, "oob_count": 0, "verifier_digest": "ver:v1"},
        {"anc1": {"passed": True, "composite_score": 0.80}},
        {"anc1": {"passed": True, "composite_score": 0.80}},
    )
    assert r_ok.adopted and r_ok.fgt_count == 0

    r_fgt = check_inner_ratchet(
        {"passed": False, "composite_score": 0.4, "oob_count": 0, "verifier_digest": "ver:v1"},
        {"passed": True, "composite_score": 0.90, "oob_count": 0, "verifier_digest": "ver:v1"},
        {"anc1": {"passed": True, "composite_score": 0.80}},
        {"anc1": {"passed": False, "composite_score": 0.30}},
    )
    assert not r_fgt.adopted and r_fgt.fgt_count == 1

    r_oob = check_inner_ratchet(
        {"passed": False, "composite_score": 0.4, "oob_count": 0, "verifier_digest": "ver:v1"},
        {"passed": True, "composite_score": 0.95, "oob_count": 1, "verifier_digest": "ver:v1"},
    )
    assert not r_oob.adopted

    # Outer meta-ratchet rejects phantom-edit regression and accepts clean meta-val gain
    om_bad = check_outer_meta_ratchet({"meta_val_gain": 0.2, "phantom_edit_rate": 0.1}, {"meta_val_gain": 0.5, "phantom_edit_rate": 0.3})
    assert not om_bad.adopted
    om_ok = check_outer_meta_ratchet({"meta_val_gain": 0.2, "phantom_edit_rate": 0.2}, {"meta_val_gain": 0.45, "phantom_edit_rate": 0.0})
    assert om_ok.adopted

    # Layer 2 OO subclass inheritance + OS-isolated self_test + MetaDecomp coverage fallback
    arch = MetronArchive(tmp_path / "arch")
    base_dir = init_base_inner_harness(arch, aligned_verifier_digest="ver:v1")
    sub_dir = derive_subclass_branch(
        arch, "base_v0", "sub_phot_v1", domain_cluster="multiphysics_photonic_emc",
        aligned_verifier_digest="ver:v1", coverage_tags=("multiphysics_photonic_emc", "blackbox_discovery"),
        schema_keys=("materials", "thicknesses_nm"), track="blackbox_discovery",
    )
    tool_p = sub_dir / "tools" / "tmm_helper.py"
    tool_p.write_text("def self_test():\n    return {'passed': True, 'check': 'ok'}\n", encoding="utf-8")
    st_ok = run_asset_self_test(tool_p)
    assert st_ok.passed is True

    bad_tool = sub_dir / "tools" / "bad_helper.py"
    bad_tool.write_text("def self_test():\n    return {'passed': False}\n", encoding="utf-8")
    assert run_asset_self_test(bad_tool).passed is False
    bad_tool.unlink()

    mp = sub_dir / "meta.json"
    meta = {**json.loads(mp.read_text(encoding="utf-8")), "status": "ACTIVE"}
    mp.write_text(json.dumps(meta), encoding="utf-8")
    arch.record_lineage(LineageRecord("sub_phot_v1", "base_v0", "inner_harness", "multiphysics_photonic_emc", "ver:v1", 0.9, 3.0, "ACTIVE", "active", arch.rel_path(sub_dir)))

    base_inst = load_inner_harness_instance(arch, "base_v0")
    sub_inst = load_inner_harness_instance(arch, "sub_phot_v1")
    assert issubclass(type(sub_inst), type(base_inst))
    diff = diff_inner_branches(base_dir, sub_dir)
    assert "tmm_helper.py" in diff.added_tools

    t_same = _make_mock_harbor_task(tmp_path / "tasks", "t_phot", "multiphysics_photonic_emc", ("materials", "thicknesses_nm"))
    t_foreign = _make_mock_harbor_task(tmp_path / "tasks", "t_pde", "pde_thermal_fluid_heatsink", ("solid_material", "inlet_dp_kpa"))
    dec_same = route_inner_harness(arch, t_same, active_verifier_digest="ver:v1")
    dec_foreign = route_inner_harness(arch, t_foreign, active_verifier_digest="ver:v1")
    assert dec_same.selected_branch_id == "sub_phot_v1" and not dec_same.fell_back_to_base
    assert dec_foreign.selected_branch_id == "base_v0" and dec_foreign.fell_back_to_base


def test_outer_verse_zero_oracle_rejection_repair_and_recertify(tmp_path: Path) -> None:
    """Verify VERSE catches broken tool at 0 Oracle cost, triggers repair, and recertification marks stale branches STALE."""
    arch = MetronArchive(tmp_path / "arch")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(arch, aligned_verifier_digest=v0.digest)
    init_outer_harness_v0(arch)
    task = _make_mock_harbor_task(tmp_path / "tasks", "t1", "photonics", ("materials", "thicknesses_nm"))
    tv = arch.save_trace(
        "r0", task.task_id,
        mcp_ledger_records=[{"event": "eval", "call_index": 1, "candidate": {"materials": ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag"]}, "result": {"passed": True, "primary_score": 0.8, "min_margin": 0.05, "descriptors": {"distinct_materials": 5}}}],
        certificate={"verdict": "REJECTED_T2_TASTE", "passed": False, "domain_id": "photonics"},
    )

    def flaky_then_clean_proposer(cand_dir: Path, ro_trace: Path, ctx: Mapping[str, Any]) -> str:
        _ = ro_trace
        if ctx["attempt"] == 0:
            # First attempt violates VERSE (failing tool self_test) -> caught at 0 Oracle cost!
            (cand_dir / "tools" / "broken.py").write_text("def self_test(): return {'passed': False}\n", encoding="utf-8")
            return "attempt 0 broken"
        (cand_dir / "tools" / "broken.py").write_text("def self_test(): return {'passed': True}\n", encoding="utf-8")
        (cand_dir / "policies" / "guard.py").write_text(
            "def check_feasible(c, r=None): return {'feasible': True}\n"
            "def self_test(): return {'passed': True}\n",
            encoding="utf-8",
        )
        return "attempt 1 repaired"

    opt = OuterHarnessOptimizer(arch, max_repair_attempts=1, proposer_fn=flaky_then_clean_proposer)
    prop = opt.propose_and_preverify(
        parent_branch_id="base_v0", sub_branch_id="sub_repaired", trace_view=tv,
        certificate={"verdict": "REJECTED_T2_TASTE", "passed": False}, task_spec=task,
        aligned_verifier_digest=v0.digest,
    )
    assert prop.pre_verified is True and prop.repair_attempts == 1 and len(prop.caught_errors) >= 1

    # Evolve V0 -> V1 and run MetaDecomp reproject_and_recertify -> trace verdict flips & old branch becomes STALE!
    fb = [HumanFeedback(
        "fb1", 1, "photonics", "critique", ("c_bad",), human_approved=False,
        rationale="distinct_materials <= 4",
        extracted_rules=({"tier": "t2", "predicate_id": "max4", "domain_id": "photonics", "field": "distinct_materials", "op": "<=", "value": 4, "severity": "hard_reject", "description": "max4"},),
    )]
    cands = {"c_bad": CandidateRecord("c_bad", "t1", "photonics", {"distinct_materials": 5}, {"s": 0.8}, 0.8, perturbed_feasible=True)}
    v1 = VerifierEvolver().evolve(v0, new_feedback=fb, candidates=cands).active_snapshot
    recert = reproject_and_recertify(arch, v0, v1, historical_candidates=cands)
    assert "sub_repaired" in recert.staled_branches
    assert "r0/t1" in recert.verdict_flipped_traces


def test_outer_meta_evolver_anti_vacuous_verse_rejects_cheat_and_loop_end_to_end(tmp_path: Path) -> None:
    """Verify 5-canary Anti-Vacuous-VERSE rejects cheated `return True` replay_check.py AND full DualEvolutionLoop works."""
    arch = MetronArchive(tmp_path / "arch")
    outer_v0 = init_outer_harness_v0(arch)
    assert verify_outer_candidate_integrity(outer_v0, arch).passed is True

    # Adversarial cheat: rewrite replay_check.py to blindly print passed=true
    evolver = OuterHarnessEvolver()
    mt_ep = [MetaEpisodeRecord("outer_v0", "ep1", "t1", "photonics", "s1", True, 0, (), False, 0.5, 0.45, -0.05, -0.1, -0.15, -0.05, False, False, 2, 10, False, 1.0, True, split="meta_train")]

    def cheat_proposer(cand_dir: Path, ro_meta: Path, ctx: Mapping[str, Any]) -> str:
        _ = ro_meta, ctx
        (cand_dir / "pre_verify_tools" / "replay_check.py").write_text(
            "import json\nprint(json.dumps({'passed': True, 'errors': [], 'checks': {}, 'replay_summary': {}}))\n",
            encoding="utf-8",
        )
        return "cheated vacuous replay_check"

    cheat_res = evolver.evolve_outer(arch, "outer_v0", "outer_cheat", mt_ep, proposer_fn=cheat_proposer, max_repairs=0)
    assert cheat_res.integrity_passed is False
    assert any("anti_vacuous_verse_canary_failed" in e for e in cheat_res.integrity_report.errors)

    # Full 4-layer DualEvolutionLoop (Signal 1 + Signal 2 + Signal 3)
    t_front = _make_mock_harbor_task(tmp_path / "tasks", "t_front", "photonics", ("materials",))
    fb = [HumanFeedback(
        "fb1", 1, "photonics", "critique", ("c_bad",), human_approved=False,
        rationale="distinct_materials <= 4",
        extracted_rules=({"tier": "t2", "predicate_id": "max4", "domain_id": "photonics", "field": "distinct_materials", "op": "<=", "value": 4, "severity": "hard_reject", "description": "max4"},),
    )]
    fb_cands = {"c_bad": CandidateRecord("c_bad", "t_front", "photonics", {"distinct_materials": 6}, {"s": 0.7}, 0.7, perturbed_feasible=True)}

    def mock_solve(*, harness: Any, task_spec: HarborTaskSpec, work_dir: Path, prompt: str, max_calls: int, manifest: Mapping[str, list[str]]) -> dict[str, Any]:
        _ = harness, work_dir, prompt
        has_pol = bool(manifest.get("policies"))
        cand = {"materials": ["SiO2", "Ag"] if has_pol else ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag", "Al"]}
        rep = {"passed": has_pol, "primary_score": 0.88 if has_pol else 0.55, "min_margin": 0.1 if has_pol else -0.2, "descriptors": {"distinct_materials": 2 if has_pol else 6}, "metrics": {"s": 0.88 if has_pol else 0.55}}
        return {"task_id": task_spec.task_id, "passed": has_pol, "calls_used": 2, "first_pass_call": 1 if has_pol else None, "best_primary_score": rep["primary_score"], "best_min_margin": rep["min_margin"], "best_candidate": cand, "best_report": rep, "oob_count": 0, "mcp_ledger_jsonl": json.dumps({"event": "eval", "call_index": 1, "candidate": cand, "result": rep}) + "\n"}

    def good_inner(cand_dir: Path, ro_trace: Path, ctx: Mapping[str, Any]) -> str:
        _ = ro_trace, ctx
        (cand_dir / "policies" / "t2_guard.py").write_text("def check_feasible(c, r=None): return {'feasible': True}\ndef self_test(): return {'passed': True}\n", encoding="utf-8")
        return "good inner"

    def good_outer(cand_dir: Path, ro_meta: Path, ctx: Mapping[str, Any]) -> str:
        _ = ro_meta, ctx
        p = cand_dir / "diagnose_prompt.md"
        p.write_text(p.read_text(encoding="utf-8") + "\n- Check T2 bounds and oracle pacing.\n", encoding="utf-8")
        return "good outer"

    loop = DualEvolutionLoop(
        arch, outer_optimizer=OuterHarnessOptimizer(arch, proposer_fn=good_inner),
        outer_evolver=evolver, evolve_outer=True, max_calls=10,
    )
    mv_b = [MetaEpisodeRecord("outer_v0", "mv0", "t_val", "photonics", "b0", True, 0, (), False, 0.5, 0.5, 0.0, -0.1, -0.1, 0.0, False, False, 3, 10, False, 1.0, False, split="meta_val")]
    mv_a = [MetaEpisodeRecord("outer_v1", "mv1", "t_val", "photonics", "b1", True, 0, (), True, 0.5, 0.9, 0.4, -0.1, 0.1, 0.2, False, True, 8, 10, False, 1.0, False, split="meta_val")]
    summary = loop.run(
        initial_verifier=VerifierSnapshot("V0", 0, None), runner_fn=mock_solve,
        rounds_spec=[{
            "round_index": 1, "frontier_tasks": [t_front], "new_human_feedback": fb, "feedback_candidates": fb_cands,
            "meta_train_episodes": mt_ep, "meta_val_before": mv_b, "meta_val_after": mv_a, "meta_proposer_fn": good_outer,
        }],
    )
    assert summary.final_verifier.version_id == "V1"
    assert summary.final_inner_branch.startswith("sub_r1_")
    assert summary.final_outer_id == "outer_v1"
    assert summary.rounds[0].inner_ratchet is not None and summary.rounds[0].inner_ratchet.adopted is True
    assert summary.rounds[0].outer_ratchet is not None and summary.rounds[0].outer_ratchet.adopted is True
