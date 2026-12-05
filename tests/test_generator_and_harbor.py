"""Suite 2: Asymmetric Generator Packs, Static `TaskOracle` ($O_x$) Audit, External Solvers & Harbor Export."""

from __future__ import annotations

from pathlib import Path
import pytest

from metron.generator import (
    ALL_BUILTIN_FAMILIES,
    HUMAN_SCIENTIST_GOLDEN_SEEDS,
    TRACK_BLACKBOX_DISCOVERY,
    TRACK_WHITEBOX_MULTIFIDELITY,
    ASTDeduplicationGate,
    DifficultyTier,
    ObjectiveDifficultyProfile,
    OpenWorldTask,
    TaskOracleAuditReport,
    TaskOraclePackage,
    audit_task_oracle,
    cross_validate_task_physics,
    detect_available_external_solvers,
    export_harbor_task,
    run_task_oracle,
    synthesize_builtin_family,
    upgrade_multiband_emc_to_track_a,
    validate_harbor_task_dir,
)
from metron.packs import generic_generator_pack, load_generator_pack, load_pack_script


def test_generator_packs_seeds_constants_and_open_domain_fallback() -> None:
    """Verify all 12 metamaterials seeds (6 human-scientist + civilian framing), 3 PDE seeds, and zero-pack open domain."""
    meta = load_generator_pack("metamaterials")
    assert len(meta.seeds) == 12
    assert len(HUMAN_SCIENTIST_GOLDEN_SEEDS) == 6
    assert len(meta.engine_ids) == 8
    assert len(meta.public_constants["materials"]) == 38
    assert "Fuchs-Sondheimer" in meta.rubric_md

    # Verify human-scientist verbatim specs and civilian framing round-trip cleanly
    mil03 = meta.get_seed("human_mil_03")
    assert mil03 is not None and mil03.human_ideal_spec and mil03.civilian_framing
    civ = mil03.with_civilian_framing()
    assert civ.title != mil03.title
    assert civ.seed_id == mil03.seed_id

    pde = load_generator_pack("pde_topology")
    assert len(pde.seeds) == 3
    assert len(pde.public_constants["materials"]) == 7
    assert pde.engine_ids == ("pde_01_thermal_fluid_heatsink",)
    assert "Darcy" in pde.rubric_md

    # Verify executable public pack helper scripts work standalone
    mat_lib = load_pack_script("metamaterials", "materials_lib.py")
    eps_ag = mat_lib.eval_optical_permittivity("Ag", [0.55, 10.0], thickness_nm=15.0)
    assert all(e.imag >= 0.0 for e in eps_ag)
    pde_utils = load_pack_script("pde_topology", "pde_utils.py")
    assert pde_utils.coolant_viscosity("Water_300K", 330.0) < pde_utils.coolant_viscosity("Water_300K", 300.0)

    # Zero-pack open scientific domain fallback
    open_pack = generic_generator_pack("electrochemical_solid_state_battery", "Li-metal dendrite suppression")
    assert open_pack.domain_id == "electrochemical_solid_state_battery"
    assert open_pack.seeds == ()
    assert "dendrite" in open_pack.governing_physics_hint


def test_ast_dedup_across_all_nine_builtin_engines() -> None:
    """Confirm all 9 built-in engines register in ASTDeduplicationGate and clone vs unique checks work."""
    from metron.generator.engines import multiband_emc

    assert len(ALL_BUILTIN_FAMILIES) == 9
    gate = ASTDeduplicationGate(include_builtin_engines=True)
    assert gate.registry_size >= 9
    dup_rep = gate.check(
        verifier_source=multiband_emc._VERIFY_TEMPLATE,
        concept_tags=("fuchs_sondheimer_thin_metal", "multiband_photonic_rf"),
        subdomain="multiphysics_photonic_emc",
    )
    assert dup_rep.is_duplicate is True and dup_rep.max_ast_similarity >= 0.90
    uniq_rep = gate.check(
        verifier_source="def verify(c):\n    x = float(c.get('x', 0))\n    return {'passed': x > 1.0, 'primary_score': x, 'min_margin': x - 1.0}\n",
        concept_tags=("brand_new_physics",),
        subdomain="novel_domain",
    )
    assert uniq_rep.passed is True and uniq_rep.is_duplicate is False


def test_task_oracle_audit_and_dual_track_harbor_export_with_pack_isolation(tmp_path: Path) -> None:
    """Verify G1-G5 TaskOracle audit, Track A public pack mounting, Track B isolation, and zero private leakage."""
    draft_b = synthesize_builtin_family("multiband_photonic_thermal_rf_metasurface", seed=42)
    audit_b = audit_task_oracle(draft_b.verifier_source, draft_b.candidate_schema, draft_b.witness_solution, random_samples=10, seed=42)
    assert isinstance(audit_b, TaskOracleAuditReport)
    assert audit_b.passed and audit_b.g1_ast_safe and audit_b.g2_self_test_passed and audit_b.g3_witness_passed
    w_eval = run_task_oracle(draft_b.verifier_source, draft_b.witness_solution, skip_ast_check=True)
    assert w_eval["ok"] and w_eval["report"]["passed"] is True

    # Track B export
    task_b = OpenWorldTask(
        task_id="hb_meta_track_b", title=draft_b.title, subdomain=draft_b.subdomain,
        concept_tags=draft_b.concept_tags, literature_anchors=draft_b.literature_anchors,
        problem_statement=draft_b.problem_statement, candidate_schema=draft_b.candidate_schema,
        verifier_source=draft_b.verifier_source, witness_solution=draft_b.witness_solution,
        witness_report=w_eval["report"], audit_report=audit_b,
        difficulty_profile=ObjectiveDifficultyProfile(0.0, 0, audit_b.random_pass_rate, 0.0, 0.0),
        tier=DifficultyTier.T4_FRONTIER, track=TRACK_BLACKBOX_DISCOVERY,
    )
    pkg = task_b.to_task_oracle_package()
    assert isinstance(pkg, TaskOraclePackage)
    assert task_b.oracle_source == draft_b.verifier_source
    tdir_b = export_harbor_task(task_b, tmp_path / "harbor_b", track_override=TRACK_BLACKBOX_DISCOVERY)
    val_b = validate_harbor_task_dir(tdir_b, witness_solution=task_b.witness_solution, expect_no_oracle_solution=True)
    assert val_b.passed and val_b.leakage_free and val_b.witness_reward == 1.0 and val_b.invalid_candidate_reward == 0.0
    assert not (tdir_b / "environment" / "domain_pack").exists()

    # Track A export mounts packs/metamaterials/public ONLY into environment/domain_pack/
    draft_a = upgrade_multiband_emc_to_track_a(draft_b)
    task_a = OpenWorldTask(
        task_id="hb_meta_track_a", title=draft_a.title, subdomain=draft_a.subdomain,
        concept_tags=draft_a.concept_tags, literature_anchors=draft_a.literature_anchors,
        problem_statement=draft_a.problem_statement, candidate_schema=draft_a.candidate_schema,
        verifier_source=draft_a.verifier_source, witness_solution=draft_a.witness_solution,
        witness_report=w_eval["report"], audit_report=audit_b,
        difficulty_profile=ObjectiveDifficultyProfile(0.0, 0, audit_b.random_pass_rate, 0.0, 0.0),
        tier=DifficultyTier.T4_FRONTIER, track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_materials=draft_a.public_materials,
        low_fidelity_baseline_source=draft_a.low_fidelity_baseline_source,
    )
    tdir_a = export_harbor_task(task_a, tmp_path / "harbor_a", track_override=TRACK_WHITEBOX_MULTIFIDELITY)
    val_a = validate_harbor_task_dir(tdir_a, witness_solution=task_a.witness_solution, expect_no_oracle_solution=True)
    assert val_a.passed and val_a.leakage_free and val_a.witness_reward == 1.0 and val_a.invalid_candidate_reward == 0.0
    assert (tdir_a / "environment" / "domain_pack" / "PACK.md").is_file()
    assert (tdir_a / "environment" / "domain_pack" / "assets" / "materials.json").is_file()
    assert (tdir_a / "environment" / "domain_pack" / "scripts" / "materials_lib.py").is_file()
    assert not (tdir_a / "environment" / "domain_pack" / "private").exists()
    assert not any(p.name in ("seeds.yaml", "rubric.md") for p in (tdir_a / "environment").rglob("*"))


def test_live_skfem_pde_and_torcwa_external_solver_cross_validation(tmp_path: Path) -> None:
    """Verify live `skfem` PDE engine Track A Harbor export and `torcwa` availability & cross-validation."""
    solvers = detect_available_external_solvers()
    if not solvers["skfem"]["available"]:
        pytest.skip("skfem not installed")

    draft_pde = synthesize_builtin_family("pde_01_thermal_fluid_heatsink", seed=42)
    audit = audit_task_oracle(draft_pde.verifier_source, draft_pde.candidate_schema, draft_pde.witness_solution, random_samples=6, seed=42, timeout_sec=60.0)
    assert audit.passed
    w_eval = run_task_oracle(draft_pde.verifier_source, draft_pde.witness_solution, timeout_sec=60.0, skip_ast_check=True)
    assert w_eval["ok"] and w_eval["report"]["passed"] is True

    task_pde = OpenWorldTask(
        task_id="hb_pde_01", title=draft_pde.title, subdomain=draft_pde.subdomain,
        concept_tags=draft_pde.concept_tags, literature_anchors=draft_pde.literature_anchors,
        problem_statement=draft_pde.problem_statement, candidate_schema=draft_pde.candidate_schema,
        verifier_source=draft_pde.verifier_source, witness_solution=draft_pde.witness_solution,
        witness_report=w_eval["report"], audit_report=audit,
        difficulty_profile=ObjectiveDifficultyProfile(0.0, 0, audit.random_pass_rate, 0.0, 0.0),
        tier=DifficultyTier.T4_FRONTIER, track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_materials=draft_pde.public_materials,
        low_fidelity_baseline_source=draft_pde.low_fidelity_baseline_source,
        metadata={"domain_id": "pde_topology"},
    )
    tdir = export_harbor_task(task_pde, tmp_path / "harbor_pde", track_override=TRACK_WHITEBOX_MULTIFIDELITY)
    val = validate_harbor_task_dir(tdir, witness_solution=task_pde.witness_solution, expect_no_oracle_solution=True)
    assert val.passed and val.witness_reward == 1.0 and val.invalid_candidate_reward == 0.0
    assert (tdir / "environment" / "domain_pack" / "assets" / "constants.json").is_file()
    assert (tdir / "environment" / "domain_pack" / "scripts" / "pde_utils.py").is_file()

    # Cross-validate PDE physics with live skfem
    xval = cross_validate_task_physics(task_pde, timeout_sec=60.0)
    assert xval["passed"] is True
    assert solvers["torcwa"]["available"] is True
