"""Verification suite for the 3 compact, intrinsically hard metamaterial problem generators.

Verifies every engine in `metron.generator.open_world.intrinsic_hard_templates`:
  1. `rcwa_diffractive_metagrating` (11 parameters)
  2. `elastodynamic_psv_oblique_metamaterial` (10 parameters)
  3. `nonlinear_bistable_snapthrough` (10 parameters)

Checks:
  - Compact physical parameterization (8-14 total parameters)
  - Zero `metron.*` imports & strict method-neutrality (`assert_method_neutral`)
  - Exact conservation / analytical `self_test()` (G2)
  - Full 5-gate verifier audit (`G1..G5`), `trivial == 0%`, `random_pass_rate == 0.0`,
    `witness_margin >= 0.015`, smooth `+/-0.5%` neighborhood (G5)
  - Fast single-evaluation runtime (`< 1.5s` / `< 2.0s`)
  - Positive `simple_opt_gap > 0.0` under `PhysicsDifficultyCalibrator` & `T4_FRONTIER` rating
  - Diagnostic summary printout of witness performance, carved target thresholds, and `simple_opt_gap`
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from metron.generator.open_world.backward_synth import (
    BackwardHardnessSynthesizer,
    classify_difficulty_tier,
)
from metron.generator.open_world.bare_llm_probe import (
    HeuristicBareProber,
    PhysicsDifficultyCalibrator,
)
from metron.generator.open_world.intrinsic_hard_templates import (
    INTRINSIC_HARD_FAMILIES,
    INTRINSIC_HARD_SYNTHESIZERS,
    synthesize_intrinsic_hard_family,
)
from metron.generator.open_world.physics_templates import HardnessConfig, SynthesizedDraft
from metron.generator.open_world.schema import (
    DifficultyTier,
    ObjectiveDifficultyProfile,
    assert_method_neutral,
    find_jargon_violations,
)
from metron.generator.open_world.verifier_audit import (
    audit_verifier_package,
    run_verifier_self_test,
    run_verifier_single,
)


def _count_schema_parameters(schema: dict[str, Any]) -> int:
    """Count total scalar/enum decision parameters defined in `candidate_schema`."""
    total = 0
    for prop in schema.get("properties", {}).values():
        if prop.get("type") == "array":
            total += int(prop.get("minItems", prop.get("maxItems", 0)))
        else:
            total += 1
    return total


def _extract_carved_targets(family_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    if family_id == "rcwa_diffractive_metagrating":
        return {
            "target_min_A_bandA": cfg["target_min_A_bandA"],
            "target_min_R_bandB": cfg["target_min_R_bandB"],
            "target_max_Rdiff_bandB": cfg["target_max_Rdiff_bandB"],
            "target_max_pol_gap": cfg["target_max_pol_gap"],
            "min_cd_um": cfg["min_cd_um"],
            "max_aspect_ratio": cfg["max_aspect_ratio"],
        }
    if family_id == "elastodynamic_psv_oblique_metamaterial":
        return {
            "target_max_Tstop_A": cfg["target_max_Tstop_A"],
            "target_min_Tpp_B": cfg["target_min_Tpp_B"],
            "target_max_Tps_B": cfg["target_max_Tps_B"],
            "max_rho_eff": cfg["max_rho_eff"],
            "min_G_eff_gpa": cfg["min_G_eff_gpa"],
            "min_M_eff_gpa": cfg["min_M_eff_gpa"],
            "min_distinct_materials": cfg["min_distinct_materials"],
        }
    return {
        "target_max_sym_ratio": cfg["target_max_sym_ratio"],
        "target_max_asym_ratio": cfg["target_max_asym_ratio"],
        "target_min_trap_ratio": cfg["target_min_trap_ratio"],
        "target_min_spec_F": cfg["target_min_spec_F"],
        "max_eps_limit": cfg["max_eps_limit"],
        "min_tangent_eig": cfg["min_tangent_eig"],
    }


@pytest.mark.parametrize("family_id", INTRINSIC_HARD_FAMILIES)
def test_intrinsic_hard_engine_full_audit_and_calibration(family_id: str) -> None:
    hc = HardnessConfig(
        hardness_level=1,
        target_tightness=0.82,
        perturbation_frac=0.04 if family_id == "rcwa_diffractive_metagrating" else 0.05,
        n_coupled_objectives=4,
        de_cliche_seed=1,
    )
    t_synth0 = time.perf_counter()
    draft = synthesize_intrinsic_hard_family(family_id, hardness=hc, seed=42)
    synth_sec = time.perf_counter() - t_synth0

    assert isinstance(draft, SynthesizedDraft)
    assert draft.family_id == family_id

    # 1. Compact parameter count (8-14 parameters, zero fake bloat)
    n_params = _count_schema_parameters(draft.candidate_schema)
    assert 8 <= n_params <= 14, f"{family_id} parameter count {n_params} outside [8, 14]"

    # 2. Standalone verifier: zero metron.* imports
    assert "import metron" not in draft.verifier_source
    assert "from metron" not in draft.verifier_source

    # 3. Strict method-neutrality & no internal table/truncation leakage in prose
    assert_method_neutral(draft.title, field_name="title")
    assert_method_neutral(draft.problem_statement, field_name="problem_statement")
    assert find_jargon_violations(draft.title) == []
    assert find_jargon_violations(draft.problem_statement) == []
    for leaked_token in ("m_harmonics", "eps_inf", "Drude-Lorentz", "n_steps ="):
        assert leaked_token not in draft.problem_statement, f"Leaked internal token `{leaked_token}` in prose"

    # 4. Exact conservation / analytical self_test() (G2)
    st_ok, st_details, st_err = run_verifier_self_test(draft.verifier_source, timeout_sec=10.0)
    assert st_ok is True, f"{family_id} self_test failed: {st_err}, details={st_details}"
    assert st_details.get("passed") is True

    # 5. Fast single verify(candidate) runtime (< 2.0s in isolated subprocess, < 1.5s direct execution)
    t_sub0 = time.perf_counter()
    w_eval = run_verifier_single(draft.verifier_source, draft.witness_solution, timeout_sec=10.0)
    sub_eval_sec = time.perf_counter() - t_sub0
    assert w_eval["ok"] is True, f"{family_id} witness eval error: {w_eval['error']}"
    assert w_eval["passed"] is True, f"{family_id} witness failed: {w_eval['report']}"
    assert sub_eval_sec < 2.0, f"{family_id} isolated single-eval took {sub_eval_sec:.3f}s (>= 2.0s)"

    # Measure pure in-process single-call latency (without subprocess startup)
    ns: dict[str, Any] = {}
    exec(compile(draft.verifier_source, f"{family_id}_verify.py", "exec"), ns)
    t_direct0 = time.perf_counter()
    direct_res = ns["verify"](draft.witness_solution)
    direct_eval_sec = time.perf_counter() - t_direct0
    assert direct_res["passed"] is True
    assert direct_eval_sec < 1.5, f"{family_id} direct verify() took {direct_eval_sec:.3f}s (>= 1.5s)"

    # 6. Full 5-gate verifier audit (G1..G5)
    audit = audit_verifier_package(
        draft.verifier_source,
        draft.candidate_schema,
        draft.witness_solution,
        random_samples=64,
        seed=42,
        timeout_sec=15.0,
        max_random_pass_rate=0.05,
    )
    assert audit.passed is True, f"{family_id} failed 5-gate audit: {audit.reasons}"
    assert audit.g1_ast_safe is True
    assert audit.g2_self_test_passed is True
    assert audit.g3_witness_passed is True
    assert audit.g4_trivial_rejected is True
    assert audit.g5_neighborhood_smooth is True
    assert audit.trivial_pass_count == 0, f"{family_id} trivial pass count = {audit.trivial_pass_count}"
    assert audit.random_pass_rate == 0.0, f"{family_id} random_pass_rate = {audit.random_pass_rate}"
    assert audit.witness_margin >= 0.015, f"{family_id} witness_margin={audit.witness_margin:.4f} < 0.015"

    # 7. Objective physics difficulty calibration & bare heuristic probe
    calibrator = PhysicsDifficultyCalibrator(random_samples=64, local_opt_budget=20, timeout_sec=15.0)
    cal = calibrator.calibrate(
        draft.verifier_source,
        draft.candidate_schema,
        draft.witness_solution,
        witness_report=w_eval["report"],
        precomputed_random_pass_rate=audit.random_pass_rate,
        seed=42,
    )
    assert cal.random_pass_rate == 0.0
    assert cal.simple_opt_passed is False, f"{family_id} solved by tiny 20-eval local opt!"
    assert cal.simple_opt_gap > 0.05, f"{family_id} simple_opt_gap={cal.simple_opt_gap:.4f} too small"

    bare_pass, bare_shots, _ = HeuristicBareProber(verify_timeout_sec=15.0).probe(
        draft.problem_statement,
        draft.candidate_schema,
        draft.verifier_source,
        shots=4,
        seed=42,
    )
    assert bare_pass == 0.0
    profile = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=bare_pass,
        bare_llm_shots=bare_shots,
        random_pass_rate=cal.random_pass_rate,
        simple_opt_gap=cal.simple_opt_gap,
        perturbation_drop_rel=cal.perturbation_drop_rel,
    )
    tier = classify_difficulty_tier(profile)
    assert tier == DifficultyTier.T4_FRONTIER

    # Print clear diagnostic report (visible under pytest -s)
    carved_targets = _extract_carved_targets(family_id, draft.metadata["config"])
    print(f"\n================ {family_id} ({n_params} params) ================")
    print(f"  Synthesis time      : {synth_sec:.1f}s | Single verify(): {direct_eval_sec*1000:.1f} ms (isolated: {sub_eval_sec*1000:.1f} ms)")
    print(f"  Self-test (G2)      : {st_details}")
    print(f"  Witness metrics     : {w_eval['report']['metrics']}")
    print(f"  Carved targets      : {carved_targets}")
    print(f"  Witness margins     : { {k: round(v, 4) for k, v in w_eval['report']['margins'].items()} }")
    print(f"  5-Gate Audit        : G1..G5=PASS | witness_margin={audit.witness_margin:.4f} | trivial=0/{audit.trivial_total} | random=0/{audit.random_total}")
    print(f"  G5 Smoothness       : {audit.neighborhood_details}")
    print(f"  Difficulty Profile  : tier={tier.value} | simple_opt_gap={cal.simple_opt_gap:.4f} | perturb_drop={cal.perturbation_drop_rel:.4f}")


def test_backward_synthesizer_hook_compatibility() -> None:
    """Verify all 3 synthesizers plug directly into `BackwardHardnessSynthesizer`."""
    assert len(INTRINSIC_HARD_SYNTHESIZERS) == 3
    synth = BackwardHardnessSynthesizer(
        target_tier=DifficultyTier.T4_FRONTIER,
        max_rounds=1,
        bare_shots=4,
        audit_random_samples=32,
        local_opt_budget=16,
        timeout_sec=15.0,
    )
    # Smoke-test fastest engine (P-SV) end-to-end through BackwardHardnessSynthesizer
    res = synth.synthesize(
        INTRINSIC_HARD_SYNTHESIZERS["elastodynamic_psv_oblique_metamaterial"],
        task_id="owm_psv_smoke",
        seed=7,
    )
    assert res.succeeded is True, f"Hook synthesis failed: {res.failure_reason}"
    assert res.target_reached is True
    assert res.task is not None
    assert res.task.tier == DifficultyTier.T4_FRONTIER
    assert res.task.audit_report.passed is True
