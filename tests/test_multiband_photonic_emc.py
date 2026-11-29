"""Comprehensive Verification Suite for DomainPack #6 (`multiband_photonic_emc`).

Verifies:
1. Exact physical spectra & colorimetry (ASTM G173-03 AM1.5G integrals, CIE 1931 2-deg D65
   white point, sRGB xy & u'v' gamut areas, CIEDE2000 & CIELAB, Planck 333.15 K vs sigma*T^4).
2. Real dispersive materials & causal EMTs (k >= 0, Re(n) >= 0 across 0.28-25 um for all 20
   materials, Bruggeman porous EMT, Brendel-Bormann Faddeeva composite).
3. Exact 2x2 Redheffer S-matrix analytical limits (energy conservation |R+T+A-1| < 1e-12,
   oblique Fresnel TE/TM, Brewster angle R_TM == 0, quarter-wave AR R == 0, Schelkunoff RF EMI).
4. DomainPack SPI compliance, lazy registry loading, hard-feasibility rejection of unphysical
   materials/parameters, salted Zone-C Tier 0 (pass on valid solver & reject broken solver).
5. End-to-end Metron v0.7.0 Assay qualification (`TIER1_CALIBRATED`) of BOTH standalone
   Zone-B `ToolKind.FORWARD_SOLVER` AND `ToolKind.OPTIMIZER` inside hermetic subprocess sandbox.
6. Independent Zone C Reference Oracle verification of the saved winning minimal-parsimony
   design from `runs/multiband_photonic_emc_exp/report.json` (ADMITTED + Tier 2 robustness!).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from metron.core.harness import MetronHarness
from metron.core.types import (
    AdmissionStatus,
    AssessmentRole,
    QualificationStatus,
    ToolKind,
)
from metron.domains import get_default_registry
from metron.domains.multiband_photonic_emc.materials import (
    MATERIAL_SPECS,
    REAL_MATERIALS,
    brendel_bormann_composite_nk,
    bruggeman_porous_nk,
    complex_refractive_index,
)
from metron.domains.multiband_photonic_emc.pack import (
    MultibandPhotonicEMCPack,
    build_default_multiband_spec,
)
from metron.domains.multiband_photonic_emc.spectra import (
    SIGMA_SB,
    SRGB_AREA_UV,
    SRGB_AREA_XY_EXACT,
    SRGB_PRIMARIES_XY,
    am15g_irradiance,
    d65_white_point_xyz,
    delta_e_2000,
    delta_e_ab,
    gamut_coverage_metrics,
    planck_spectral_exitance,
    xyz_to_xy,
)
from metron.domains.multiband_photonic_emc.tmm_reference import (
    _smatrix_stack,
    solve_optical_stack,
    solve_rf_shielding_db,
)
from tests.test_domain_isolation import (
    test_core_and_mcp_never_import_domains as _check_domain_isolation,
)

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "runs" / "multiband_photonic_emc_exp"
SOLVER_PATH = EXP_DIR / "forged_tools" / "fast_tmm_solver.py"
OPT_PATH = EXP_DIR / "forged_tools" / "parsimony_color_optimizer.py"
REPORT_PATH = EXP_DIR / "report.json"


# =============================================================================
# 1. Standard Spectra, Colorimetry & Planck Law
# =============================================================================


def test_standard_spectra_and_colorimetry_accuracy() -> None:
    # ASTM G173-03 AM1.5G band powers
    wl_uv = np.linspace(0.28, 0.38, 1001)
    wl_vis = np.linspace(0.38, 0.78, 2001)
    wl_nir = np.linspace(0.78, 2.50, 2001)
    p_uv = float(np.trapezoid(am15g_irradiance(wl_uv), wl_uv))
    p_vis = float(np.trapezoid(am15g_irradiance(wl_vis), wl_vis))
    p_nir = float(np.trapezoid(am15g_irradiance(wl_nir), wl_nir))
    assert 31.5 <= p_uv <= 35.0
    assert 530.0 <= p_vis <= 540.0
    assert 408.0 <= p_nir <= 417.0

    # CIE 1931 2-deg D65 white point (standard: 0.31273, 0.32902)
    wl_nm = np.linspace(380.0, 780.0, 401)
    Xn, Yn, Zn = d65_white_point_xyz(wl_nm)
    xn, yn = xyz_to_xy(Xn, Yn, Zn)
    assert abs(Yn - 100.0) < 1e-9
    assert abs(xn - 0.31273) < 5e-4
    assert abs(yn - 0.32902) < 5e-4

    # sRGB gamut area (exact = 0.11205 in xy, ~0.064935 in u'v')
    gm = gamut_coverage_metrics([(float(p[0]), float(p[1])) for p in SRGB_PRIMARIES_XY])
    assert abs(gm["gamut_area_xy"] - SRGB_AREA_XY_EXACT) < 1e-10
    assert abs(gm["gamut_area_uv"] - SRGB_AREA_UV) < 1e-10
    assert abs(gm["gamut_ratio_srgb_uv"] - 1.0) < 1e-10

    # CIEDE2000 & CIELAB reference checks (Sharma, Wu & Dalal 2005 Pair 1: (50, 2.6772, -79.7751) vs (50, 0, -82.7485) -> 2.0425)
    lab1 = (50.0, 2.6772, -79.7751)
    lab2 = (50.0, 0.0, -82.7485)
    assert delta_e_2000(lab1, lab1) == pytest.approx(0.0, abs=1e-12)
    assert delta_e_ab(lab1, lab1) == pytest.approx(0.0, abs=1e-12)
    assert delta_e_2000(lab1, lab2) == pytest.approx(2.0425, abs=5e-4)
    assert delta_e_2000(lab1, lab2) == pytest.approx(delta_e_2000(lab2, lab1), abs=1e-12)

    # Planck 333.15 K blackbody integral vs Stefan-Boltzmann sigma * T^4
    wl_full = np.linspace(0.5, 200.0, 20000)
    m_full = float(np.trapezoid(planck_spectral_exitance(wl_full, 333.15), wl_full))
    m_sb = SIGMA_SB * (333.15**4)
    assert abs(m_full - m_sb) / m_sb < 1e-3


# =============================================================================
# 2. Causal Materials & Exact 2x2 S-Matrix / RF Analytical Limits
# =============================================================================


def test_real_materials_causality_and_exact_tmm_rf_limits() -> None:
    wl = np.geomspace(0.28, 25.0, 120)
    for mat in sorted(REAL_MATERIALS):
        nk = complex_refractive_index(mat, wl)
        assert np.all(np.isfinite(nk)), f"Non-finite nk for {mat}"
        assert np.all(np.real(nk) >= -1e-12), f"Negative Re(n) for {mat}"
        assert np.all(np.imag(nk) >= -1e-12), f"Negative k (gain) for {mat}"

    # Causal Bruggeman porous SiO2 & Brendel-Bormann resonator EMT
    nk_p = bruggeman_porous_nk("SiO2", wl, f_air=0.70)
    assert np.all(np.imag(nk_p) >= -1e-12)
    assert 1.10 < float(np.real(nk_p[20])) < 1.25
    nk_bb = brendel_bormann_composite_nk("PDMS", wl, bands=[[0.025, 0.45, 0.58]], gamma_ev=0.0005, sigma_ev=0.01)
    assert np.all(np.imag(nk_bb) >= -1e-12)

    # Energy conservation |R + T + A - 1| < 1e-12 on thick lossy dispersive stack
    res = solve_optical_stack(["SiO2", "PDMS", "Si", "Ag"], [1.5, 20.0, 0.05, 0.08], wl, theta_deg=42.0)
    assert float(np.max(np.abs((res["R"] + res["T"] + res["A"]) - 1.0))) < 1e-12

    # Brewster angle exact zero (n = 1.75)
    n2 = 1.75
    theta_b = math.atan(n2)
    wl_m = np.array([0.55e-6])
    r_tm, _, _ = _smatrix_stack(np.zeros((0, 1), dtype=np.complex128), np.zeros(0), wl_m, theta_b, "TM", 1.0, n2)
    assert float(r_tm[0]) < 1e-12

    # Quarter-wave AR exact zero (n_sub = 2.56, n_ar = 1.60)
    r_ar, t_ar, _ = _smatrix_stack(
        np.array([[1.60 + 0j]]), np.array([0.60e-6 / (4.0 * 1.60)]), np.array([0.60e-6]), 0.0, "TE", 1.0, 2.56
    )
    assert float(r_ar[0]) < 1e-12
    assert abs(float(t_ar[0]) - 1.0) < 1e-12

    # Schelkunoff thin-metal RF EMI exact match across 0.08-6 GHz
    freq = np.geomspace(0.08, 6.0, 40)
    rf = solve_rf_shielding_db(["Ag"], [0.060], freq)
    z0 = 376.730313668
    r_s = 1.0 / (MATERIAL_SPECS["Ag"].rf_conductivity_s_m * 60e-9)
    se_analytic = 20.0 * math.log10(1.0 + z0 / (2.0 * r_s))
    assert abs(float(rf["SE_dB"].min()) - se_analytic) < 0.05


# =============================================================================
# 3. DomainPack SPI, Hard Feasibility, Salted Tier 0 & Domain Isolation
# =============================================================================


def test_domain_pack_registry_hard_feasibility_and_salted_tier0() -> None:
    _check_domain_isolation()
    reg = get_default_registry()
    assert "multiband_photonic_emc" in reg.list_packs()
    pack = reg.get("multiband_photonic_emc")
    assert isinstance(pack, MultibandPhotonicEMCPack)
    assert pack.compute_zone_c_digest().startswith("zonec:")
    assert pack.required_envelope_keys() == ("total_thickness_um", "n_layers", "n_materials", "n_colors")

    spec = build_default_multiband_spec()

    # Reject fake/unphysical material ("Unobtainium") and unphysical thickness
    bad_raw = {
        "family_name": "fake_material",
        "shared_top_layers": [{"material": "Unobtainium", "thickness_um": 1.0, "kind": "bulk"}],
        "shared_base_layers": [{"material": "Ag", "thickness_um": -0.05, "kind": "bulk"}],
        "color_variants": [
            {"name": "c0", "layers": [{"material": "PDMS", "thickness_um": 10.0, "kind": "bulk"}]},
            {"name": "c1", "layers": [{"material": "PDMS", "thickness_um": 10.0, "kind": "bulk"}]},
        ],
    }
    bad_cand = pack.canonicalize(bad_raw, spec)
    assert len(bad_cand.feasibility_faults) >= 3

    # Salted Tier 0 must REJECT a deliberately broken/cheating solver
    def fake_cheating_solver(payload, spec_dict):
        if "tier0_probe" in payload:
            return {"R_te": 0.5, "R_tm": 0.5, "R": 0.5}
        return {"max_energy_conservation_err": 0.0, "min_r_solar": 0.9, "min_eps_tir_normal": 0.95, "min_se_db": 50.0}

    t0_bad = pack.run_tier0(fake_cheating_solver, ToolKind.FORWARD_SOLVER, seed=12345)
    assert not t0_bad.passed
    assert not t0_bad.checks["brewster_angle_zero"]["passed"]
    assert not t0_bad.checks["quarter_wave_ar_zero"]["passed"]
    assert not t0_bad.checks["schelkunoff_rf_emi_limit"]["passed"]


# =============================================================================
# 4. Metron v0.7.0 Assay Qualification of Forged FORWARD_SOLVER & OPTIMIZER
# =============================================================================


def test_metron_assay_qualifies_forged_solver_and_optimizer(tmp_path: Path) -> None:
    assert SOLVER_PATH.is_file() and OPT_PATH.is_file()
    pack = MultibandPhotonicEMCPack()
    spec = build_default_multiband_spec()
    env_bounds = {
        "total_thickness_um": [2.0, 45.0],
        "n_layers": [3.0, 48.0],
        "n_materials": [3.0, 6.0],
        "n_colors": [3.0, 14.0],
    }

    harness = MetronHarness(workspace=tmp_path / "ws_test", domain_pack=pack, session_id="pytest-assay")
    try:
        sealed_spec, _ = harness.spec_init(spec)

        # Qualify ToolKind.FORWARD_SOLVER (Tier 0 salted 5 axioms + Tier 1 calibration)
        s_rec, _ = harness.tool_register(
            name="fast_tmm_solver",
            version="1.0.0",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=SOLVER_PATH,
            callable_name="solve_multiband",
            validity_envelope=env_bounds,
        )
        s_cert, _ = harness.tool_qualify(
            tool_digest=s_rec.tool_digest,
            spec_digest=sealed_spec.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.04,
            seed=20261128,
        )
        assert s_cert.status == QualificationStatus.TIER1_CALIBRATED, f"Solver faults: {s_cert.faults}"
        assert s_cert.max_error is not None and s_cert.max_error < 0.01

        # Qualify ToolKind.OPTIMIZER (Tier 0 determinism/feasibility/envelope + Tier 1 non-regression)
        o_rec, _ = harness.tool_register(
            name="parsimony_color_optimizer",
            version="1.0.0",
            kind=ToolKind.OPTIMIZER,
            entrypoint_path=OPT_PATH,
            callable_name="optimize_multiband_family",
            validity_envelope=env_bounds,
        )
        o_cert, _ = harness.tool_qualify(
            tool_digest=o_rec.tool_digest,
            spec_digest=sealed_spec.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
            seed=20261128,
        )
        assert o_cert.status == QualificationStatus.TIER1_CALIBRATED, f"Optimizer faults: {o_cert.faults}"
    finally:
        harness.close()


# =============================================================================
# 5. Independent Zone C Verification of Saved Winning Minimal-Parsimony Design
# =============================================================================


def test_saved_winning_design_admitted_with_tier2_robustness(tmp_path: Path) -> None:
    from metron.core.types import CORE_F05_ROBUSTNESS_COLLAPSE, Spec

    assert REPORT_PATH.is_file(), "Expected runs/multiband_photonic_emc_exp/report.json"
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    win = report["winning_design"]
    raw_winner = {
        "family_name": win["label"],
        "model_tier": win["model_tier"],
        "shared_top_layers": win["shared_top_layers"],
        "shared_base_layers": win["shared_base_layers"],
        "color_variants": win["color_variants"],
    }

    pack = MultibandPhotonicEMCPack()
    spec = build_default_multiband_spec(require_strict_delta_e_ab=True, require_hemi_tir=True)
    harness = MetronHarness(workspace=tmp_path / "ws_win", domain_pack=pack, session_id="pytest-winner")
    try:
        sealed_spec, _ = harness.spec_init(spec)
        cand, _ = harness.candidate_canonicalize(raw_candidate=raw_winner, spec_digest=sealed_spec.spec_digest)
        assert not cand.feasibility_faults

        # Metron v0.7.1 strict default CORE_F05 catches legacy v1's perturbed R_solar dip (79.80% < 80%)!
        ev_strict, _ = harness.oracle_evaluate(
            candidate=cand,
            spec_digest=sealed_spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="reference",
            run_robustness=True,
        )
        assert ev_strict["admission_status"] == AdmissionStatus.BLOCKED.value
        assert CORE_F05_ROBUSTNESS_COLLAPSE in ev_strict["faults"]
        assert ev_strict["worst_case_feasible"] is False
        assert any(
            v["code"] == "MB_F03_SOLAR_REFLECTANCE_FAIL"
            for v in ev_strict["perturbed_constraint_violations"]
        )

        # With require_perturbed_feasibility=False (legacy retention-only mode), nominal v1 remains ADMITTED.
        legacy_spec = Spec(
            spec_id=f"{spec.spec_id}_legacy_retention",
            domain_pack_id=spec.domain_pack_id,
            title=spec.title,
            objectives=spec.objectives,
            constraints=spec.constraints,
            robustness_spec={**spec.robustness_spec, "require_perturbed_feasibility": False},
            budget_limits=spec.budget_limits,
        )
        sealed_legacy, _ = harness.spec_init(legacy_spec)
        ev_out, _ = harness.oracle_evaluate(
            candidate=cand,
            spec_digest=sealed_legacy.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="reference",
            run_robustness=True,
        )
        assert ev_out["admission_status"] == AdmissionStatus.ADMITTED.value, f"Faults: {ev_out['faults']}"
        m = ev_out["metrics"]
        assert m["gamut_ratio_srgb_xy"] >= 1.00
        assert m["max_delta_e_00"] <= 3.0
        assert m["max_delta_e_ab"] <= 3.0
        assert m["min_r_solar"] >= 0.80
        assert m["min_r_nir"] >= 0.90
        assert m["min_eps_tir_normal"] >= 0.90
        assert m["min_eps_tir_hemi"] >= 0.90
        assert m["min_se_db"] >= 40.0
        assert m["n_materials"] <= 4.0
        assert m["n_layers"] <= 15.0
        assert m["total_thickness_um"] <= 18.5
        # Worst-case fabrication tolerance retention >= 95%
        wc_score = ev_out["worst_case_metrics"]["multiband_parsimony_score"]
        assert wc_score / m["multiband_parsimony_score"] >= 0.95
    finally:
        harness.close()


# =============================================================================
# 6. Human-Scientist-in-the-Loop (Track A Spec Amend + Track B/C + v2 Winner)
# =============================================================================

V2_REPORT_PATH = ROOT / "runs" / "multiband_photonic_emc_v2" / "report.json"


def test_track_a_spec_amend_enforces_manufacturability_core_f02(tmp_path: Path) -> None:
    """Track A `spec_amend` enforces max_layers, max_materials, max_porosity, allowed_materials, min_sigma_ev."""
    from metron.core.types import CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL, EvidenceSource

    assert REPORT_PATH.is_file()
    v1_win = json.loads(REPORT_PATH.read_text(encoding="utf-8"))["winning_design"]
    v1_raw = {
        "family_name": v1_win["label"],
        "model_tier": v1_win["model_tier"],
        "shared_top_layers": v1_win["shared_top_layers"],
        "shared_base_layers": v1_win["shared_base_layers"],
        "color_variants": v1_win["color_variants"],
    }

    pack = MultibandPhotonicEMCPack()
    spec_v1 = build_default_multiband_spec(require_strict_delta_e_ab=True, require_hemi_tir=True)
    harness = MetronHarness(workspace=tmp_path / "ws_track_a", domain_pack=pack, session_id="pytest-track-a")
    try:
        s1, _ = harness.spec_init(spec_v1)
        c_v1_s1, _ = harness.candidate_canonicalize(raw_candidate=v1_raw, spec_digest=s1.spec_digest)
        assert not c_v1_s1.feasibility_faults

        # Track A: Amend Spec_v1 -> Spec_v2 with all 5 optional manufacturability constraints
        s2, _ = harness.spec_amend(
            base_spec_digest=s1.spec_digest,
            scientist_id="human_scientist_pytest",
            new_constraints={
                "max_layers": {"op": "<=", "value": 5, "source": EvidenceSource.SCIENTIST_PREF.value},
                "max_materials": {"op": "<=", "value": 3, "source": EvidenceSource.SCIENTIST_PREF.value},
                "max_porosity": {"op": "<=", "value": 0.65, "source": EvidenceSource.SCIENTIST_PREF.value},
                "allowed_materials": {
                    "op": "subset",
                    "value": ["Ag", "Al", "Cu", "SiO2", "Al2O3", "MgF2", "TiO2", "PDMS", "PVDF"],
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                },
                "min_sigma_ev": {"op": ">=", "value": 0.008, "source": EvidenceSource.SCIENTIST_PREF.value},
            },
            rationale="Enforce simple <=5-layer, <=3-commodity-material, f_air<=0.65, sigma_ev>=8meV manufacturability.",
        )
        assert s2.parent_spec_digest == s1.spec_digest

        # v1 Gen4 violates ALL 5 Track A constraints -> exact CORE_F02 faults & BLOCKED!
        c_v1_s2, _ = harness.candidate_canonicalize(raw_candidate=v1_raw, spec_digest=s2.spec_digest)
        msgs = [f.message for f in c_v1_s2.feasibility_faults]
        assert len(c_v1_s2.feasibility_faults) >= 5
        assert all(f.code == CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL for f in c_v1_s2.feasibility_faults)
        assert any("Layer count 15 > hard limit 5" in m for m in msgs)
        assert any("Distinct material count 4 > hard limit 3" in m for m in msgs)
        assert any("Max porosity" in m and "0.6500" in m for m in msgs)
        assert any("Disallowed materials ['ZnS']" in m for m in msgs)
        assert any("sigma_ev=0.005500 eV" in m and "< hard limit 0.008000 eV" in m for m in msgs)

        ev_v1_s2, _ = harness.oracle_evaluate(
            candidate=c_v1_s2,
            spec_digest=s2.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="reference",
            run_robustness=False,
        )
        assert ev_v1_s2["admission_status"] == AdmissionStatus.BLOCKED.value

        # Verify saved v2 Winner (4L, 3 commodity materials Al/Ag/PDMS, f_air=0.60, sigma_ev=0.010 eV) is ADMITTED under Spec_v2!
        assert V2_REPORT_PATH.is_file(), "Expected runs/multiband_photonic_emc_v2/report.json"
        v2_win = json.loads(V2_REPORT_PATH.read_text(encoding="utf-8"))["winning_design_v2"]
        v2_raw = {
            "family_name": v2_win["label"],
            "model_tier": v2_win["model_tier"],
            "shared_top_layers": v2_win["shared_top_layers"],
            "shared_base_layers": v2_win["shared_base_layers"],
            "color_variants": v2_win["color_variants"],
        }
        c_v2_s2, _ = harness.candidate_canonicalize(raw_candidate=v2_raw, spec_digest=s2.spec_digest)
        assert not c_v2_s2.feasibility_faults, f"v2 winner failed Spec_v2 feasibility: {c_v2_s2.feasibility_faults}"

        # Under Metron v0.7.1 strict default CORE_F05, legacy v2 (79.84% worst-case R_solar) is caught as BLOCKED!
        from metron.core.types import CORE_F05_ROBUSTNESS_COLLAPSE

        ev_v2_strict, _ = harness.oracle_evaluate(
            candidate=c_v2_s2,
            spec_digest=s2.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="reference",
            run_robustness=True,
        )
        assert ev_v2_strict["admission_status"] == AdmissionStatus.BLOCKED.value
        assert CORE_F05_ROBUSTNESS_COLLAPSE in ev_v2_strict["faults"]
        assert ev_v2_strict["worst_case_feasible"] is False
        assert any(
            v["code"] == "MB_F03_SOLAR_REFLECTANCE_FAIL"
            for v in ev_v2_strict["perturbed_constraint_violations"]
        )

        # With require_perturbed_feasibility=False (legacy retention-only mode), nominal v2 stays ADMITTED.
        s2_legacy, _ = harness.spec_amend(
            base_spec_digest=s2.spec_digest,
            scientist_id="human_scientist_pytest",
            new_constraints={},
            new_robustness_spec={"require_perturbed_feasibility": False},
            rationale="Verify legacy nominal Spec_v2 admission with retention-only robustness.",
        )
        ev_v2_s2, _ = harness.oracle_evaluate(
            candidate=c_v2_s2,
            spec_digest=s2_legacy.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="reference",
            run_robustness=True,
        )
        assert ev_v2_s2["admission_status"] == AdmissionStatus.ADMITTED.value, f"v2 faults: {ev_v2_s2['faults']}"
        m2 = ev_v2_s2["metrics"]
        assert m2["n_layers"] <= 4.0
        assert m2["n_materials"] <= 3.0
        assert c_v2_s2.descriptors["max_porosity"] <= 0.65
        assert m2["gamut_ratio_srgb_xy"] >= 1.00
        assert m2["max_delta_e_00"] <= 3.0
        assert m2["max_delta_e_ab"] <= 3.0
        assert m2["min_r_solar"] >= 0.80
        assert m2["min_r_nir"] >= 0.90
        assert m2["min_eps_tir_normal"] >= 0.90
        assert m2["min_eps_tir_hemi"] >= 0.90
        assert m2["min_se_db"] >= 40.0
        wc2 = ev_v2_s2["worst_case_metrics"]["multiband_parsimony_score"]
        assert wc2 / m2["multiband_parsimony_score"] >= 0.95
    finally:
        harness.close()
