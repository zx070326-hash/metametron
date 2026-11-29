"""Comprehensive tests for Pilot DomainPack #2: SpongeLatticeNM2021Pack (Nature Materials 2021).

Covers:
1. Iron Law 1 Reproduction Calibration Gate (Designs A-D vs published Data/Fig2 & Data/Fig3)
2. Canonicalizer & EXACT Hard Feasibility Checker
3. Tier 0 rejection of a buggy solver & Tier 0 rejection of a wrong buckling gradient
4. Tier 1 calibration & qualification of the forged differentiable buckling solver
5. Deterministic perturbation operator (erosion, eigenmode imperfection, nodal imperfection, load tilt)
6. End-to-end Freeze-Chronology Bounded RSI + Track S Beat-the-Paper 5-rule verification
7. Zero Core/MCP coupling verification
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

from metron.core.harness import MetronHarness
from metron.core.types import (
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    EvidenceSource,
    QualificationStatus,
    Spec,
    ToolKind,
)
from metron.domains.sponge_lattice_nm2021 import (
    PUBLISHED_NM2021_DATA,
    SPONGE_F01_DISCONNECTED_OR_MECHANISM,
    SpongeLatticeNM2021Pack,
    build_paper_design,
    compute_total_volume,
    solve_buckling_2d,
)

ROOT = Path(__file__).resolve().parent.parent
FORGED_SOLVER_PATH = (
    ROOT / "runs" / "sponge_nm2021_exp" / "forged_tools" / "adjoint_buckling_solver.py"
)
EXP_SCRIPT_PATH = ROOT / "runs" / "sponge_nm2021_exp" / "run_experiment.py"


def _make_spec(max_volume: float = 160.0) -> Spec:
    return Spec(
        spec_id="test-sponge-nm2021",
        domain_pack_id=SpongeLatticeNM2021Pack.PACK_ID,
        title="SpongeLatticeNM2021 unit test spec",
        objectives={
            "primary": {"name": "norm_critical_stress", "direction": "higher"},
            "template_topology": build_paper_design("A", n_cells=2, n_subdiv=2),
        },
        constraints={
            "max_volume": {"value": max_volume, "source": EvidenceSource.LITERATURE.value},
            "min_width": {"value": 0.05, "source": EvidenceSource.LITERATURE.value},
            "max_width": {"value": 0.25, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
        robustness_spec={
            "width_erosion_frac": 0.05,
            "eigenmode_imperfection_amp": 0.02,
            "nodal_imperfection_amp": 0.01,
            "load_tilt_deg": 5.0,
            "min_retention_ratio": 0.70,
        },
    )


def test_iron_law1_reproduction_designs_a_to_d() -> None:
    """Reference Oracle reproduces Designs A-D linear buckling ranking and published magnitudes."""
    sols = {d: solve_buckling_2d(build_paper_design(d, n_cells=3, n_subdiv=2)) for d in ("A", "B", "C", "D")}

    # Exact published linear buckling ranking (Fig. 3d, theta=0): A > B > D > C
    assert sols["A"].norm_critical_stress > sols["B"].norm_critical_stress
    assert sols["B"].norm_critical_stress > sols["D"].norm_critical_stress
    assert sols["D"].norm_critical_stress > sols["C"].norm_critical_stress

    # Design A reproduces Fig. 2 FEA peak (0.014752) and Fig. 3d linear buckling (0.012199) within 10%
    sig_a = sols["A"].norm_critical_stress
    assert abs(sig_a - PUBLISHED_NM2021_DATA["A"]["fig2_fea_peak_norm_stress"]) / PUBLISHED_NM2021_DATA["A"]["fig2_fea_peak_norm_stress"] <= 0.10
    assert abs(sig_a - PUBLISHED_NM2021_DATA["A"]["fig3d_theta0_norm_buckling"]) / PUBLISHED_NM2021_DATA["A"]["fig3d_theta0_norm_buckling"] <= 0.10

    # All four designs match Fig. 3d linear buckling within 11% and pass postflight residuals
    for d, sol in sols.items():
        ref_3d = PUBLISHED_NM2021_DATA[d]["fig3d_theta0_norm_buckling"]
        assert abs(sol.norm_critical_stress - ref_3d) / ref_3d <= 0.11
        assert sol.equilibrium_residual <= 1e-8
        assert sol.eigenpair_residual <= 1e-6


def test_canonicalization_and_exact_hard_feasibility() -> None:
    pack = SpongeLatticeNM2021Pack()
    des_a = build_paper_design("A", n_cells=2, n_subdiv=2)
    vol_a = compute_total_volume(des_a["nodes"], des_a["struts"], des_a["widths"], des_a["depth"])
    spec = _make_spec(max_volume=vol_a)

    c1 = pack.canonicalize(des_a, spec)
    assert len(c1.feasibility_faults) == 0

    # Permutation invariance of struts & widths
    des_rev = {
        **des_a,
        "struts": list(reversed(des_a["struts"])),
        "widths": list(reversed(des_a["widths"])),
        "roles": list(reversed(des_a["roles"])),
    }
    c2 = pack.canonicalize(des_rev, spec)
    assert c1.candidate_digest == c2.candidate_digest

    # Hard feasibility: volume cap exceeded & min width violated
    bad_vol = {**des_a, "widths": [w * 1.2 for w in des_a["widths"]]}
    c_bad_vol = pack.canonicalize(bad_vol, spec)
    assert any(f.code == CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL for f in c_bad_vol.feasibility_faults)

    bad_minw = {**des_a, "widths": [0.01] + list(des_a["widths"][1:])}
    c_bad_minw = pack.canonicalize(bad_minw, spec)
    assert any(f.code == CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL for f in c_bad_minw.feasibility_faults)

    # Hard feasibility: disconnected floating strut
    nodes_disc = list(des_a["nodes"]) + [[10.0, 10.0], [11.0, 10.0]]
    struts_disc = list(des_a["struts"]) + [[len(des_a["nodes"]), len(des_a["nodes"]) + 1]]
    widths_disc = list(des_a["widths"]) + [0.1]
    roles_disc = list(des_a["roles"]) + ["diagonal"]
    c_disc = pack.canonicalize(
        {**des_a, "nodes": nodes_disc, "struts": struts_disc, "widths": widths_disc, "roles": roles_disc},
        _make_spec(max_volume=vol_a * 2.0),
    )
    assert any(f.code == SPONGE_F01_DISCONNECTED_OR_MECHANISM for f in c_disc.feasibility_faults)


def test_tier0_rejects_buggy_solver_and_wrong_gradient(tmp_path: Path) -> None:
    """Tier 0 MUST reject both a wrong-physics solver and a wrong-gradient differentiable solver."""
    h = MetronHarness(workspace=tmp_path, domain_pack=SpongeLatticeNM2021Pack())
    try:
        spec, _ = h.spec_init(_make_spec())

        # 1. Buggy forward solver (returns wrong constant buckling load)
        buggy_path = tmp_path / "buggy_solver.py"
        buggy_path.write_text(
            "def solve_bad(payload, objectives):\n"
            "    return {'critical_buckling_load': 0.12345, 'axial_stiffness': 1.0, 'norm_critical_stress': 0.01}\n",
            encoding="utf-8",
        )
        t_bad, _ = h.tool_register(
            name="buggy_buckling",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=buggy_path,
            callable_name="solve_bad",
            validity_envelope={"min_width": [0.04, 0.25], "max_width": [0.04, 0.25]},
        )
        cert_bad, _ = h.tool_qualify(
            tool_digest=t_bad.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=4,
        )
        assert cert_bad.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert_bad.faults)

        # 2. Wrong gradient on an otherwise valid solver (negated sensitivity)
        bad_grad_path = tmp_path / "bad_grad_solver.py"
        src = FORGED_SOLVER_PATH.read_text(encoding="utf-8")
        bad_grad_src = src.replace("return dP_modes[0].tolist()", "return (-dP_modes[0]).tolist()")
        bad_grad_path.write_text(bad_grad_src, encoding="utf-8")

        t_bgrad, _ = h.tool_register(
            name="bad_grad_buckling",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=bad_grad_path,
            callable_name="solve_buckling_fast",
            validity_envelope={"min_width": [0.04, 0.25], "max_width": [0.04, 0.25]},
        )
        cert_bgrad, _ = h.tool_qualify(
            tool_digest=t_bgrad.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=False,
            grad_callable_name="grad_buckling",
        )
        assert cert_bgrad.status == QualificationStatus.REJECTED_TIER0
        assert cert_bgrad.tier0_checks["buckling_sensitivity_fd"]["passed"] is False
    finally:
        h.close()


def test_tier1_calibration_and_perturbation_operator(tmp_path: Path) -> None:
    """Forged differentiable solver achieves TIER1_CALIBRATED; perturb generates all 5 variants."""
    pack = SpongeLatticeNM2021Pack()
    h = MetronHarness(workspace=tmp_path, domain_pack=pack)
    try:
        spec, _ = h.spec_init(_make_spec())
        t_rec, _ = h.tool_register(
            name="adjoint_buckling_solver",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=FORGED_SOLVER_PATH,
            callable_name="solve_buckling_fast",
            validity_envelope={"min_width": [0.04, 0.25], "max_width": [0.04, 0.25]},
        )
        cert, _ = h.tool_qualify(
            tool_digest=t_rec.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
            grad_callable_name="grad_buckling",
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED
        assert cert.max_error is not None and cert.max_error <= 1e-4
        assert cert.tier0_checks["buckling_sensitivity_fd"]["passed"] is True

        # Perturbation operator generates 5 distinct deterministic variants
        cand = pack.canonicalize(build_paper_design("A", n_cells=2, n_subdiv=2), spec)
        variants = pack.perturb(cand, spec)
        assert len(variants) == 5
        assert len({v.candidate_digest for v in variants}) == 5
    finally:
        h.close()


def test_end_to_end_track_s_beat_the_paper_and_rsi(tmp_path: Path) -> None:
    """Full end-to-end experiment passes Bounded RSI adoption and Track S Beat-the-Paper."""
    spec_mod = importlib.util.spec_from_file_location("run_nm2021_exp", EXP_SCRIPT_PATH)
    assert spec_mod is not None and spec_mod.loader is not None
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    summary = mod.run_experiment(workspace=tmp_path)

    assert summary["qualification"]["status"] == "TIER1_CALIBRATED"
    assert summary["rsi_resolution"]["disposition"] == "adopt"
    assert summary["rsi_resolution"]["marginal_oracle_saved"] > 0

    btp = summary["beat_the_paper"]
    assert btp["passed"] is True
    assert btp["track"] == "Track_S"
    assert btp["admission_status"] == "ADMITTED"
    assert btp["blocking_reasons"] == []

    da = summary["design_a_eval"]
    opt = summary["track_s_opt_eval"]
    assert opt["metrics"]["total_volume"] <= da["metrics"]["total_volume"] * (1.0 + 1e-9)
    assert opt["min_width"] >= 0.05 - 1e-9
    assert opt["metrics"]["critical_buckling_load"] > da["metrics"]["critical_buckling_load"] * 1.25
    assert opt["worst_case_metrics"]["norm_critical_stress"] > da["worst_case_metrics"]["norm_critical_stress"] * 1.25
    assert opt["metrics"]["axial_stiffness"] >= da["metrics"]["axial_stiffness"]


def test_zero_core_coupling_for_sponge_pack() -> None:
    """Guarantee Core & MCP never import or reference sponge_lattice_nm2021."""
    core_dirs = [ROOT / "src" / "metron" / "core", ROOT / "src" / "metron" / "mcp"]
    for directory in core_dirs:
        for pyfile in sorted(directory.rglob("*.py")):
            src = pyfile.read_text(encoding="utf-8")
            assert "sponge_lattice" not in src.lower(), f"Leak in {pyfile}"
            tree = ast.parse(src, filename=str(pyfile))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("metron.domains")
