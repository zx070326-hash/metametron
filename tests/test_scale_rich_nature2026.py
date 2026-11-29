"""Comprehensive tests for Pilot DomainPack #4: ScaleRichNature2026Pack (Nature 2026).

Covers:
1. Iron Law 1 physics & scaling gate (exact analytical square grid + monotonic Scale-Rich
   stiffness & stress-delocalization scaling across alpha = 0.0, 0.3, 0.9)
2. Canonicalizer & EXACT Hard Feasibility Checker (permutation invariance, density cap,
   thickness bounds, disconnected subgraph, non-conformal crossing ligaments)
3. Tier 0 rejection of a buggy solver & Tier 0 rejection of a wrong adjoint gradient
4. Tier 1 calibration & qualification of the forged differentiable Timoshenko solver
5. Deterministic perturbation operator (-5% erosion, +/-5 deg load tilt, L5 ligament knockout)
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
from metron.domains.scale_rich_nature2026 import (
    PUBLISHED_NATURE2026_DATA,
    SR_F01_DISCONNECTED_OR_MECHANISM,
    SR_F02_OVERLAPPING_OR_CROSSING_LIGAMENTS,
    ScaleRichNature2026Pack,
    build_uniform_square_grid,
    compute_affine_directional_stiffness,
    compute_relative_density,
    generate_scale_rich_network,
    solve_scale_rich_network,
)

ROOT = Path(__file__).resolve().parent.parent
FORGED_SOLVER_PATH = (
    ROOT / "runs" / "barabasi_nature2026_exp" / "forged_tools" / "adjoint_scale_rich_solver.py"
)
EXP_SCRIPT_PATH = ROOT / "runs" / "barabasi_nature2026_exp" / "run_experiment.py"


def _make_spec(max_relative_density: float = 0.30) -> Spec:
    return Spec(
        spec_id="test-scale-rich-nature2026",
        domain_pack_id=ScaleRichNature2026Pack.PACK_ID,
        title="ScaleRichNature2026 unit test spec",
        objectives={
            "primary": {"name": "specific_stiffness", "direction": "higher"},
            "template_topology": generate_scale_rich_network(
                n_cuts=16, lambda_0=0.045, alpha=0.5, target_relative_density=0.25, seed=2026
            ),
        },
        constraints={
            "max_relative_density": {
                "value": max_relative_density,
                "source": EvidenceSource.LITERATURE.value,
            },
            "min_thickness": {"value": 0.006, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_thickness": {"value": 0.085, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_box_size": {"value": 1.0, "source": EvidenceSource.LITERATURE.value},
        },
        robustness_spec={
            "thickness_erosion_frac": 0.05,
            "load_tilt_deg": 5.0,
            "min_retention_ratio": 0.50,
        },
    )


def test_iron_law1_analytical_limit_and_scale_rich_monotonic_scaling() -> None:
    """Reference Oracle matches exact square-grid limit and reproduces Nature 2026 alpha scaling."""
    # Exact analytical 4x4 uniform square grid at rho=0.25: E_eff/E = 0.125, E_spec = 0.5
    sq = build_uniform_square_grid(nx=4, ny=4, target_relative_density=0.25, box_size=1.0)
    sol_sq = solve_scale_rich_network(sq)
    assert abs(sol_sq.specific_stiffness - 0.5) <= 1e-9
    assert abs(sol_sq.effective_modulus - 0.125) <= 1e-9
    assert sol_sq.equilibrium_residual <= 1e-10
    assert sol_sq.spd_ok is True

    # Monotonic stiffness & delocalization scaling with power-law exponent alpha (0.0 -> 0.3 -> 0.9)
    specs = []
    sdis = []
    ed_means = []
    for alpha_v, l0_v, pub_key in (
        (0.0, 0.01, "sr_l0p01_a0_d43"),
        (0.3, 0.03, "sr_l0p03_a3_d40"),
        (0.9, 0.15, "sr_l0p15_a9_d40"),
    ):
        rho = PUBLISHED_NATURE2026_DATA[pub_key]["relative_density"]
        net = generate_scale_rich_network(
            n_cuts=32,
            lambda_0=l0_v,
            alpha=alpha_v,
            target_relative_density=rho,
            min_thickness=0.005,
            max_thickness=0.15,
            seed=2026,
        )
        sol = solve_scale_rich_network(net)
        aff = compute_affine_directional_stiffness(net)
        assert sol.equilibrium_residual <= 1e-8
        assert sol.spd_ok is True
        specs.append(sol.specific_stiffness)
        sdis.append(sol.stress_delocalization_index)
        ed_means.append(aff["Ed_mean"])

    # Matches published Abaqus monotonic trend: alpha=0.0 < alpha=0.3 < alpha=0.9
    assert specs[0] < specs[1] < specs[2]
    assert sdis[0] < sdis[1] < sdis[2]
    assert ed_means[0] < ed_means[1] < ed_means[2]


def test_canonicalization_and_exact_hard_feasibility() -> None:
    pack = ScaleRichNature2026Pack()
    net = generate_scale_rich_network(
        n_cuts=16, lambda_0=0.045, alpha=0.5, target_relative_density=0.25, seed=2026
    )
    rho = compute_relative_density(net["nodes"], net["ligaments"], net["thicknesses"], net["box_size"])
    spec = _make_spec(max_relative_density=rho)

    c1 = pack.canonicalize(net, spec)
    assert len(c1.feasibility_faults) == 0

    # Permutation invariance of ligaments, thicknesses, birth_orders
    net_rev = {
        **net,
        "ligaments": [[v, u] for u, v in reversed(net["ligaments"])],
        "thicknesses": list(reversed(net["thicknesses"])),
        "birth_orders": list(reversed(net["birth_orders"])),
    }
    c2 = pack.canonicalize(net_rev, spec)
    assert c1.candidate_digest == c2.candidate_digest

    # Hard feasibility: relative density cap exceeded
    bad_rho = {**net, "thicknesses": [t * 1.15 for t in net["thicknesses"]]}
    c_bad_rho = pack.canonicalize(bad_rho, spec)
    assert any(f.code == CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL for f in c_bad_rho.feasibility_faults)

    # Hard feasibility: min_thickness violated
    bad_mint = {**net, "thicknesses": [0.001] + list(net["thicknesses"][1:])}
    c_bad_mint = pack.canonicalize(bad_mint, spec)
    assert any(f.code == CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL for f in c_bad_mint.feasibility_faults)

    # Hard feasibility: disconnected floating ligament
    nodes_disc = list(net["nodes"]) + [[0.2, 0.2], [0.25, 0.2]]
    ligs_disc = list(net["ligaments"]) + [[len(net["nodes"]), len(net["nodes"]) + 1]]
    thick_disc = list(net["thicknesses"]) + [0.02]
    births_disc = list(net["birth_orders"]) + [1]
    c_disc = pack.canonicalize(
        {
            **net,
            "nodes": nodes_disc,
            "ligaments": ligs_disc,
            "thicknesses": thick_disc,
            "birth_orders": births_disc,
        },
        _make_spec(max_relative_density=0.50),
    )
    assert any(f.code == SR_F01_DISCONNECTED_OR_MECHANISM for f in c_disc.feasibility_faults)

    # Hard feasibility: non-conformal crossing ligaments (X-cross without center node)
    cross_net = {
        "nodes": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        "ligaments": [[0, 1], [1, 2], [2, 3], [0, 3], [0, 2], [1, 3]],
        "thicknesses": [0.02] * 6,
        "birth_orders": [1] * 6,
        "box_size": 1.0,
    }
    c_cross = pack.canonicalize(cross_net, _make_spec(max_relative_density=0.50))
    assert any(f.code == SR_F02_OVERLAPPING_OR_CROSSING_LIGAMENTS for f in c_cross.feasibility_faults)


def test_tier0_rejects_buggy_solver_and_wrong_gradient(tmp_path: Path) -> None:
    """Tier 0 MUST reject both a wrong-physics solver and a wrong-gradient differentiable solver."""
    h = MetronHarness(workspace=tmp_path, domain_pack=ScaleRichNature2026Pack())
    try:
        spec, _ = h.spec_init(_make_spec())

        # 1. Buggy forward solver returning wrong constants
        buggy_path = tmp_path / "buggy_sr_solver.py"
        buggy_path.write_text(
            "def solve_bad(payload, objectives):\n"
            "    return {'specific_stiffness': 0.123, 'effective_modulus': 0.05, 'compliance': 1.0}\n",
            encoding="utf-8",
        )
        t_bad, _ = h.tool_register(
            name="buggy_sr",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=buggy_path,
            callable_name="solve_bad",
            validity_envelope={"min_thickness": [0.005, 0.085], "max_thickness": [0.005, 0.085]},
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
        bad_grad_path = tmp_path / "bad_grad_sr_solver.py"
        src = FORGED_SOLVER_PATH.read_text(encoding="utf-8")
        bad_grad_src = src.replace('return res["_dspec_dt"].tolist()', 'return (-res["_dspec_dt"]).tolist()')
        bad_grad_path.write_text(bad_grad_src, encoding="utf-8")

        t_bgrad, _ = h.tool_register(
            name="bad_grad_sr",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=bad_grad_path,
            callable_name="solve_network_fast",
            validity_envelope={"min_thickness": [0.005, 0.085], "max_thickness": [0.005, 0.085]},
        )
        cert_bgrad, _ = h.tool_qualify(
            tool_digest=t_bgrad.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=False,
            grad_callable_name="grad_specific_stiffness",
        )
        assert cert_bgrad.status == QualificationStatus.REJECTED_TIER0
        assert cert_bgrad.tier0_checks["adjoint_sensitivity_fd"]["passed"] is False
    finally:
        h.close()


def test_tier1_calibration_and_perturbation_operator(tmp_path: Path) -> None:
    """Forged differentiable solver achieves TIER1_CALIBRATED; perturb generates 4 variants incl. L5 knockout."""
    pack = ScaleRichNature2026Pack()
    h = MetronHarness(workspace=tmp_path, domain_pack=pack)
    try:
        spec, _ = h.spec_init(_make_spec())
        t_rec, _ = h.tool_register(
            name="adjoint_scale_rich_solver",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=FORGED_SOLVER_PATH,
            callable_name="solve_network_fast",
            validity_envelope={"min_thickness": [0.005, 0.085], "max_thickness": [0.005, 0.085]},
        )
        cert, _ = h.tool_qualify(
            tool_digest=t_rec.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
            grad_callable_name="grad_specific_stiffness",
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED
        assert cert.max_error is not None and cert.max_error <= 1e-6
        for check_name in (
            "analytical_square_grid_stiffness",
            "betti_reciprocity",
            "spd_positive_energy",
            "rotation_invariance",
            "dimensional_scale_invariance",
            "adjoint_sensitivity_fd",
        ):
            assert cert.tier0_checks[check_name]["passed"] is True

        # Perturbation operator generates 4 distinct deterministic variants including L5 ligament knockout
        net = generate_scale_rich_network(
            n_cuts=16, lambda_0=0.045, alpha=0.5, target_relative_density=0.25, seed=2026
        )
        cand = pack.canonicalize(net, spec)
        variants = pack.perturb(cand, spec)
        assert len(variants) == 4
        assert len({v.candidate_digest for v in variants}) == 4
        # Variant 4 must have strictly 1 fewer ligament (L5 highest-stress ligament knockout)
        assert len(variants[-1].canonical_payload["ligaments"]) == len(cand.canonical_payload["ligaments"]) - 1
    finally:
        h.close()


def test_end_to_end_track_s_beat_the_paper_and_rsi(tmp_path: Path) -> None:
    """Full end-to-end experiment passes Bounded RSI adoption and Track S Beat-the-Paper."""
    spec_mod = importlib.util.spec_from_file_location("run_nature2026_exp", EXP_SCRIPT_PATH)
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

    pb = summary["paper_baseline_eval"]
    opt = summary["track_s_opt_eval"]
    assert opt["metrics"]["relative_density"] <= pb["metrics"]["relative_density"] * (1.0 + 1e-9)
    assert opt["min_thickness"] >= 0.006 - 1e-9
    assert opt["max_thickness"] <= 0.080 + 1e-9
    assert opt["metrics"]["specific_stiffness"] > pb["metrics"]["specific_stiffness"] * 2.0
    assert opt["metrics"]["stress_delocalization_index"] > pb["metrics"]["stress_delocalization_index"] * 2.0
    assert opt["metrics"]["damage_resilience_ratio"] > pb["metrics"]["damage_resilience_ratio"]
    assert opt["worst_case_metrics"]["specific_stiffness"] > pb["worst_case_metrics"]["specific_stiffness"] * 2.5


def test_zero_core_coupling_for_scale_rich_pack() -> None:
    """Guarantee Core & MCP never import or reference scale_rich_nature2026."""
    core_dirs = [ROOT / "src" / "metron" / "core", ROOT / "src" / "metron" / "mcp"]
    for directory in core_dirs:
        for pyfile in sorted(directory.rglob("*.py")):
            src = pyfile.read_text(encoding="utf-8")
            assert "scale_rich" not in src.lower(), f"Leak in {pyfile}"
            tree = ast.parse(src, filename=str(pyfile))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("metron.domains")
