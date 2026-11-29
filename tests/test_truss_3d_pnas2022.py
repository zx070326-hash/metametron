"""Comprehensive pytest suite for Pilot DomainPack #3: Truss3DPNAS2022Pack (Bastek et al., PNAS 2022)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from metron.core.harness import MetronHarness
from metron.core.rsi import PairedOutcome
from metron.core.scientist import PaperBaselineAnchor
from metron.core.types import (
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    AdmissionStatus,
    AssessmentRole,
    CostVector,
    EvidenceSource,
    QualificationStatus,
    Spec,
    ToolKind,
)
from metron.domains.truss_3d_pnas2022 import Truss3DPNAS2022Pack
from metron.domains.truss_3d_pnas2022.homogenization_reference import homogenize_truss_3d
from metron.domains.truss_3d_pnas2022.pack import TRUSS3D_F01_PERIODIC_CONNECTIVITY_FAIL
from metron.domains.truss_3d_pnas2022.topologies import (
    PNAS2022_BONE_TARGETS_21,
    make_bcc,
    make_octet,
    make_sc_bcc_octet_compound,
    make_simple_cubic,
    voigt21_to_matrix6,
)

ROOT = Path(__file__).resolve().parent.parent
FORGED_TOOL_PATH = ROOT / "runs" / "truss_pnas2022_exp" / "forged_tools" / "fast_homog_adjoint.py"


def _make_bone1_spec() -> Spec:
    C_bone1 = voigt21_to_matrix6(PNAS2022_BONE_TARGETS_21["bone_sample_1"])
    F = np.array([[0.88, -0.02, -0.03], [0.0, 1.0, -0.04], [0.0, 0.0, 1.14]])
    tmpl = make_sc_bcc_octet_compound(radii=0.02, L=1.0, E_s=114.0, nu_s=0.3, affine_F=F)
    return Spec(
        spec_id="test-pnas2022-bone1",
        domain_pack_id=Truss3DPNAS2022Pack.PACK_ID,
        title="PNAS 2022 Bone Sample 1 Test Spec",
        objectives={
            "primary": {"name": "tensor_nrmse", "direction": "lower"},
            "target_C_matrix": C_bone1.tolist(),
            "template_topology": tmpl,
        },
        constraints={
            "topology_class": {
                "value": "sc_bcc_octet_compound",
                "source": EvidenceSource.LITERATURE.value,
            },
            "max_relative_density": {
                "value": 0.10,
                "source": EvidenceSource.LITERATURE.value,
            },
            "min_radius": {
                "value": 0.006,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "max_radius": {
                "value": 0.045,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "max_slenderness": {
                "value": 250.0,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
        },
        robustness_spec={
            "radius_delta_frac": 0.03,
            "nodal_jitter": 0.004,
            "min_retention_ratio": 0.35,
        },
    )


def test_iron_law_1_reproduction_gate_analytical_and_published_targets() -> None:
    """Iron Law 1: Exact analytical SC, Deshpande-Fleck-Ashby Octet, BCC, and bone CSV targets."""
    E_s, nu_s, L, r = 114.0, 0.3, 1.0, 0.05
    sc = homogenize_truss_3d(make_simple_cubic(r, L, E_s, nu_s))
    A = math.pi * r * r
    I = 0.25 * math.pi * (r ** 4)
    kappa = (6.0 * (1.0 + nu_s)) / (7.0 + 6.0 * nu_s)
    G_s = E_s / (2.0 * (1.0 + nu_s))
    phi = (12.0 * E_s * I) / (kappa * G_s * A * L * L)
    c11_exact = E_s * A / (L * L)
    c44_exact = (6.0 * E_s * I) / ((1.0 + phi) * (L ** 4))

    assert abs(sc.C_eff[0, 0] - c11_exact) / c11_exact < 1e-12
    assert abs(sc.C_eff[3, 3] - c44_exact) / c44_exact < 1e-12
    assert sc.symmetry_error < 1e-12
    assert sc.equilibrium_residual < 1e-12
    assert sc.min_eig_C > 0.0
    assert sc.hs_bulk_ratio <= 1.0

    # Octet truss Deshpande-Fleck-Ashby (2001) asymptotic limit at rho ~ 1%
    oct_sol = homogenize_truss_3d(make_octet(0.0136, L, E_s, nu_s))
    c11_dfa = (1.0 / 6.0) * oct_sol.relative_density * E_s
    c12_dfa = (1.0 / 12.0) * oct_sol.relative_density * E_s
    assert abs(oct_sol.C_eff[0, 0] - c11_dfa) / c11_dfa < 5e-3
    assert abs(oct_sol.C_eff[0, 1] - c12_dfa) / c12_dfa < 5e-3
    assert oct_sol.hs_bulk_ratio <= 1.0

    # BCC Timoshenko beam bending stabilization yields strict SPD
    bcc = homogenize_truss_3d(make_bcc(0.02, L, E_s, nu_s))
    assert bcc.min_eig_C > 0.0
    assert bcc.C_eff[0, 0] > bcc.C_eff[0, 1]

    # Published bone targets from data/prediction.csv are all strictly SPD
    for name, c21 in PNAS2022_BONE_TARGETS_21.items():
        C = voigt21_to_matrix6(c21)
        assert float(np.linalg.eigvalsh(C)[0]) > 0.0, f"{name} not SPD"


def test_canonicalize_and_hard_feasibility_checks() -> None:
    pack = Truss3DPNAS2022Pack()
    spec = _make_bone1_spec()
    tmpl = spec.objectives["template_topology"]

    # Order-invariance of canonicalization (reversing strut list & flipping orientation)
    rev_struts = [[j, i, -sx, -sy, -sz] for i, j, sx, sy, sz in reversed(tmpl["struts"])]
    rev_radii = list(reversed(tmpl["radii"]))
    c1 = pack.canonicalize(tmpl, spec)
    c2 = pack.canonicalize({**tmpl, "struts": rev_struts, "radii": rev_radii}, spec)
    assert c1.candidate_digest == c2.candidate_digest
    assert len(c1.feasibility_faults) == 0

    # 2D-only periodic sheet fails 3D periodic connectivity (rank 2 < 3)
    sheet_2d = {
        "topology_class": "sc_bcc_octet_compound",
        "cell_vectors": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "nodes": [[0.0, 0.0, 0.0]],
        "struts": [[0, 0, 1, 0, 0], [0, 0, 0, 1, 0]],
        "radii": [0.02, 0.02],
        "E_s": 114.0,
        "nu_s": 0.3,
    }
    c_sheet = pack.canonicalize(sheet_2d, spec)
    assert any(f.code == TRUSS3D_F01_PERIODIC_CONNECTIVITY_FAIL for f in c_sheet.feasibility_faults)

    # Exceeding relative density cap triggers EXACT CORE_F02 fault
    c_dense = pack.canonicalize({**tmpl, "radii": [0.044] * len(tmpl["struts"])}, spec)
    assert any(f.code == CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL for f in c_dense.feasibility_faults)


def test_tier0_rejects_buggy_solver_and_buggy_gradient(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=Truss3DPNAS2022Pack())
    try:
        spec, _ = h.spec_init(_make_bone1_spec())

        # 1. Buggy solver violating exact Simple Cubic analytical limit
        buggy_solver = tmp_path / "buggy_solver.py"
        buggy_solver.write_text(
            "import numpy as np\n"
            "def solve_bad(payload, objectives):\n"
            "    return {'C_eff': (np.eye(6) * 999.0).tolist(), 'tensor_nrmse': 0.1}\n",
            encoding="utf-8",
        )
        t_bad, _ = h.tool_register(
            name="buggy_solver",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=buggy_solver,
            callable_name="solve_bad",
            validity_envelope={"min_radius": [0.005, 0.05], "max_radius": [0.005, 0.05]},
        )
        cert_bad, _ = h.tool_qualify(
            tool_digest=t_bad.tool_digest, spec_digest=spec.spec_digest, run_tier1=True
        )
        assert cert_bad.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert_bad.faults)

        # 2. Valid forward solver paired with wrong-sign adjoint gradient -> REJECTED_TIER0
        bad_grad = tmp_path / "bad_grad.py"
        bad_grad.write_text(
            FORGED_TOOL_PATH.read_text(encoding="utf-8")
            + "\n\ndef solve_ok(payload, objectives):\n"
            + "    return solve_fast(payload, objectives)\n\n"
            + "def solve_ok_grad(payload, objectives):\n"
            + "    return [-x for x in solve_fast_grad(payload, objectives)]\n",
            encoding="utf-8",
        )
        t_bgrad, _ = h.tool_register(
            name="bad_grad_solver",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=bad_grad,
            callable_name="solve_ok",
            validity_envelope={"min_radius": [0.005, 0.05], "max_radius": [0.005, 0.05]},
        )
        cert_bgrad, _ = h.tool_qualify(
            tool_digest=t_bgrad.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            grad_callable_name="solve_ok_grad",
        )
        assert cert_bgrad.status == QualificationStatus.REJECTED_TIER0
        assert cert_bgrad.tier0_checks["adjoint_gradient_fd"]["passed"] is False
    finally:
        h.close()


def test_tier1_calibration_envelope_drift_and_track_s_beat_the_paper(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(FORGED_TOOL_PATH.parent))
    from fast_homog_adjoint import optimize_truss_radii

    h = MetronHarness(workspace=tmp_path, domain_pack=Truss3DPNAS2022Pack())
    try:
        spec, spec_trace = h.spec_init(_make_bone1_spec())
        tmpl = spec.objectives["template_topology"]
        C_bone1 = np.asarray(spec.objectives["target_C_matrix"], dtype=np.float64)

        # Register & qualify fast_homog_adjoint (Tier 0 + Tier 1)
        tool, _ = h.tool_register(
            name="fast_homog_adjoint",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=FORGED_TOOL_PATH,
            callable_name="solve_fast",
            validity_envelope={
                "min_radius": [0.006, 0.045],
                "max_radius": [0.006, 0.045],
                "relative_density": [0.001, 0.10],
            },
        )
        cert, _ = h.tool_qualify(
            tool_digest=tool.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=1e-3,
            grad_callable_name="solve_fast_grad",
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED
        assert cert.max_error is not None and cert.max_error < 1e-6

        # Out-of-envelope candidate triggers CORE_F04 refusal
        c_oof, _ = h.candidate_canonicalize(
            raw_candidate={**tmpl, "radii": [0.005] * len(tmpl["struts"])},
            spec_digest=spec.spec_digest,
        )
        ev_oof, _ = h.oracle_evaluate(
            candidate=c_oof,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            tool_digest=tool.tool_digest,
        )
        assert CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE in ev_oof["faults"]

        # Paper uniform-radius baseline
        c_paper, _ = h.candidate_canonicalize(
            raw_candidate={**tmpl, "radii": [0.01585] * len(tmpl["struts"])},
            spec_digest=spec.spec_digest,
        )
        ev_paper, paper_trace = h.oracle_evaluate(
            candidate=c_paper,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev_paper["admission_status"] == AdmissionStatus.ADMITTED.value

        # Bounded RSI proposal + post-freeze paired trial + adopt
        prop, _ = h.rsi_propose_revision(
            problem_event_id=paper_trace,
            base_ref="uniform_grid_search",
            candidate_ref=tool.tool_digest,
            candidate_is_tool_digest=True,
            declared_scope={"topology_class": "sc_bcc_octet_compound"},
            task_ids=["bone_sample_1"],
            min_oracle_cost_reduction=0.70,
        )
        opt_raw = optimize_truss_radii(
            tmpl,
            C_bone1,
            r_min=0.006,
            r_max=0.045,
            max_rho=ev_paper["metrics"]["relative_density"] * 0.98,
            dr_frac=0.03,
            robust_weight=0.35,
            n_restarts=2,
            seed=2026,
        )
        opt_clean = {k: v for k, v in opt_raw.items() if not k.startswith("_")}
        c_opt, _ = h.candidate_canonicalize(raw_candidate=opt_clean, spec_digest=spec.spec_digest)
        ev_opt, _ = h.oracle_evaluate(
            candidate=c_opt,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev_opt["admission_status"] == AdmissionStatus.ADMITTED.value

        rsi_res, _ = h.rsi_resolve_revision(
            revision_id=prop["revision_id"],
            disposition="adopt",
            paired_outcomes=[
                PairedOutcome(
                    trial_id="t1",
                    task_id="bone_sample_1",
                    base_record_id=ev_paper["record_id"],
                    candidate_record_id=ev_opt["record_id"],
                    base_cost=CostVector(oracle_calls=30, compute_sec=0.1),
                    candidate_cost=CostVector(oracle_calls=5, compute_sec=0.05),
                    base_primary=ev_paper["metrics"]["tensor_nrmse"],
                    candidate_primary=ev_opt["metrics"]["tensor_nrmse"],
                    higher_is_better=False,
                )
            ],
        )
        assert rsi_res["disposition"] == "adopt"
        assert rsi_res["amortization_break_even_tasks"] == 1

        # Track S Beat-the-Paper 5-rule verification (zero waiver)
        anchor = PaperBaselineAnchor(
            paper_id="Bastek_et_al_PNAS_2022_bone_sample_1",
            task_kind="paper_original",
            reported_primary=ev_paper["metrics"]["tensor_nrmse"],
            oracle_reproduced_primary=ev_paper["metrics"]["tensor_nrmse"],
            reproduction_tol_rel=0.05,
            oracle_secondary={
                "max_component_rel_err": ev_paper["metrics"]["max_component_rel_err"],
                "relative_density": ev_paper["metrics"]["relative_density"],
            },
            oracle_worst_case_primary=ev_paper["worst_case_metrics"]["tensor_nrmse"],
            zone_c_digest=h.zone_c_digest,
        )
        btp, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_opt["record_id"],
            anchor=anchor,
            track="Track_S",
            higher_is_better=False,
            min_primary_margin=0.05,
            secondary_directions={
                "max_component_rel_err": "lower",
                "relative_density": "lower",
            },
            primary_metric_name="tensor_nrmse",
        )
        assert btp["passed"] is True, f"Beat-the-Paper blocked: {btp['blocking_reasons']}"
        assert btp["primary_gain"] > 0.10
        assert btp["worst_case_gain"] > 0.08
    finally:
        h.close()


def test_zero_core_and_mcp_coupling_for_truss_3d_pnas2022() -> None:
    """Ensure Core & MCP never import or reference truss_3d_pnas2022 or homogenization_reference."""
    for subdir in (ROOT / "src" / "metron" / "core", ROOT / "src" / "metron" / "mcp"):
        for pyfile in sorted(subdir.rglob("*.py")):
            src = pyfile.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pyfile))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("metron.domains")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("metron.domains")
            lower = src.lower()
            assert "truss_3d_pnas2022" not in lower
            assert "homogenization_reference" not in lower
