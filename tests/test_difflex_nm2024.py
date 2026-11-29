"""Comprehensive test suite for Pilot DomainPack #5: DifFlexNM2024Pack (Nature Materials 2024)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from metron.core.harness import MetronHarness
from metron.core.types import (
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    AssessmentRole,
    EvidenceSource,
    QualificationStatus,
    Spec,
    ToolKind,
)
from metron.domains.difflex_nm2024 import (
    DIFFLEX_F01_GEOMETRY_SELF_INTERSECTION,
    DIFFLEX_F02_FABRICATION_ANGLE_OR_EDGE,
    DIFFLEX_F03_DYNAMICS_DIVERGED,
    DIFFLEX_F04_TIMESTEP_NOT_CONVERGED,
    PAPER_PLA_SHIM_PARAMS,
    DifFlexNM2024Pack,
    build_quad_candidate,
    build_quad_geometry,
    compute_strain_energy_and_forces,
    solve_difflex_dynamics,
)

FORGED_TOOL_PATH = (
    Path(__file__).resolve().parent.parent
    / "runs"
    / "difflex_nm2024_exp"
    / "forged_tools"
    / "adjoint_difflex_solver.py"
)


def _make_spec(template: dict | None = None) -> Spec:
    tmpl = template or build_quad_candidate(
        n1_blocks=4,
        n2_blocks=3,
        initial_angle_deg=25.0,
        n_excited_blocks=1,
        n_blocks_clamped_corner=1,
        target_size=(1, 1),
        target_shift=(1, 0),
        simulation_time=0.010,
        dt=2.5e-5,
    )
    return Spec(
        spec_id="test-difflex-nm2024",
        domain_pack_id=DifFlexNM2024Pack.PACK_ID,
        title="DifFlexMM Test Spec",
        objectives={
            "primary": {"name": "focusing_objective", "direction": "higher"},
            "template_candidate": tmpl,
        },
        constraints={
            "min_void_angle_deg": {"value": 0.0, "source": EvidenceSource.LITERATURE.value},
            "min_block_angle_deg": {"value": 30.0, "source": EvidenceSource.LITERATURE.value},
            "min_edge_length": {"value": 3.0, "source": EvidenceSource.LITERATURE.value},
            "max_shift_ratio": {"value": 0.25, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_timestep_rel_diff": {"value": 0.02, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
        robustness_spec={
            "stiffness_scatter_frac": 0.05,
            "hinge_jitter_frac": 0.01,
            "amplitude_perturb_frac": 0.05,
            "min_retention_ratio": 0.50,
        },
    )


def test_iron_law_1_paper_constants_and_frame_invariance() -> None:
    # 1. Exact Cell 8 unit-square area (0.36125) and polar moment (0.02175026)
    c0 = build_quad_candidate(n1_blocks=2, n2_blocks=2, initial_angle_deg=0.0, spacing=1.0, bond_length=0.15)
    g0 = build_quad_geometry(2, 2, 1.0, 0.15, c0["horizontal_shifts"], c0["vertical_shifts"])
    assert abs(float(g0.areas[0]) - PAPER_PLA_SHIM_PARAMS["ref_unit_area_coeff"]) < 1e-12
    assert abs(float(g0.polar_moments[0]) - PAPER_PLA_SHIM_PARAMS["ref_unit_ip_coeff"]) < 1e-8

    # 2. Exact rigid-body rotation frame invariance (matching test_difflexmm.py)
    cand = build_quad_candidate(n1_blocks=3, n2_blocks=2, initial_angle_deg=25.0)
    geom = build_quad_geometry(
        3, 2, cand["spacing"], cand["bond_length"], cand["horizontal_shifts"], cand["vertical_shifts"]
    )
    for ang in np.linspace(-math.pi, math.pi, 9):
        ca, sa = math.cos(float(ang)), math.sin(float(ang))
        R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
        q_rot = np.zeros((geom.n_blocks, 3), dtype=np.float64)
        for b in range(geom.n_blocks):
            q_rot[b, :2] = R @ geom.block_centroids[b] - geom.block_centroids[b]
            q_rot[b, 2] = float(ang)
        e_rot, _ = compute_strain_energy_and_forces(
            q_rot,
            geom.centroid_node_vectors,
            geom.bond_connectivity,
            geom.reference_bond_vectors,
            cand["k_stretch"],
            cand["k_shear"],
            cand["k_rot"],
        )
        assert e_rot < 1e-24

    # 3. Analytical forces == -grad U(q) on large nonlinear rotations
    rng = np.random.default_rng(7)
    q = rng.normal(0.0, 0.35, size=(geom.n_blocks, 3))
    _, F = compute_strain_energy_and_forces(
        q,
        geom.centroid_node_vectors,
        geom.bond_connectivity,
        geom.reference_bond_vectors,
        cand["k_stretch"],
        cand["k_shear"],
        cand["k_rot"],
    )
    F_fd = np.zeros_like(F)
    eps = 1e-6
    for b in range(geom.n_blocks):
        for d in range(3):
            qp = q.copy()
            qm = q.copy()
            qp[b, d] += eps
            qm[b, d] -= eps
            Ep, _ = compute_strain_energy_and_forces(
                qp, geom.centroid_node_vectors, geom.bond_connectivity, geom.reference_bond_vectors,
                cand["k_stretch"], cand["k_shear"], cand["k_rot"],
            )
            Em, _ = compute_strain_energy_and_forces(
                qm, geom.centroid_node_vectors, geom.bond_connectivity, geom.reference_bond_vectors,
                cand["k_stretch"], cand["k_shear"], cand["k_rot"],
            )
            F_fd[b, d] = -(Ep - Em) / (2.0 * eps)
    rel_err = float(np.linalg.norm(F - F_fd) / np.linalg.norm(F_fd))
    assert rel_err < 1e-8


def test_hard_feasibility_checks() -> None:
    pack = DifFlexNM2024Pack()
    spec = _make_spec()

    # Valid rotated square
    valid = build_quad_candidate(n1_blocks=4, n2_blocks=3, initial_angle_deg=25.0)
    cand_ok = pack.canonicalize(valid, spec)
    assert len(cand_ok.feasibility_faults) == 0

    # Non-positive stiffness -> CORE_F02
    bad_k = {**valid, "k_stretch": -5.0}
    cand_k = pack.canonicalize(bad_k, spec)
    assert any(f.code == CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL for f in cand_k.feasibility_faults)

    # Self-intersecting / inverted quad -> DIFFLEX_F01
    h_inv = np.asarray(valid["horizontal_shifts"], dtype=np.float64).copy()
    h_inv[1, 1, 0] = -14.0  # pushes right vertex past left vertex -> bowtie/inverted quad
    cand_inv = pack.canonicalize({**valid, "horizontal_shifts": h_inv.tolist()}, spec)
    assert any(f.code == DIFFLEX_F01_GEOMETRY_SELF_INTERSECTION for f in cand_inv.feasibility_faults)

    # Extreme angle (46 deg -> negative void angle -2 deg < 0 deg) -> DIFFLEX_F02
    bad_ang = build_quad_candidate(n1_blocks=4, n2_blocks=3, initial_angle_deg=46.0)
    cand_ang = pack.canonicalize(bad_ang, spec)
    assert any(f.code == DIFFLEX_F02_FABRICATION_ANGLE_OR_EDGE for f in cand_ang.feasibility_faults)

    # Pinched short edge (< 3.0 mm) & acute block angle (< 30 deg) -> DIFFLEX_F02
    zero_sq = build_quad_candidate(n1_blocks=4, n2_blocks=3, initial_angle_deg=0.0)
    h_pinch = np.asarray(zero_sq["horizontal_shifts"], dtype=np.float64).copy()
    h_pinch[1, 1] = [-5.8, 5.8]  # moves right vertex within ~0.8 mm of top vertex (0, 6.375)
    cand_pinch = pack.canonicalize(
        {**zero_sq, "horizontal_shifts": h_pinch.tolist()}, spec
    )
    assert cand_pinch.descriptors["min_edge_length"] < 3.0
    assert any(f.code == DIFFLEX_F02_FABRICATION_ANGLE_OR_EDGE for f in cand_pinch.feasibility_faults)


def test_tier0_rejects_broken_non_conserving_euler_integrator(tmp_path: Path) -> None:
    """Explicit Forward Euler blows up energy on undamped nonlinear oscillators -> MUST fail Tier 0."""
    broken_tool = tmp_path / "broken_euler_solver.py"
    broken_tool.write_text(
        '''
import math
import numpy as np

def _polygons_props(vertices):
    v1 = np.roll(vertices, shift=1, axis=1)
    v2 = vertices
    cross = v1[:, :, 0] * v2[:, :, 1] - v1[:, :, 1] * v2[:, :, 0]
    signed_areas = 0.5 * np.sum(cross, axis=1)
    areas = np.abs(signed_areas)
    denom = 6.0 * signed_areas + np.where(np.abs(signed_areas) > 1e-18, 0.0, 1.0)
    x_plus_y = v1 + v2
    centroids = np.column_stack((
        np.sum(x_plus_y[:, :, 0] * cross, axis=1) / denom,
        np.sum(x_plus_y[:, :, 1] * cross, axis=1) / denom,
    ))
    r1 = v1 - centroids[:, None, :]
    r2 = v2 - centroids[:, None, :]
    rcross = r1[:, :, 0] * r2[:, :, 1] - r1[:, :, 1] * r2[:, :, 0]
    quad_term = (
        r1[:, :, 0] ** 2 + r1[:, :, 0] * r2[:, :, 0] + r2[:, :, 0] ** 2
        + r1[:, :, 1] ** 2 + r1[:, :, 1] * r2[:, :, 1] + r2[:, :, 1] ** 2
    )
    polar_moments = np.abs(np.sum(rcross * quad_term, axis=1) / 12.0)
    return centroids, areas, polar_moments

def _build_geom(payload):
    n1 = int(payload["n1_blocks"])
    n2 = int(payload["n2_blocks"])
    spacing = float(payload["spacing"])
    bl = float(payload["bond_length"])
    h_s = np.asarray(payload["horizontal_shifts"], dtype=np.float64)
    v_s = np.asarray(payload["vertical_shifts"], dtype=np.float64)
    n_blocks = n1 * n2
    half = 0.5 * (spacing - bl)
    v0s = np.array([[half, 0.0], [0.0, half], [-half, 0.0], [0.0, -half]], dtype=np.float64)
    n1_grid, n2_grid = np.meshgrid(np.arange(n1), np.arange(n2))
    n1_flat = n1_grid.reshape(-1)
    n2_flat = n2_grid.reshape(-1)
    ref = np.empty((n_blocks, 4, 2), dtype=np.float64)
    ref[:, 0, :] = v0s[0] + h_s[n1_flat + 1, n2_flat]
    ref[:, 1, :] = v0s[1] + v_s[n1_flat, n2_flat + 1]
    ref[:, 2, :] = v0s[2] + h_s[n1_flat, n2_flat]
    ref[:, 3, :] = v0s[3] + v_s[n1_flat, n2_flat]
    c_sh, areas, ip = _polygons_props(ref)
    cnv = ref - c_sh[:, None, :]
    h_bonds = [[n1 * j * 4 + i * 4, n1 * j * 4 + (i + 1) * 4 + 2] for j in range(n2) for i in range(n1 - 1)]
    v_bonds = [[n1 * j * 4 + i * 4 + 1, n1 * (j + 1) * 4 + i * 4 + 3] for j in range(n2 - 1) for i in range(n1)]
    bonds = np.array(h_bonds + v_bonds, dtype=np.int64) if (h_bonds or v_bonds) else np.zeros((0, 2), dtype=np.int64)
    parts = []
    if h_bonds:
        parts.append(np.tile(np.array([bl, 0.0]), (len(h_bonds), 1)))
    if v_bonds:
        parts.append(np.tile(np.array([0.0, bl]), (len(v_bonds), 1)))
    ref_bonds = np.vstack(parts) if parts else np.zeros((0, 2), dtype=np.float64)
    dens = float(payload["density"])
    inertia = np.column_stack((dens * areas, dens * areas, dens * ip))
    return n_blocks, cnv, bonds, ref_bonds, inertia

def _energy_and_forces(q, cnv, bonds, ref_bonds, ks, ksh, kr):
    n_blocks = q.shape[0]
    forces = np.zeros((n_blocks, 3), dtype=np.float64)
    if len(bonds) == 0:
        return 0.0, forces
    theta = q[:, 2]
    c, s = np.cos(theta), np.sin(theta)
    rx, ry = cnv[:, :, 0], cnv[:, :, 1]
    rrx = c[:, None] * rx - s[:, None] * ry
    rry = s[:, None] * rx + c[:, None] * ry
    ux = (q[:, 0:1] + (rrx - rx)).reshape(-1)
    uy = (q[:, 1:2] + (rry - ry)).reshape(-1)
    rrx_f, rry_f = rrx.reshape(-1), rry.reshape(-1)
    n1, n2 = bonds[:, 0], bonds[:, 1]
    b1, b2 = n1 // 4, n2 // 4
    vx = (ux[n2] - ux[n1]) + ref_bonds[:, 0]
    vy = (uy[n2] - uy[n1]) + ref_bonds[:, 1]
    l = np.sqrt(np.maximum(vx * vx + vy * vy, 1e-30))
    l0 = np.sqrt(ref_bonds[:, 0] ** 2 + ref_bonds[:, 1] ** 2)
    inv_l0 = 1.0 / np.maximum(l0, 1e-15)
    rux, ruy = ref_bonds[:, 0] * inv_l0, ref_bonds[:, 1] * inv_l0
    th1, th2 = theta[b1], theta[b2]
    dth = th2 - th1
    mth = 0.5 * (th1 + th2)
    cm, sm = np.cos(mth), np.sin(mth)
    e0x, e0y = cm * rux - sm * ruy, sm * rux + cm * ruy
    gamma = np.arctan2(e0x * vy - e0y * vx, e0x * vx + e0y * vy)
    dl = l - l0
    ks = np.asarray(ks, dtype=np.float64)
    ksh = np.asarray(ksh, dtype=np.float64)
    kr = np.asarray(kr, dtype=np.float64)
    energy = float(np.sum(0.5 * ks * dl * dl + 0.5 * ksh * (l0 * gamma) ** 2 + 0.5 * kr * dth * dth))
    inv_l = 1.0 / l
    inv_l2 = inv_l * inv_l
    c_ax = -ks * dl * inv_l
    c_sh = -ksh * (l0 * l0) * gamma * inv_l2
    f2x = c_ax * vx - c_sh * vy
    f2y = c_ax * vy + c_sh * vx
    f1x, f1y = -f2x, -f2y
    m_sh = 0.5 * ksh * (l0 * l0) * gamma
    m_r = kr * dth
    tau1 = m_sh + m_r + (rrx_f[n1] * f1y - rry_f[n1] * f1x)
    tau2 = m_sh - m_r + (rrx_f[n2] * f2y - rry_f[n2] * f2x)
    np.add.at(forces[:, 0], b1, f1x)
    np.add.at(forces[:, 1], b1, f1y)
    np.add.at(forces[:, 2], b1, tau1)
    np.add.at(forces[:, 0], b2, f2x)
    np.add.at(forces[:, 1], b2, f2y)
    np.add.at(forces[:, 2], b2, tau2)
    return energy, forces

def solve_broken_euler(payload, objectives):
    # Deliberately broken explicit Forward Euler integrator (does NOT conserve energy!)
    n_blocks, cnv, bonds, ref_bonds, inertia = _build_geom(payload)
    inv_m = 1.0 / inertia
    q = np.asarray(payload["q0"], dtype=np.float64).copy() if payload.get("q0") is not None else np.zeros((n_blocks, 3))
    v = np.asarray(payload["v0"], dtype=np.float64).copy() if payload.get("v0") is not None else np.zeros((n_blocks, 3))
    dt = float(payload["dt"])
    n_steps = max(1, int(round(float(payload["simulation_time"]) / dt)))
    dt = float(payload["simulation_time"]) / n_steps
    u0, _ = _energy_and_forces(q, cnv, bonds, ref_bonds, payload["k_stretch"], payload["k_shear"], payload["k_rot"])
    e0 = float(u0 + 0.5 * np.sum(inertia * v * v))
    max_drift = 0.0
    ke_int = 0.0
    for _ in range(n_steps):
        u_pot, forces = _energy_and_forces(q, cnv, bonds, ref_bonds, payload["k_stretch"], payload["k_shear"], payload["k_rot"])
        # Forward Euler: q_{n+1} = q_n + dt*v_n, v_{n+1} = v_n + dt*a_n (energy grows exponentially!)
        a = forces * inv_m
        q = q + dt * v
        v = v + dt * a
        ke = float(0.5 * np.sum(inertia * v * v))
        ke_int += ke * dt
        e_tot = float(u_pot + ke)
        max_drift = max(max_drift, abs(e_tot - e0) / max(e0, 1e-15))
    u_fin, _ = _energy_and_forces(q, cnv, bonds, ref_bonds, payload["k_stretch"], payload["k_shear"], payload["k_rot"])
    e_fin = float(u_fin + 0.5 * np.sum(inertia * v * v))
    return {
        "focusing_objective": ke_int / max(float(payload["simulation_time"]), 1e-15),
        "energy_conservation_drift": max_drift,
        "initial_mechanical_energy": e0,
        "final_mechanical_energy": e_fin,
    }
''',
        encoding="utf-8",
    )

    pack = DifFlexNM2024Pack()
    harness = MetronHarness(workspace=tmp_path / "ws_broken", domain_pack=pack, session_id="test-broken")
    try:
        spec, _ = harness.spec_init(_make_spec())
        t_rec, _ = harness.tool_register(
            name="broken_euler",
            version="v0",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=broken_tool,
            callable_name="solve_broken_euler",
            validity_envelope={"max_shift_ratio": [0.0, 0.25]},
        )
        cert, _ = harness.tool_qualify(
            tool_digest=t_rec.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=False,
        )
        assert cert.status == QualificationStatus.REJECTED_TIER0
        assert cert.tier0_checks["undamped_energy_conservation"]["passed"] is False
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert.faults)
    finally:
        harness.close()


def test_tier0_rejects_wrong_gradient() -> None:
    if str(FORGED_TOOL_PATH.parent) not in sys.path:
        sys.path.insert(0, str(FORGED_TOOL_PATH.parent))
    from adjoint_difflex_solver import grad_focusing_objective, solve_difflex_fast

    pack = DifFlexNM2024Pack()
    # Sign-flipped gradient must fail Tier 0 FD check
    def bad_grad(payload, objectives):
        return [-g for g in grad_focusing_objective(payload, objectives)]

    res = pack.run_tier0(solve_difflex_fast, ToolKind.DIFFERENTIABLE_SOLVER, bad_grad)
    assert res.passed is False
    assert res.checks["discrete_adjoint_gradient_fd"]["passed"] is False
    assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in res.faults)


def test_postflight_timestep_convergence_fault() -> None:
    pack = DifFlexNM2024Pack()
    spec = _make_spec()

    # Converged dt = 2.5e-5 -> zero postflight faults
    good_raw = build_quad_candidate(
        n1_blocks=4, n2_blocks=3, initial_angle_deg=25.0,
        n_excited_blocks=1, n_blocks_clamped_corner=1,
        target_size=(1, 1), target_shift=(1, 0),
        simulation_time=0.010, dt=2.5e-5,
    )
    cand_good = pack.canonicalize(good_raw, spec)
    ev_good = pack.evaluate_reference(cand_good, spec)
    assert len(ev_good.postflight_faults) == 0
    assert ev_good.metrics["timestep_rel_diff"] < 0.01

    # Deliberately coarse dt = 1.2e-4 (violates stability/convergence) -> DIFFLEX_F04 or F03
    coarse_raw = {**good_raw, "dt": 1.2e-4}
    cand_coarse = pack.canonicalize(coarse_raw, spec)
    ev_coarse = pack.evaluate_reference(cand_coarse, spec)
    assert any(
        f.code in (DIFFLEX_F04_TIMESTEP_NOT_CONVERGED, DIFFLEX_F03_DYNAMICS_DIVERGED)
        for f in ev_coarse.postflight_faults
    )


def test_perturb_operator_and_tool_qualification_e2e(tmp_path: Path) -> None:
    pack = DifFlexNM2024Pack()
    harness = MetronHarness(workspace=tmp_path / "ws_e2e", domain_pack=pack, session_id="test-e2e")
    try:
        spec, _ = harness.spec_init(_make_spec())
        tmpl = spec.objectives["template_candidate"]
        cand, _ = harness.candidate_canonicalize(raw_candidate=tmpl, spec_digest=spec.spec_digest)
        assert not cand.feasibility_faults

        # Perturb generates 6 deterministic variants (+/-Delta_k, hetero Delta_k, hinge jitter, +/-Delta_A)
        v1 = pack.perturb(cand, spec)
        v2 = pack.perturb(cand, spec)
        assert len(v1) == 6
        assert [c.candidate_digest for c in v1] == [c.candidate_digest for c in v2]

        # Register & qualify forged discrete-adjoint solver through sandboxed Tier 0 + Tier 1
        t_rec, _ = harness.tool_register(
            name="adjoint_difflex_solver",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=FORGED_TOOL_PATH,
            callable_name="solve_difflex_fast",
            validity_envelope={
                "max_shift_ratio": [0.0, 0.25],
                "min_void_angle_deg": [0.0, 180.0],
                "min_block_angle_deg": [30.0, 180.0],
            },
        )
        cert, _ = harness.tool_qualify(
            tool_digest=t_rec.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
            grad_callable_name="grad_focusing_objective",
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED
        assert cert.max_error is not None and cert.max_error < 0.02

        # Reference oracle evaluation with Tier-2 robustness
        ev, _ = harness.oracle_evaluate(
            candidate=cand,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev["admission_status"] == "ADMITTED"
        assert "focusing_objective" in ev["worst_case_metrics"]
    finally:
        harness.close()
