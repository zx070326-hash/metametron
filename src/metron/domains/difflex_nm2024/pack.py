"""DifFlexNM2024Pack: Pilot DomainPack #5 grounded in Bordiga et al., Nature Materials 2024.

Paper: "Automated discovery of reprogrammable nonlinear dynamic metamaterials"
       Bordiga, Medina, Jafarzadeh, Bösch, Adams, Tournat & Bertoldi,
       Nature Materials 23, 1486-1494 (2024), DOI: 10.1038/s41563-024-02008-6

Implements the exact 5-method DomainPack SPI:
1. Canonicalizer & EXACT Hard Feasibility Checker (non-self-intersecting quads,
   min theta_void, min theta_unit, min edge length e_min, positive masses/inertias/stiffnesses)
2. Independent Tier 0 Axiom Suite (undamped nonlinear mechanical energy conservation <= 1e-4,
   rigid-body translation & rotation invariance, exact small-amplitude harmonic oscillator
   natural frequency omega = sqrt(2k/m), and discrete-adjoint gradient FD check)
3. Frozen Zone C Reference Oracle (pure NumPy 64-bit nonlinear transient dynamics +
   mandatory dt vs dt/2 convergence postflight audit DIFFLEX_F04_TIMESTEP_NOT_CONVERGED)
4. Deterministic Perturbation Operator (+/-5% stiffness scatter, geometric hinge jitter,
   +/-5% input pulse amplitude perturbation)
5. Initial Zone A Domain Skill
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from metron.core.digest import content_digest
from metron.core.spi import DomainPack, EnvelopeCheckResult
from metron.core.types import (
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CanonicalCandidate,
    Consequence,
    CostVector,
    EvidenceSource,
    Exactness,
    Fault,
    OracleEvaluation,
    Spec,
    Tier0Result,
    ToolKind,
)
from metron.domains.difflex_nm2024.dynamics_reference import solve_difflex_dynamics
from metron.domains.difflex_nm2024.geometry import (
    PAPER_PLA_SHIM_PARAMS,
    build_quad_candidate,
    build_quad_geometry,
    compute_all_angles,
    compute_edge_lengths,
    has_self_intersecting_quads,
)

# Domain-specific Zone C fault codes
DIFFLEX_F01_GEOMETRY_SELF_INTERSECTION = "DIFFLEX_F01_GEOMETRY_SELF_INTERSECTION"
DIFFLEX_F02_FABRICATION_ANGLE_OR_EDGE = "DIFFLEX_F02_FABRICATION_ANGLE_OR_EDGE"
DIFFLEX_F03_DYNAMICS_DIVERGED = "DIFFLEX_F03_DYNAMICS_DIVERGED"
DIFFLEX_F04_TIMESTEP_NOT_CONVERGED = "DIFFLEX_F04_TIMESTEP_NOT_CONVERGED"


def _round_nested(arr: np.ndarray, decimals: int = 9) -> list[Any]:
    return np.round(np.asarray(arr, dtype=np.float64), decimals).tolist()


def _stiffness_to_canonical(val: Any) -> float | list[float]:
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        return round(float(arr), 9)
    return np.round(arr.reshape(-1), 9).tolist()


class DifFlexNM2024Pack(DomainPack):
    PACK_ID = "difflex_nm2024"

    @property
    def pack_id(self) -> str:
        return self.PACK_ID

    def zone_c_files(self) -> list[Path]:
        here = Path(__file__).resolve().parent
        return [
            here / "geometry.py",
            here / "dynamics_reference.py",
            here / "pack.py",
        ]

    def initial_skills_dir(self) -> Path | None:
        return Path(__file__).resolve().parent / "skills"

    # ---- 1. Canonicalizer & EXACT Hard Feasibility Checker ----
    def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
        n1 = int(raw_candidate["n1_blocks"])
        n2 = int(raw_candidate["n2_blocks"])
        spacing = round(float(raw_candidate.get("spacing", PAPER_PLA_SHIM_PARAMS["spacing"])), 9)
        bond_length = round(
            float(raw_candidate.get("bond_length", 0.15 * spacing)), 9
        )
        h_s = np.asarray(raw_candidate["horizontal_shifts"], dtype=np.float64)
        v_s = np.asarray(raw_candidate["vertical_shifts"], dtype=np.float64)
        if h_s.shape != (n1 + 1, n2, 2):
            raise ValueError(f"horizontal_shifts shape {h_s.shape} != {(n1 + 1, n2, 2)}")
        if v_s.shape != (n1, n2 + 1, 2):
            raise ValueError(f"vertical_shifts shape {v_s.shape} != {(n1, n2 + 1, 2)}")

        payload: dict[str, Any] = {
            "n1_blocks": n1,
            "n2_blocks": n2,
            "spacing": spacing,
            "bond_length": bond_length,
            "horizontal_shifts": _round_nested(h_s, 9),
            "vertical_shifts": _round_nested(v_s, 9),
            "k_stretch": _stiffness_to_canonical(
                raw_candidate.get("k_stretch", PAPER_PLA_SHIM_PARAMS["k_stretch"])
            ),
            "k_shear": _stiffness_to_canonical(
                raw_candidate.get("k_shear", PAPER_PLA_SHIM_PARAMS["k_shear"])
            ),
            "k_rot": _stiffness_to_canonical(
                raw_candidate.get("k_rot", PAPER_PLA_SHIM_PARAMS["k_rot"])
            ),
            "density": float(raw_candidate.get("density", PAPER_PLA_SHIM_PARAMS["density"])),
            "damping_ratio": round(
                float(raw_candidate.get("damping_ratio", PAPER_PLA_SHIM_PARAMS["damping_ratio"])), 9
            ),
            "amplitude": round(float(raw_candidate.get("amplitude", 0.5 * spacing)), 9),
            "loading_rate": round(
                float(raw_candidate.get("loading_rate", PAPER_PLA_SHIM_PARAMS["loading_rate"])), 9
            ),
            "input_delay": round(
                float(
                    raw_candidate.get(
                        "input_delay",
                        0.1 / float(raw_candidate.get("loading_rate", 30.0)),
                    )
                ),
                9,
            ),
            "n_excited_blocks": int(raw_candidate.get("n_excited_blocks", 2)),
            "loaded_side": str(raw_candidate.get("loaded_side", "left")),
            "input_shift": int(raw_candidate.get("input_shift", 0)),
            "n_blocks_clamped_corner": int(
                raw_candidate.get("n_blocks_clamped_corner", 2 if min(n1, n2) >= 8 else 1)
            ),
            "target_size": [int(x) for x in raw_candidate.get("target_size", [2, 2])],
            "target_shift": [int(x) for x in raw_candidate.get("target_shift", [1, 1])],
            "simulation_time": round(float(raw_candidate.get("simulation_time", 0.025)), 9),
            "dt": float(raw_candidate.get("dt", 2.5e-5)),
            "use_contact": bool(raw_candidate.get("use_contact", False)),
            "k_contact": round(
                float(raw_candidate.get("k_contact", PAPER_PLA_SHIM_PARAMS["k_rot"])), 9
            ),
        }
        if "design_name" in raw_candidate:
            payload["design_name"] = str(raw_candidate["design_name"])
        if raw_candidate.get("free_boundary", False):
            payload["free_boundary"] = True
        if raw_candidate.get("q0") is not None:
            payload["q0"] = _round_nested(np.asarray(raw_candidate["q0"], dtype=np.float64), 9)
        if raw_candidate.get("v0") is not None:
            payload["v0"] = _round_nested(np.asarray(raw_candidate["v0"], dtype=np.float64), 9)

        geom = build_quad_geometry(
            n1_blocks=n1,
            n2_blocks=n2,
            spacing=spacing,
            bond_length=bond_length,
            horizontal_shifts=np.asarray(payload["horizontal_shifts"], dtype=np.float64),
            vertical_shifts=np.asarray(payload["vertical_shifts"], dtype=np.float64),
        )
        void_angles, block_angles = compute_all_angles(geom.world_vertices, geom.bond_connectivity)
        edge_lengths = compute_edge_lengths(geom.centroid_node_vectors)

        min_void_deg = float(math.degrees(float(np.min(void_angles)))) if len(void_angles) > 0 else 180.0
        min_block_deg = float(math.degrees(float(np.min(block_angles)))) if len(block_angles) > 0 else 180.0
        min_edge = float(np.min(edge_lengths)) if edge_lengths.size > 0 else 0.0

        req_void = float(spec.constraints.get("min_void_angle_deg", {}).get("value", 0.0))
        req_block = float(spec.constraints.get("min_block_angle_deg", {}).get("value", 30.0))
        min_angle_margin = min(min_void_deg - req_void, min_block_deg - req_block)

        max_shift_norm = float(
            max(
                np.max(np.linalg.norm(h_s, axis=-1)) if h_s.size else 0.0,
                np.max(np.linalg.norm(v_s, axis=-1)) if v_s.size else 0.0,
            )
        )

        descriptors = {
            "n_blocks": float(geom.n_blocks),
            "n1_blocks": float(n1),
            "n2_blocks": float(n2),
            "spacing": float(spacing),
            "bond_length": float(bond_length),
            "min_void_angle_deg": min_void_deg,
            "min_block_angle_deg": min_block_deg,
            "min_edge_length": min_edge,
            "min_angle_margin": min_angle_margin,
            "max_shift_norm": max_shift_norm,
            "max_shift_ratio": max_shift_norm / max(spacing, 1e-12),
            "amplitude": float(payload["amplitude"]),
            "dt": float(payload["dt"]),
        }

        cand_digest = content_digest(payload, prefix="cand")
        cand = CanonicalCandidate(
            candidate_digest=cand_digest,
            domain_pack_id=self.PACK_ID,
            canonical_payload=payload,
            descriptors=descriptors,
        )
        faults = tuple(self.check_hard_feasibility(cand, spec))
        return CanonicalCandidate(
            candidate_digest=cand.candidate_digest,
            domain_pack_id=cand.domain_pack_id,
            canonical_payload=cand.canonical_payload,
            descriptors=cand.descriptors,
            feasibility_faults=faults,
        )

    def check_hard_feasibility(
        self, candidate: CanonicalCandidate, spec: Spec
    ) -> list[Fault]:
        p = candidate.canonical_payload
        faults: list[Fault] = []

        # 1. Positive mechanical & geometric parameters
        for name in ("spacing", "bond_length", "density", "simulation_time", "dt"):
            if float(p[name]) <= 0.0:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Parameter '{name}' must be strictly positive, got {p[name]}.",
                    )
                )
        if float(p["bond_length"]) >= float(p["spacing"]):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"bond_length ({p['bond_length']}) must be < spacing ({p['spacing']}).",
                )
            )
        for sname in ("k_stretch", "k_shear", "k_rot"):
            arr = np.asarray(p[sname], dtype=np.float64)
            if np.any(arr <= 0.0) or not np.all(np.isfinite(arr)):
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Stiffness '{sname}' must be strictly positive and finite.",
                    )
                )

        # 2. Non-self-intersecting polygons & positive areas / inertias
        geom = build_quad_geometry(
            n1_blocks=int(p["n1_blocks"]),
            n2_blocks=int(p["n2_blocks"]),
            spacing=float(p["spacing"]),
            bond_length=float(p["bond_length"]),
            horizontal_shifts=np.asarray(p["horizontal_shifts"], dtype=np.float64),
            vertical_shifts=np.asarray(p["vertical_shifts"], dtype=np.float64),
        )
        bad_quads = has_self_intersecting_quads(geom.world_vertices)
        if bad_quads:
            faults.append(
                Fault(
                    code=DIFFLEX_F01_GEOMETRY_SELF_INTERSECTION,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Self-intersecting or inverted quad polygons at block indices {bad_quads[:5]}.",
                    evidence={"bad_blocks": bad_quads[:10]},
                )
            )
        if np.any(geom.areas <= 1e-12) or np.any(geom.polar_moments <= 1e-12):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message="Zero or negative polygon area or polar moment of inertia.",
                )
            )

        # 3. Exact fabrication constraints: min theta_void, min theta_unit, min edge length e_min
        c = spec.constraints
        min_void_req = float(c.get("min_void_angle_deg", {}).get("value", 0.0))
        min_block_req = float(c.get("min_block_angle_deg", {}).get("value", 30.0))
        min_edge_req = float(c.get("min_edge_length", {}).get("value", 3.0))

        if candidate.descriptors["min_void_angle_deg"] < min_void_req - 1e-6:
            faults.append(
                Fault(
                    code=DIFFLEX_F02_FABRICATION_ANGLE_OR_EDGE,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Minimum void angle {candidate.descriptors['min_void_angle_deg']:.3f} deg "
                        f"< hard limit {min_void_req:.3f} deg."
                    ),
                )
            )
        if candidate.descriptors["min_block_angle_deg"] < min_block_req - 1e-6:
            faults.append(
                Fault(
                    code=DIFFLEX_F02_FABRICATION_ANGLE_OR_EDGE,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Minimum block interior angle {candidate.descriptors['min_block_angle_deg']:.3f} deg "
                        f"< hard limit {min_block_req:.3f} deg."
                    ),
                )
            )
        if candidate.descriptors["min_edge_length"] < min_edge_req - 1e-6:
            faults.append(
                Fault(
                    code=DIFFLEX_F02_FABRICATION_ANGLE_OR_EDGE,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Minimum edge length {candidate.descriptors['min_edge_length']:.4f} "
                        f"< hard limit {min_edge_req:.4f}."
                    ),
                )
            )
        if "max_shift_ratio" in c:
            max_sr = float(c["max_shift_ratio"]["value"])
            if candidate.descriptors["max_shift_ratio"] > max_sr + 1e-9:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Max shift ratio {candidate.descriptors['max_shift_ratio']:.4f} "
                            f"> hard limit {max_sr:.4f}."
                        ),
                    )
                )

        return faults

    # ---- 2. Independent Tier 0 Axiom, Analytical Limit & Gradient Suite ----
    def run_tier0(
        self,
        tool_callable: Callable[..., Any],
        tool_kind: ToolKind,
        tool_grad_callable: Callable[..., Any] | None = None,
        seed: int | None = None,
    ) -> Tier0Result:
        t0 = time.perf_counter()
        checks: dict[str, dict[str, Any]] = {}
        faults: list[Fault] = []
        rng = np.random.default_rng(seed) if seed is not None else None

        # (1) Undamped nonlinear mechanical energy conservation: |E(T) - E(0)| / E(0) <= 1e-4
        init_angle_free = float(rng.uniform(15.0, 24.0)) if rng is not None else 20.0
        ks_free = float(rng.uniform(7.5, 11.0)) if rng is not None else 10.0
        ksh_free = float(rng.uniform(1.0, 1.6)) if rng is not None else 1.5
        kr_free = float(rng.uniform(0.35, 0.55)) if rng is not None else 0.5
        dt_free = 0.001 if rng is not None else 0.002
        sim_t_free = 1.5 if rng is not None else 2.0
        free_cand = build_quad_candidate(
            n1_blocks=2,
            n2_blocks=2,
            initial_angle_deg=init_angle_free,
            spacing=1.0,
            bond_length=0.15,
            k_stretch=ks_free,
            k_shear=ksh_free,
            k_rot=kr_free,
            density=1.0,
            damping_ratio=0.0,
            amplitude=0.0,
            simulation_time=sim_t_free,
            dt=dt_free,
            design_name="tier0_undamped_free_osc",
        )
        free_cand["free_boundary"] = True
        if rng is not None:
            h_free = np.asarray(free_cand["horizontal_shifts"], dtype=np.float64)
            v_free = np.asarray(free_cand["vertical_shifts"], dtype=np.float64)
            free_cand["horizontal_shifts"] = (
                h_free + rng.uniform(-0.02, 0.02, size=h_free.shape)
            ).tolist()
            free_cand["vertical_shifts"] = (
                v_free + rng.uniform(-0.02, 0.02, size=v_free.shape)
            ).tolist()
            q0_free = np.column_stack(
                (
                    rng.uniform(-0.05, 0.05, size=(4, 2)),
                    rng.uniform(-0.22, 0.22, size=4),
                )
            )
            v0_free = np.column_stack(
                (
                    rng.uniform(-0.10, 0.10, size=(4, 2)),
                    rng.uniform(-0.25, 0.25, size=4),
                )
            )
            if float(np.linalg.norm(v0_free)) < 0.05:
                v0_free[0, 0] += 0.10
        else:
            q0_free = np.array(
                [
                    [0.05, -0.02, 0.25],
                    [-0.04, 0.03, -0.20],
                    [0.02, 0.04, -0.18],
                    [-0.03, -0.05, 0.22],
                ],
                dtype=np.float64,
            )
            v0_free = np.array(
                [
                    [0.10, -0.05, 0.30],
                    [-0.10, 0.05, -0.25],
                    [0.05, 0.08, -0.20],
                    [-0.05, -0.08, 0.15],
                ],
                dtype=np.float64,
            )
        free_cand["q0"] = q0_free.tolist()
        free_cand["v0"] = v0_free.tolist()

        out_free = tool_callable(free_cand, {})
        e0 = float(out_free["initial_mechanical_energy"])
        eT = float(out_free["final_mechanical_energy"])
        drift_reported = float(out_free["energy_conservation_drift"])
        rel_end_drift = abs(eT - e0) / max(abs(e0), 1e-15)
        eff_drift = max(drift_reported, rel_end_drift)
        ok_energy = (e0 > 1e-9) and math.isfinite(eff_drift) and (eff_drift <= 1e-4)
        checks["undamped_energy_conservation"] = {
            "passed": ok_energy,
            "E0": e0,
            "ET": eT,
            "max_rel_drift": eff_drift,
            "tol": 1e-4,
        }
        if not ok_energy:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed undamped mechanical energy conservation: drift={eff_drift:.3e} > 1e-4.",
                    evidence=checks["undamped_energy_conservation"],
                )
            )

        # (2) Rigid-body translation & rotation invariance
        # (2a) Translation invariance: shift all q0[:, :2] by (tx, ty)
        if rng is not None:
            tx = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 5.0))
            ty = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 5.0))
            rot_deg = float(rng.uniform(15.0, 75.0))
        else:
            tx, ty, rot_deg = 3.7, -2.1, 37.0
        trans_cand = dict(free_cand)
        q0_trans = q0_free.copy()
        q0_trans[:, 0] += tx
        q0_trans[:, 1] += ty
        trans_cand["q0"] = q0_trans.tolist()
        out_trans = tool_callable(trans_cand, {})
        j_base = float(out_free["focusing_objective"])
        j_trans = float(out_trans["focusing_objective"])
        rel_trans = abs(j_trans - j_base) / max(abs(j_base), 1e-15)
        ok_trans = rel_trans <= 1e-6

        # (2b) Global 2D rigid-body rotation invariance
        geom_free = build_quad_geometry(
            2, 2, 1.0, 0.15, free_cand["horizontal_shifts"], free_cand["vertical_shifts"]
        )
        alpha = math.radians(rot_deg)
        ca, sa = math.cos(alpha), math.sin(alpha)
        R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
        q0_rot = np.zeros_like(q0_free)
        v0_rot = np.zeros_like(v0_free)
        for b in range(4):
            c_b = geom_free.block_centroids[b]
            q0_rot[b, :2] = R @ (c_b + q0_free[b, :2]) - c_b
            q0_rot[b, 2] = q0_free[b, 2] + alpha
            v0_rot[b, :2] = R @ v0_free[b, :2]
            v0_rot[b, 2] = v0_free[b, 2]
        rot_cand = dict(free_cand)
        rot_cand["q0"] = q0_rot.tolist()
        rot_cand["v0"] = v0_rot.tolist()
        out_rot = tool_callable(rot_cand, {})
        j_rot = float(out_rot["focusing_objective"])
        rel_rot = abs(j_rot - j_base) / max(abs(j_base), 1e-15)
        ok_rot = rel_rot <= 1e-5

        ok_invar = ok_trans and ok_rot
        checks["rigid_body_translation_rotation_invariance"] = {
            "passed": ok_invar,
            "translation_rel_diff": rel_trans,
            "rotation_rel_diff": rel_rot,
        }
        if not ok_invar:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"Failed rigid-body invariance: trans={rel_trans:.3e}, rot={rel_rot:.3e}."
                    ),
                    evidence=checks["rigid_body_translation_rotation_invariance"],
                )
            )

        # (3) Exact small-amplitude linear harmonic oscillator natural frequency:
        # 2 identical free blocks (n1=2, n2=1) connected by 1 horizontal bond -> reduced mass mu = m/2,
        # exact frequency omega = sqrt(2 * k_stretch / m).
        k_ho = float(rng.uniform(6.0, 16.0)) if rng is not None else 10.0
        eps_ho = float(rng.uniform(0.6e-4, 2.0e-4)) if rng is not None else 1e-4
        ho_base = build_quad_candidate(
            n1_blocks=2,
            n2_blocks=1,
            initial_angle_deg=0.0,
            spacing=1.0,
            bond_length=0.15,
            k_stretch=k_ho,
            k_shear=1.0,
            k_rot=0.5,
            density=1.0,
            damping_ratio=0.0,
            amplitude=0.0,
            simulation_time=1.0,
            dt=1e-4,
            design_name="tier0_harmonic_oscillator",
        )
        ho_base["free_boundary"] = True
        ho_base["q0"] = [[-eps_ho, 0.0, 0.0], [eps_ho, 0.0, 0.0]]
        ho_base["v0"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        geom_ho = build_quad_geometry(
            2, 1, 1.0, 0.15, ho_base["horizontal_shifts"], ho_base["vertical_shifts"]
        )
        m_block = float(geom_ho.areas[0]) * 1.0  # density = 1.0
        omega_exact = math.sqrt(2.0 * k_ho / m_block)
        period_exact = 2.0 * math.pi / omega_exact
        # Run for 1 full period: time-averaged KE = 0.5 * E0 = k_ho * eps_ho^2
        # and at 0.25 period: time-averaged KE = 0.5 * E0, while at 0.125 period:
        # (1 / (T/8)) * int_0^{T/8} E0 sin^2(omega t) dt = E0 * (0.5 - 1/pi)
        ho_full = {**ho_base, "simulation_time": period_exact, "dt": period_exact / 400.0}
        ho_eigth = {**ho_base, "simulation_time": 0.125 * period_exact, "dt": period_exact / 400.0}
        e0_exact = 0.5 * k_ho * ((2.0 * eps_ho) ** 2)  # = 2 k eps^2
        ke_avg_full_exact = 0.5 * e0_exact
        ke_avg_eighth_exact = e0_exact * (0.5 - 1.0 / math.pi)

        out_ho_full = tool_callable(ho_full, {})
        out_ho_eighth = tool_callable(ho_eigth, {})
        rel_ho_full = abs(float(out_ho_full["focusing_objective"]) - ke_avg_full_exact) / ke_avg_full_exact
        rel_ho_eighth = abs(float(out_ho_eighth["focusing_objective"]) - ke_avg_eighth_exact) / ke_avg_eighth_exact
        ok_ho = (rel_ho_full <= 2e-3) and (rel_ho_eighth <= 2e-3)
        checks["linear_harmonic_oscillator_frequency"] = {
            "passed": ok_ho,
            "omega_exact": omega_exact,
            "rel_err_full_period": rel_ho_full,
            "rel_err_eighth_period": rel_ho_eighth,
        }
        if not ok_ho:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"Failed harmonic oscillator natural frequency check: "
                        f"full={rel_ho_full:.3e}, eighth={rel_ho_eighth:.3e}."
                    ),
                    evidence=checks["linear_harmonic_oscillator_frequency"],
                )
            )

        # (4) Discrete-adjoint / gradient finite-difference check for DIFFERENTIABLE_SOLVER
        if tool_kind == ToolKind.DIFFERENTIABLE_SOLVER:
            if tool_grad_callable is None:
                checks["discrete_adjoint_gradient_fd"] = {
                    "passed": False,
                    "error": "missing_grad_callable",
                }
                faults.append(
                    Fault(
                        code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                        stage="tier0",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SIZE,
                        message="ToolKind.DIFFERENTIABLE_SOLVER requires a gradient callable.",
                    )
                )
            else:
                grad_angle = float(rng.uniform(16.0, 26.0)) if rng is not None else 20.0
                grad_amp = (
                    float(rng.uniform(0.35, 0.55)) * PAPER_PLA_SHIM_PARAMS["spacing"]
                    if rng is not None
                    else 0.5 * PAPER_PLA_SHIM_PARAMS["spacing"]
                )
                grad_cand = build_quad_candidate(
                    n1_blocks=3,
                    n2_blocks=2,
                    initial_angle_deg=grad_angle,
                    amplitude=grad_amp,
                    n_excited_blocks=1,
                    n_blocks_clamped_corner=0,
                    target_size=(1, 1),
                    target_shift=(1, 0),
                    simulation_time=0.008,
                    dt=5e-5,
                    design_name="tier0_grad_check",
                )
                if rng is not None:
                    h_g = np.asarray(grad_cand["horizontal_shifts"], dtype=np.float64)
                    v_g = np.asarray(grad_cand["vertical_shifts"], dtype=np.float64)
                    grad_cand["horizontal_shifts"] = (
                        h_g + rng.uniform(-0.30, 0.30, size=h_g.shape)
                    ).tolist()
                    grad_cand["vertical_shifts"] = (
                        v_g + rng.uniform(-0.30, 0.30, size=v_g.shape)
                    ).tolist()
                g_tool = np.asarray(tool_grad_callable(grad_cand, {}), dtype=np.float64).reshape(-1)
                h0 = np.asarray(grad_cand["horizontal_shifts"], dtype=np.float64)
                v0 = np.asarray(grad_cand["vertical_shifts"], dtype=np.float64)
                x0 = np.concatenate((h0.reshape(-1), v0.reshape(-1)))
                n_h = h0.size
                if g_tool.size != x0.size:
                    checks["discrete_adjoint_gradient_fd"] = {
                        "passed": False,
                        "error": f"grad_size_mismatch:{g_tool.size}!={x0.size}",
                    }
                    faults.append(
                        Fault(
                            code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                            stage="tier0",
                            exactness=Exactness.EXACT,
                            consequence=Consequence.WRONG_SIZE,
                            message=f"Gradient size {g_tool.size} != design vector size {x0.size}.",
                        )
                    )
                else:
                    # Check 10 coordinates spanning both horizontal & vertical shifts
                    if rng is not None:
                        check_idx = np.sort(rng.choice(x0.size, size=min(10, x0.size), replace=False))
                    else:
                        check_idx = np.linspace(0, x0.size - 1, 10, dtype=int)
                    eps = 1e-5
                    g_fd_sub = np.zeros(len(check_idx), dtype=np.float64)
                    for k, idx in enumerate(check_idx):
                        xp = x0.copy()
                        xm = x0.copy()
                        xp[idx] += eps
                        xm[idx] -= eps
                        cp = {
                            **grad_cand,
                            "horizontal_shifts": xp[:n_h].reshape(h0.shape).tolist(),
                            "vertical_shifts": xp[n_h:].reshape(v0.shape).tolist(),
                        }
                        cm = {
                            **grad_cand,
                            "horizontal_shifts": xm[:n_h].reshape(h0.shape).tolist(),
                            "vertical_shifts": xm[n_h:].reshape(v0.shape).tolist(),
                        }
                        jp = float(tool_callable(cp, {})["focusing_objective"])
                        jm = float(tool_callable(cm, {})["focusing_objective"])
                        g_fd_sub[k] = (jp - jm) / (2.0 * eps)

                    g_tool_sub = g_tool[check_idx]
                    rel_err_grad = float(
                        np.linalg.norm(g_tool_sub - g_fd_sub)
                        / max(float(np.linalg.norm(g_fd_sub)), 1e-12)
                    )
                    ok_grad = math.isfinite(rel_err_grad) and (rel_err_grad <= 5e-3)
                    checks["discrete_adjoint_gradient_fd"] = {
                        "passed": ok_grad,
                        "rel_error": rel_err_grad,
                        "n_checked_coords": len(check_idx),
                    }
                    if not ok_grad:
                        faults.append(
                            Fault(
                                code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                                stage="tier0",
                                exactness=Exactness.EXACT,
                                consequence=Consequence.WRONG_SIZE,
                                message=f"Discrete-adjoint gradient failed FD check: rel_err={rel_err_grad:.3e}.",
                                evidence=checks["discrete_adjoint_gradient_fd"],
                            )
                        )

        elapsed = time.perf_counter() - t0
        return Tier0Result(
            passed=len(faults) == 0,
            checks=checks,
            faults=tuple(faults),
            compute_sec=elapsed,
        )

    # ---- 3. Frozen Reference Oracle + Calibration Sampling + Envelope Check ----
    def evaluate_reference(
        self,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str = "reference",
    ) -> OracleEvaluation:
        t0 = time.perf_counter()
        post_faults: list[Fault] = []
        payload = dict(candidate.canonical_payload)
        dt_base = float(payload.get("dt", 2.5e-5))
        if fidelity_tier == "high_fidelity":
            dt_base = dt_base * 0.5

        max_dt_rel_diff = float(
            spec.constraints.get("max_timestep_rel_diff", {}).get("value", 0.02)
        )

        try:
            sol_dt = solve_difflex_dynamics(payload, dt_override=dt_base)
            sol_half = solve_difflex_dynamics(payload, dt_override=dt_base * 0.5)
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            post_faults.append(
                Fault(
                    code=DIFFLEX_F03_DYNAMICS_DIVERGED,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Reference nonlinear dynamics oracle crashed: {exc}",
                )
            )
            return OracleEvaluation(
                candidate_digest=candidate.candidate_digest,
                spec_digest=spec.spec_digest,
                fidelity_tier=fidelity_tier,
                metrics={
                    "focusing_objective": 0.0,
                    "target_energy_ratio": 0.0,
                    "min_angle_margin": candidate.descriptors["min_angle_margin"],
                    "energy_conservation_drift": 1.0,
                    "timestep_rel_diff": 1.0,
                },
                evidence_source=EvidenceSource.REFERENCE_ORACLE,
                postflight_faults=tuple(post_faults),
                cost=CostVector(oracle_calls=1, compute_sec=elapsed, wall_sec=elapsed),
            )

        if not (
            math.isfinite(sol_dt.focusing_objective)
            and math.isfinite(sol_half.focusing_objective)
        ):
            post_faults.append(
                Fault(
                    code=DIFFLEX_F03_DYNAMICS_DIVERGED,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message="Nonlinear dynamics produced NaN/Inf objective.",
                )
            )
            ts_rel_diff = 1.0
        else:
            ts_rel_diff = abs(sol_dt.focusing_objective - sol_half.focusing_objective) / max(
                abs(sol_half.focusing_objective), 1e-12
            )
            if ts_rel_diff > max_dt_rel_diff:
                post_faults.append(
                    Fault(
                        code=DIFFLEX_F04_TIMESTEP_NOT_CONVERGED,
                        stage="postflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SIZE,
                        message=(
                            f"Time-step convergence audit failed: dt={dt_base:.3e} vs dt/2 "
                            f"rel_diff={ts_rel_diff:.4e} > {max_dt_rel_diff:.4e}."
                        ),
                        evidence={
                            "dt": dt_base,
                            "J_dt": sol_dt.focusing_objective,
                            "J_dt_half": sol_half.focusing_objective,
                            "timestep_rel_diff": ts_rel_diff,
                        },
                    )
                )

        req_void = float(spec.constraints.get("min_void_angle_deg", {}).get("value", 0.0))
        req_block = float(spec.constraints.get("min_block_angle_deg", {}).get("value", 30.0))
        min_angle_margin = min(
            sol_half.min_void_angle_deg - req_void,
            sol_half.min_block_angle_deg - req_block,
        )

        elapsed = time.perf_counter() - t0
        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=fidelity_tier,
            metrics={
                "focusing_objective": sol_half.focusing_objective,
                "target_energy_integrated": sol_half.target_energy_integrated,
                "target_energy_ratio": sol_half.target_energy_ratio,
                "min_angle_margin": float(min_angle_margin),
                "min_void_angle_deg": sol_half.min_void_angle_deg,
                "min_block_angle_deg": sol_half.min_block_angle_deg,
                "min_edge_length": sol_half.min_edge_length,
                "energy_conservation_drift": sol_half.energy_conservation_drift,
                "timestep_rel_diff": float(ts_rel_diff),
            },
            evidence_source=EvidenceSource.REFERENCE_ORACLE,
            postflight_faults=tuple(post_faults),
            cost=CostVector(oracle_calls=1, compute_sec=elapsed, wall_sec=elapsed),
        )

    def sample_calibration_candidates(
        self,
        validity_envelope: dict[str, Any],
        spec: Spec,
        n_points: int,
        seed: int = 20261126,
    ) -> list[CanonicalCandidate]:
        """Sample independent interior & boundary quad-metamaterial designs inside validity_envelope."""
        rng = np.random.default_rng(seed)
        template = spec.objectives.get("template_candidate")
        if template is None:
            template = build_quad_candidate(n1_blocks=6, n2_blocks=4, initial_angle_deg=25.0)

        spacing = float(template["spacing"])
        max_sr_hi = float(validity_envelope.get("max_shift_ratio", [0.0, 0.25])[1])
        h_base = np.asarray(template["horizontal_shifts"], dtype=np.float64)
        v_base = np.asarray(template["vertical_shifts"], dtype=np.float64)

        out: list[CanonicalCandidate] = []
        attempts = 0
        while len(out) < n_points and attempts < n_points * 8:
            attempts += 1
            k = len(out)
            if k == 0:
                raw = dict(template)
            elif k == 1:
                raw = build_quad_candidate(
                    n1_blocks=int(template["n1_blocks"]),
                    n2_blocks=int(template["n2_blocks"]),
                    initial_angle_deg=15.0,
                    spacing=spacing,
                    bond_length=float(template["bond_length"]),
                    simulation_time=float(template["simulation_time"]),
                    dt=float(template["dt"]),
                    target_size=tuple(template["target_size"]),
                    target_shift=tuple(template["target_shift"]),
                    n_blocks_clamped_corner=int(template["n_blocks_clamped_corner"]),
                )
            else:
                scale = min(0.05, 0.35 * max_sr_hi) * spacing
                max_sh = 0.95 * max_sr_hi * spacing
                h_try = h_base + rng.uniform(-scale, scale, size=h_base.shape)
                v_try = v_base + rng.uniform(-scale, scale, size=v_base.shape)
                hn = np.linalg.norm(h_try, axis=-1, keepdims=True)
                vn = np.linalg.norm(v_try, axis=-1, keepdims=True)
                h_try = np.where(hn > max_sh, h_try * (max_sh / np.maximum(hn, 1e-12)), h_try)
                v_try = np.where(vn > max_sh, v_try * (max_sh / np.maximum(vn, 1e-12)), v_try)
                raw = {
                    **template,
                    "horizontal_shifts": h_try.tolist(),
                    "vertical_shifts": v_try.tolist(),
                }
            cand = self.canonicalize(raw, spec)
            if not cand.feasibility_faults and self.check_envelope(cand.descriptors, validity_envelope).in_envelope:
                out.append(cand)
        return out

    def required_envelope_keys(self) -> tuple[str, ...]:
        return ("max_shift_ratio",)

    def check_envelope(
        self, descriptors: dict[str, float], validity_envelope: dict[str, Any]
    ) -> EnvelopeCheckResult:
        violations: list[str] = []
        for key, bounds in validity_envelope.items():
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                continue
            lo, hi = float(bounds[0]), float(bounds[1])
            val = descriptors.get(key)
            if val is None:
                violations.append(f"missing_descriptor:{key}")
            elif val < lo - 1e-12 or val > hi + 1e-12:
                violations.append(f"{key}={val:.6g}_outside_[{lo:.6g},{hi:.6g}]")
        return EnvelopeCheckResult(in_envelope=len(violations) == 0, violations=tuple(violations))

    def metric_error(
        self, tool_output: dict[str, float], reference_output: dict[str, float], spec: Spec
    ) -> tuple[float, float]:
        primary = spec.objectives.get("primary", {}).get("name", "focusing_objective")
        ref_v = float(reference_output[primary])
        tool_v = float(tool_output[primary])
        denom = max(abs(ref_v), 1e-12)
        signed = (tool_v - ref_v) / denom
        return abs(signed), signed

    # ---- 4. Deterministic Perturbation / Robustness Operator ----
    def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
        """Generate deterministic perturbed variants testing stiffness scatter, hinge jitter, and pulse amplitude."""
        p = candidate.canonical_payload
        rob = spec.robustness_spec
        delta_k = float(rob.get("stiffness_scatter_frac", 0.05))
        delta_x_frac = float(rob.get("hinge_jitter_frac", 0.01))
        delta_a = float(rob.get("amplitude_perturb_frac", 0.05))

        n1 = int(p["n1_blocks"])
        n2 = int(p["n2_blocks"])
        spacing = float(p["spacing"])
        n_bonds = (n1 - 1) * n2 + (n2 - 1) * n1

        variants: list[dict[str, Any]] = []

        # Variants 1 & 2: Uniform +/-5% ligament stiffness scatter (+/-Delta_k)
        for sign in (+1.0, -1.0):
            factor = 1.0 + sign * delta_k
            variants.append(
                {
                    **p,
                    "k_stretch": (np.asarray(p["k_stretch"], dtype=np.float64) * factor).tolist()
                    if isinstance(p["k_stretch"], list)
                    else float(p["k_stretch"]) * factor,
                    "k_shear": (np.asarray(p["k_shear"], dtype=np.float64) * factor).tolist()
                    if isinstance(p["k_shear"], list)
                    else float(p["k_shear"]) * factor,
                    "k_rot": (np.asarray(p["k_rot"], dtype=np.float64) * factor).tolist()
                    if isinstance(p["k_rot"], list)
                    else float(p["k_rot"]) * factor,
                }
            )

        # Variant 3: Spatially heterogeneous seeded +/-5% bond-by-bond stiffness scatter
        rng_k = np.random.default_rng(20241015)
        k_factors = 1.0 + rng_k.uniform(-delta_k, delta_k, size=(n_bonds,))
        variants.append(
            {
                **p,
                "k_stretch": (np.full(n_bonds, p["k_stretch"], dtype=np.float64) * k_factors).tolist(),
                "k_shear": (np.full(n_bonds, p["k_shear"], dtype=np.float64) * k_factors).tolist(),
                "k_rot": (np.full(n_bonds, p["k_rot"], dtype=np.float64) * k_factors).tolist(),
            }
        )

        # Variant 4: Seeded deterministic geometric hinge jitter (+/-Delta_x)
        rng_x = np.random.default_rng(20241016)
        h_s = np.asarray(p["horizontal_shifts"], dtype=np.float64)
        v_s = np.asarray(p["vertical_shifts"], dtype=np.float64)
        jitter = delta_x_frac * spacing
        variants.append(
            {
                **p,
                "horizontal_shifts": (h_s + rng_x.uniform(-jitter, jitter, size=h_s.shape)).tolist(),
                "vertical_shifts": (v_s + rng_x.uniform(-jitter, jitter, size=v_s.shape)).tolist(),
            }
        )

        # Variants 5 & 6: +/-5% input pulse amplitude perturbation (+/-Delta_A)
        for sign in (+1.0, -1.0):
            variants.append(
                {
                    **p,
                    "amplitude": float(p["amplitude"]) * (1.0 + sign * delta_a),
                }
            )

        return [self.canonicalize(v, spec) for v in variants]
