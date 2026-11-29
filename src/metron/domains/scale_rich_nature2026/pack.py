"""ScaleRichNature2026Pack: Pilot DomainPack #4 grounded in Both, Portela, Barabasi et al., Nature 2026.

Paper: "Scale-rich network-based metamaterials"
       Both, Chen, Gao, Mooij, Charara, Wadhwa, Portela & Barabasi, Nature 659, 345-356 (2026)
       DOI: 10.1038/s41586-026-11191-2

Implements the exact 5-method DomainPack SPI:
1. Canonicalizer & EXACT Hard Feasibility Checker (connectivity, no mechanisms/zero-length/
   duplicate/crossing ligaments, exact relative density cap, min/max ligament thickness bounds)
2. Independent Tier 0 Axiom Suite (exact analytical uniform square-grid stiffness, Betti
   reciprocity, 2D rigid-body rotation invariance, dimensional scale invariance, SPD stiffness,
   and finite-difference adjoint sensitivity check for ToolKind.DIFFERENTIABLE_SOLVER)
3. Frozen Zone C Reference Oracle (vectorized 2D Timoshenko frame-network solver computing
   specific_stiffness, stress_delocalization_index, damage_resilience_ratio, relative_density,
   equilibrium_residual, and SPD audit)
4. Deterministic Perturbation Operator (-5% thickness erosion, +/-5 deg off-axis load tilt,
   and L5 non-local structural damage: deterministic highest-stress ligament knockout)
5. Initial Zone A Domain Skill
"""

from __future__ import annotations

import math
import time
from collections import deque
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
from metron.domains.scale_rich_nature2026.geometry import (
    build_uniform_square_grid,
    generate_scale_rich_network,
)
from metron.domains.scale_rich_nature2026.network_reference import solve_scale_rich_network

# Domain-specific Zone C fault codes
SR_F01_DISCONNECTED_OR_MECHANISM = "SR_F01_DISCONNECTED_OR_MECHANISM"
SR_F02_OVERLAPPING_OR_CROSSING_LIGAMENTS = "SR_F02_OVERLAPPING_OR_CROSSING_LIGAMENTS"
SR_F03_EQUILIBRIUM_OR_SPD_FAIL = "SR_F03_EQUILIBRIUM_OR_SPD_FAIL"


def _is_connected_network(payload: dict[str, Any]) -> bool:
    nodes = payload["nodes"]
    ligaments = payload["ligaments"]
    n_nodes = len(nodes)
    if n_nodes < 2 or len(ligaments) == 0:
        return False

    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for i, j in ligaments:
        if i < 0 or j < 0 or i >= n_nodes or j >= n_nodes:
            return False
        adj[i].append(j)
        adj[j].append(i)

    bc_mode = payload.get("bc_mode", "uniaxial_compression")
    if bc_mode == "uniaxial_compression":
        support_nodes = {int(n) for n in payload.get("bottom_nodes", [])}
        if not support_nodes:
            ys = [p[1] for p in nodes]
            y_min = min(ys)
            support_nodes = {idx for idx, y in enumerate(ys) if y <= y_min + 1e-6}
    else:
        support_nodes = {int(d) // 3 for d in payload.get("fixed_dofs", [])}

    if not support_nodes:
        return False

    visited: set[int] = set(support_nodes)
    q: deque[int] = deque(support_nodes)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                q.append(v)

    active_nodes = {int(n) for i, j in ligaments for n in (i, j)}
    if bc_mode == "uniaxial_compression":
        top_nodes = {int(n) for n in payload.get("top_nodes", [])}
        if not top_nodes:
            return False
        active_nodes |= top_nodes
    else:
        active_nodes |= {int(ld[0]) for ld in payload.get("loads", [])}
    return active_nodes.issubset(visited)


def _segments_properly_intersect(
    p1: list[float], p2: list[float], p3: list[float], p4: list[float], tol: float = 1e-9
) -> bool:
    """Return True if open segments (p1, p2) and (p3, p4) cross in their strict interiors."""
    # Quick AABB reject
    if (
        max(p1[0], p2[0]) < min(p3[0], p4[0]) - tol
        or max(p3[0], p4[0]) < min(p1[0], p2[0]) - tol
        or max(p1[1], p2[1]) < min(p3[1], p4[1]) - tol
        or max(p3[1], p4[1]) < min(p1[1], p2[1]) - tol
    ):
        return False

    def _orient(a: list[float], b: list[float], c: list[float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = _orient(p1, p2, p3)
    o2 = _orient(p1, p2, p4)
    o3 = _orient(p3, p4, p1)
    o4 = _orient(p3, p4, p2)
    return (o1 * o2 < -tol) and (o3 * o4 < -tol)


def _has_crossing_ligaments(nodes: list[list[float]], ligaments: list[list[int]]) -> tuple[int, int] | None:
    """Check if any two non-adjacent ligaments cross improperly in their interiors."""
    n_e = len(ligaments)
    for a in range(n_e):
        i1, j1 = ligaments[a]
        p1, p2 = nodes[i1], nodes[j1]
        for b in range(a + 1, n_e):
            i2, j2 = ligaments[b]
            if i1 == i2 or i1 == j2 or j1 == i2 or j1 == j2:
                continue
            if _segments_properly_intersect(p1, p2, nodes[i2], nodes[j2]):
                return (a, b)
    return None


class ScaleRichNature2026Pack(DomainPack):
    PACK_ID = "scale_rich_nature2026"

    @property
    def pack_id(self) -> str:
        return self.PACK_ID

    def zone_c_files(self) -> list[Path]:
        here = Path(__file__).resolve().parent
        return [
            here / "geometry.py",
            here / "network_reference.py",
            here / "pack.py",
        ]

    def initial_skills_dir(self) -> Path | None:
        return Path(__file__).resolve().parent / "skills"

    # ---- 1. Canonicalizer & EXACT Hard Feasibility Checker ----
    def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
        nodes = [[round(float(x), 9), round(float(y), 9)] for x, y in raw_candidate["nodes"]]
        ligs_raw = raw_candidate["ligaments"]
        thick_raw = [float(t) for t in raw_candidate["thicknesses"]]
        births_raw = raw_candidate.get("birth_orders")
        if len(ligs_raw) != len(thick_raw):
            raise ValueError("len(ligaments) must equal len(thicknesses).")
        if births_raw is not None and len(births_raw) != len(ligs_raw):
            raise ValueError("len(birth_orders) must equal len(ligaments) when provided.")

        paired = []
        for idx, ((i, j), t) in enumerate(zip(ligs_raw, thick_raw)):
            u, v = (int(i), int(j)) if int(i) <= int(j) else (int(j), int(i))
            b = int(births_raw[idx]) if births_raw is not None else 1
            paired.append(((u, v), round(t, 12), b))
        paired.sort(key=lambda item: item[0])

        ligaments = [[u, v] for (u, v), _, _ in paired]
        thicknesses = [t for _, t, _ in paired]
        birth_orders = [b for _, _, b in paired]

        bc_mode = str(raw_candidate.get("bc_mode", "uniaxial_compression"))
        box_size = round(float(raw_candidate.get("box_size", 1.0)), 9)
        depth = round(float(raw_candidate.get("depth", 1.0)), 9)
        E = float(raw_candidate.get("youngs_modulus", 1.0))
        nu = float(raw_candidate.get("poisson_ratio", 0.35))
        density = float(raw_candidate.get("density", 1.0))

        payload: dict[str, Any] = {
            "nodes": nodes,
            "ligaments": ligaments,
            "thicknesses": thicknesses,
            "birth_orders": birth_orders,
            "box_size": box_size,
            "depth": depth,
            "youngs_modulus": E,
            "poisson_ratio": nu,
            "density": density,
            "bc_mode": bc_mode,
        }
        if "design_name" in raw_candidate:
            payload["design_name"] = str(raw_candidate["design_name"])

        if bc_mode == "uniaxial_compression":
            ys = [p[1] for p in nodes]
            y_min, y_max = (min(ys), max(ys)) if ys else (0.0, 0.0)
            bot = raw_candidate.get("bottom_nodes")
            top = raw_candidate.get("top_nodes")
            payload["bottom_nodes"] = (
                sorted({int(n) for n in bot})
                if bot is not None
                else [idx for idx, y in enumerate(ys) if y <= y_min + 1e-6]
            )
            payload["top_nodes"] = (
                sorted({int(n) for n in top})
                if top is not None
                else [idx for idx, y in enumerate(ys) if y >= y_max - 1e-6]
            )
            payload["applied_strain"] = round(float(raw_candidate.get("applied_strain", 0.01)), 9)
            payload["load_angle_deg"] = round(float(raw_candidate.get("load_angle_deg", 0.0)), 9)
        else:
            payload["fixed_dofs"] = sorted({int(d) for d in raw_candidate.get("fixed_dofs", [])})
            payload["loads"] = sorted(
                [
                    [
                        int(ld[0]),
                        round(float(ld[1]), 9),
                        round(float(ld[2]), 9),
                        round(float(ld[3]), 9) if len(ld) > 3 else 0.0,
                    ]
                    for ld in raw_candidate.get("loads", [])
                ],
                key=lambda x: x[0],
            )

        xs = [p[0] for p in nodes]
        ys = [p[1] for p in nodes]
        lengths = [
            math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1])
            for i, j in ligaments
        ]
        total_len = sum(lengths)
        span_x = float(max(xs) - min(xs)) if xs else 0.0
        span_y = float(max(ys) - min(ys)) if ys else 0.0
        domain_area = max(box_size * (span_y if span_y > 1e-9 else box_size), 1e-15)
        rel_density = sum(L * t for L, t in zip(lengths, thicknesses)) / domain_area
        min_t = min(thicknesses) if thicknesses else 0.0
        max_t = max(thicknesses) if thicknesses else 0.0

        descriptors = {
            "n_nodes": float(len(nodes)),
            "n_ligaments": float(len(ligaments)),
            "relative_density": float(rel_density),
            "min_thickness": float(min_t),
            "max_thickness": float(max_t),
            "thickness_ratio": float(max_t / max(min_t, 1e-15)),
            "total_length": float(total_len),
            "box_size": float(box_size),
            "span_x": float(span_x),
            "span_y": float(span_y),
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
        nodes = p["nodes"]
        ligaments = p["ligaments"]
        thicknesses = p["thicknesses"]

        seen_edges: set[tuple[int, int]] = set()
        for e, (i, j) in enumerate(ligaments):
            if i == j or (i, j) in seen_edges:
                faults.append(
                    Fault(
                        code=SR_F01_DISCONNECTED_OR_MECHANISM,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Duplicate or self-loop ligament at index {e}: ({i}, {j}).",
                    )
                )
            seen_edges.add((i, j))
            L = math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1])
            if L <= 1e-9:
                faults.append(
                    Fault(
                        code=SR_F01_DISCONNECTED_OR_MECHANISM,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Zero-length ligament at index {e}.",
                    )
                )
            if thicknesses[e] <= 0.0:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Non-positive ligament thickness at index {e}: {thicknesses[e]}.",
                    )
                )

        crossing = _has_crossing_ligaments(nodes, ligaments)
        if crossing is not None:
            faults.append(
                Fault(
                    code=SR_F02_OVERLAPPING_OR_CROSSING_LIGAMENTS,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Non-conformal crossing ligaments detected at indices {crossing}.",
                )
            )

        if not _is_connected_network(p):
            faults.append(
                Fault(
                    code=SR_F01_DISCONNECTED_OR_MECHANISM,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message="Network has floating/disconnected nodes not tied to supports.",
                )
            )

        c = spec.constraints
        if "max_relative_density" in c and candidate.descriptors["relative_density"] > float(
            c["max_relative_density"]["value"]
        ) * (1.0 + 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Relative density {candidate.descriptors['relative_density']:.6g} exceeds "
                        f"hard cap {c['max_relative_density']['value']}."
                    ),
                )
            )
        if "min_thickness" in c and candidate.descriptors["min_thickness"] < float(
            c["min_thickness"]["value"]
        ) * (1.0 - 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Minimum ligament thickness {candidate.descriptors['min_thickness']:.6g} "
                        f"below hard limit {c['min_thickness']['value']}."
                    ),
                )
            )
        if "max_thickness" in c and candidate.descriptors["max_thickness"] > float(
            c["max_thickness"]["value"]
        ) * (1.0 + 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Maximum ligament thickness {candidate.descriptors['max_thickness']:.6g} "
                        f"exceeds hard limit {c['max_thickness']['value']}."
                    ),
                )
            )
        if "max_box_size" in c and candidate.descriptors["box_size"] > float(
            c["max_box_size"]["value"]
        ) * (1.0 + 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Box size {candidate.descriptors['box_size']:.6g} exceeds "
                        f"hard limit {c['max_box_size']['value']}."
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

        # (a) Exact analytical uniform 4x4 square-grid effective & specific axial stiffness
        if rng is not None:
            t_sq = float(rng.uniform(0.02, 0.055))
            sq = build_uniform_square_grid(nx=4, ny=4, thickness=t_sq, box_size=1.0)
            exact_spec = 5.0 / 10.0  # (nx + 1) / (nx + ny + 2) = 0.5 exactly
            exact_eff = 5.0 * float(sq["thicknesses"][0])  # (nx + 1) * t / W
        else:
            sq = build_uniform_square_grid(nx=4, ny=4, target_relative_density=0.25, box_size=1.0)
            exact_spec = 5.0 / 10.0  # (nx + 1) / (nx + ny + 2) = 0.5 exactly
            exact_eff = 0.125  # (nx + 1) * t / W = 5 * 0.025 = 0.125
        out_sq = tool_callable(sq, {})
        got_spec = float(out_sq["specific_stiffness"])
        got_eff = float(out_sq["effective_modulus"])
        rel_err_sq = max(
            abs(got_spec - exact_spec) / exact_spec,
            abs(got_eff - exact_eff) / exact_eff,
        )
        ok_sq = rel_err_sq <= 1e-4
        checks["analytical_square_grid_stiffness"] = {
            "passed": ok_sq,
            "exact_spec": exact_spec,
            "got_spec": got_spec,
            "exact_eff": exact_eff,
            "got_eff": got_eff,
            "rel_error": rel_err_sq,
        }
        if not ok_sq:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed analytical square-grid stiffness limit: rel_err={rel_err_sq:.3e}",
                    evidence=checks["analytical_square_grid_stiffness"],
                )
            )

        # (b) Betti's Reciprocity Theorem on an asymmetric 2D frame (general BC mode)
        asym_thicknesses = (
            rng.uniform(0.02, 0.055, size=5).tolist()
            if rng is not None
            else [0.06, 0.045, 0.035, 0.025, 0.03]
        )
        asym_base = {
            "nodes": [[0.0, 0.0], [1.0, 0.0], [0.2, 0.85], [0.95, 1.05]],
            "ligaments": [[0, 2], [1, 3], [2, 3], [0, 3], [1, 2]],
            "thicknesses": asym_thicknesses,
            "box_size": 1.0,
            "depth": 1.0,
            "youngs_modulus": 2.0,
            "poisson_ratio": 0.35,
            "density": 1.0,
            "bc_mode": "general",
            "fixed_dofs": [0, 1, 2, 3, 4, 5],
        }
        if rng is not None:
            f1x = float(rng.uniform(0.7, 2.0))
            f1y = -float(rng.uniform(0.4, 1.5))
            f2x = -float(rng.uniform(0.4, 1.5))
            f2y = float(rng.uniform(0.7, 2.0))
        else:
            f1x, f1y, f2x, f2y = 1.3, -0.7, -0.6, 1.1
        loads_1 = [[2, f1x, f1y, 0.0]]
        loads_2 = [[3, f2x, f2y, 0.0]]
        out_b1 = tool_callable({**asym_base, "loads": loads_1}, {})
        out_b2 = tool_callable({**asym_base, "loads": loads_2}, {})
        if "displacements" in out_b1 and "displacements" in out_b2:
            u1 = np.asarray(out_b1["displacements"], dtype=np.float64)
            u2 = np.asarray(out_b2["displacements"], dtype=np.float64)
            w12 = f1x * float(u2[6]) + f1y * float(u2[7])
            w21 = f2x * float(u1[9]) + f2y * float(u1[10])
            rel_err_betti = abs(w12 - w21) / max(abs(w12), abs(w21), 1e-12)
        else:
            # Fallback linearity / parallelogram check via scalar compliance
            out_sum = tool_callable({**asym_base, "loads": loads_1 + loads_2}, {})
            loads_diff = [loads_1[0], [3, -f2x, -f2y, 0.0]]
            out_diff = tool_callable({**asym_base, "loads": loads_diff}, {})
            lhs = float(out_sum["compliance"]) + float(out_diff["compliance"])
            rhs = 2.0 * (float(out_b1["compliance"]) + float(out_b2["compliance"]))
            rel_err_betti = abs(lhs - rhs) / max(abs(rhs), 1e-12)
        ok_betti = rel_err_betti <= 1e-5
        checks["betti_reciprocity"] = {
            "passed": ok_betti,
            "rel_error": rel_err_betti,
        }
        if not ok_betti:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed Betti reciprocity check: rel_err={rel_err_betti:.3e}",
                    evidence=checks["betti_reciprocity"],
                )
            )

        # (c) SPD stiffness check (strictly positive compliance / strain energy)
        c1 = float(out_b1["compliance"])
        c2 = float(out_b2["compliance"])
        ok_spd = c1 > 0.0 and c2 > 0.0 and got_spec > 0.0
        checks["spd_positive_energy"] = {
            "passed": ok_spd,
            "compliance_1": c1,
            "compliance_2": c2,
            "specific_stiffness": got_spec,
        }
        if not ok_spd:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message="Failed SPD positive strain-energy check.",
                    evidence=checks["spd_positive_energy"],
                )
            )

        # (d) Rigid-body 2D rotation invariance
        theta_deg = float(rng.uniform(15.0, 75.0)) if rng is not None else 37.0
        theta = math.radians(theta_deg)
        ct, st = math.cos(theta), math.sin(theta)
        rot_case = {
            **asym_base,
            "nodes": [[ct * x - st * y, st * x + ct * y] for x, y in asym_base["nodes"]],
            "loads": [[n, ct * fx - st * fy, st * fx + ct * fy, mz] for n, fx, fy, mz in loads_1],
        }
        out_rot = tool_callable(rot_case, {})
        c_rot = float(out_rot["compliance"])
        rel_err_rot = abs(c_rot - c1) / max(abs(c1), 1e-12)
        ok_rot = rel_err_rot <= 1e-4
        checks["rotation_invariance"] = {
            "passed": ok_rot,
            "base_compliance": c1,
            "rot_compliance": c_rot,
            "rel_error": rel_err_rot,
        }
        if not ok_rot:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed 2D rotation invariance: rel_err={rel_err_rot:.3e}",
                    evidence=checks["rotation_invariance"],
                )
            )

        # (e) Dimensional scale invariance (scale coords, thicknesses, box_size by alpha)
        alpha = float(rng.uniform(1.3, 2.0)) if rng is not None else 2.5
        sr_seed = int(rng.integers(1, 100_000)) if rng is not None else 77
        sr_small = generate_scale_rich_network(
            n_cuts=8, lambda_0=0.05, alpha=0.4, target_relative_density=0.25, seed=sr_seed
        )
        if rng is not None:
            sr_small = {
                **sr_small,
                "thicknesses": rng.uniform(0.02, 0.055, size=len(sr_small["ligaments"])).tolist(),
            }
        out_base_sr = tool_callable(sr_small, {})
        sr_scaled = {
            **sr_small,
            "nodes": [[x * alpha, y * alpha] for x, y in sr_small["nodes"]],
            "thicknesses": [t * alpha for t in sr_small["thicknesses"]],
            "box_size": float(sr_small["box_size"]) * alpha,
        }
        out_scaled_sr = tool_callable(sr_scaled, {})
        s_base = float(out_base_sr["specific_stiffness"])
        s_scaled = float(out_scaled_sr["specific_stiffness"])
        rel_err_scale = abs(s_scaled - s_base) / max(abs(s_base), 1e-12)
        ok_scale = rel_err_scale <= 1e-4
        checks["dimensional_scale_invariance"] = {
            "passed": ok_scale,
            "base": s_base,
            "scaled": s_scaled,
            "rel_error": rel_err_scale,
        }
        if not ok_scale:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed dimensional scale invariance: rel_err={rel_err_scale:.3e}",
                    evidence=checks["dimensional_scale_invariance"],
                )
            )

        # (f) Finite-difference adjoint sensitivity check for DIFFERENTIABLE_SOLVER
        if tool_kind == ToolKind.DIFFERENTIABLE_SOLVER:
            if tool_grad_callable is None:
                checks["adjoint_sensitivity_fd"] = {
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
                g_tool = np.asarray(tool_grad_callable(sr_small, {}), dtype=np.float64)
                eps = 1e-6
                g_fd = np.zeros_like(g_tool)
                t0_vec = list(sr_small["thicknesses"])
                for idx in range(len(t0_vec)):
                    tp = list(t0_vec)
                    tm = list(t0_vec)
                    tp[idx] += eps
                    tm[idx] -= eps
                    sp_val = float(tool_callable({**sr_small, "thicknesses": tp}, {})["specific_stiffness"])
                    sm_val = float(tool_callable({**sr_small, "thicknesses": tm}, {})["specific_stiffness"])
                    g_fd[idx] = (sp_val - sm_val) / (2.0 * eps)

                grad_rel_err = float(
                    np.linalg.norm(g_tool - g_fd) / max(float(np.linalg.norm(g_fd)), 1e-12)
                )
                ok_grad = grad_rel_err <= 1e-3
                checks["adjoint_sensitivity_fd"] = {
                    "passed": ok_grad,
                    "rel_error": grad_rel_err,
                }
                if not ok_grad:
                    faults.append(
                        Fault(
                            code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                            stage="tier0",
                            exactness=Exactness.EXACT,
                            consequence=Consequence.WRONG_SIZE,
                            message=f"Adjoint sensitivity failed FD check: rel_err={grad_rel_err:.3e}",
                            evidence=checks["adjoint_sensitivity_fd"],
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

        try:
            n_dmg = 5 if fidelity_tier == "high_fidelity" else 3
            sol = solve_scale_rich_network(
                payload,
                compute_damage_resilience=True,
                n_damage_knockouts=n_dmg,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            post_faults.append(
                Fault(
                    code=SR_F03_EQUILIBRIUM_OR_SPD_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Reference network oracle failed: {exc}",
                )
            )
            return OracleEvaluation(
                candidate_digest=candidate.candidate_digest,
                spec_digest=spec.spec_digest,
                fidelity_tier=fidelity_tier,
                metrics={
                    "specific_stiffness": 0.0,
                    "effective_modulus": 0.0,
                    "stress_delocalization_index": 0.0,
                    "stress_concentration_factor": 1e9,
                    "smooth_p_norm_stress": 1e9,
                    "damage_resilience_ratio": 0.0,
                    "relative_density": candidate.descriptors["relative_density"],
                    "equilibrium_residual": 1.0,
                },
                evidence_source=EvidenceSource.REFERENCE_ORACLE,
                postflight_faults=tuple(post_faults),
                cost=CostVector(oracle_calls=1, compute_sec=elapsed, wall_sec=elapsed),
            )

        if sol.equilibrium_residual > 1e-8:
            post_faults.append(
                Fault(
                    code=SR_F03_EQUILIBRIUM_OR_SPD_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Static equilibrium residual {sol.equilibrium_residual:.3e} > 1e-8.",
                )
            )
        if not sol.spd_ok:
            post_faults.append(
                Fault(
                    code=SR_F03_EQUILIBRIUM_OR_SPD_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Stiffness matrix failed SPD check (k_min_diag={sol.k_min_diag:.3e}).",
                )
            )

        elapsed = time.perf_counter() - t0
        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=fidelity_tier,
            metrics={
                "specific_stiffness": sol.specific_stiffness,
                "effective_modulus": sol.effective_modulus,
                "stress_delocalization_index": sol.stress_delocalization_index,
                "stress_concentration_factor": sol.stress_concentration_factor,
                "smooth_p_norm_stress": sol.smooth_p_norm_stress,
                "damage_resilience_ratio": sol.damage_resilience_ratio,
                "relative_density": sol.relative_density,
                "strain_energy": sol.strain_energy,
                "equilibrium_residual": sol.equilibrium_residual,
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
        """Sample interior & boundary Scale-Rich network variants within validity_envelope."""
        rng = np.random.default_rng(seed)
        min_t_lo = float(validity_envelope.get("min_thickness", [0.005, 0.09])[0])
        max_t_hi = float(validity_envelope.get("max_thickness", [0.005, 0.09])[1])
        template = spec.objectives.get("template_topology")
        if template is None:
            template = generate_scale_rich_network(
                n_cuts=18, lambda_0=0.045, alpha=0.5, target_relative_density=0.25, seed=2026
            )

        n_lig = len(template["ligaments"])
        out: list[CanonicalCandidate] = []
        for k in range(n_points):
            if k == 0:
                # Boundary low uniform
                t = np.full(n_lig, min_t_lo * 1.15, dtype=np.float64)
            elif k == 1:
                # Boundary high power-law
                births = np.asarray(template.get("birth_orders", [1] * n_lig), dtype=np.float64)
                t = np.clip(max_t_hi * 0.90 * (births ** -0.6), min_t_lo * 1.05, max_t_hi * 0.95)
            else:
                alpha_k = float(rng.uniform(0.1, 0.9))
                births = np.asarray(template.get("birth_orders", [1] * n_lig), dtype=np.float64)
                scale_k = float(rng.uniform(min_t_lo * 2.0, max_t_hi * 0.90))
                noise = rng.uniform(0.85, 1.15, size=n_lig)
                t = np.clip(scale_k * (births ** -alpha_k) * noise, min_t_lo * 1.05, max_t_hi * 0.95)
            raw = {**template, "thicknesses": t.tolist()}
            out.append(self.canonicalize(raw, spec))
        return out

    def required_envelope_keys(self) -> tuple[str, ...]:
        return ("min_thickness", "max_thickness")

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
        primary = spec.objectives.get("primary", {}).get("name", "specific_stiffness")
        ref_v = float(reference_output[primary])
        tool_v = float(tool_output[primary])
        denom = max(abs(ref_v), 1e-12)
        signed = (tool_v - ref_v) / denom
        return abs(signed), signed

    # ---- 4. Deterministic Perturbation / Robustness Operator (incl. L5 Ligament Knockout) ----
    def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
        """Generate deterministic perturbed variants:
          1. -5% uniform ligament thickness erosion
          2. +5 deg off-axis load tilt
          3. -5 deg off-axis load tilt
          4. L5 non-local structural damage: deterministic highest-stress ligament knockout
        """
        p = candidate.canonical_payload
        rob = spec.robustness_spec
        erosion_frac = float(rob.get("thickness_erosion_frac", 0.05))
        load_tilt_deg = float(rob.get("load_tilt_deg", 5.0))

        variants: list[dict[str, Any]] = []

        # Variant 1: Uniform manufacturing thickness erosion (-5%)
        variants.append(
            {
                **p,
                "thicknesses": [t * (1.0 - erosion_frac) for t in p["thicknesses"]],
            }
        )

        # Variants 2 & 3: Off-axis load tilt (+5 deg / -5 deg)
        bc_mode = p.get("bc_mode", "uniaxial_compression")
        if bc_mode == "uniaxial_compression":
            base_angle = float(p.get("load_angle_deg", 0.0))
            for sign in (+1.0, -1.0):
                variants.append({**p, "load_angle_deg": base_angle + sign * load_tilt_deg})
        else:
            for sign in (+1.0, -1.0):
                rad = math.radians(sign * load_tilt_deg)
                ct, st = math.cos(rad), math.sin(rad)
                tilted = [
                    [n, ct * fx - st * fy, st * fx + ct * fy, mz]
                    for n, fx, fy, mz in p.get("loads", [])
                ]
                variants.append({**p, "loads": tilted})

        # Variant 4: L5 non-local structural damage — deterministic highest-stress ligament knockout
        if len(p["ligaments"]) > 4:
            try:
                sol = solve_scale_rich_network(p, compute_damage_resilience=False)
                crit_idx = int(sol.critical_ligament_idx)
                ligs_d = [lig for idx, lig in enumerate(p["ligaments"]) if idx != crit_idx]
                thick_d = [t for idx, t in enumerate(p["thicknesses"]) if idx != crit_idx]
                births_d = [b for idx, b in enumerate(p["birth_orders"]) if idx != crit_idx]
                # Prune any node that became isolated (degree 0) after ligament removal
                deg = [0] * len(p["nodes"])
                for u, v in ligs_d:
                    deg[u] += 1
                    deg[v] += 1
                active = [i for i, d in enumerate(deg) if d > 0]
                remap = {old: new for new, old in enumerate(active)}
                nodes_d = [p["nodes"][i] for i in active]
                ligs_remap = [[remap[u], remap[v]] for u, v in ligs_d]
                v_dmg: dict[str, Any] = {
                    **p,
                    "nodes": nodes_d,
                    "ligaments": ligs_remap,
                    "thicknesses": thick_d,
                    "birth_orders": births_d,
                }
                if bc_mode == "uniaxial_compression":
                    v_dmg["bottom_nodes"] = [remap[n] for n in p["bottom_nodes"] if n in remap]
                    v_dmg["top_nodes"] = [remap[n] for n in p["top_nodes"] if n in remap]
                variants.append(v_dmg)
            except Exception:
                pass

        return [self.canonicalize(v, spec) for v in variants]
