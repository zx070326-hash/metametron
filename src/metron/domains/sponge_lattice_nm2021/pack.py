"""SpongeLatticeNM2021Pack: Pilot DomainPack #2 grounded in Fernandes et al., Nature Materials 2021.

Paper: "Mechanically robust lattices inspired by deep-sea glass sponges"
       Fernandes, Aizenberg, Weaver & Bertoldi, Nature Materials 20, 237-241 (2021)
       DOI: 10.1038/s41563-020-0798-1

Implements the exact 5-method DomainPack SPI:
1. Canonicalizer & EXACT Hard Feasibility Checker (connectivity, volume/mass cap,
   min/max strut width, bounding box, no degenerate/duplicate struts)
2. Independent Tier 0 Axiom Suite (analytical pinned-pinned & clamped-clamped Euler
   column critical loads, 2D rotation invariance, dimensional scale invariance,
   positive-definite axial stiffness, and finite-difference buckling sensitivity check)
3. Frozen Zone C Reference Oracle (2D Euler-Bernoulli frame-beam linear buckling)
4. Deterministic Perturbation Operator (thickness erosion, eigenmode imperfection,
   seeded nodal imperfection, and oblique load-tilt +/-Delta_theta)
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
from metron.domains.sponge_lattice_nm2021.buckling_reference import solve_buckling_2d
from metron.domains.sponge_lattice_nm2021.geometry import build_paper_design

# Domain-specific Zone C fault codes
SPONGE_F01_DISCONNECTED_OR_MECHANISM = "SPONGE_F01_DISCONNECTED_OR_MECHANISM"
SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL = "SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL"


def _is_connected_frame(payload: dict[str, Any]) -> bool:
    nodes = payload["nodes"]
    struts = payload["struts"]
    n_nodes = len(nodes)
    if n_nodes == 0 or len(struts) == 0:
        return False

    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for i, j in struts:
        if i < 0 or j < 0 or i >= n_nodes or j >= n_nodes:
            return False
        adj[i].append(j)
        adj[j].append(i)

    bc_mode = payload.get("bc_mode", "rigid_platen")
    if bc_mode == "rigid_platen":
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

    active_nodes = {int(n) for i, j in struts for n in (i, j)}
    if bc_mode == "rigid_platen":
        active_nodes |= {int(n) for n in payload.get("top_nodes", [])}
    else:
        active_nodes |= {int(ld[0]) for ld in payload.get("loads", [])}
    return active_nodes.issubset(visited)


class SpongeLatticeNM2021Pack(DomainPack):
    PACK_ID = "sponge_lattice_nm2021"

    @property
    def pack_id(self) -> str:
        return self.PACK_ID

    def zone_c_files(self) -> list[Path]:
        here = Path(__file__).resolve().parent
        return [
            here / "geometry.py",
            here / "buckling_reference.py",
            here / "pack.py",
        ]

    def initial_skills_dir(self) -> Path | None:
        return Path(__file__).resolve().parent / "skills"

    # ---- 1. Canonicalizer & EXACT Hard Feasibility Checker ----
    def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
        nodes = [[round(float(x), 9), round(float(y), 9)] for x, y in raw_candidate["nodes"]]
        struts_raw = raw_candidate["struts"]
        widths_raw = [float(w) for w in raw_candidate["widths"]]
        roles_raw = raw_candidate.get("roles")
        if len(struts_raw) != len(widths_raw):
            raise ValueError("len(struts) must equal len(widths).")
        if roles_raw is not None and len(roles_raw) != len(struts_raw):
            raise ValueError("len(roles) must equal len(struts) when provided.")

        paired = []
        for idx, ((i, j), w) in enumerate(zip(struts_raw, widths_raw)):
            u, v = (int(i), int(j)) if int(i) <= int(j) else (int(j), int(i))
            role = str(roles_raw[idx]) if roles_raw is not None else "strut"
            paired.append(((u, v), round(w, 12), role))
        paired.sort(key=lambda item: item[0])

        struts = [[u, v] for (u, v), _, _ in paired]
        widths = [w for _, w, _ in paired]
        roles = [r for _, _, r in paired]

        bc_mode = str(raw_candidate.get("bc_mode", "rigid_platen"))
        depth = round(float(raw_candidate.get("depth", 10.0)), 9)
        E = float(raw_candidate.get("youngs_modulus", 1.0))
        density = float(raw_candidate.get("density", 1.0))
        n_subdiv = int(raw_candidate.get("n_subdiv", 2))

        payload: dict[str, Any] = {
            "nodes": nodes,
            "struts": struts,
            "widths": widths,
            "roles": roles,
            "depth": depth,
            "youngs_modulus": E,
            "density": density,
            "bc_mode": bc_mode,
            "n_subdiv": n_subdiv,
        }
        if "design_name" in raw_candidate:
            payload["design_name"] = str(raw_candidate["design_name"])

        if bc_mode == "rigid_platen":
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
            math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1]) for i, j in struts
        ]
        total_vol = sum(L * w * depth for L, w in zip(lengths, widths))
        min_w = min(widths) if widths else 0.0
        max_w = max(widths) if widths else 0.0
        max_slenderness = (
            max(L / max(w / math.sqrt(12.0), 1e-12) for L, w in zip(lengths, widths))
            if widths
            else 0.0
        )

        descriptors = {
            "n_nodes": float(len(nodes)),
            "n_struts": float(len(struts)),
            "total_volume": float(total_vol),
            "total_mass": float(total_vol * density),
            "min_width": float(min_w),
            "max_width": float(max_w),
            "width_ratio": float(max_w / max(min_w, 1e-15)),
            "max_slenderness": float(max_slenderness),
            "span_x": float(max(xs) - min(xs)) if xs else 0.0,
            "span_y": float(max(ys) - min(ys)) if ys else 0.0,
            "depth": float(depth),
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
        struts = p["struts"]
        widths = p["widths"]

        seen_edges: set[tuple[int, int]] = set()
        for e, (i, j) in enumerate(struts):
            if i == j or (i, j) in seen_edges:
                faults.append(
                    Fault(
                        code=SPONGE_F01_DISCONNECTED_OR_MECHANISM,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Duplicate or self-loop strut at index {e}: ({i}, {j}).",
                    )
                )
            seen_edges.add((i, j))
            L = math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1])
            if L <= 1e-9:
                faults.append(
                    Fault(
                        code=SPONGE_F01_DISCONNECTED_OR_MECHANISM,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Zero-length strut at index {e}.",
                    )
                )
            if widths[e] <= 0.0:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Non-positive strut width at index {e}: {widths[e]}.",
                    )
                )

        if not _is_connected_frame(p):
            faults.append(
                Fault(
                    code=SPONGE_F01_DISCONNECTED_OR_MECHANISM,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message="Lattice has floating/disconnected nodes not tied to supports.",
                )
            )

        c = spec.constraints
        if "max_volume" in c and candidate.descriptors["total_volume"] > float(
            c["max_volume"]["value"]
        ) * (1.0 + 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Total volume {candidate.descriptors['total_volume']:.6g} exceeds "
                        f"hard limit {c['max_volume']['value']}."
                    ),
                )
            )
        if "max_mass" in c and candidate.descriptors["total_mass"] > float(
            c["max_mass"]["value"]
        ) * (1.0 + 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Total mass {candidate.descriptors['total_mass']:.6g} exceeds "
                        f"hard limit {c['max_mass']['value']}."
                    ),
                )
            )
        if "min_width" in c and candidate.descriptors["min_width"] < float(
            c["min_width"]["value"]
        ) * (1.0 - 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Minimum strut width {candidate.descriptors['min_width']:.6g} below "
                        f"hard limit {c['min_width']['value']}."
                    ),
                )
            )
        if "max_width" in c and candidate.descriptors["max_width"] > float(
            c["max_width"]["value"]
        ) * (1.0 + 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Maximum strut width {candidate.descriptors['max_width']:.6g} exceeds "
                        f"hard limit {c['max_width']['value']}."
                    ),
                )
            )
        if "max_span_x" in c and candidate.descriptors["span_x"] > float(
            c["max_span_x"]["value"]
        ) * (1.0 + 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Span X {candidate.descriptors['span_x']:.6g} exceeds "
                        f"hard limit {c['max_span_x']['value']}."
                    ),
                )
            )
        if "max_span_y" in c and candidate.descriptors["span_y"] > float(
            c["max_span_y"]["value"]
        ) * (1.0 + 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Span Y {candidate.descriptors['span_y']:.6g} exceeds "
                        f"hard limit {c['max_span_y']['value']}."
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

        # (a) Exact analytical Euler column critical loads: P_cr = pi^2 E I / (K L)^2
        E = 2.0
        L = float(rng.uniform(3.5, 5.0)) if rng is not None else 4.0
        w = float(rng.uniform(0.08, 0.16)) if rng is not None else 0.2
        depth = 1.0
        I_val = depth * (w ** 3) / 12.0

        # (a1) Pinned-pinned column (K = 1.0): bottom pinned (ux=uy=0), top roller (ux=0, Fy=-1)
        pinned_col = {
            "nodes": [[0.0, 0.0], [0.0, L]],
            "struts": [[0, 1]],
            "widths": [w],
            "depth": depth,
            "youngs_modulus": E,
            "density": 1.0,
            "bc_mode": "general",
            "fixed_dofs": [0, 1, 3],
            "loads": [[1, 0.0, -1.0, 0.0]],
            "n_subdiv": 8,
        }
        exact_pinned = (math.pi ** 2) * E * I_val / (L ** 2)
        out_pinned = tool_callable(pinned_col, {})
        p_pinned = float(out_pinned["critical_buckling_load"])
        rel_err_pinned = abs(p_pinned - exact_pinned) / exact_pinned
        ok_pinned = rel_err_pinned <= 2e-3
        checks["analytical_euler_pinned_column"] = {
            "passed": ok_pinned,
            "exact": exact_pinned,
            "got": p_pinned,
            "rel_error": rel_err_pinned,
        }
        if not ok_pinned:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed pinned-pinned Euler column limit: rel_err={rel_err_pinned:.3e}",
                    evidence=checks["analytical_euler_pinned_column"],
                )
            )

        # (a2) Clamped-clamped column (K = 0.5): rigid platen BC
        clamped_col = {
            "nodes": [[0.0, 0.0], [0.0, L]],
            "struts": [[0, 1]],
            "widths": [w],
            "depth": depth,
            "youngs_modulus": E,
            "density": 1.0,
            "bc_mode": "rigid_platen",
            "bottom_nodes": [0],
            "top_nodes": [1],
            "applied_strain": 0.01,
            "load_angle_deg": 0.0,
            "n_subdiv": 8,
        }
        exact_clamped = 4.0 * (math.pi ** 2) * E * I_val / (L ** 2)
        out_clamped = tool_callable(clamped_col, {})
        p_clamped = float(out_clamped["critical_buckling_load"])
        rel_err_clamped = abs(p_clamped - exact_clamped) / exact_clamped
        ok_clamped = rel_err_clamped <= 2e-3
        checks["analytical_euler_clamped_column"] = {
            "passed": ok_clamped,
            "exact": exact_clamped,
            "got": p_clamped,
            "rel_error": rel_err_clamped,
        }
        if not ok_clamped:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed clamped-clamped Euler column limit: rel_err={rel_err_clamped:.3e}",
                    evidence=checks["analytical_euler_clamped_column"],
                )
            )

        # (b) Positive-definite axial stiffness check on clamped column: K_axial = E * A / L
        exact_k_ax = E * (depth * w) / L
        k_ax_got = float(out_clamped["axial_stiffness"])
        rel_err_stiff = abs(k_ax_got - exact_k_ax) / exact_k_ax
        ok_stiff = k_ax_got > 0.0 and rel_err_stiff <= 2e-3
        checks["positive_definite_axial_stiffness"] = {
            "passed": ok_stiff,
            "exact": exact_k_ax,
            "got": k_ax_got,
            "rel_error": rel_err_stiff,
        }
        if not ok_stiff:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed SPD axial stiffness check: rel_err={rel_err_stiff:.3e}",
                    evidence=checks["positive_definite_axial_stiffness"],
                )
            )

        # (c) Dimensional scale invariance: L->a*L, w->a*w, depth->a*depth => P_cr -> a^2 * P_cr
        alpha = float(rng.uniform(1.3, 2.2)) if rng is not None else 2.5
        scaled_col = {
            **clamped_col,
            "nodes": [[x * alpha, y * alpha] for x, y in clamped_col["nodes"]],
            "widths": [wi * alpha for wi in clamped_col["widths"]],
            "depth": depth * alpha,
        }
        p_scaled = float(tool_callable(scaled_col, {})["critical_buckling_load"])
        expected_scaled = p_clamped * (alpha ** 2)
        rel_err_scale = abs(p_scaled - expected_scaled) / max(abs(expected_scaled), 1e-18)
        ok_scale = rel_err_scale <= 1e-3
        checks["dimensional_scale_invariance"] = {
            "passed": ok_scale,
            "expected": expected_scaled,
            "got": p_scaled,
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

        # (d) Rigid-body 2D rotation invariance (on a cantilever column, K=2)
        cant_col = {
            "nodes": [[0.0, 0.0], [0.0, L]],
            "struts": [[0, 1]],
            "widths": [w],
            "depth": depth,
            "youngs_modulus": E,
            "density": 1.0,
            "bc_mode": "general",
            "fixed_dofs": [0, 1, 2],
            "loads": [[1, 0.0, -1.0, 0.0]],
            "n_subdiv": 4,
        }
        p_cant = float(tool_callable(cant_col, {})["critical_buckling_load"])
        theta_deg = float(rng.uniform(15.0, 75.0)) if rng is not None else 37.0
        theta = math.radians(theta_deg)
        ct, st = math.cos(theta), math.sin(theta)
        rot_col = {
            **cant_col,
            "nodes": [[ct * x - st * y, st * x + ct * y] for x, y in cant_col["nodes"]],
            "loads": [
                [n, ct * fx - st * fy, st * fx + ct * fy, mz]
                for n, fx, fy, mz in cant_col["loads"]
            ],
        }
        p_rot = float(tool_callable(rot_col, {})["critical_buckling_load"])
        rel_err_rot = abs(p_rot - p_cant) / max(abs(p_cant), 1e-18)
        ok_rot = rel_err_rot <= 1e-3
        checks["rotation_invariance"] = {
            "passed": ok_rot,
            "base": p_cant,
            "rotated": p_rot,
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

        # (e) Finite-difference buckling sensitivity check for DIFFERENTIABLE_SOLVER
        if tool_kind == ToolKind.DIFFERENTIABLE_SOLVER:
            if tool_grad_callable is None:
                checks["buckling_sensitivity_fd"] = {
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
                # Asymmetric braced 2-story frame (distinct first buckling mode)
                if rng is not None:
                    # Keep story-2 lighter than story-1 so Mode 1 stays well-separated from Mode 2
                    fd_widths = [
                        float(rng.uniform(0.11, 0.16)),
                        float(rng.uniform(0.095, 0.135)),
                        float(rng.uniform(0.085, 0.125)),
                        float(rng.uniform(0.065, 0.095)),
                        float(rng.uniform(0.080, 0.105)),
                        float(rng.uniform(0.062, 0.082)),
                        float(rng.uniform(0.075, 0.105)),
                        float(rng.uniform(0.048, 0.068)),
                    ]
                else:
                    fd_widths = [0.11, 0.09, 0.08, 0.06, 0.10, 0.085, 0.09, 0.055]
                frame = {
                    "nodes": [
                        [0.0, 0.0],
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [1.0, 1.0],
                        [0.0, 2.0],
                        [1.0, 2.0],
                    ],
                    "struts": [
                        [0, 2],
                        [1, 3],
                        [2, 3],
                        [0, 3],
                        [2, 4],
                        [3, 5],
                        [4, 5],
                        [2, 5],
                    ],
                    "widths": fd_widths,
                    "depth": 2.0,
                    "youngs_modulus": 1.0,
                    "density": 1.0,
                    "bc_mode": "rigid_platen",
                    "bottom_nodes": [0, 1],
                    "top_nodes": [4, 5],
                    "applied_strain": 0.01,
                    "load_angle_deg": 0.0,
                    "n_subdiv": 2,
                }
                g_tool = np.asarray(tool_grad_callable(frame, {}), dtype=np.float64)
                eps = 1e-6
                g_fd = np.zeros_like(g_tool)
                for idx in range(len(frame["widths"])):
                    wp = list(frame["widths"])
                    wm = list(frame["widths"])
                    wp[idx] += eps
                    wm[idx] -= eps
                    pp = float(tool_callable({**frame, "widths": wp}, {})["critical_buckling_load"])
                    pm = float(tool_callable({**frame, "widths": wm}, {})["critical_buckling_load"])
                    g_fd[idx] = (pp - pm) / (2.0 * eps)

                grad_rel_err = float(
                    np.linalg.norm(g_tool - g_fd) / max(float(np.linalg.norm(g_fd)), 1e-12)
                )
                ok_grad = grad_rel_err <= 1e-3
                checks["buckling_sensitivity_fd"] = {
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
                            message=f"Buckling sensitivity failed FD check: rel_err={grad_rel_err:.3e}",
                            evidence=checks["buckling_sensitivity_fd"],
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
        if fidelity_tier == "high_fidelity":
            payload["n_subdiv"] = max(int(payload.get("n_subdiv", 2)), 4)

        try:
            sol = solve_buckling_2d(payload, n_modes=4)
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            post_faults.append(
                Fault(
                    code=SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Reference buckling oracle failed: {exc}",
                )
            )
            return OracleEvaluation(
                candidate_digest=candidate.candidate_digest,
                spec_digest=spec.spec_digest,
                fidelity_tier=fidelity_tier,
                metrics={
                    "critical_buckling_load": 0.0,
                    "norm_critical_stress": 0.0,
                    "axial_stiffness": 0.0,
                    "norm_effective_modulus": 0.0,
                    "mode_gap_ratio": 0.0,
                    "total_volume": candidate.descriptors["total_volume"],
                    "total_mass": candidate.descriptors["total_mass"],
                },
                evidence_source=EvidenceSource.REFERENCE_ORACLE,
                postflight_faults=tuple(post_faults),
                cost=CostVector(oracle_calls=1, compute_sec=elapsed, wall_sec=elapsed),
            )

        if sol.equilibrium_residual > 1e-8:
            post_faults.append(
                Fault(
                    code=SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Static equilibrium residual {sol.equilibrium_residual:.3e} > 1e-8.",
                )
            )
        if sol.eigenpair_residual > 1e-6:
            post_faults.append(
                Fault(
                    code=SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Buckling eigenpair residual {sol.eigenpair_residual:.3e} > 1e-6.",
                )
            )

        elapsed = time.perf_counter() - t0
        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=fidelity_tier,
            metrics={
                "critical_buckling_load": sol.critical_buckling_load,
                "norm_critical_stress": sol.norm_critical_stress,
                "axial_stiffness": sol.axial_stiffness,
                "norm_effective_modulus": sol.norm_effective_modulus,
                "mode_gap_ratio": sol.mode_gap_ratio,
                "total_volume": sol.total_volume,
                "total_mass": sol.total_mass,
                "equilibrium_residual": sol.equilibrium_residual,
                "eigenpair_residual": sol.eigenpair_residual,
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
        """Sample independent interior & boundary sponge-lattice variants inside validity_envelope."""
        rng = np.random.default_rng(seed)
        min_w_lo = float(validity_envelope.get("min_width", [0.04, 0.25])[0])
        max_w_hi = float(validity_envelope.get("max_width", [0.04, 0.25])[1])
        template = spec.objectives.get("template_topology")

        if template is None:
            template = build_paper_design("A", n_cells=2, n_subdiv=2)

        roles = template.get("roles", ["strut"] * len(template["struts"]))
        out: list[CanonicalCandidate] = []
        for k in range(n_points):
            if k == 0:
                # Boundary low uniform
                widths = [min_w_lo * 1.05] * len(template["struts"])
            elif k == 1:
                # Boundary high role-structured
                widths = [
                    min(max_w_hi * 0.95, min_w_lo * 2.5)
                    if r in ("perimeter_v", "grid_v")
                    else min_w_lo * 1.1
                    for r in roles
                ]
            else:
                # Interior random role-based + per-strut variation
                w_pv = float(rng.uniform(min_w_lo * 1.05, max_w_hi * 0.95))
                w_ph = float(rng.uniform(min_w_lo * 1.05, min(max_w_hi * 0.95, min_w_lo * 2.5)))
                w_gv = float(rng.uniform(min_w_lo * 1.05, max_w_hi * 0.95))
                w_gh = float(rng.uniform(min_w_lo * 1.05, min(max_w_hi * 0.95, min_w_lo * 2.0)))
                w_dg = float(rng.uniform(min_w_lo * 1.05, min(max_w_hi * 0.95, min_w_lo * 2.0)))
                rmap = {
                    "perimeter_v": w_pv,
                    "perimeter_h": w_ph,
                    "grid_v": w_gv,
                    "grid_h": w_gh,
                    "diagonal": w_dg,
                }
                widths = [
                    float(
                        np.clip(
                            rmap.get(r, w_gv) * float(rng.uniform(0.92, 1.08)),
                            min_w_lo * 1.02,
                            max_w_hi * 0.98,
                        )
                    )
                    for r in roles
                ]
            raw = {**template, "widths": widths}
            out.append(self.canonicalize(raw, spec))
        return out

    def required_envelope_keys(self) -> tuple[str, ...]:
        return ("min_width", "max_width")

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
        primary = spec.objectives.get("primary", {}).get("name", "critical_buckling_load")
        ref_v = float(reference_output[primary])
        tool_v = float(tool_output[primary])
        denom = max(abs(ref_v), 1e-12)
        signed = (tool_v - ref_v) / denom
        return abs(signed), signed

    # ---- 4. Deterministic Perturbation / Robustness Operator ----
    def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
        """Generate deterministic perturbed variants testing manufacturing, imperfection, and tilt."""
        p = candidate.canonical_payload
        rob = spec.robustness_spec
        erosion_frac = float(rob.get("width_erosion_frac", 0.05))
        eigen_imp_amp = float(rob.get("eigenmode_imperfection_amp", 0.02))
        nodal_imp_amp = float(rob.get("nodal_imperfection_amp", 0.01))
        load_tilt_deg = float(rob.get("load_tilt_deg", 5.0))

        variants: list[dict[str, Any]] = []

        # Variant 1: Uniform manufacturing thickness erosion (-Delta_t)
        variants.append({**p, "widths": [w * (1.0 - erosion_frac) for w in p["widths"]]})

        # Determine boundary/fixed nodes that must stay anchored on platens
        bc_mode = p.get("bc_mode", "rigid_platen")
        if bc_mode == "rigid_platen":
            anchor_nodes = set(p.get("bottom_nodes", [])) | set(p.get("top_nodes", []))
        else:
            anchor_nodes = {int(d) // 3 for d in p.get("fixed_dofs", [])}

        # Variant 2: First buckling eigenmode geometric imperfection (tests mode-coalescence collapse)
        try:
            sol = solve_buckling_2d(p, n_modes=2)
            mode_xy = sol.first_mode_nodal_xy
            imp_nodes_eigen = []
            for idx, (x, y) in enumerate(p["nodes"]):
                if idx in anchor_nodes:
                    imp_nodes_eigen.append([x, y])
                else:
                    imp_nodes_eigen.append(
                        [
                            x + eigen_imp_amp * float(mode_xy[idx, 0]),
                            y + eigen_imp_amp * float(mode_xy[idx, 1]),
                        ]
                    )
            variants.append({**p, "nodes": imp_nodes_eigen})
        except Exception:
            pass

        # Variant 3: Seeded deterministic geometric nodal imperfection on free interior nodes
        rng = np.random.default_rng(20210201)
        noise = rng.uniform(-1.0, 1.0, size=(len(p["nodes"]), 2))
        imp_nodes_seed = []
        for idx, (x, y) in enumerate(p["nodes"]):
            if idx in anchor_nodes:
                imp_nodes_seed.append([x, y])
            else:
                imp_nodes_seed.append(
                    [x + nodal_imp_amp * float(noise[idx, 0]), y + nodal_imp_amp * float(noise[idx, 1])]
                )
        variants.append({**p, "nodes": imp_nodes_seed})

        # Variants 4 & 5: Oblique load-tilt (+Delta_theta / -Delta_theta)
        if bc_mode == "rigid_platen":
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

        return [self.canonicalize(v, spec) for v in variants]
