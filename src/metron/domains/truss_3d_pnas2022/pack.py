"""Truss3DPNAS2022Pack: Pilot DomainPack #3 implementing the 5-method Metron Core SPI.

Grounded in Bastek, Kumar, Telgen, Glaesener & Kochmann, PNAS 119(1), e2111505119 (2022):
"Inverting the structure-property map of truss metamaterials by deep learning".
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
from metron.domains.truss_3d_pnas2022.homogenization_reference import (
    hashin_shtrikman_bulk_upper_bound,
    homogenize_truss_3d,
)
from metron.domains.truss_3d_pnas2022.topologies import (
    make_octet,
    make_sc_bcc_octet_compound,
    make_simple_cubic,
    voigt21_to_matrix6,
)

# Domain-specific Zone C fault codes
TRUSS3D_F01_PERIODIC_CONNECTIVITY_FAIL = "TRUSS3D_F01_PERIODIC_CONNECTIVITY_FAIL"
TRUSS3D_F02_STIFFNESS_SPD_OR_SYMMETRY_FAIL = "TRUSS3D_F02_STIFFNESS_SPD_OR_SYMMETRY_FAIL"
TRUSS3D_F03_HS_BOUND_VIOLATION = "TRUSS3D_F03_HS_BOUND_VIOLATION"


def _canonicalize_strut(i: int, j: int, sx: int, sy: int, sz: int) -> tuple[int, int, int, int, int]:
    """Normalize undirected periodic strut (i, j, s) so (i < j) or (i == j and first nonzero s > 0)."""
    if i > j:
        return (j, i, -sx, -sy, -sz)
    if i == j:
        for comp in (sx, sy, sz):
            if comp < 0:
                return (i, j, -sx, -sy, -sz)
            if comp > 0:
                break
    return (i, j, sx, sy, sz)


def _check_3d_periodic_connectivity(n_nodes: int, struts: list[list[int]]) -> tuple[bool, int]:
    """Verify the periodic quotient graph is connected AND its cycle space spans all 3 lattice axes.

    Returns (is_connected_3d, periodic_rank).
    """
    if n_nodes <= 0 or not struts:
        return False, 0

    adj: list[list[tuple[int, tuple[int, int, int]]]] = [[] for _ in range(n_nodes)]
    for i, j, sx, sy, sz in struts:
        adj[i].append((j, (sx, sy, sz)))
        adj[j].append((i, (-sx, -sy, -sz)))

    visited: dict[int, tuple[int, int, int]] = {0: (0, 0, 0)}
    q: deque[int] = deque([0])
    cycle_shifts: list[list[int]] = []

    while q:
        u = q.popleft()
        pu = visited[u]
        for v, s in adj[u]:
            cand_pos = (pu[0] + s[0], pu[1] + s[1], pu[2] + s[2])
            if v not in visited:
                visited[v] = cand_pos
                q.append(v)
            else:
                pv = visited[v]
                diff = [cand_pos[0] - pv[0], cand_pos[1] - pv[1], cand_pos[2] - pv[2]]
                if any(d != 0 for d in diff):
                    cycle_shifts.append(diff)

    if len(visited) != n_nodes:
        return False, 0
    if not cycle_shifts:
        return False, 0

    rank = int(np.linalg.matrix_rank(np.asarray(cycle_shifts, dtype=np.float64)))
    return (rank == 3), rank


class Truss3DPNAS2022Pack(DomainPack):
    PACK_ID = "truss_3d_pnas2022"

    @property
    def pack_id(self) -> str:
        return self.PACK_ID

    def zone_c_files(self) -> list[Path]:
        here = Path(__file__).resolve().parent
        return [
            here / "topologies.py",
            here / "homogenization_reference.py",
            here / "pack.py",
        ]

    def initial_skills_dir(self) -> Path | None:
        return Path(__file__).resolve().parent / "skills"

    # ---- 1. Canonicalizer & Hard Feasibility Checker ----
    def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
        cell = [
            [round(float(v), 9) for v in row]
            for row in raw_candidate["cell_vectors"]
        ]
        nodes = [
            [round(float(v), 9) for v in pt]
            for pt in raw_candidate["nodes"]
        ]
        struts_raw = raw_candidate["struts"]
        radii_raw = [float(r) for r in raw_candidate["radii"]]
        if len(struts_raw) != len(radii_raw):
            raise ValueError("len(struts) must equal len(radii).")

        paired = []
        for st, r in zip(struts_raw, radii_raw):
            key = _canonicalize_strut(int(st[0]), int(st[1]), int(st[2]), int(st[3]), int(st[4]))
            paired.append((key, round(float(r), 12)))
        paired.sort(key=lambda item: item[0])

        struts = [list(k) for k, _ in paired]
        radii = [r for _, r in paired]

        payload = {
            "topology_class": str(raw_candidate.get("topology_class", "custom")),
            "cell_vectors": cell,
            "nodes": nodes,
            "struts": struts,
            "radii": radii,
            "E_s": round(float(raw_candidate.get("E_s", 114.0)), 9),
            "nu_s": round(float(raw_candidate.get("nu_s", 0.3)), 9),
        }

        cell_arr = np.asarray(cell, dtype=np.float64)
        nodes_arr = np.asarray(nodes, dtype=np.float64)
        cell_vol = abs(float(np.linalg.det(cell_arr)))

        lengths: list[float] = []
        solid_vol = 0.0
        for (i, j, sx, sy, sz), r in zip(struts, radii):
            if 0 <= i < len(nodes) and 0 <= j < len(nodes):
                d_vec = nodes_arr[j] + sx * cell_arr[0] + sy * cell_arr[1] + sz * cell_arr[2] - nodes_arr[i]
                L = float(np.linalg.norm(d_vec))
            else:
                L = 0.0
            lengths.append(L)
            if r > 0.0 and L > 0.0:
                solid_vol += math.pi * r * r * L

        rel_density = solid_vol / max(cell_vol, 1e-15)
        min_r = min(radii) if radii else 0.0
        max_r = max(radii) if radii else 0.0
        min_L = min(lengths) if lengths else 0.0
        max_slenderness = (
            max(L / max(r, 1e-12) for L, r in zip(lengths, radii))
            if radii
            else 0.0
        )

        descriptors = {
            "n_nodes": float(len(nodes)),
            "n_struts": float(len(struts)),
            "cell_volume": float(cell_vol),
            "relative_density": float(rel_density),
            "min_radius": float(min_r),
            "max_radius": float(max_r),
            "radius_ratio": float(max_r / max(min_r, 1e-15)),
            "max_slenderness": float(max_slenderness),
            "min_strut_length": float(min_L),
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
        d = candidate.descriptors
        faults: list[Fault] = []

        cell_arr = np.asarray(p["cell_vectors"], dtype=np.float64)
        nodes_arr = np.asarray(p["nodes"], dtype=np.float64)
        struts = p["struts"]
        radii = p["radii"]
        n_nodes = len(nodes_arr)

        if d["cell_volume"] <= 1e-12:
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Degenerate unit cell volume: {d['cell_volume']:.3e}.",
                )
            )

        seen_struts: set[tuple[int, int, int, int, int]] = set()
        for idx, (st, r) in enumerate(zip(struts, radii)):
            i, j, sx, sy, sz = int(st[0]), int(st[1]), int(st[2]), int(st[3]), int(st[4])
            key = (i, j, sx, sy, sz)
            if not (0 <= i < n_nodes and 0 <= j < n_nodes):
                faults.append(
                    Fault(
                        code=TRUSS3D_F01_PERIODIC_CONNECTIVITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Strut {idx} references out-of-range node ({i}, {j}).",
                    )
                )
                continue
            if key in seen_struts:
                faults.append(
                    Fault(
                        code=TRUSS3D_F01_PERIODIC_CONNECTIVITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Duplicate periodic strut at index {idx}: {key}.",
                    )
                )
            seen_struts.add(key)

            d_vec = nodes_arr[j] + sx * cell_arr[0] + sy * cell_arr[1] + sz * cell_arr[2] - nodes_arr[i]
            L = float(np.linalg.norm(d_vec))
            if L <= 1e-9:
                faults.append(
                    Fault(
                        code=TRUSS3D_F01_PERIODIC_CONNECTIVITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Zero-length strut at index {idx}.",
                    )
                )
            if r <= 0.0:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Non-positive strut radius at index {idx}: {r}.",
                    )
                )

        connected_3d, rank = _check_3d_periodic_connectivity(n_nodes, struts)
        if not connected_3d:
            faults.append(
                Fault(
                    code=TRUSS3D_F01_PERIODIC_CONNECTIVITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Unit cell fails 3D periodic connectivity (periodic span rank={rank} < 3).",
                )
            )

        c = spec.constraints
        if "max_relative_density" in c:
            lim = float(c["max_relative_density"]["value"])
            if d["relative_density"] > lim * (1.0 + 1e-9):
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Relative density {d['relative_density']:.6g} exceeds cap {lim:.6g}.",
                    )
                )
        if "min_relative_density" in c:
            lim = float(c["min_relative_density"]["value"])
            if d["relative_density"] < lim * (1.0 - 1e-9):
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Relative density {d['relative_density']:.6g} below floor {lim:.6g}.",
                    )
                )
        if "min_radius" in c:
            lim = float(c["min_radius"]["value"])
            if d["min_radius"] < lim * (1.0 - 1e-9):
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Min strut radius {d['min_radius']:.6g} below limit {lim:.6g}.",
                    )
                )
        if "max_radius" in c:
            lim = float(c["max_radius"]["value"])
            if d["max_radius"] > lim * (1.0 + 1e-9):
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Max strut radius {d['max_radius']:.6g} exceeds limit {lim:.6g}.",
                    )
                )
        if "max_slenderness" in c:
            lim = float(c["max_slenderness"]["value"])
            if d["max_slenderness"] > lim * (1.0 + 1e-9):
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Max slenderness L/r {d['max_slenderness']:.6g} exceeds limit {lim:.6g}.",
                    )
                )
        if "topology_class" in c:
            req_cls = str(c["topology_class"]["value"])
            if p["topology_class"] != req_cls:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Topology class '{p['topology_class']}' != required '{req_cls}'.",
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

        def _extract_C(out: dict[str, Any]) -> np.ndarray:
            if "C_eff" in out:
                return np.asarray(out["C_eff"], dtype=np.float64).reshape(6, 6)
            if "C_voigt_21" in out:
                return voigt21_to_matrix6(out["C_voigt_21"])
            raise KeyError("Tool output must include 'C_eff' (6x6) or 'C_voigt_21' (21-list).")

        # (a) Exact analytical 3D Simple Cubic homogenization: C11 = E_s*A/L^2, C44 = 6*E_s*I/((1+Phi)*L^4)
        E_s, nu_s, L = 114.0, 0.3, 1.0
        r = float(rng.uniform(0.015, 0.032)) if rng is not None else 0.05
        sc = make_simple_cubic(radius=r, L=L, E_s=E_s, nu_s=nu_s)
        out_sc = tool_callable(sc, {})
        C_sc = _extract_C(out_sc)
        A = math.pi * r * r
        I = 0.25 * math.pi * (r ** 4)
        kappa = (6.0 * (1.0 + nu_s)) / (7.0 + 6.0 * nu_s)
        G_s = E_s / (2.0 * (1.0 + nu_s))
        phi = (12.0 * E_s * I) / (kappa * G_s * A * L * L)
        c11_exact = E_s * A / (L * L)
        c44_exact = (6.0 * E_s * I) / ((1.0 + phi) * (L ** 4))

        err_c11 = abs(float(C_sc[0, 0]) - c11_exact) / c11_exact
        err_c44 = abs(float(C_sc[3, 3]) - c44_exact) / c44_exact
        ok_sc = (err_c11 <= 1e-3) and (err_c44 <= 1e-2)
        checks["analytical_simple_cubic"] = {
            "passed": ok_sc,
            "c11_exact": c11_exact,
            "c11_got": float(C_sc[0, 0]),
            "c11_rel_error": err_c11,
            "c44_exact": c44_exact,
            "c44_got": float(C_sc[3, 3]),
            "c44_rel_error": err_c44,
        }
        if not ok_sc:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"Failed analytical 3D Simple Cubic limit: "
                        f"c11_err={err_c11:.3e}, c44_err={err_c44:.3e}"
                    ),
                    evidence=checks["analytical_simple_cubic"],
                )
            )

        # (b) Voigt symmetry (C == C^T) & strict SPD check on Octet truss
        r_oct = float(rng.uniform(0.015, 0.032)) if rng is not None else 0.025
        octet = make_octet(radius=r_oct, L=1.0, E_s=E_s, nu_s=nu_s)
        out_oct = tool_callable(octet, {})
        C_oct = _extract_C(out_oct)
        sym_err = float(
            np.linalg.norm(C_oct - C_oct.T, ord="fro") / max(float(np.linalg.norm(C_oct, ord="fro")), 1e-12)
        )
        C_oct_sym = 0.5 * (C_oct + C_oct.T)
        min_eig = float(np.linalg.eigvalsh(C_oct_sym)[0])
        ok_spd = (sym_err <= 1e-6) and (min_eig > 0.0)
        checks["voigt_symmetry_and_spd"] = {
            "passed": ok_spd,
            "symmetry_error": sym_err,
            "min_eig_C": min_eig,
        }
        if not ok_spd:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed Voigt symmetry or SPD check: sym_err={sym_err:.3e}, min_eig={min_eig:.3e}",
                    evidence=checks["voigt_symmetry_and_spd"],
                )
            )

        # (c) Hashin-Shtrikman bulk upper bound compliance on Octet truss
        rho_oct = 24.0 * math.pi * (r_oct ** 2) * (1.0 / math.sqrt(2.0))
        K_V = float(np.sum(C_oct_sym[0:3, 0:3]) / 9.0)
        K_HS = hashin_shtrikman_bulk_upper_bound(E_s, nu_s, rho_oct)
        ok_hs = (K_V > 0.0) and (K_V <= K_HS * (1.0 + 1e-6))
        checks["hashin_shtrikman_upper_bound"] = {
            "passed": ok_hs,
            "K_V": K_V,
            "K_HS": K_HS,
            "ratio": K_V / max(K_HS, 1e-15),
        }
        if not ok_hs:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Violated Hashin-Shtrikman bulk upper bound: K_V={K_V:.5g} > K_HS={K_HS:.5g}",
                    evidence=checks["hashin_shtrikman_upper_bound"],
                )
            )

        # (d) 90-degree cyclic cubic axis-permutation symmetry: (x, y, z) -> (y, z, x)
        # Test on an anisotropic SC lattice with radii [rx, ry, rz] -> permuted [rz, rx, ry]
        if rng is not None:
            rx, ry, rz = [float(v) for v in rng.uniform(0.015, 0.048, size=3)]
        else:
            rx, ry, rz = 0.06, 0.045, 0.03
        sc_aniso = {**sc, "radii": [rx, ry, rz]}
        sc_perm = {**sc, "radii": [rz, rx, ry]}
        C_a = _extract_C(tool_callable(sc_aniso, {}))
        C_p = _extract_C(tool_callable(sc_perm, {}))
        # Under x->y, y->z, z->x: C'_11=C_33, C'_22=C_11, C'_33=C_22, C'_44=C_66, C'_55=C_44, C'_66=C_55
        perm_idx = [2, 0, 1, 5, 3, 4]
        C_expected_p = C_a[np.ix_(perm_idx, perm_idx)]
        err_perm = float(
            np.linalg.norm(C_p - C_expected_p, ord="fro")
            / max(float(np.linalg.norm(C_expected_p, ord="fro")), 1e-12)
        )
        ok_perm = err_perm <= 1e-3
        checks["cubic_axis_permutation_symmetry"] = {
            "passed": ok_perm,
            "rel_error": err_perm,
        }
        if not ok_perm:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed 90-deg cubic axis-permutation symmetry: rel_err={err_perm:.3e}",
                    evidence=checks["cubic_axis_permutation_symmetry"],
                )
            )

        # (e) Dimensional scale invariance: L -> alpha*L, r -> alpha*r => C_eff invariant
        alpha = float(rng.uniform(1.4, 3.2)) if rng is not None else 2.75
        octet_scaled = make_octet(radius=r_oct * alpha, L=1.0 * alpha, E_s=E_s, nu_s=nu_s)
        C_oct_scaled = _extract_C(tool_callable(octet_scaled, {}))
        err_scale = float(
            np.linalg.norm(C_oct_scaled - C_oct, ord="fro")
            / max(float(np.linalg.norm(C_oct, ord="fro")), 1e-12)
        )
        ok_scale = err_scale <= 1e-3
        checks["dimensional_scale_invariance"] = {
            "passed": ok_scale,
            "alpha": alpha,
            "rel_error": err_scale,
        }
        if not ok_scale:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed dimensional scale invariance: rel_err={err_scale:.3e}",
                    evidence=checks["dimensional_scale_invariance"],
                )
            )

        # (f) Finite-difference adjoint gradient check (required for DIFFERENTIABLE_SOLVER)
        if tool_kind == ToolKind.DIFFERENTIABLE_SOLVER:
            if tool_grad_callable is None:
                checks["adjoint_gradient_fd"] = {"passed": False, "error": "missing_grad_callable"}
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
                # Non-trivial anisotropic compound truss with target C_target
                fd_rng = rng if rng is not None else np.random.default_rng(2022)
                base_radii = fd_rng.uniform(0.015, 0.032, size=35).tolist()
                test_truss = make_sc_bcc_octet_compound(radii=base_radii, L=1.0, E_s=E_s, nu_s=nu_s)
                target_radii = fd_rng.uniform(0.016, 0.030, size=35).tolist()
                C_tgt = homogenize_truss_3d(
                    make_sc_bcc_octet_compound(radii=target_radii, L=1.0, E_s=E_s, nu_s=nu_s)
                ).C_eff
                obj = {"target_C_matrix": C_tgt.tolist()}

                g_tool = np.asarray(tool_grad_callable(test_truss, obj), dtype=np.float64).reshape(-1)
                eps = 1e-6
                # Check 10 struts (covering SC, BCC, and Octet families) for fast exact FD check
                check_indices = (
                    sorted(int(i) for i in fd_rng.choice(len(base_radii), size=10, replace=False))
                    if rng is not None
                    else [0, 1, 2, 3, 5, 10, 11, 15, 23, 30]
                )
                g_fd = np.zeros(len(check_indices), dtype=np.float64)
                for k, s_idx in enumerate(check_indices):
                    rp = list(base_radii)
                    rm = list(base_radii)
                    rp[s_idx] += eps
                    rm[s_idx] -= eps
                    fp = float(tool_callable({**test_truss, "radii": rp}, obj)["tensor_nrmse"])
                    fm = float(tool_callable({**test_truss, "radii": rm}, obj)["tensor_nrmse"])
                    g_fd[k] = (fp - fm) / (2.0 * eps)

                g_sub = g_tool[check_indices]
                grad_rel_err = float(
                    np.linalg.norm(g_sub - g_fd) / max(float(np.linalg.norm(g_fd)), 1e-12)
                )
                ok_grad = (len(g_tool) == len(base_radii)) and (grad_rel_err <= 1e-4)
                checks["adjoint_gradient_fd"] = {
                    "passed": ok_grad,
                    "rel_error": grad_rel_err,
                    "grad_len": int(len(g_tool)),
                }
                if not ok_grad:
                    faults.append(
                        Fault(
                            code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                            stage="tier0",
                            exactness=Exactness.EXACT,
                            consequence=Consequence.WRONG_SIZE,
                            message=f"Adjoint gradient failed finite-difference check: rel_err={grad_rel_err:.3e}",
                            evidence=checks["adjoint_gradient_fd"],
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
        try:
            sol = homogenize_truss_3d(candidate.canonical_payload, spec.objectives)
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            post_faults.append(
                Fault(
                    code=TRUSS3D_F02_STIFFNESS_SPD_OR_SYMMETRY_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Reference homogenization failed (singular/mechanism): {exc}",
                )
            )
            return OracleEvaluation(
                candidate_digest=candidate.candidate_digest,
                spec_digest=spec.spec_digest,
                fidelity_tier=fidelity_tier,
                metrics={
                    "tensor_nrmse": 1e6,
                    "max_component_rel_err": 1e6,
                    "relative_density": candidate.descriptors["relative_density"],
                    "effective_bulk_modulus": 0.0,
                    "effective_shear_modulus": 0.0,
                    "zener_anisotropy": 0.0,
                    "min_eig_C": -1.0,
                    "hs_bulk_ratio": 0.0,
                    "symmetry_error": 1.0,
                    "equilibrium_residual": 1.0,
                },
                evidence_source=EvidenceSource.REFERENCE_ORACLE,
                postflight_faults=tuple(post_faults),
                cost=CostVector(oracle_calls=1, compute_sec=elapsed, wall_sec=elapsed),
            )

        if sol.min_eig_C <= 1e-10:
            post_faults.append(
                Fault(
                    code=TRUSS3D_F02_STIFFNESS_SPD_OR_SYMMETRY_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Homogenized stiffness C_eff is not SPD: min_eig_C={sol.min_eig_C:.3e}.",
                )
            )
        if sol.symmetry_error > 1e-6:
            post_faults.append(
                Fault(
                    code=TRUSS3D_F02_STIFFNESS_SPD_OR_SYMMETRY_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Voigt stiffness symmetry error {sol.symmetry_error:.3e} > 1e-6.",
                )
            )
        if sol.equilibrium_residual > 1e-7:
            post_faults.append(
                Fault(
                    code=TRUSS3D_F02_STIFFNESS_SPD_OR_SYMMETRY_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Periodic equilibrium residual {sol.equilibrium_residual:.3e} > 1e-7.",
                )
            )
        if sol.hs_bulk_ratio > 1.0 + 1e-6:
            post_faults.append(
                Fault(
                    code=TRUSS3D_F03_HS_BOUND_VIOLATION,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Bulk modulus exceeds Hashin-Shtrikman upper bound: ratio={sol.hs_bulk_ratio:.4f}.",
                )
            )

        elapsed = time.perf_counter() - t0
        metrics = {
            "tensor_nrmse": sol.tensor_nrmse,
            "max_component_rel_err": sol.max_component_rel_err,
            "relative_density": sol.relative_density,
            "effective_bulk_modulus": sol.effective_bulk_modulus,
            "effective_shear_modulus": sol.effective_shear_modulus,
            "zener_anisotropy": sol.zener_anisotropy,
            "min_eig_C": sol.min_eig_C,
            "hs_bulk_ratio": sol.hs_bulk_ratio,
            "symmetry_error": sol.symmetry_error,
            "equilibrium_residual": sol.equilibrium_residual,
            "C11": float(sol.C_eff[0, 0]),
            "C22": float(sol.C_eff[1, 1]),
            "C33": float(sol.C_eff[2, 2]),
            "C44": float(sol.C_eff[3, 3]),
            "C55": float(sol.C_eff[4, 4]),
            "C66": float(sol.C_eff[5, 5]),
        }
        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=fidelity_tier,
            metrics=metrics,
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
        """Sample independent interior & boundary 3D truss candidates inside validity_envelope."""
        rng = np.random.default_rng(seed)
        r_lo = float(validity_envelope.get("min_radius", [0.008, 0.045])[0])
        r_hi = float(validity_envelope.get("max_radius", [0.008, 0.045])[1])
        rho_hi = float(validity_envelope.get("relative_density", [0.002, 0.10])[1])
        template = spec.objectives.get("template_topology")
        if template is None:
            template = make_sc_bcc_octet_compound(radii=0.02)

        n_struts = len(template["struts"])
        cell = np.asarray(template["cell_vectors"], dtype=np.float64)
        nodes = np.asarray(template["nodes"], dtype=np.float64)
        vol = abs(float(np.linalg.det(cell)))
        lengths = np.array(
            [
                float(np.linalg.norm(nodes[j] + sx * cell[0] + sy * cell[1] + sz * cell[2] - nodes[i]))
                for i, j, sx, sy, sz in template["struts"]
            ],
            dtype=np.float64,
        )

        out: list[CanonicalCandidate] = []
        for k in range(n_points):
            if k == 0:
                radii = np.full(n_struts, r_lo * 1.05, dtype=np.float64)
            elif k == 1:
                radii = np.full(n_struts, min(r_hi * 0.92, r_lo * 2.5), dtype=np.float64)
            else:
                radii = rng.uniform(r_lo * 1.05, r_hi * 0.92, size=n_struts)

            # Scale down gently if relative density exceeds envelope cap
            rho = float(np.sum(math.pi * radii * radii * lengths) / max(vol, 1e-15))
            if rho > rho_hi * 0.95:
                scale = math.sqrt((rho_hi * 0.92) / rho)
                radii = np.maximum(radii * scale, r_lo * 1.01)

            raw = {**template, "radii": radii.tolist()}
            out.append(self.canonicalize(raw, spec))
        return out

    def required_envelope_keys(self) -> tuple[str, ...]:
        return ("min_radius", "max_radius")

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
        primary = spec.objectives.get("primary", {}).get("name", "tensor_nrmse")
        ref_v = float(reference_output[primary])
        tool_v = float(tool_output[primary])
        denom = max(abs(ref_v), 1e-6)
        signed = (tool_v - ref_v) / denom
        return abs(signed), signed

    # ---- 4. Deterministic Perturbation / Robustness Operator ----
    def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
        """Deterministic manufacturing perturbations: strut radius erosion/dilation +-dr and nodal jitter."""
        p = candidate.canonical_payload
        rob = spec.robustness_spec
        dr_abs = rob.get("radius_delta_abs")
        dr_frac = float(rob.get("radius_delta_frac", 0.03))
        node_jitter = float(rob.get("nodal_jitter", 0.005))

        radii = p["radii"]
        if dr_abs is not None:
            dr = float(dr_abs)
            r_eroded = [max(r - dr, 0.5 * r) for r in radii]
            r_dilated = [r + dr for r in radii]
        else:
            r_eroded = [r * (1.0 - dr_frac) for r in radii]
            r_dilated = [r * (1.0 + dr_frac) for r in radii]

        variants: list[dict[str, Any]] = [
            {**p, "radii": r_eroded},
            {**p, "radii": r_dilated},
        ]

        # Deterministic alternating nodal coordinate jitter on non-origin master nodes
        if len(p["nodes"]) > 1 and node_jitter > 0.0:
            for sign_global in (+1.0, -1.0):
                jittered = []
                for idx, (x, y, z) in enumerate(p["nodes"]):
                    if idx == 0:
                        jittered.append([x, y, z])
                    else:
                        s = sign_global * (1.0 if idx % 2 == 1 else -1.0)
                        jittered.append([x + s * node_jitter, y - s * node_jitter, z + 0.5 * s * node_jitter])
                variants.append({**p, "nodes": jittered})

        return [self.canonicalize(v, spec) for v in variants]
