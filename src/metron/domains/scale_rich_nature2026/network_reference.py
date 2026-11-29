"""Frozen Zone C Reference Oracle: 2D Timoshenko Frame-Network Solver for Scale-Rich Metamaterials.

Computes:
  - specific_stiffness: E_eff / (E_s * relative_density)
  - effective_modulus:  E_eff / E_s
  - stress_delocalization_index (SDI): volume-weighted mean stress / peak ligament stress in (0, 1]
  - stress_concentration_factor (SCF): peak stress / mean stress = 1 / SDI >= 1
  - smooth_p_norm_stress: volume-weighted p-norm (p=8) ligament stress
  - damage_resilience_ratio: worst-case stiffness retention under deterministic knockout of the
    top-3 highest-stress ligaments (L5 non-local structural damage audit)
  - relative_density, equilibrium_residual, spd_ok, k_min_diag

Also provides:
  - 'general' BC mode for Tier 0 Betti reciprocity, 2D rotation invariance, scale invariance, and SPD checks.
  - `compute_affine_directional_stiffness` implementing the 3-load-case affine homogenization
    from `Sample_files/README_FEA.md` for Iron Law 1 comparison against published Abaqus CSVs.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass(frozen=True)
class NetworkSolution:
    specific_stiffness: float
    effective_modulus: float
    stress_delocalization_index: float
    stress_concentration_factor: float
    smooth_p_norm_stress: float
    damage_resilience_ratio: float
    relative_density: float
    strain_energy: float
    compliance: float
    equilibrium_residual: float
    spd_ok: bool
    k_min_diag: float
    critical_ligament_idx: int
    element_stresses: np.ndarray
    displacements: np.ndarray


def assemble_timoshenko_frame(
    nodes: np.ndarray,
    ligaments: np.ndarray,
    thicknesses: np.ndarray,
    depth: float,
    E: float,
    nu: float,
    kappa: float = 5.0 / 6.0,
) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized assembly of global 2D Timoshenko beam-frame stiffness matrix K."""
    n_nodes = len(nodes)
    n_elem = len(ligaments)
    ndof = 3 * n_nodes

    i_idx = ligaments[:, 0]
    j_idx = ligaments[:, 1]
    dx = nodes[j_idx, 0] - nodes[i_idx, 0]
    dy = nodes[j_idx, 1] - nodes[i_idx, 1]
    Le = np.hypot(dx, dy)
    if np.any(Le <= 1e-12):
        raise ValueError("Degenerate zero-length ligament encountered.")

    c = dx / Le
    s = dy / Le
    A = depth * thicknesses
    I = depth * (thicknesses ** 3) / 12.0
    G = E / (2.0 * (1.0 + nu))
    # Timoshenko shear parameter Phi = 12 E I / (kappa G A L^2)
    phi = (12.0 * E * I) / np.maximum(kappa * G * A * (Le ** 2), 1e-30)
    denom = 1.0 + phi

    ea_l = E * A / Le
    ei_l3 = E * I / (denom * (Le ** 3))
    ei_l2 = E * I / (denom * (Le ** 2))
    ei_l1 = E * I / (denom * Le)

    ke = np.zeros((n_elem, 6, 6), dtype=np.float64)
    # Axial
    ke[:, 0, 0] = ea_l
    ke[:, 0, 3] = -ea_l
    ke[:, 3, 0] = -ea_l
    ke[:, 3, 3] = ea_l

    # Bending + shear
    ke[:, 1, 1] = 12.0 * ei_l3
    ke[:, 1, 2] = 6.0 * ei_l2
    ke[:, 1, 4] = -12.0 * ei_l3
    ke[:, 1, 5] = 6.0 * ei_l2

    ke[:, 2, 1] = 6.0 * ei_l2
    ke[:, 2, 2] = (4.0 + phi) * ei_l1
    ke[:, 2, 4] = -6.0 * ei_l2
    ke[:, 2, 5] = (2.0 - phi) * ei_l1

    ke[:, 4, 1] = -12.0 * ei_l3
    ke[:, 4, 2] = -6.0 * ei_l2
    ke[:, 4, 4] = 12.0 * ei_l3
    ke[:, 4, 5] = -6.0 * ei_l2

    ke[:, 5, 1] = 6.0 * ei_l2
    ke[:, 5, 2] = (2.0 - phi) * ei_l1
    ke[:, 5, 4] = -6.0 * ei_l2
    ke[:, 5, 5] = (4.0 + phi) * ei_l1

    # Transformation matrix T (local = T @ global)
    T = np.zeros((n_elem, 6, 6), dtype=np.float64)
    T[:, 0, 0] = c
    T[:, 0, 1] = s
    T[:, 1, 0] = -s
    T[:, 1, 1] = c
    T[:, 2, 2] = 1.0
    T[:, 3, 3] = c
    T[:, 3, 4] = s
    T[:, 4, 3] = -s
    T[:, 4, 4] = c
    T[:, 5, 5] = 1.0

    kg_e = np.einsum("eji,ejk,ekl->eil", T, ke, T)
    dofs = np.stack(
        [3 * i_idx, 3 * i_idx + 1, 3 * i_idx + 2, 3 * j_idx, 3 * j_idx + 1, 3 * j_idx + 2],
        axis=1,
    )
    rows = np.repeat(dofs, 6, axis=1).ravel()
    cols = np.tile(dofs, (1, 6)).ravel()
    K = sp.csc_matrix((kg_e.ravel(), (rows, cols)), shape=(ndof, ndof))
    K = 0.5 * (K + K.T)
    return K, Le, T, ke, dofs, A


def _compute_element_stresses(
    u: np.ndarray,
    T: np.ndarray,
    ke: np.ndarray,
    dofs: np.ndarray,
    thicknesses: np.ndarray,
    depth: float,
    eps_reg: float = 1e-16,
) -> np.ndarray:
    """Compute smooth combined outer-fiber stress per ligament."""
    u_el = u[dofs]  # (n_elem, 6)
    u_loc = np.einsum("eij,ej->ei", T, u_el)
    q_loc = np.einsum("eij,ej->ei", ke, u_loc)

    A = depth * thicknesses
    sig_ax = q_loc[:, 3] / A
    sig_b1 = (6.0 * q_loc[:, 2]) / (depth * (thicknesses ** 2))
    sig_b2 = (6.0 * q_loc[:, 5]) / (depth * (thicknesses ** 2))
    return np.sqrt(sig_ax ** 2 + 0.5 * (sig_b1 ** 2 + sig_b2 ** 2) + eps_reg)


def _solve_uniaxial_core(
    nodes: np.ndarray,
    ligaments: np.ndarray,
    thicknesses: np.ndarray,
    bottom_nodes: list[int],
    top_nodes: list[int],
    box_size: float,
    depth: float,
    E: float,
    nu: float,
    applied_strain: float,
    load_angle_deg: float,
) -> tuple[float, float, np.ndarray, np.ndarray, float, bool, float, np.ndarray]:
    """Solve single uniaxial compression state; returns (E_eff_norm, E_spec, stresses, u, eq_res, spd_ok, k_min_diag, Le)."""
    ndof = 3 * len(nodes)
    K, Le, T, ke, dofs, _ = assemble_timoshenko_frame(nodes, ligaments, thicknesses, depth, E, nu)

    ys = nodes[:, 1]
    xs = nodes[:, 0]
    span_y = max(float(np.max(ys) - np.min(ys)), 1e-12)
    span_x = max(float(np.max(xs) - np.min(xs)), 1e-12)
    H = span_y
    W = box_size if box_size > 0 else span_x

    presc_map: dict[int, float] = {}
    for n in bottom_nodes:
        presc_map[3 * n] = 0.0
        presc_map[3 * n + 1] = 0.0
        presc_map[3 * n + 2] = 0.0

    rad = math.radians(load_angle_deg)
    ux_top = -applied_strain * H * math.sin(rad)
    uy_top = -applied_strain * H * math.cos(rad)
    for n in top_nodes:
        presc_map[3 * n] = ux_top
        presc_map[3 * n + 1] = uy_top
        presc_map[3 * n + 2] = 0.0

    presc_dofs = np.array(sorted(presc_map.keys()), dtype=np.int64)
    u_p = np.array([presc_map[d] for d in presc_dofs], dtype=np.float64)
    free_mask = np.ones(ndof, dtype=bool)
    free_mask[presc_dofs] = False
    free_dofs = np.where(free_mask)[0]

    u = np.zeros(ndof, dtype=np.float64)
    u[presc_dofs] = u_p

    if len(free_dofs) > 0:
        K_ff = K[free_dofs][:, free_dofs].tocsc()
        k_diag = K_ff.diagonal()
        k_min_diag = float(np.min(k_diag)) if len(k_diag) > 0 else 0.0
        if k_min_diag <= 1e-15:
            raise ValueError(f"Singular or mechanism stiffness matrix: k_min_diag={k_min_diag:.3e}")
        rhs = -(K[free_dofs][:, presc_dofs] @ u_p)
        u_f = spla.spsolve(K_ff, rhs)
        if not np.all(np.isfinite(u_f)):
            raise ValueError("Non-finite displacement in linear equilibrium solve.")
        u[free_dofs] = u_f
        res_num = float(np.linalg.norm(K_ff @ u_f - rhs))
        res_den = max(float(np.linalg.norm(rhs)), 1e-12)
        eq_res = res_num / res_den
    else:
        k_min_diag = float(np.min(K.diagonal()))
        eq_res = 0.0

    # Total strain energy U = 0.5 * u^T K u
    ku = K @ u
    strain_energy = 0.5 * float(np.dot(u, ku))
    spd_ok = bool(k_min_diag > 0.0 and strain_energy > 0.0)

    # Reaction force on top platen projected along load direction (-sin(rad), -cos(rad))
    f_load = 0.0
    for n in top_nodes:
        f_load += -float(ku[3 * n]) * math.sin(rad) - float(ku[3 * n + 1]) * math.cos(rad)

    eff_mod = float(f_load / max(W * depth * E * applied_strain, 1e-30))
    rel_density = float(np.sum(Le * thicknesses) / max(W * H, 1e-30))
    spec_stiff = float(eff_mod / max(rel_density, 1e-30))
    stresses = _compute_element_stresses(u, T, ke, dofs, thicknesses, depth)

    return eff_mod, spec_stiff, stresses, u, eq_res, spd_ok, k_min_diag, Le


def _is_still_connected_bottom_to_top(
    n_nodes: int,
    ligaments: np.ndarray,
    bottom_nodes: list[int],
    top_nodes: list[int],
) -> bool:
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for i, j in ligaments:
        adj[int(i)].append(int(j))
        adj[int(j)].append(int(i))
    visited = set(bottom_nodes)
    q: deque[int] = deque(bottom_nodes)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                q.append(v)
    return any(t in visited for t in top_nodes)


def solve_scale_rich_network(
    payload: dict[str, Any],
    *,
    compute_damage_resilience: bool = True,
    n_damage_knockouts: int = 3,
    p_norm: float = 8.0,
) -> NetworkSolution:
    """Reference 2D Timoshenko frame-network oracle for Scale-Rich metamaterials."""
    nodes = np.asarray(payload["nodes"], dtype=np.float64)
    ligaments = np.asarray(payload["ligaments"], dtype=np.int64)
    thicknesses = np.asarray(payload["thicknesses"], dtype=np.float64)
    depth = float(payload.get("depth", 1.0))
    E = float(payload.get("youngs_modulus", 1.0))
    nu = float(payload.get("poisson_ratio", 0.35))
    box_size = float(payload.get("box_size", 1.0))
    bc_mode = str(payload.get("bc_mode", "uniaxial_compression"))

    if len(ligaments) == 0 or len(nodes) < 2:
        raise ValueError("Network must have at least 2 nodes and 1 ligament.")

    if bc_mode == "general":
        ndof = 3 * len(nodes)
        K, Le, T, ke, dofs, _ = assemble_timoshenko_frame(nodes, ligaments, thicknesses, depth, E, nu)
        fixed_dofs = sorted({int(d) for d in payload.get("fixed_dofs", [])})
        f = np.zeros(ndof, dtype=np.float64)
        for ld in payload.get("loads", []):
            nid = int(ld[0])
            f[3 * nid] += float(ld[1])
            f[3 * nid + 1] += float(ld[2])
            if len(ld) > 3:
                f[3 * nid + 2] += float(ld[3])

        free_mask = np.ones(ndof, dtype=bool)
        if fixed_dofs:
            free_mask[fixed_dofs] = False
        free_dofs = np.where(free_mask)[0]
        K_ff = K[free_dofs][:, free_dofs].tocsc()
        k_diag = K_ff.diagonal()
        k_min_diag = float(np.min(k_diag)) if len(k_diag) > 0 else 0.0
        if k_min_diag <= 1e-15:
            raise ValueError("Singular stiffness matrix in general BC mode.")
        u_f = spla.spsolve(K_ff, f[free_dofs])
        if not np.all(np.isfinite(u_f)):
            raise ValueError("Non-finite displacement in general BC mode.")
        u = np.zeros(ndof, dtype=np.float64)
        u[free_dofs] = u_f

        eq_res = float(np.linalg.norm(K_ff @ u_f - f[free_dofs])) / max(
            float(np.linalg.norm(f[free_dofs])), 1e-12
        )
        compliance = float(np.dot(f, u))
        strain_energy = 0.5 * compliance
        stresses = _compute_element_stresses(u, T, ke, dofs, thicknesses, depth)
        vols = Le * thicknesses * depth
        v_tot = float(np.sum(vols))
        mean_sig = float(np.dot(vols, stresses) / max(v_tot, 1e-30))
        max_sig = float(np.max(stresses))
        sdi = float(mean_sig / max(max_sig, 1e-30))
        p_sig = float((np.dot(vols, stresses ** p_norm) / max(v_tot, 1e-30)) ** (1.0 / p_norm))
        rel_density = float(np.sum(Le * thicknesses) / max(box_size * box_size, 1e-30))
        crit_idx = int(np.argmax(stresses))
        return NetworkSolution(
            specific_stiffness=float(1.0 / max(compliance * rel_density, 1e-30)),
            effective_modulus=float(1.0 / max(compliance, 1e-30)),
            stress_delocalization_index=sdi,
            stress_concentration_factor=float(1.0 / max(sdi, 1e-30)),
            smooth_p_norm_stress=p_sig,
            damage_resilience_ratio=1.0,
            relative_density=rel_density,
            strain_energy=strain_energy,
            compliance=compliance,
            equilibrium_residual=eq_res,
            spd_ok=bool(k_min_diag > 0.0 and compliance > 0.0),
            k_min_diag=k_min_diag,
            critical_ligament_idx=crit_idx,
            element_stresses=stresses,
            displacements=u,
        )

    # Default: uniaxial_compression
    ys = nodes[:, 1]
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    bottom_nodes = payload.get("bottom_nodes") or [
        i for i, y in enumerate(ys) if y <= y_min + 1e-6
    ]
    top_nodes = payload.get("top_nodes") or [
        i for i, y in enumerate(ys) if y >= y_max - 1e-6
    ]
    applied_strain = float(payload.get("applied_strain", 0.01))
    load_angle_deg = float(payload.get("load_angle_deg", 0.0))

    eff_mod, spec_stiff, stresses, u, eq_res, spd_ok, k_min_diag, Le = _solve_uniaxial_core(
        nodes=nodes,
        ligaments=ligaments,
        thicknesses=thicknesses,
        bottom_nodes=bottom_nodes,
        top_nodes=top_nodes,
        box_size=box_size,
        depth=depth,
        E=E,
        nu=nu,
        applied_strain=applied_strain,
        load_angle_deg=load_angle_deg,
    )

    vols = Le * thicknesses * depth
    v_tot = float(np.sum(vols))
    mean_sig = float(np.dot(vols, stresses) / max(v_tot, 1e-30))
    max_sig = float(np.max(stresses))
    sdi = float(mean_sig / max(max_sig, 1e-30))
    scf = float(max_sig / max(mean_sig, 1e-30))
    p_sig = float((np.dot(vols, stresses ** p_norm) / max(v_tot, 1e-30)) ** (1.0 / p_norm))
    rel_density = float(np.sum(Le * thicknesses) / max(box_size * max(y_max - y_min, 1e-12), 1e-30))
    crit_idx = int(np.argmax(stresses))

    # Deterministic L5 non-local structural damage resilience audit:
    # knock out each of the top-k highest-stress ligaments individually and take worst-case retention.
    dmg_ratio = 1.0
    if compute_damage_resilience and len(ligaments) > 4:
        order = np.argsort(-stresses)
        k_check = min(n_damage_knockouts, len(ligaments) - 1)
        retentions: list[float] = []
        for idx in order[:k_check]:
            keep = np.ones(len(ligaments), dtype=bool)
            keep[int(idx)] = False
            lig_d = ligaments[keep]
            t_d = thicknesses[keep]
            if not _is_still_connected_bottom_to_top(len(nodes), lig_d, bottom_nodes, top_nodes):
                retentions.append(0.0)
                continue
            try:
                # Prune any node that became completely isolated (degree 0) after knockout
                deg = np.zeros(len(nodes), dtype=np.int64)
                np.add.at(deg, lig_d[:, 0], 1)
                np.add.at(deg, lig_d[:, 1], 1)
                active_nodes = np.where(deg > 0)[0]
                remap = np.full(len(nodes), -1, dtype=np.int64)
                remap[active_nodes] = np.arange(len(active_nodes), dtype=np.int64)
                nodes_d = nodes[active_nodes]
                lig_d_remap = remap[lig_d]
                bot_d = [int(remap[n]) for n in bottom_nodes if remap[n] >= 0]
                top_d = [int(remap[n]) for n in top_nodes if remap[n] >= 0]
                if not bot_d or not top_d:
                    retentions.append(0.0)
                    continue
                eff_d, _, _, _, eq_d, spd_d, _, _ = _solve_uniaxial_core(
                    nodes=nodes_d,
                    ligaments=lig_d_remap,
                    thicknesses=t_d,
                    bottom_nodes=bot_d,
                    top_nodes=top_d,
                    box_size=box_size,
                    depth=depth,
                    E=E,
                    nu=nu,
                    applied_strain=applied_strain,
                    load_angle_deg=load_angle_deg,
                )
                if not spd_d or eq_d > 1e-6:
                    retentions.append(0.0)
                else:
                    retentions.append(float(eff_d / max(eff_mod, 1e-30)))
            except Exception:
                retentions.append(0.0)
        if retentions:
            dmg_ratio = float(min(retentions))

    H = max(y_max - y_min, 1e-12)
    W = box_size
    strain_energy = 0.5 * eff_mod * E * (applied_strain ** 2) * W * H * depth
    return NetworkSolution(
        specific_stiffness=spec_stiff,
        effective_modulus=eff_mod,
        stress_delocalization_index=sdi,
        stress_concentration_factor=scf,
        smooth_p_norm_stress=p_sig,
        damage_resilience_ratio=dmg_ratio,
        relative_density=rel_density,
        strain_energy=strain_energy,
        compliance=2.0 * strain_energy,
        equilibrium_residual=eq_res,
        spd_ok=spd_ok,
        k_min_diag=k_min_diag,
        critical_ligament_idx=crit_idx,
        element_stresses=stresses,
        displacements=u,
    )


def compute_affine_directional_stiffness(
    payload: dict[str, Any],
    n_angles: int = 72,
) -> dict[str, float]:
    """3-load-case affine homogenization matching Sample_files/README_FEA.md.

    Applies macroscopic unit strains (eps_xx, eps_yy, gamma_xy) on all outer boundary
    nodes of [0, box_size]^2, computes the homogenized 3x3 stiffness tensor C via
    virtual work C_ab = (1 / V_box) u_a^T K u_b, and extracts directional stiffness E_d(theta).
    """
    nodes = np.asarray(payload["nodes"], dtype=np.float64)
    ligaments = np.asarray(payload["ligaments"], dtype=np.int64)
    thicknesses = np.asarray(payload["thicknesses"], dtype=np.float64)
    depth = float(payload.get("depth", 1.0))
    E = float(payload.get("youngs_modulus", 1.0))
    nu = float(payload.get("poisson_ratio", 0.35))
    box_size = float(payload.get("box_size", 1.0))

    ndof = 3 * len(nodes)
    K, _, _, _, _, _ = assemble_timoshenko_frame(nodes, ligaments, thicknesses, depth, E, nu)

    x_min, x_max = float(np.min(nodes[:, 0])), float(np.max(nodes[:, 0]))
    y_min, y_max = float(np.min(nodes[:, 1])), float(np.max(nodes[:, 1]))
    tol = 1e-6 * box_size
    bnd_nodes = [
        i
        for i, (x, y) in enumerate(nodes)
        if (x <= x_min + tol or x >= x_max - tol or y <= y_min + tol or y >= y_max - tol)
    ]

    presc_dofs = np.array([d for n in bnd_nodes for d in (3 * n, 3 * n + 1)], dtype=np.int64)
    free_mask = np.ones(ndof, dtype=bool)
    free_mask[presc_dofs] = False
    free_dofs = np.where(free_mask)[0]
    K_ff = K[free_dofs][:, free_dofs].tocsc()
    lu = spla.splu(K_ff)

    # Three Voigt strain cases: [eps_xx, eps_yy, 2*eps_xy]
    # Note README_FEA.md uses n_d = [cos^2, sin^2, cos*sin] with gamma_12 = 2*eps_12 ->
    # here we use engineering shear gamma_xy = 2*eps_xy so W = 0.5 * eps^T C eps with
    # n_d = [cos^2(th), sin^2(th), 2*cos(th)*sin(th)] in engineering Voigt convention.
    strain_cases = [
        (1.0, 0.0, 0.0),  # eps_xx = 1
        (0.0, 1.0, 0.0),  # eps_yy = 1
        (0.0, 0.0, 1.0),  # gamma_xy = 1 (u_x = 0.5*y, u_y = 0.5*x)
    ]
    us: list[np.ndarray] = []
    for exx, eyy, gxy in strain_cases:
        u = np.zeros(ndof, dtype=np.float64)
        for n in bnd_nodes:
            x, y = float(nodes[n, 0]), float(nodes[n, 1])
            u[3 * n] = exx * x + 0.5 * gxy * y
            u[3 * n + 1] = 0.5 * gxy * x + eyy * y
        rhs = -(K[free_dofs][:, presc_dofs] @ u[presc_dofs])
        u[free_dofs] = lu.solve(rhs)
        us.append(u)

    V_box = (x_max - x_min) * (y_max - y_min) * depth
    C = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        Ku_a = K @ us[a]
        for b in range(3):
            C[a, b] = float(np.dot(us[b], Ku_a)) / (V_box * E)
    C = 0.5 * (C + C.T)
    S = np.linalg.inv(C)

    thetas = np.linspace(0.0, math.pi, n_angles, endpoint=False)
    eds = np.zeros(n_angles, dtype=np.float64)
    for idx, th in enumerate(thetas):
        ct, st = math.cos(th), math.sin(th)
        # Engineering Voigt strain compliance vector for uniaxial stress along e_d:
        # sigma_voigt = [cos^2, sin^2, cos*sin] -> eps_voigt = S @ sigma_voigt, 1/Ed = sigma^T S sigma
        sv = np.array([ct * ct, st * st, ct * st], dtype=np.float64)
        eds[idx] = 1.0 / max(float(sv @ S @ sv), 1e-30)

    i45 = int(np.argmin(np.abs(thetas - math.pi / 4.0)))
    i90 = int(np.argmin(np.abs(thetas - math.pi / 2.0)))
    return {
        "Ed_0": float(eds[0]),
        "Ed_45": float(eds[i45]),
        "Ed_90": float(eds[i90]),
        "Ed_mean": float(np.mean(eds)),
        "Ed_min": float(np.min(eds)),
        "Ed_max": float(np.max(eds)),
        "anisotropy_ratio": float(np.max(eds) / max(float(np.min(eds)), 1e-30)),
    }
