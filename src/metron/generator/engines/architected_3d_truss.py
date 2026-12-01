"""Frontier Engine 4: 3D Periodic Multi-Scale Architected Lattice Under Multi-Axial Buckling (11 params).

Elevates our top-journal paper golden seeds:
  - Bastek et al., PNAS 119(1), e2111505119 (2022) (3D periodic truss homogenization)
  - Fernandes et al., Nature Materials 20, 237-241 (2021) (hierarchical buckling resistance)
  - Scale-Rich Network Metamaterials (Nature 2026)

Compact 11-parameter design space (1 discrete AM alloy/polymer + 10 continuous geometric
parameters: multi-family strut radii, cross-section ellipticity, unit-cell stretch, and
periodic internal vertex shifts) evaluated by exact 3D periodic 6-DOF Timoshenko beam-frame
homogenization + 3D geometric-stiffness multi-axial buckling + finite-junction nodal-overlap
and fillet stress-concentration knockdown under +/-6% LPBF AM erosion corners.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy.optimize import differential_evolution, minimize

from metron.generator.engines.base import (
    HardnessConfig,
    SynthesizedDraft,
)
from metron.generator.schema import (
    ConceptPrimitive,
    assert_method_neutral,
)

_CONT_KEYS: tuple[str, ...] = (
    "r_sc_z",
    "r_sc_xy",
    "r_bcc",
    "r_oct_xy",
    "r_oct_z",
    "r_sub",
    "oval_ratio",
    "c_over_a",
    "shift_face",
    "shift_body",
)

_CONT_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.018, 0.085),  # r_sc_z (vertical SC strut normalized radius r/a)
    (0.018, 0.080),  # r_sc_xy (horizontal SC strut normalized radius r/a)
    (0.018, 0.082),  # r_bcc (body-diagonal BCC strut radius)
    (0.016, 0.075),  # r_oct_xy (in-plane octet diagonal strut radius)
    (0.016, 0.078),  # r_oct_z (out-of-plane octet diagonal strut radius)
    (0.012, 0.055),  # r_sub (hierarchical face-to-body cross-brace radius)
    (0.72, 1.38),    # oval_ratio (cross-section aspect a_y/a_z)
    (0.78, 1.28),    # c_over_a (unit-cell vertical aspect ratio L_z / L_xy)
    (-0.08, 0.08),   # shift_face (periodic face-center shift)
    (-0.08, 0.08),   # shift_body (periodic body-center shift)
)

_AM_MATERIALS: tuple[str, ...] = ("Ti6Al4V", "AlSi10Mg", "Inconel718", "PA12_Nylon")

_VERIFY_TEMPLATE = '''"""Standalone verifier: 3D Periodic Timoshenko Beam-Frame Homogenization & Multi-Axial Buckling."""
from __future__ import annotations

import math
import numpy as np
from scipy.linalg import eigh

CONFIG = __CONFIG_JSON__

CONT_KEYS = (
    "r_sc_z",
    "r_sc_xy",
    "r_bcc",
    "r_oct_xy",
    "r_oct_z",
    "r_sub",
    "oval_ratio",
    "c_over_a",
    "shift_face",
    "shift_body",
)

# AM base material catalog: (E_gpa, nu_s, rho_kg_m3, sigma_y_mpa, min_r_over_a)
AM_MATERIALS = {
    "Ti6Al4V":    (114.0, 0.34, 4430.0, 880.0, 0.018),
    "AlSi10Mg":   (71.0,  0.33, 2670.0, 270.0, 0.018),
    "Inconel718": (205.0, 0.29, 8190.0, 980.0, 0.018),
    "PA12_Nylon": (1.85,  0.39, 1010.0,  46.0, 0.022),
}


def _build_3d_periodic_cell(vals):
    """Build 5-unique-node 3D periodic multi-scale unit cell (corner + 3 face centers + body center)."""
    c_a = vals["c_over_a"]
    sf = vals["shift_face"]
    sb = vals["shift_body"]
    # Lattice vectors diag(1, 1, c_a)
    lat = np.array([1.0, 1.0, c_a], dtype=np.float64)
    # 5 unique periodic nodes in fractional coordinates:
    # 0: corner (0,0,0)
    # 1: xy-face (0.5+sf, 0.5-sf, 0)
    # 2: xz-face (0.5, 0, 0.5+sf)
    # 3: yz-face (0, 0.5, 0.5-sf)
    # 4: body center (0.5+sb, 0.5+sb, 0.5-sb)
    frac_nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5 + sf, 0.5 - sf, 0.0],
            [0.5, 0.0, 0.5 + sf],
            [0.0, 0.5, 0.5 - sf],
            [0.5 + sb, 0.5 + sb, 0.5 - sb],
        ],
        dtype=np.float64,
    )
    nodes = frac_nodes * lat[None, :]

    r_scz = vals["r_sc_z"]
    r_scxy = vals["r_sc_xy"]
    r_bcc = vals["r_bcc"]
    r_oxy = vals["r_oct_xy"]
    r_oz = vals["r_oct_z"]
    r_sub = vals["r_sub"]

    # Periodic strut list: (i, j, (sx, sy, sz), radius, family_tag)
    struts = [
        # Simple-cubic frame (corner to corner across periodic boundaries)
        (0, 0, (1, 0, 0), r_scxy, "sc_xy"),
        (0, 0, (0, 1, 0), r_scxy, "sc_xy"),
        (0, 0, (0, 0, 1), r_scz,  "sc_z"),
        # BCC 8 half-diagonals connecting corner 0 and its periodic images to body center 4
        (0, 4, (0, 0, 0), r_bcc, "bcc"),
        (0, 4, (-1, 0, 0), r_bcc, "bcc"),
        (0, 4, (0, -1, 0), r_bcc, "bcc"),
        (0, 4, (0, 0, -1), r_bcc, "bcc"),
        (0, 4, (-1, -1, 0), r_bcc, "bcc"),
        (0, 4, (-1, 0, -1), r_bcc, "bcc"),
        (0, 4, (0, -1, -1), r_bcc, "bcc"),
        (0, 4, (-1, -1, -1), r_bcc, "bcc"),
        # Face-center octet network (corner to face centers)
        (0, 1, (0, 0, 0), r_oxy, "oct_xy"),
        (0, 1, (-1, 0, 0), r_oxy, "oct_xy"),
        (0, 1, (0, -1, 0), r_oxy, "oct_xy"),
        (0, 1, (-1, -1, 0), r_oxy, "oct_xy"),
        (0, 2, (0, 0, 0), r_oz, "oct_z"),
        (0, 2, (-1, 0, 0), r_oz, "oct_z"),
        (0, 2, (0, 0, -1), r_oz, "oct_z"),
        (0, 2, (-1, 0, -1), r_oz, "oct_z"),
        (0, 3, (0, 0, 0), r_oz, "oct_z"),
        (0, 3, (0, -1, 0), r_oz, "oct_z"),
        (0, 3, (0, 0, -1), r_oz, "oct_z"),
        (0, 3, (0, -1, -1), r_oz, "oct_z"),
        # Octahedral face-to-face diagonals
        (1, 2, (0, 0, 0), r_oz, "oct_z"),
        (1, 2, (0, 1, 0), r_oz, "oct_z"),
        (1, 3, (0, 0, 0), r_oz, "oct_z"),
        (1, 3, (1, 0, 0), r_oz, "oct_z"),
        (2, 3, (0, 0, 0), r_oxy, "oct_xy"),
        (2, 3, (1, 0, 0), r_oxy, "oct_xy"),
        # Hierarchical scale-rich cross-braces (face centers to body center)
        (1, 4, (0, 0, 0), r_sub, "sub"),
        (1, 4, (0, 0, -1), r_sub, "sub"),
        (2, 4, (0, 0, 0), r_sub, "sub"),
        (2, 4, (0, -1, 0), r_sub, "sub"),
        (3, 4, (0, 0, 0), r_sub, "sub"),
        (3, 4, (-1, 0, 0), r_sub, "sub"),
    ]
    return nodes, lat, struts


def _beam3d_local_stiffness(E, G, A, Iy, Iz, J, L, kappa=0.88):
    """Exact 12x12 local 3D Timoshenko beam stiffness matrix [u,v,w,rx,ry,rz] x 2."""
    k = np.zeros((12, 12), dtype=np.float64)
    ea = E * A / L
    gj = G * J / L
    # Shear deformation parameters Phi_z (bending in x-y plane about z) and Phi_y (x-z plane about y)
    phi_z = (12.0 * E * Iz) / max(kappa * G * A * L * L, 1e-12)
    phi_y = (12.0 * E * Iy) / max(kappa * G * A * L * L, 1e-12)
    cz = E * Iz / ((1.0 + phi_z) * (L ** 3))
    cy = E * Iy / ((1.0 + phi_y) * (L ** 3))

    # Axial (0, 6)
    k[0, 0] = k[6, 6] = ea
    k[0, 6] = k[6, 0] = -ea
    # Torsion (3, 9)
    k[3, 3] = k[9, 9] = gj
    k[3, 9] = k[9, 3] = -gj
    # Bending in x-y plane (v: 1,7; rz: 5,11)
    k[1, 1] = k[7, 7] = 12.0 * cz
    k[1, 7] = k[7, 1] = -12.0 * cz
    k[1, 5] = k[5, 1] = k[1, 11] = k[11, 1] = 6.0 * L * cz
    k[7, 5] = k[5, 7] = k[7, 11] = k[11, 7] = -6.0 * L * cz
    k[5, 5] = k[11, 11] = (4.0 + phi_z) * L * L * cz
    k[5, 11] = k[11, 5] = (2.0 - phi_z) * L * L * cz
    # Bending in x-z plane (w: 2,8; ry: 4,10) — sign convention: positive ry rotates +x toward -z
    k[2, 2] = k[8, 8] = 12.0 * cy
    k[2, 8] = k[8, 2] = -12.0 * cy
    k[2, 4] = k[4, 2] = k[2, 10] = k[10, 2] = -6.0 * L * cy
    k[8, 4] = k[4, 8] = k[8, 10] = k[10, 8] = 6.0 * L * cy
    k[4, 4] = k[10, 10] = (4.0 + phi_y) * L * L * cy
    k[4, 10] = k[10, 4] = (2.0 - phi_y) * L * L * cy
    return k


def _beam3d_local_geo_stiffness(N_axial, L):
    """Exact 12x12 consistent 3D beam geometric stiffness matrix (N_axial > 0 tension, < 0 compression)."""
    kg = np.zeros((12, 12), dtype=np.float64)
    c = N_axial / (30.0 * L)
    # x-y plane (v: 1,7; rz: 5,11)
    kg[1, 1] = kg[7, 7] = 36.0 * c
    kg[1, 7] = kg[7, 1] = -36.0 * c
    kg[1, 5] = kg[5, 1] = kg[1, 11] = kg[11, 1] = 3.0 * L * c
    kg[7, 5] = kg[5, 7] = kg[7, 11] = kg[11, 7] = -3.0 * L * c
    kg[5, 5] = kg[11, 11] = 4.0 * L * L * c
    kg[5, 11] = kg[11, 5] = -1.0 * L * L * c
    # x-z plane (w: 2,8; ry: 4,10)
    kg[2, 2] = kg[8, 8] = 36.0 * c
    kg[2, 8] = kg[8, 2] = -36.0 * c
    kg[2, 4] = kg[4, 2] = kg[2, 10] = kg[10, 2] = -3.0 * L * c
    kg[8, 4] = kg[4, 8] = kg[8, 10] = kg[10, 8] = 3.0 * L * c
    kg[4, 4] = kg[10, 10] = 4.0 * L * L * c
    kg[4, 10] = kg[10, 4] = -1.0 * L * L * c
    return kg


def _rotation_12x12(dx):
    L = float(np.linalg.norm(dx))
    ex = dx / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(ex[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ey = np.cross(ref, ex)
    ey = ey / np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    r3 = np.vstack([ex, ey, ez])
    T = np.zeros((12, 12), dtype=np.float64)
    for b in range(4):
        T[3 * b : 3 * b + 3, 3 * b : 3 * b + 3] = r3
    return T, L


def _homogenize_and_buckle_3d(nodes, lat, struts, E_gpa, nu_s, oval_ratio, sigma_y_mpa, timoshenko_mode=True):
    """Exact 3D periodic homogenization (6x6 C_eff) + multi-axial buckling + overlap & notch audit."""
    n_nodes = len(nodes)
    n_dof = 6 * n_nodes
    vol_cell = float(lat[0] * lat[1] * lat[2])
    G_gpa = E_gpa / (2.0 * (1.0 + nu_s))

    K_glob = np.zeros((n_dof, n_dof), dtype=np.float64)
    elem_data = []
    raw_vol = 0.0
    node_r_sum = np.zeros(n_nodes, dtype=np.float64)
    node_deg = np.zeros(n_nodes, dtype=np.int64)
    max_overhang_deg = 0.0

    for i, j, s, r, ftag in struts:
        shift_vec = np.array(s, dtype=np.float64) * lat
        dx = (nodes[j] + shift_vec) - nodes[i]
        T, L = _rotation_12x12(dx)
        if L < 1e-6:
            return None

        # Elliptical cross-section with equivalent area pi*r^2: a_y = r*sqrt(oval), a_z = r/sqrt(oval)
        a_y = r * math.sqrt(oval_ratio)
        a_z = r / math.sqrt(oval_ratio)
        A = math.pi * a_y * a_z
        Iy = 0.25 * math.pi * a_y * (a_z ** 3)
        Iz = 0.25 * math.pi * (a_y ** 3) * a_z
        J = (math.pi * (a_y ** 3) * (a_z ** 3)) / (a_y * a_y + a_z * a_z)

        if timoshenko_mode:
            # Exact chord-length 3D Timoshenko beam stiffness (preserves exact rigid translation & rotation invariance)
            ke_loc = _beam3d_local_stiffness(E_gpa, G_gpa, A, Iy, Iz, J, L, kappa=0.88)
        else:
            # Rigid-body-invariant pin-jointed slender truss proxy: exact axial E*A/L + 1e-4 rotational/bending reg
            ke_loc = _beam3d_local_stiffness(E_gpa, G_gpa, A, 1e-4 * Iy, 1e-4 * Iz, 1e-4 * J, L, kappa=0.88)

        ke_glob = T.T @ ke_loc @ T
        dofs = np.array(list(range(6 * i, 6 * i + 6)) + list(range(6 * j, 6 * j + 6)), dtype=np.int64)
        # Duplicate-safe periodic assembly (critical for self-loop SC struts where i == j)
        np.add.at(K_glob, (dofs[:, None], dofs[None, :]), ke_glob)

        raw_vol += A * L
        node_r_sum[i] += r
        node_r_sum[j] += r
        node_deg[i] += 1
        node_deg[j] += 1

        # Build-direction overhang angle from vertical (+z) axis for inclined 3D diagonal struts
        if ftag in ("bcc", "oct_z"):
            cos_v = abs(dx[2]) / L
            ang_from_z = math.degrees(math.acos(min(1.0, max(0.0, cos_v))))
            max_overhang_deg = max(max_overhang_deg, ang_from_z)

        elem_data.append((i, j, shift_vec, dx, L, T, ke_loc, ke_glob, A, Iy, Iz, r, dofs))

    # Finite-radius nodal junction overlap volume subtraction (important high-fidelity correction!)
    overlap_vol = 0.0
    for idx_n in range(n_nodes):
        if node_deg[idx_n] >= 2:
            r_avg = node_r_sum[idx_n] / float(node_deg[idx_n])
            overlap_vol += 0.42 * float(node_deg[idx_n] - 1.5) * (r_avg ** 3)
    true_vol = max(0.25 * raw_vol, raw_vol - (overlap_vol if timoshenko_mode else 0.0))
    rho_rel = true_vol / vol_cell

    # Pin translation of corner node 0 (DOFs 0,1,2) to remove rigid-body translation
    free_dofs = [d for d in range(n_dof) if d not in (0, 1, 2)]
    K_ff = K_glob[np.ix_(free_dofs, free_dofs)]
    # Check non-singularity
    spd_tol = 1e-10 if timoshenko_mode else 1e-14
    eig_min_k = float(np.min(np.linalg.eigvalsh(K_ff)))
    if eig_min_k <= spd_tol:
        return None

    # Macroscopic Voigt strain basis (6 modes: exx, eyy, ezz, gyz, gxz, gxy)
    def _strain_mat(v6):
        return np.array(
            [
                [v6[0], 0.5 * v6[5], 0.5 * v6[4]],
                [0.5 * v6[5], v6[1], 0.5 * v6[3]],
                [0.5 * v6[4], 0.5 * v6[3], v6[2]],
            ],
            dtype=np.float64,
        )

    # Assemble RHS for all 6 unit strain modes simultaneously
    rhs_all = np.zeros((n_dof, 6), dtype=np.float64)
    u_macro_elem = []
    for e_idx, (i, j, shift_vec, dx, L, T, ke_loc, ke_glob, A, Iy, Iz, r, dofs) in enumerate(elem_data):
        ue_macro = np.zeros((12, 6), dtype=np.float64)
        for m in range(6):
            v6 = np.zeros(6)
            v6[m] = 1.0
            eps_m = _strain_mat(v6)
            # Periodic jump delta_u = eps_m @ shift_vec applied at node j relative to i
            du_shift = eps_m @ shift_vec
            ue_macro[6:9, m] = du_shift
        fe = ke_glob @ ue_macro
        np.add.at(rhs_all, dofs, -fe)
        u_macro_elem.append(ue_macro)

    u_fluct = np.zeros((n_dof, 6), dtype=np.float64)
    u_fluct[free_dofs, :] = np.linalg.solve(K_ff, rhs_all[free_dofs, :])

    # Compute exact 6x6 homogenized stiffness tensor C_eff[m, n] = (1/V) * sum_e u_tot_m^T k_e u_tot_n
    C_eff = np.zeros((6, 6), dtype=np.float64)
    for e_idx, (i, j, shift_vec, dx, L, T, ke_loc, ke_glob, A, Iy, Iz, r, dofs) in enumerate(elem_data):
        u_tot = u_fluct[dofs, :] + u_macro_elem[e_idx]
        C_eff += (u_tot.T @ (ke_glob @ u_tot)) / vol_cell
    C_eff = 0.5 * (C_eff + C_eff.T)
    if float(np.min(np.linalg.eigvalsh(C_eff))) <= spd_tol:
        return None

    S_eff = np.linalg.inv(C_eff)
    Ex = 1.0 / S_eff[0, 0]
    Ey = 1.0 / S_eff[1, 1]
    Ez = 1.0 / S_eff[2, 2]
    Gyz = 1.0 / S_eff[3, 3]
    Gxz = 1.0 / S_eff[4, 4]
    Gxy = 1.0 / S_eff[5, 5]
    K_eff = float(np.sum(C_eff[:3, :3]) / 9.0)
    # Hashin-Shtrikman 3D upper bound for isotropic bulk modulus
    Ks = E_gpa / (3.0 * (1.0 - 2.0 * nu_s))
    Gs = G_gpa
    K_hs = (4.0 * Ks * Gs * rho_rel) / (4.0 * Gs + 3.0 * Ks * (1.0 - rho_rel))
    hs_ratio = K_eff / max(K_hs, 1e-12)
    zener_iso = (2.0 * Gxy) / max(0.5 * (C_eff[0, 0] + C_eff[1, 1]) - C_eff[0, 1], 1e-9)
    e_mean = (Ex + Ey + Ez) / 3.0
    g_mean = (Gxy + Gxz + Gyz) / 3.0
    # Exact SO(3)-invariant Mandel/Kelvin Frobenius distance to the closest isotropic 6x6 elasticity tensor
    s2 = math.sqrt(2.0)
    w_m = np.array([1.0, 1.0, 1.0, s2, s2, s2], dtype=np.float64)
    C_mandel = C_eff * np.outer(w_m, w_m)
    J_hyd = np.zeros((6, 6), dtype=np.float64)
    J_hyd[:3, :3] = 1.0 / 3.0
    K_dev = np.eye(6, dtype=np.float64) - J_hyd
    K_voigt = float(np.trace(J_hyd @ C_mandel) / 3.0)
    G_voigt = float(np.trace(K_dev @ C_mandel) / 10.0)
    C_iso_mandel = (3.0 * K_voigt) * J_hyd + (2.0 * G_voigt) * K_dev
    aniso_err = float(np.linalg.norm(C_mandel - C_iso_mandel) / max(np.linalg.norm(C_mandel), 1e-12))

    # Multi-axial buckling & fillet-knockdown yield under:
    # Load case 1: uniaxial z-compression (sigma_zz = -1 GPa)
    # Load case 2: combined compression + shear (sigma_zz = -1 GPa, tau_xz = 0.35 GPa)
    load_cases = [
        np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, -1.0, 0.0, 0.35, 0.0]),
    ]
    min_buckling_mpa = 1e9
    min_yield_mpa = 1e9
    for sig_vec in load_cases:
        eps_mac = S_eff @ sig_vec
        Kg_glob = np.zeros((n_dof, n_dof), dtype=np.float64)
        local_euler_crit = 1e9
        max_stress_env_per_gpa = 0.0

        for e_idx, (i, j, shift_vec, dx, L, T, ke_loc, ke_glob, A, Iy, Iz, r, dofs) in enumerate(elem_data):
            u_tot_e = (u_fluct[dofs, :] + u_macro_elem[e_idx]) @ eps_mac
            u_loc = T @ u_tot_e
            f_loc = ke_loc @ u_loc
            N_ax = 0.5 * (f_loc[6] - f_loc[0])  # axial tension (>0) or compression (<0)
            if timoshenko_mode:
                kg_loc = _beam3d_local_geo_stiffness(N_ax, L)
                np.add.at(Kg_glob, (dofs[:, None], dofs[None, :]), T.T @ kg_loc @ T)

            # Local strut shear-corrected Euler-Engesser buckling for compressed members
            if N_ax < -1e-12:
                I_min = min(Iy, Iz)
                L_eff = 0.72 * L if timoshenko_mode else L  # semi-rigid frame end restraint
                P_eul = (math.pi ** 2) * E_gpa * I_min / (L_eff * L_eff)
                if timoshenko_mode:
                    P_eng = P_eul / (1.0 + P_eul / max(0.88 * G_gpa * A, 1e-12))
                else:
                    P_eng = P_eul
                lam_loc = P_eng / (-N_ax)
                local_euler_crit = min(local_euler_crit, lam_loc)

            # Conservative combined stress envelope (axial + peak biaxial bending + peak shear/torsion)
            sig_ax = abs(N_ax) / A
            a_y_e = r * math.sqrt(oval_ratio)
            a_z_e = r / math.sqrt(oval_ratio)
            a_maj, a_min = (a_y_e, a_z_e) if a_y_e >= a_z_e else (a_z_e, a_y_e)
            sig_b1 = abs(f_loc[4]) * a_z_e / max(Iy, 1e-12) + abs(f_loc[5]) * a_y_e / max(Iz, 1e-12)
            sig_b2 = abs(f_loc[10]) * a_z_e / max(Iy, 1e-12) + abs(f_loc[11]) * a_y_e / max(Iz, 1e-12)
            sig_bend = max(sig_b1, sig_b2)
            v_shear = max(math.hypot(f_loc[1], f_loc[2]), math.hypot(f_loc[7], f_loc[8]))
            tau_shear = (4.0 / 3.0) * v_shear / A
            t_torq = 0.5 * (abs(f_loc[3]) + abs(f_loc[9]))
            tau_tors = (2.0 * t_torq) / max(math.pi * a_maj * (a_min ** 2), 1e-12)
            sig_env = math.sqrt((sig_ax + sig_bend) ** 2 + 3.0 * ((tau_shear + tau_tors) ** 2))
            # Empirical AM joint fillet stress concentration proxy K_t
            kt_notch = (1.0 + 0.55 * ((r / 0.025) ** 0.35)) if timoshenko_mode else 1.0
            max_stress_env_per_gpa = max(max_stress_env_per_gpa, kt_notch * sig_env)

        # Cooperative 3D frame buckling eigenvalue: K_ff v = lambda (-Kg_ff) v
        coop_crit = local_euler_crit
        if timoshenko_mode:
            Kg_ff = -Kg_glob[np.ix_(free_dofs, free_dofs)]
            Kg_ff = 0.5 * (Kg_ff + Kg_ff.T)
            try:
                # Solve generalized eigenvalues of (Kg_ff, K_ff): max pos mu = 1/lambda_crit
                mu_vals = eigh(Kg_ff, K_ff, eigvals_only=True)
            except Exception:
                return None
            mu_max = float(np.max(mu_vals))
            if mu_max > 1e-12:
                coop_crit = min(coop_crit, 1.0 / mu_max)

        # Convert critical load factor (per 1 GPa macro stress) to MPa
        min_buckling_mpa = min(min_buckling_mpa, coop_crit * 1000.0)
        if max_stress_env_per_gpa > 1e-12:
            min_yield_mpa = min(min_yield_mpa, (sigma_y_mpa / max_stress_env_per_gpa))

    return {
        "rho_rel": float(rho_rel),
        "K_eff_gpa": float(K_eff),
        "K_hs_gpa": float(K_hs),
        "hs_ratio": float(hs_ratio),
        "E_mean_gpa": float(e_mean),
        "G_mean_gpa": float(g_mean),
        "aniso_err": float(aniso_err),
        "zener_iso": float(zener_iso),
        "buckling_mpa": float(min_buckling_mpa),
        "yield_mpa": float(min_yield_mpa),
        "spec_buckling": float(min_buckling_mpa / max(rho_rel, 1e-4)),
        "max_overhang_deg": float(max_overhang_deg),
        "C_eff": C_eff,
    }


def self_test():
    # 1. Exact element 6-DOF rigid-body translation & rotation zero-energy invariance
    L_rb = 1.25
    ke_rb = _beam3d_local_stiffness(114.0, 114.0 / (2.0 * 1.34), 0.005, 1.8e-6, 2.2e-6, 4.0e-6, L_rb, kappa=0.88)
    rb_modes = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],      # tx
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],      # ty
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],      # tz
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],      # rx
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -L_rb, 0.0, 1.0, 0.0],    # ry (rotates +x toward -z)
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, L_rb, 0.0, 0.0, 0.0, 1.0],     # rz (rotates +x toward +y)
        ],
        dtype=np.float64,
    ).T
    rigid_body_err = float(np.linalg.norm(ke_rb @ rb_modes) / max(np.linalg.norm(ke_rb), 1e-12))

    # 2. Symmetry, SPD, and strict Hashin-Shtrikman compliance on a rich 3D cell
    vals = {
        "r_sc_z": 0.045, "r_sc_xy": 0.042, "r_bcc": 0.038,
        "r_oct_xy": 0.034, "r_oct_z": 0.036, "r_sub": 0.025,
        "oval_ratio": 1.05, "c_over_a": 1.02, "shift_face": 0.02, "shift_body": -0.02,
    }
    nodes, lat, struts = _build_3d_periodic_cell(vals)
    res = _homogenize_and_buckle_3d(nodes, lat, struts, 114.0, 0.34, 1.05, 880.0, timoshenko_mode=True)
    assert res is not None
    c_mat = res["C_eff"]
    sym_err = float(np.max(np.abs(c_mat - c_mat.T)))
    min_eig = float(np.min(np.linalg.eigvalsh(c_mat)))
    hs_ok = bool(res["K_eff_gpa"] <= res["K_hs_gpa"] + 1e-9)

    # 3. Exact isolated slender vertical column axial modulus & Euler buckling limit + periodic self-loop consistency
    nodes_sc = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    lat_sc = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    r_sl = 0.01
    struts_sc = [
        (0, 0, (1, 0, 0), r_sl, "sc_xy"),
        (0, 0, (0, 1, 0), r_sl, "sc_xy"),
        (0, 0, (0, 0, 1), r_sl, "sc_z"),
    ]
    res_sc = _homogenize_and_buckle_3d(nodes_sc, lat_sc, struts_sc, 100.0, 0.30, 1.0, 500.0, timoshenko_mode=False)
    e_exact = 100.0 * math.pi * (r_sl ** 2)
    sc_err = abs(res_sc["E_mean_gpa"] - e_exact) / e_exact
    # Compare 1-node self-loop Timoshenko SC cell against an explicit 2x1x1 doubled periodic cell
    res_sc_t1 = _homogenize_and_buckle_3d(nodes_sc, lat_sc, struts_sc, 100.0, 0.30, 1.0, 500.0, timoshenko_mode=True)
    nodes_sc2 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    lat_sc2 = np.array([2.0, 1.0, 1.0], dtype=np.float64)
    struts_sc2 = [
        (0, 1, (0, 0, 0), r_sl, "sc_xy"),
        (1, 0, (1, 0, 0), r_sl, "sc_xy"),
        (0, 0, (0, 1, 0), r_sl, "sc_xy"),
        (1, 1, (0, 1, 0), r_sl, "sc_xy"),
        (0, 0, (0, 0, 1), r_sl, "sc_z"),
        (1, 1, (0, 0, 1), r_sl, "sc_z"),
    ]
    res_sc_t2 = _homogenize_and_buckle_3d(nodes_sc2, lat_sc2, struts_sc2, 100.0, 0.30, 1.0, 500.0, timoshenko_mode=True)
    self_loop_err = float(np.max(np.abs(res_sc_t1["C_eff"] - res_sc_t2["C_eff"])) / max(np.max(np.abs(res_sc_t1["C_eff"])), 1e-12))

    # Exact Euler buckling stress = pi^2 * E * I / L^2 = pi^2 * 100 * (pi*r^4/4) GPa -> MPa
    p_eul_exact_mpa = (math.pi ** 2) * 100.0 * (0.25 * math.pi * (r_sl ** 4)) * 1000.0
    euler_buck_err = abs(res_sc["buckling_mpa"] - p_eul_exact_mpa) / p_eul_exact_mpa
    # Exact Timoshenko Engesser shear-corrected buckling on a stocky vertical column (r = 0.08, L = 1.0, L_eff = 0.72)
    r_st = 0.08
    struts_st = [(0, 0, (1, 0, 0), r_st, "sc_xy"), (0, 0, (0, 1, 0), r_st, "sc_xy"), (0, 0, (0, 0, 1), r_st, "sc_z")]
    res_st = _homogenize_and_buckle_3d(nodes_sc, lat_sc, struts_st, 100.0, 0.30, 1.0, 5000.0, timoshenko_mode=True)
    A_st = math.pi * (r_st ** 2)
    I_st = 0.25 * math.pi * (r_st ** 4)
    G_st = 100.0 / (2.0 * 1.30)
    P_eul_st = (math.pi ** 2) * 100.0 * I_st / ((0.72 * 1.0) ** 2)
    P_eng_exact_mpa = (P_eul_st / (1.0 + P_eul_st / (0.88 * G_st * A_st))) * 1000.0
    engesser_buck_err = abs(res_st["buckling_mpa"] - P_eng_exact_mpa) / P_eng_exact_mpa
    # Independent cooperative periodic buckling check: 2-node vertical periodic column with weak lateral bracing
    # at mid-node (z=0.5) so cooperative global sway eigenmode governs strictly before local half-member Engesser!
    nodes_coop = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]], dtype=np.float64)
    r_col, r_lat = 0.04, 0.008
    struts_coop = [
        (0, 1, (0, 0, 0), r_col, "sc_z"),
        (1, 0, (0, 0, 1), r_col, "sc_z"),
        (0, 0, (1, 0, 0), r_col, "sc_xy"),
        (0, 0, (0, 1, 0), r_col, "sc_xy"),
        (1, 1, (1, 0, 0), r_lat, "sc_xy"),
        (1, 1, (0, 1, 0), r_lat, "sc_xy"),
    ]
    res_coop = _homogenize_and_buckle_3d(nodes_coop, lat_sc, struts_coop, 100.0, 0.30, 1.0, 5000.0, timoshenko_mode=True)
    I_c = 0.25 * math.pi * (r_col ** 4)
    A_c = math.pi * (r_col ** 2)
    P_eul_half = (math.pi ** 2) * 100.0 * I_c / ((0.72 * 0.5) ** 2)
    P_eng_half_mpa = (P_eul_half / (1.0 + P_eul_half / (0.88 * G_st * A_c))) * 1000.0
    P_fixed_fixed_mpa = 4.0 * (math.pi ** 2) * 100.0 * I_c / (1.0 ** 2) * 1000.0
    coop_governs_ok = bool(
        res_coop is not None
        and res_coop["buckling_mpa"] < 0.65 * P_eng_half_mpa
        and abs(res_coop["buckling_mpa"] - P_fixed_fixed_mpa) / P_fixed_fixed_mpa < 0.12
    )
    # Also verify rigid-body invariance of the low-fidelity truss element
    ke_lf_rb = _beam3d_local_stiffness(114.0, 114.0 / (2.0 * 1.34), 0.005, 1.8e-10, 2.2e-10, 4.0e-10, L_rb, kappa=0.88)
    lf_rb_err = float(np.linalg.norm(ke_lf_rb @ rb_modes) / max(np.linalg.norm(ke_lf_rb), 1e-12))
    passed = (
        rigid_body_err < 1e-12
        and lf_rb_err < 1e-12
        and sym_err < 1e-12
        and min_eig > 0.0
        and hs_ok
        and sc_err < 1e-4
        and self_loop_err < 1e-10
        and euler_buck_err < 1e-3
        and engesser_buck_err < 1e-3
        and coop_governs_ok
    )
    return {
        "passed": bool(passed),
        "rigid_body_invariance_err": rigid_body_err,
        "lf_truss_rigid_body_err": lf_rb_err,
        "c_eff_sym_err": sym_err,
        "c_eff_min_eig": min_eig,
        "hs_bound_satisfied": hs_ok,
        "hs_ratio_sample": res["hs_ratio"],
        "slender_sc_modulus_rel_err": float(sc_err),
        "periodic_self_loop_rel_err": self_loop_err,
        "slender_euler_buckling_rel_err": float(euler_buck_err),
        "stocky_engesser_buckling_rel_err": float(engesser_buck_err),
        "cooperative_buckling_governs_ok": coop_governs_ok,
        "cooperative_buckling_mpa": float(res_coop["buckling_mpa"]) if res_coop is not None else 0.0,
    }


def verify(candidate):
    if not isinstance(candidate, dict):
        return {
            "passed": False, "primary_score": 0.0, "min_margin": -1.0,
            "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
            "reasons": ["candidate must be a dict"],
        }
    mat_name = candidate.get("material")
    if not isinstance(mat_name, str) or mat_name not in AM_MATERIALS:
        return {
            "passed": False, "primary_score": 0.0, "min_margin": -1.0,
            "margins": {"material_catalog": -1.0}, "metrics": {}, "descriptors": {},
            "reasons": ["invalid AM base material"],
        }
    bounds = CONFIG["bounds"]
    vals = {}
    bm_min = 1e9
    for k in CONT_KEYS:
        if k not in candidate:
            return {
                "passed": False, "primary_score": 0.0, "min_margin": -1.0,
                "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
                "reasons": [f"missing key: {k}"],
            }
        raw = candidate[k]
        if not isinstance(raw, (int, float)) or isinstance(raw, bool):
            return {
                "passed": False, "primary_score": 0.0, "min_margin": -1.0,
                "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
                "reasons": [f"non-numeric value for {k}"],
            }
        try:
            v = float(raw)
        except OverflowError:
            v = float("inf")
        if not math.isfinite(v):
            return {
                "passed": False, "primary_score": 0.0, "min_margin": -1.0,
                "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
                "reasons": [f"non-finite value for {k}"],
            }
        lo, hi = float(bounds[k][0]), float(bounds[k][1])
        bm = max(-1e6, min(v - lo, hi - v) / max(hi - lo, 1e-9))
        if not math.isfinite(bm):
            bm = -1e6
        if bm < bm_min:
            bm_min = bm
        vals[k] = v
    if bm_min < 0.0:
        return {
            "passed": False, "primary_score": 0.0, "min_margin": float(bm_min),
            "margins": {"bounds": float(bm_min)}, "metrics": {}, "descriptors": {},
            "reasons": ["parameter out of schema bounds"],
        }

    E_gpa, nu_s, rho_s, sig_y, mat_min_r = AM_MATERIALS[mat_name]
    eps_tol = float(CONFIG["perturbation_frac"])
    r_keys = ("r_sc_z", "r_sc_xy", "r_bcc", "r_oct_xy", "r_oct_z", "r_sub")
    min_r = min(vals[k] for k in r_keys)
    max_r = max(vals[k] for k in r_keys)
    r_ratio = max_r / max(min_r, 1e-6)

    # Nominal + 4 LPBF AM erosion/swell & vertex-shift tolerance corners
    corner_specs = [
        (1.0, 0.0),
        (1.0 - eps_tol, +0.008),
        (1.0 + eps_tol, -0.008),
        (1.0 - eps_tol, -0.008),
        (1.0 + eps_tol, +0.008),
    ]
    evs = []
    evs_lf = []
    wc_min_r = 1e9
    for s_r, d_sh in corner_specs:
        vc = dict(vals)
        for rk in r_keys:
            vc[rk] = max(0.008, vals[rk] * s_r)
            if vc[rk] < wc_min_r:
                wc_min_r = vc[rk]
        vc["shift_face"] = vals["shift_face"] + d_sh
        vc["shift_body"] = vals["shift_body"] - d_sh
        nodes, lat, struts = _build_3d_periodic_cell(vc)
        ev = _homogenize_and_buckle_3d(nodes, lat, struts, E_gpa, nu_s, vc["oval_ratio"], sig_y, timoshenko_mode=True)
        if ev is None:
            return {
                "passed": False, "primary_score": 0.0, "min_margin": -1.0,
                "margins": {"stiffness_spd": -1.0}, "metrics": {}, "descriptors": {},
                "reasons": ["singular 3D periodic stiffness matrix or buckling eigensolver failure"],
            }
        evs.append(ev)
        ev_lf = _homogenize_and_buckle_3d(nodes, lat, struts, E_gpa, nu_s, vc["oval_ratio"], sig_y, timoshenko_mode=False)
        evs_lf.append(ev_lf)

    nom = evs[0]
    wc_hs = min(e["hs_ratio"] for e in evs)
    wc_buck = min(e["buckling_mpa"] for e in evs)
    wc_yield = min(e["yield_mpa"] for e in evs)
    wc_rho = max(e["rho_rel"] for e in evs)
    wc_aniso = max(e["aniso_err"] for e in evs)
    wc_overhang = max(e["max_overhang_deg"] for e in evs)
    # Per-corner specific strength (kN*m/kg) before taking worst-case minimum across corners
    corner_ss = [
        min(e["buckling_mpa"], e["yield_mpa"]) / max(e["rho_rel"] * (rho_s / 1000.0), 1e-4)
        for e in evs
    ]
    wc_spec_strength = float(min(corner_ss))
    nom_spec_strength = float(corner_ss[0])

    t_hs = float(CONFIG["target_min_hs_ratio"])
    t_ss = float(CONFIG["target_min_spec_strength"])
    t_rho = float(CONFIG["max_rho_rel"])
    t_aniso = float(CONFIG["target_max_aniso_err"])
    t_oh = float(CONFIG["max_overhang_deg"])
    t_rr = float(CONFIG["max_radius_ratio"])

    margins = {
        "wc_hs_ratio": (wc_hs - t_hs) / max(t_hs, 0.1),
        "wc_spec_strength": (wc_spec_strength - t_ss) / max(t_ss, 10.0),
        "max_rho_rel": (t_rho - wc_rho) / max(t_rho, 0.1),
        "wc_aniso_err": (t_aniso - wc_aniso) / max(t_aniso, 0.08),
        "max_overhang_deg": (t_oh - wc_overhang) / max(t_oh, 10.0),
        "min_printable_radius": (wc_min_r - mat_min_r) / max(mat_min_r, 0.01),
        "max_radius_ratio": (t_rr - r_ratio) / max(t_rr, 1.0),
    }
    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    nom_score = 0.55 * nom["hs_ratio"] + 0.45 * (nom_spec_strength / 100.0)
    wc_score = 0.55 * wc_hs + 0.45 * (wc_spec_strength / 100.0)
    lf_valid = all(e is not None for e in evs_lf)
    if lf_valid:
        lf_wc_hs = min(e["hs_ratio"] for e in evs_lf)
        lf_wc_rho = max(e["rho_rel"] for e in evs_lf)
        lf_wc_aniso = max(e["aniso_err"] for e in evs_lf)
        lf_wc_oh = max(e["max_overhang_deg"] for e in evs_lf)
        lf_corner_ss = [
            min(e["buckling_mpa"], e["yield_mpa"]) / max(e["rho_rel"] * (rho_s / 1000.0), 1e-4)
            for e in evs_lf
        ]
        lf_wc_ss = float(min(lf_corner_ss))
        lf_score = 0.55 * lf_wc_hs + 0.45 * (lf_wc_ss / 100.0)
    else:
        lf_wc_hs, lf_wc_rho, lf_wc_aniso, lf_wc_oh, lf_wc_ss, lf_score = 0.0, 1.0, 1.0, 90.0, 0.0, 0.0
    score_gap_rel = abs(lf_score - wc_score) / max(abs(wc_score), 0.1)
    ss_gap_rel = abs(lf_wc_ss - wc_spec_strength) / max(abs(wc_spec_strength), 1.0)
    rel_disc = max(score_gap_rel, ss_gap_rel)

    return {
        "passed": passed,
        "primary_score": float(wc_score),
        "nominal_score": float(nom_score),
        "worst_case_score": float(wc_score),
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "wc_hs_ratio": float(wc_hs),
            "wc_buckling_mpa": float(wc_buck),
            "wc_yield_mpa": float(wc_yield),
            "wc_spec_strength_knm_kg": float(wc_spec_strength),
            "wc_rho_rel": float(wc_rho),
            "wc_aniso_err": float(wc_aniso),
            "wc_overhang_deg": float(wc_overhang),
            "wc_min_strut_radius": float(wc_min_r),
            "radius_ratio": float(r_ratio),
        },
        "descriptors": {
            "material": mat_name,
            "wc_rho_rel": float(wc_rho),
            "min_strut_radius": float(min_r),
            "wc_min_strut_radius": float(wc_min_r),
            "radius_ratio": float(r_ratio),
            "wc_overhang_deg": float(wc_overhang),
            "c_over_a": float(vals["c_over_a"]),
        },
        "fidelity_diagnostics": {
            "mechanism": "matched_corner_3d_timoshenko_frame_nodal_overlap_and_fillet_buckling_knockdown",
            "low_fid_score": float(lf_score),
            "high_fid_score": float(wc_score),
            "low_fid_wc_spec_strength": float(lf_wc_ss),
            "high_fid_wc_spec_strength": float(wc_spec_strength),
            "rel_discrepancy": float(rel_disc),
            "low_fid_would_pass": bool(
                lf_valid
                and lf_wc_hs >= t_hs
                and lf_wc_ss >= t_ss
                and lf_wc_rho <= t_rho
                and lf_wc_aniso <= t_aniso
                and lf_wc_oh <= t_oh
                and wc_min_r >= mat_min_r
                and r_ratio <= t_rr
            ),
            "high_fid_passed": passed,
        },
        "reasons": reasons,
    }
'''


def _compile_ns() -> dict[str, Any]:
    ns: dict[str, Any] = {}
    dummy_cfg = {
        "bounds": {k: list(b) for k, b in zip(_CONT_KEYS, _CONT_BOUNDS)},
        "perturbation_frac": 0.06,
        "target_min_hs_ratio": 0.50, "target_min_spec_strength": 50.0,
        "max_rho_rel": 0.25, "target_max_aniso_err": 0.25,
        "max_overhang_deg": 62.0, "max_radius_ratio": 3.5,
    }
    src = _VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(dummy_cfg))
    exec(compile(src, "architected_3d_truss_synth.py", "exec"), ns)
    return ns


def synthesize_architected_3d_truss_buckling_metamaterial(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
) -> SynthesizedDraft:
    """Synthesize an 11-parameter 3D periodic Timoshenko homogenization + buckling frontier task."""
    hc = hardness or HardnessConfig(
        hardness_level=2,
        target_tightness=0.95,
        perturbation_frac=0.06,
        n_coupled_objectives=4,
        de_cliche_seed=1,
    )
    rng = np.random.default_rng(int(seed + 223 * hc.de_cliche_seed + 31 * hc.hardness_level))

    eps_tol = float(np.clip(hc.perturbation_frac, 0.04, 0.085))
    max_rho_rel = round(float(rng.uniform(0.20, 0.26)), 3)
    max_overhang = round(float(rng.uniform(58.0, 62.5)), 1)
    max_r_ratio = round(float(rng.uniform(3.1, 3.6)), 2)

    ns = _compile_ns()
    build_cell = ns["_build_3d_periodic_cell"]
    homog_buckle = ns["_homogenize_and_buckle_3d"]
    am_mats = ns["AM_MATERIALS"]

    lo_v = np.array([b[0] for b in _CONT_BOUNDS], dtype=np.float64)
    hi_v = np.array([b[1] for b in _CONT_BOUNDS], dtype=np.float64)
    r_keys = ("r_sc_z", "r_sc_xy", "r_bcc", "r_oct_xy", "r_oct_z", "r_sub")

    corner_specs = [
        (1.0, 0.0),
        (1.0 - eps_tol, +0.008),
        (1.0 + eps_tol, -0.008),
        (1.0 - eps_tol, -0.008),
        (1.0 + eps_tol, +0.008),
    ]

    def _eval_vec(mat_name: str, x: np.ndarray, tol_mode: bool = True) -> dict[str, float] | None:
        vals = {k: float(v) for k, v in zip(_CONT_KEYS, x)}
        E_gpa, nu_s, rho_s, sig_y, min_r_req = am_mats[mat_name]
        min_r = min(vals[k] for k in r_keys)
        max_r = max(vals[k] for k in r_keys)
        r_rat = max_r / max(min_r, 1e-6)
        cs = corner_specs if tol_mode else [corner_specs[0]]
        evs = []
        for s_r, d_sh in cs:
            vc = dict(vals)
            for rk in r_keys:
                vc[rk] = max(0.008, vals[rk] * s_r)
            vc["shift_face"] = vals["shift_face"] + d_sh
            vc["shift_body"] = vals["shift_body"] - d_sh
            nodes, lat, struts = build_cell(vc)
            ev = homog_buckle(nodes, lat, struts, E_gpa, nu_s, vc["oval_ratio"], sig_y, timoshenko_mode=True)
            if ev is None:
                return None
            evs.append(ev)
        corner_ss = [
            min(e["buckling_mpa"], e["yield_mpa"]) / max(e["rho_rel"] * (rho_s / 1000.0), 1e-4)
            for e in evs
        ]
        wc_rho = max(e["rho_rel"] for e in evs)
        wc_min_r = max(0.008, min_r * (1.0 - eps_tol))
        return {
            "wc_hs": float(min(e["hs_ratio"] for e in evs)),
            "wc_ss": float(min(corner_ss)),
            "wc_rho": float(wc_rho),
            "wc_aniso": float(max(e["aniso_err"] for e in evs)),
            "wc_oh": float(max(e["max_overhang_deg"] for e in evs)),
            "min_r": float(wc_min_r),
            "min_r_req": float(min_r_req),
            "r_rat": float(r_rat),
        }

    def _make_loss(mat_name: str, tol_mode: bool = True, strict_feas: bool = False):
        def _loss(x: np.ndarray) -> float:
            xc = np.clip(x, lo_v, hi_v)
            ev = _eval_vec(mat_name, xc, tol_mode=tol_mode)
            if ev is None:
                return 40.0
            pen = 0.0
            rho_lim = max_rho_rel * (0.996 if strict_feas else 0.990)
            oh_lim = max_overhang - (0.10 if strict_feas else 0.35)
            mr_lim = ev["min_r_req"] * (1.005 if strict_feas else 1.018)
            rr_lim = max_r_ratio * (0.995 if strict_feas else 0.985)
            an_lim = 0.16 if strict_feas else 0.14
            if ev["wc_rho"] > rho_lim:
                pen += 40.0 * (ev["wc_rho"] - rho_lim) + 0.5
            if ev["wc_oh"] > oh_lim:
                pen += 0.5 * (ev["wc_oh"] - oh_lim) + 0.5
            if ev["min_r"] < mr_lim:
                pen += 90.0 * (mr_lim - ev["min_r"]) + 0.5
            if ev["r_rat"] > rr_lim:
                pen += 2.5 * (ev["r_rat"] - rr_lim) + 0.4
            if ev["wc_aniso"] > an_lim:
                pen += 8.0 * (ev["wc_aniso"] - an_lim) + 0.3
            score = 1.65 * ev["wc_hs"] + 0.015 * ev["wc_ss"] - 0.55 * ev["wc_aniso"]
            return (15.0 + pen - 0.05 * score) if pen > 0.0 else -score
        return _loss

    # Evaluate promising AM alloys (Ti6Al4V / Inconel718 / AlSi10Mg) via DE + Powell + Nelder-Mead
    cand_mats = ["Ti6Al4V", "Inconel718", "AlSi10Mg"]
    if incumbent_witness is not None:
        im = str(incumbent_witness.get("material", ""))
        if im in _AM_MATERIALS and im not in cand_mats:
            cand_mats.insert(0, im)

    basins: list[tuple[float, str, np.ndarray, bool]] = []
    if incumbent_witness is not None:
        im = str(incumbent_witness.get("material", ""))
        if im in _AM_MATERIALS and all(k in incumbent_witness for k in _CONT_KEYS):
            ix = np.clip(np.array([float(incumbent_witness[k]) for k in _CONT_KEYS], dtype=np.float64), lo_v, hi_v)
            basins.append((_make_loss(im, True, strict_feas=True)(ix), im, ix, True))

    for m_idx, m_name in enumerate(cand_mats):
        res_de = differential_evolution(
            _make_loss(m_name, tol_mode=False),
            bounds=_CONT_BOUNDS,
            seed=int(seed + 43 * m_idx + 11 * hc.hardness_level),
            maxiter=24,
            popsize=10,
            tol=2e-3,
            polish=False,
        )
        xc = np.clip(res_de.x, lo_v, hi_v)
        fc = _make_loss(m_name, tol_mode=True)(xc)
        basins.append((fc, m_name, xc, False))

    basins.sort(key=lambda item: item[0])
    best_f = 1e9
    best_mat = basins[0][1]
    best_x = basins[0][2]
    best_strict = basins[0][3]

    for f0, m_name, x0, sf in basins[:2]:
        lfn = _make_loss(m_name, tol_mode=True, strict_feas=sf)
        rp = minimize(lfn, x0, method="Powell", bounds=_CONT_BOUNDS, options={"maxfev": 150, "ftol": 5e-4})
        xc = np.clip(rp.x if rp.fun < f0 else x0, lo_v, hi_v)
        fc = lfn(xc)
        if fc < best_f:
            best_f, best_mat, best_x, best_strict = fc, m_name, xc.copy(), sf

    lfin = _make_loss(best_mat, tol_mode=True, strict_feas=best_strict)
    rnm = minimize(lfin, best_x, method="Nelder-Mead", options={"maxfev": 120, "xatol": 1e-3, "fatol": 5e-4})
    x_nm = np.clip(rnm.x, lo_v, hi_v)
    if lfin(x_nm) < best_f:
        best_x = x_nm

    witness_solution: dict[str, Any] = {
        "material": best_mat,
        **{k: round(float(v), 5) for k, v in zip(_CONT_KEYS, best_x)},
    }
    w_eval = _eval_vec(best_mat, np.array([witness_solution[k] for k in _CONT_KEYS], dtype=np.float64), tol_mode=True)
    assert w_eval is not None

    # Tight Frontier Carving (97.5% - 98.4% of witness frontier; smooth margin >= 0.016)
    t = float(np.clip(hc.target_tightness, 0.30, 0.985))
    carve = 0.92 + 0.065 * t  # 0.982 at t=0.95
    target_min_hs = round(w_eval["wc_hs"] * carve, 4)
    target_min_ss = round(w_eval["wc_ss"] * carve, 2)
    target_max_aniso = round(w_eval["wc_aniso"] + max(0.012, 0.015 + 0.045 * (1.0 - t)), 4)

    config = {
        "bounds": {k: [float(b[0]), float(b[1])] for k, b in zip(_CONT_KEYS, _CONT_BOUNDS)},
        "perturbation_frac": eps_tol,
        "target_min_hs_ratio": target_min_hs,
        "target_min_spec_strength": target_min_ss,
        "max_rho_rel": max_rho_rel,
        "target_max_aniso_err": target_max_aniso,
        "max_overhang_deg": max_overhang,
        "max_radius_ratio": max_r_ratio,
    }
    verifier_source = _VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True))

    candidate_schema: dict[str, Any] = {
        "type": "object",
        "required": ["material", *list(_CONT_KEYS)],
        "properties": {
            "material": {"type": "string", "enum": list(_AM_MATERIALS), "description": "Additive manufacturing base material."},
            "r_sc_z": {"type": "number", "minimum": 0.018, "maximum": 0.085, "description": "Vertical simple-cubic strut radius / cell pitch."},
            "r_sc_xy": {"type": "number", "minimum": 0.018, "maximum": 0.080, "description": "Horizontal simple-cubic strut radius / cell pitch."},
            "r_bcc": {"type": "number", "minimum": 0.018, "maximum": 0.082, "description": "Body-diagonal BCC strut radius / cell pitch."},
            "r_oct_xy": {"type": "number", "minimum": 0.016, "maximum": 0.075, "description": "Face-diagonal (0,1) and xz-yz face-bridging (2,3) octet strut radius / cell pitch."},
            "r_oct_z": {"type": "number", "minimum": 0.016, "maximum": 0.078, "description": "Out-of-plane octet diagonal strut radius / cell pitch."},
            "r_sub": {"type": "number", "minimum": 0.012, "maximum": 0.055, "description": "Hierarchical face-to-body cross-brace radius / cell pitch."},
            "oval_ratio": {"type": "number", "minimum": 0.72, "maximum": 1.38, "description": "Elliptical cross-section aspect ratio a_y/a_z."},
            "c_over_a": {"type": "number", "minimum": 0.78, "maximum": 1.28, "description": "Periodic unit-cell vertical aspect ratio L_z / L_xy."},
            "shift_face": {"type": "number", "minimum": -0.08, "maximum": 0.08, "description": "Periodic face-center nodal offset."},
            "shift_body": {"type": "number", "minimum": -0.08, "maximum": 0.08, "description": "Periodic body-center nodal offset."},
        },
    }

    title = (
        f"3D Multi-Scale Architected Lattice Normalized Stiffness & Buckling "
        f"(rho<={max_rho_rel:.3f}, HS>={target_min_hs:.4f})"
    )
    problem_statement = (
        f"## {title}\n\n"
        f"Design a compact 11-parameter (`1` discrete additive-manufacturing base material in `{list(_AM_MATERIALS)}` "
        f"+ `10` continuous dimensionless multi-scale strut-radius `r/a`, elliptical cross-section, cell-stretch, and "
        f"periodic nodal-shift parameters) 3D periodic compound SC+BCC+Octet+Cross-Brace architected lattice "
        f"metamaterial on lattice vectors `(1, 1, c_over_a)`.\n\n"
        f"### High-Fidelity 3D Timoshenko Frame, Multi-Axial Buckling & AM Printability Requirements\n"
        f"The periodic 5-node compound unit cell (corner, 3 shifted face centers, and shifted body center with welded "
        f"6-DOF rotational continuity) combines simple-cubic, BCC, octet, and face-to-body cross-brace struts of "
        f"elliptical cross-section (`area = pi*r^2`, aspect ratio `oval_ratio`, oriented by an internal "
        f"direction-dependent reference-axis convention that can switch principal axes for near-vertical struts). "
        f"Base-material elastic, density, yield, "
        f"and minimum-gauge constants, along with the exact periodic strut-connectivity and empirical junction/fillet "
        f"knockdown coefficients, are calibrated inside the physical oracle. Mechanical response is evaluated by "
        f"**3D periodic 6-DOF Timoshenko beam-frame homogenization** (1 beam element per strut, affine periodic jump "
        f"with fixed corner translation gauge), an **empirical nodal-overlap volume subtraction proxy**, a "
        f"**beam-resultant combined stress proxy** (combining axial, biaxial bending, transverse shear, and torsion "
        f"resultants scaled by an empirical AM fillet multiplier rather than a resolved 3D continuum yield bound), "
        f"and **primitive-cell-periodic cooperative buckling** (axial prestress at fixed macroscopic strain) combined "
        f"with **local member shear-corrected Euler-Engesser buckling** under BOTH uniaxial compression "
        f"(`sigma_zz = -1`) AND oblique compression+shear (`tau_xz / |sigma_zz| = 0.35`). All requirements below must "
        f"hold simultaneously across the nominal geometry AND all 4 signed LPBF tolerance corners "
        f"(`(r_scale, shift_delta) = (1-eps, +0.008), (1+eps, -0.008), (1-eps, -0.008), (1+eps, +0.008)` with "
        f"`eps = {eps_tol*100:.1f}%`, applied as `shift_face + shift_delta`, `shift_body - shift_delta`, and eroded radii "
        f"floored at `0.008`):\n"
        f"1. **Normalized Uniform-Dilation Stiffness Target**: worst-case `K_eff / K_HS(rho_rel) >= {target_min_hs:.4f}` "
        f"where `K_eff = sum(C_eff[:3,:3]) / 9` is the uniform-dilation bulk stiffness normalized by the isotropic "
        f"solid-void Hashin-Shtrikman upper reference `K_HS(rho_rel)` at overlap-adjusted density.\n"
        f"2. **Per-Corner Multi-Axial Specific Strength**: worst-case over corners of "
        f"`min(sigma_buckling, sigma_yield_proxy) / (rho_rel * rho_solid) >= {target_min_ss:.2f} kN*m/kg`.\n"
        f"3. **Lightweight Relative Density**: worst-case overlap-proxy `rho_rel <= {max_rho_rel:.3f}`.\n"
        f"4. **Full-Tensor 3D Elastic Isotropy**: worst-case SO(3)-invariant Mandel/Kelvin Frobenius distance to the "
        f"closest isotropic elasticity tensor `||C_M - C_iso_M||_F / ||C_M||_F <= {target_max_aniso:.4f}`.\n"
        f"5. **Dimensionless Additive Printability Proxies**: acute unoriented overhang angle from the build axis "
        f"`arccos(|dx_z| / L)` for inclined 3D diagonal struts (`bcc` and `oct_z` families; `sc` and `oct_xy` members "
        f"excluded) `<= {max_overhang:.1f} deg`, eroded-corner minimum strut radius `wc_min_r >= min_r_over_a(material)`, "
        f"and nominal strut-radius ratio `r_max / r_min <= {max_r_ratio:.2f}`.\n\n"
        f"**Ranking Objective**: Among feasible designs passing all requirements above, candidates are ranked by "
        f"`primary_score = 0.55 * wc_hs_ratio + 0.45 * (wc_spec_strength_knm_kg / 100.0)`.\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )
    assert_method_neutral(title, field_name="title")
    assert_method_neutral(problem_statement, field_name="problem_statement")

    tags = ["3d_periodic_homogenization", "timoshenko_3d_frame", "multiaxial_buckling_eigenvalue", "nodal_overlap_knockdown"]
    anchors = [
        "Bastek et al., PNAS 119(1), e2111505119 (2022)",
        "Fernandes et al., Nature Materials 20, 237-241 (2021)",
        "Scale-Rich Network Metamaterials (Nature 2026)",
    ]
    for c in concepts:
        if c.concept_id and c.concept_id not in tags:
            tags.append(c.concept_id)
        if c.literature_ref:
            for ref_item in (part.strip() for part in c.literature_ref.split(";")):
                if ref_item and ref_item not in anchors:
                    anchors.append(ref_item)

    return SynthesizedDraft(
        family_id="architected_3d_truss_buckling_metamaterial",
        subdomain="mechanical_architected_3d",
        title=title,
        concept_tags=tuple(tags),
        literature_anchors=tuple(anchors),
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=witness_solution,
        witness_metrics=w_eval,
        hardness=hc,
        metadata={"config": config, "golden_seed_id": "gs_paper_3d_architected_truss_buckling"},
    )
