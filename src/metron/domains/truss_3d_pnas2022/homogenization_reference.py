"""Zone C Frozen Reference Oracle: 3D Periodic Timoshenko-Beam Homogenization.

Computes the exact 6x6 homogenized linear elastic stiffness tensor C_eff (Voigt notation
[(0,0), (1,1), (2,2), (1,2), (0,2), (0,1)]) for a 3D periodic truss metamaterial unit cell
under the 6 canonical periodic macroscopic strain modes, matching the physics of
Bastek, Kumar, Telgen, Glaesener & Kochmann, PNAS 119(1), e2111505119 (2022).

Pure NumPy / SciPy implementation. Never modified by AI-forged tools.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from metron.domains.truss_3d_pnas2022.topologies import (
    matrix6_to_voigt21,
    voigt21_to_matrix6,
)


@dataclass(frozen=True)
class HomogenizationResult:
    C_eff: np.ndarray              # 6x6 symmetric effective stiffness tensor
    C_voigt_21: list[float]        # 21 upper-triangular Voigt components
    relative_density: float        # solid strut volume / unit cell volume
    effective_bulk_modulus: float  # Hill average bulk modulus K_H
    effective_shear_modulus: float # Hill average shear modulus G_H
    voigt_bulk_modulus: float      # K_V = (1/9) sum_{i,j<3} C_ij
    zener_anisotropy: float        # 2 * mean(C44,C55,C66) / max(mean(C11..)-mean(C12..), 1e-12)
    min_eig_C: float               # minimum eigenvalue of 6x6 C_eff (must be > 0 for SPD)
    symmetry_error: float          # ||C - C^T||_F / max(||C||_F, 1e-12)
    equilibrium_residual: float    # ||K_ff Q_f + K_qe_f||_F / max(||K_qe_f||_F, 1e-12)
    hs_bulk_upper_bound: float     # Hashin-Shtrikman bulk upper bound for (E_s, nu_s, rho)
    hs_bulk_ratio: float           # K_V / K_HS (must be <= 1 for physical slender lattices)
    tensor_nrmse: float            # ||C_eff - C_target||_F / ||C_target||_F (0 if no target)
    max_component_rel_err: float   # max |C_eff_ij - C_target_ij| / max(|C_target_ij|, 0.05*||C_target||_F)


def _beam_rotation_3x3(d_vec: np.ndarray, L: float) -> np.ndarray:
    """Build 3x3 orthonormal basis R whose rows are local (x', y', z') axes for beam vector d_vec."""
    ex = d_vec / L
    # Pick a reference vector not parallel to ex
    if abs(ex[0]) < 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ey = np.cross(ex, ref)
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    return np.vstack((ex, ey, ez))


def timoshenko_beam_stiffness_local(
    E_s: float,
    nu_s: float,
    L: float,
    r: float,
) -> np.ndarray:
    """Exact 12x12 local 3D Timoshenko beam stiffness matrix for circular cross-section."""
    G_s = E_s / (2.0 * (1.0 + nu_s))
    A = math.pi * r * r
    I = 0.25 * math.pi * (r ** 4)
    J = 0.5 * math.pi * (r ** 4)
    # Exact Cowper Timoshenko shear correction factor for solid circular cross-section
    kappa = (6.0 * (1.0 + nu_s)) / (7.0 + 6.0 * nu_s)
    phi = (12.0 * E_s * I) / (kappa * G_s * A * L * L)

    ka = E_s * A / L
    kt = G_s * J / L
    c = (E_s * I) / ((1.0 + phi) * (L ** 3))
    k1 = 12.0 * c
    k2 = 6.0 * L * c
    k3 = (4.0 + phi) * (L * L) * c
    k4 = (2.0 - phi) * (L * L) * c

    K = np.zeros((12, 12), dtype=np.float64)
    # Axial DOFs: 0 (u1), 6 (u2)
    K[0, 0] = ka; K[0, 6] = -ka
    K[6, 0] = -ka; K[6, 6] = ka

    # Torsional DOFs: 3 (thx1), 9 (thx2)
    K[3, 3] = kt; K[3, 9] = -kt
    K[9, 3] = -kt; K[9, 9] = kt

    # Bending in x'-y' plane: 1 (v1), 5 (thz1), 7 (v2), 11 (thz2)
    xy_idx = [1, 5, 7, 11]
    K_xy = np.array(
        [
            [k1, k2, -k1, k2],
            [k2, k3, -k2, k4],
            [-k1, -k2, k1, -k2],
            [k2, k4, -k2, k3],
        ],
        dtype=np.float64,
    )
    K[np.ix_(xy_idx, xy_idx)] = K_xy

    # Bending in x'-z' plane: 2 (w1), 4 (thy1), 8 (w2), 10 (thy2)
    xz_idx = [2, 4, 8, 10]
    K_xz = np.array(
        [
            [k1, -k2, -k1, -k2],
            [-k2, k3, k2, k4],
            [-k1, k2, k1, k2],
            [-k2, k4, k2, k3],
        ],
        dtype=np.float64,
    )
    K[np.ix_(xz_idx, xz_idx)] = K_xz
    return K


def _affine_jump_matrix(d_vec: np.ndarray) -> np.ndarray:
    """12x6 matrix B_aff mapping Voigt strain [e11, e22, e33, 2e23, 2e13, 2e12] to end-j jump."""
    dx, dy, dz = float(d_vec[0]), float(d_vec[1]), float(d_vec[2])
    B = np.zeros((12, 6), dtype=np.float64)
    # Rows 6, 7, 8 are (ux_j, uy_j, uz_j)
    B[6, 0] = dx
    B[6, 4] = 0.5 * dz
    B[6, 5] = 0.5 * dy

    B[7, 1] = dy
    B[7, 3] = 0.5 * dz
    B[7, 5] = 0.5 * dx

    B[8, 2] = dz
    B[8, 3] = 0.5 * dy
    B[8, 4] = 0.5 * dx
    return B


def hashin_shtrikman_bulk_upper_bound(E_s: float, nu_s: float, rho: float) -> float:
    """Hashin-Shtrikman upper bound for effective bulk modulus of solid-void composite."""
    K_s = E_s / (3.0 * (1.0 - 2.0 * nu_s))
    G_s = E_s / (2.0 * (1.0 + nu_s))
    rho_c = max(0.0, min(1.0, float(rho)))
    return (4.0 * G_s * K_s * rho_c) / (4.0 * G_s + 3.0 * K_s * (1.0 - rho_c))


def parse_target_C(objectives: dict[str, Any] | None) -> np.ndarray | None:
    """Extract 6x6 target stiffness matrix from objectives dict if provided."""
    if not objectives:
        return None
    if "target_C_matrix" in objectives and objectives["target_C_matrix"] is not None:
        return np.asarray(objectives["target_C_matrix"], dtype=np.float64).reshape(6, 6)
    if "target_C_voigt21" in objectives and objectives["target_C_voigt21"] is not None:
        return voigt21_to_matrix6(objectives["target_C_voigt21"])
    return None


def compute_tensor_errors(
    C_eff: np.ndarray, C_target: np.ndarray
) -> tuple[float, float]:
    """Compute (tensor_nrmse, max_component_rel_err) between 6x6 C_eff and C_target."""
    diff = C_eff - C_target
    target_norm = float(np.linalg.norm(C_target, ord="fro"))
    nrmse = float(np.linalg.norm(diff, ord="fro") / max(target_norm, 1e-12))
    # Componentwise relative error normalized with a small floor to prevent 0/0 on zero off-diagonals
    scale_floor = 0.05 * max(target_norm, 1e-12)
    denom = np.maximum(np.abs(C_target), scale_floor)
    max_comp_err = float(np.max(np.abs(diff) / denom))
    return nrmse, max_comp_err


def homogenize_truss_3d(
    payload: dict[str, Any],
    objectives: dict[str, Any] | None = None,
) -> HomogenizationResult:
    """Exact 3D periodic Timoshenko-beam homogenization Reference Oracle."""
    cell = np.asarray(payload["cell_vectors"], dtype=np.float64).reshape(3, 3)
    V = abs(float(np.linalg.det(cell)))
    if V <= 1e-15:
        raise ValueError("Degenerate unit cell volume (det(cell_vectors) == 0).")

    nodes = np.asarray(payload["nodes"], dtype=np.float64).reshape(-1, 3)
    struts = payload["struts"]
    radii = np.asarray(payload["radii"], dtype=np.float64).reshape(-1)
    E_s = float(payload.get("E_s", 114.0))
    nu_s = float(payload.get("nu_s", 0.3))

    n_nodes = nodes.shape[0]
    n_dof = 6 * n_nodes

    K_qq = np.zeros((n_dof, n_dof), dtype=np.float64)
    K_qe = np.zeros((n_dof, 6), dtype=np.float64)
    K_ee = np.zeros((6, 6), dtype=np.float64)

    solid_vol = 0.0
    for idx, strut in enumerate(struts):
        i, j, sx, sy, sz = int(strut[0]), int(strut[1]), int(strut[2]), int(strut[3]), int(strut[4])
        r = float(radii[idx])
        shift_vec = sx * cell[0] + sy * cell[1] + sz * cell[2]
        d_vec = nodes[j] + shift_vec - nodes[i]
        L = float(np.linalg.norm(d_vec))
        if L <= 1e-12:
            raise ValueError(f"Zero-length strut at index {idx}.")
        if r <= 0.0:
            raise ValueError(f"Non-positive radius at index {idx}: {r}.")

        solid_vol += math.pi * r * r * L

        R3 = _beam_rotation_3x3(d_vec, L)
        T = np.zeros((12, 12), dtype=np.float64)
        T[0:3, 0:3] = R3
        T[3:6, 3:6] = R3
        T[6:9, 6:9] = R3
        T[9:12, 9:12] = R3

        K_loc = timoshenko_beam_stiffness_local(E_s, nu_s, L, r)
        K_glob = T.T @ K_loc @ T
        B_aff = _affine_jump_matrix(d_vec)

        dofs = np.array(
            [
                6 * i, 6 * i + 1, 6 * i + 2, 6 * i + 3, 6 * i + 4, 6 * i + 5,
                6 * j, 6 * j + 1, 6 * j + 2, 6 * j + 3, 6 * j + 4, 6 * j + 5,
            ],
            dtype=np.int64,
        )
        # Note: when i == j (periodic self-loop across cell boundary, e.g. Simple Cubic),
        # np.add.at handles repeated indices cleanly!
        np.add.at(K_qq, (dofs[:, None], dofs[None, :]), K_glob)
        KB = K_glob @ B_aff
        np.add.at(K_qe, (dofs, slice(None)), KB)
        K_ee += B_aff.T @ KB

    # Pin rigid-body translation of master node 0 (DOFs 0, 1, 2); keep all rotations & other nodes free
    free_dofs = np.arange(3, n_dof, dtype=np.int64)
    K_ff = 0.5 * (K_qq[np.ix_(free_dofs, free_dofs)] + K_qq[np.ix_(free_dofs, free_dofs)].T)
    rhs_f = -K_qe[free_dofs, :]

    Q = np.zeros((n_dof, 6), dtype=np.float64)
    if free_dofs.size > 0:
        try:
            c_fac, low = cho_factor(K_ff, lower=True, check_finite=True)
            Q_f = cho_solve((c_fac, low), rhs_f, check_finite=True)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                f"Periodic stiffness matrix K_ff is singular or not SPD (mechanism): {exc}"
            ) from exc
        Q[free_dofs, :] = Q_f
        res_num = float(np.linalg.norm(K_ff @ Q_f - rhs_f, ord="fro"))
        res_den = max(float(np.linalg.norm(rhs_f, ord="fro")), 1e-12)
        eq_res = res_num / res_den
    else:
        eq_res = 0.0

    C_raw = (K_ee + K_qe.T @ Q) / V
    sym_err = float(
        np.linalg.norm(C_raw - C_raw.T, ord="fro") / max(float(np.linalg.norm(C_raw, ord="fro")), 1e-12)
    )
    C_eff = 0.5 * (C_raw + C_raw.T)

    eigs = np.linalg.eigvalsh(C_eff)
    min_eig_C = float(eigs[0])

    rel_density = float(solid_vol / V)
    K_V = float(np.sum(C_eff[0:3, 0:3]) / 9.0)
    G_V = float(
        (C_eff[0, 0] + C_eff[1, 1] + C_eff[2, 2] - C_eff[0, 1] - C_eff[0, 2] - C_eff[1, 2]) / 15.0
        + (C_eff[3, 3] + C_eff[4, 4] + C_eff[5, 5]) / 5.0
    )

    if min_eig_C > 1e-12:
        S_eff = np.linalg.inv(C_eff)
        K_R = float(1.0 / max(float(np.sum(S_eff[0:3, 0:3])), 1e-15))
        s_diag = S_eff[0, 0] + S_eff[1, 1] + S_eff[2, 2]
        s_off = S_eff[0, 1] + S_eff[0, 2] + S_eff[1, 2]
        s_shear = S_eff[3, 3] + S_eff[4, 4] + S_eff[5, 5]
        G_R = float(15.0 / max(4.0 * s_diag - 4.0 * s_off + 3.0 * s_shear, 1e-15))
        K_H = 0.5 * (K_V + K_R)
        G_H = 0.5 * (G_V + G_R)
    else:
        K_H = K_V
        G_H = G_V

    c11_mean = (C_eff[0, 0] + C_eff[1, 1] + C_eff[2, 2]) / 3.0
    c12_mean = (C_eff[0, 1] + C_eff[0, 2] + C_eff[1, 2]) / 3.0
    c44_mean = (C_eff[3, 3] + C_eff[4, 4] + C_eff[5, 5]) / 3.0
    zener = float(2.0 * c44_mean / max(c11_mean - c12_mean, 1e-12))

    hs_K = hashin_shtrikman_bulk_upper_bound(E_s, nu_s, rel_density)
    hs_ratio = float(K_V / max(hs_K, 1e-15))

    C_target = parse_target_C(objectives)
    if C_target is not None:
        tensor_nrmse, max_comp_err = compute_tensor_errors(C_eff, C_target)
    else:
        tensor_nrmse, max_comp_err = 0.0, 0.0

    return HomogenizationResult(
        C_eff=C_eff,
        C_voigt_21=matrix6_to_voigt21(C_eff),
        relative_density=rel_density,
        effective_bulk_modulus=K_H,
        effective_shear_modulus=G_H,
        voigt_bulk_modulus=K_V,
        zener_anisotropy=zener,
        min_eig_C=min_eig_C,
        symmetry_error=sym_err,
        equilibrium_residual=eq_res,
        hs_bulk_upper_bound=hs_K,
        hs_bulk_ratio=hs_ratio,
        tensor_nrmse=tensor_nrmse,
        max_component_rel_err=max_comp_err,
    )
