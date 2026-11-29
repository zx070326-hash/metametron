"""AI-Forged Zone B Tool: Fast Differentiable 3D Periodic Timoshenko Homogenization + Adjoint Optimizer.

Self-contained (pure NumPy/SciPy, zero imports from Zone C Reference Oracle).
Computes exact 6x6 homogenized stiffness C_eff and exact envelope-theorem adjoint gradients
d(tensor_nrmse)/d(r_e) with zero extra linear solves.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def _voigt21_to_mat6(c21: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(c21, dtype=np.float64).reshape(21)
    C = np.zeros((6, 6), dtype=np.float64)
    idx = 0
    for i in range(6):
        for j in range(i, 6):
            C[i, j] = arr[idx]
            C[j, i] = arr[idx]
            idx += 1
    return C


def _extract_target(objectives: dict[str, Any] | None) -> np.ndarray | None:
    if not objectives:
        return None
    if "target_C_matrix" in objectives and objectives["target_C_matrix"] is not None:
        return np.asarray(objectives["target_C_matrix"], dtype=np.float64).reshape(6, 6)
    if "target_C_voigt21" in objectives and objectives["target_C_voigt21"] is not None:
        return _voigt21_to_mat6(objectives["target_C_voigt21"])
    return None


def _build_geometry(payload: dict[str, Any]) -> dict[str, Any]:
    cell = np.asarray(payload["cell_vectors"], dtype=np.float64).reshape(3, 3)
    V = abs(float(np.linalg.det(cell)))
    nodes = np.asarray(payload["nodes"], dtype=np.float64).reshape(-1, 3)
    struts = np.asarray(payload["struts"], dtype=np.int64).reshape(-1, 5)
    n_nodes = nodes.shape[0]
    n_struts = struts.shape[0]

    ii = struts[:, 0]
    jj = struts[:, 1]
    shifts = struts[:, 2:5].astype(np.float64)
    d_vecs = nodes[jj] + shifts @ cell - nodes[ii]
    lengths = np.linalg.norm(d_vecs, axis=1)

    T_all = np.zeros((n_struts, 12, 12), dtype=np.float64)
    B_all = np.zeros((n_struts, 12, 6), dtype=np.float64)
    dofs_all = np.zeros((n_struts, 12), dtype=np.int64)

    for e in range(n_struts):
        L = lengths[e]
        ex = d_vecs[e] / L
        ref = np.array([1.0, 0.0, 0.0]) if abs(ex[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ey = np.cross(ex, ref)
        ey /= np.linalg.norm(ey)
        ez = np.cross(ex, ey)
        R3 = np.vstack((ex, ey, ez))
        T = T_all[e]
        T[0:3, 0:3] = R3
        T[3:6, 3:6] = R3
        T[6:9, 6:9] = R3
        T[9:12, 9:12] = R3

        dx, dy, dz = d_vecs[e]
        B = B_all[e]
        B[6, 0] = dx; B[6, 4] = 0.5 * dz; B[6, 5] = 0.5 * dy
        B[7, 1] = dy; B[7, 3] = 0.5 * dz; B[7, 5] = 0.5 * dx
        B[8, 2] = dz; B[8, 3] = 0.5 * dy; B[8, 4] = 0.5 * dx

        i, j = int(ii[e]), int(jj[e])
        dofs_all[e] = [
            6 * i, 6 * i + 1, 6 * i + 2, 6 * i + 3, 6 * i + 4, 6 * i + 5,
            6 * j, 6 * j + 1, 6 * j + 2, 6 * j + 3, 6 * j + 4, 6 * j + 5,
        ]

    return {
        "V": V,
        "n_nodes": n_nodes,
        "n_struts": n_struts,
        "lengths": lengths,
        "T_all": T_all,
        "B_all": B_all,
        "dofs_all": dofs_all,
        "E_s": float(payload.get("E_s", 114.0)),
        "nu_s": float(payload.get("nu_s", 0.3)),
    }


def _timoshenko_K_and_dKdr(
    E_s: float, nu_s: float, L: float, r: float, need_grad: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    G_s = E_s / (2.0 * (1.0 + nu_s))
    A = math.pi * r * r
    I = 0.25 * math.pi * (r ** 4)
    J = 0.5 * math.pi * (r ** 4)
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
    K[0, 0] = ka; K[0, 6] = -ka; K[6, 0] = -ka; K[6, 6] = ka
    K[3, 3] = kt; K[3, 9] = -kt; K[9, 3] = -kt; K[9, 9] = kt

    xy = [1, 5, 7, 11]
    K[np.ix_(xy, xy)] = [
        [k1, k2, -k1, k2],
        [k2, k3, -k2, k4],
        [-k1, -k2, k1, -k2],
        [k2, k4, -k2, k3],
    ]
    xz = [2, 4, 8, 10]
    K[np.ix_(xz, xz)] = [
        [k1, -k2, -k1, -k2],
        [-k2, k3, k2, k4],
        [-k1, k2, k1, k2],
        [-k2, k4, k2, k3],
    ]

    if not need_grad:
        return K, None

    dphi = 2.0 * phi / r
    dc = (2.0 * c * (2.0 + phi)) / (r * (1.0 + phi))
    dka = 2.0 * ka / r
    dkt = 4.0 * kt / r
    dk1 = 12.0 * dc
    dk2 = 6.0 * L * dc
    dk3 = (L * L) * (dphi * c + (4.0 + phi) * dc)
    dk4 = (L * L) * (-dphi * c + (2.0 - phi) * dc)

    dK = np.zeros((12, 12), dtype=np.float64)
    dK[0, 0] = dka; dK[0, 6] = -dka; dK[6, 0] = -dka; dK[6, 6] = dka
    dK[3, 3] = dkt; dK[3, 9] = -dkt; dK[9, 3] = -dkt; dK[9, 9] = dkt
    dK[np.ix_(xy, xy)] = [
        [dk1, dk2, -dk1, dk2],
        [dk2, dk3, -dk2, dk4],
        [-dk1, -dk2, dk1, -dk2],
        [dk2, dk4, -dk2, dk3],
    ]
    dK[np.ix_(xz, xz)] = [
        [dk1, -dk2, -dk1, -dk2],
        [-dk2, dk3, dk2, dk4],
        [-dk1, dk2, dk1, dk2],
        [-dk2, dk4, dk2, dk3],
    ]
    return K, dK


def _forward_and_dCdr(
    geom: dict[str, Any], radii: np.ndarray, need_grad: bool = False
) -> tuple[np.ndarray, float, np.ndarray | None]:
    V = geom["V"]
    n_nodes = geom["n_nodes"]
    n_struts = geom["n_struts"]
    n_dof = 6 * n_nodes
    lengths = geom["lengths"]
    T_all = geom["T_all"]
    B_all = geom["B_all"]
    dofs_all = geom["dofs_all"]
    E_s = geom["E_s"]
    nu_s = geom["nu_s"]

    K_qq = np.zeros((n_dof, n_dof), dtype=np.float64)
    K_qe = np.zeros((n_dof, 6), dtype=np.float64)
    K_ee = np.zeros((6, 6), dtype=np.float64)
    dK_loc_list: list[np.ndarray] | None = [] if need_grad else None

    for e in range(n_struts):
        r = float(radii[e])
        L = float(lengths[e])
        K_loc, dK_loc = _timoshenko_K_and_dKdr(E_s, nu_s, L, r, need_grad=need_grad)
        if need_grad and dK_loc_list is not None and dK_loc is not None:
            dK_loc_list.append(dK_loc)
        T = T_all[e]
        K_glob = T.T @ K_loc @ T
        B = B_all[e]
        dofs = dofs_all[e]
        np.add.at(K_qq, (dofs[:, None], dofs[None, :]), K_glob)
        KB = K_glob @ B
        np.add.at(K_qe, (dofs, slice(None)), KB)
        K_ee += B.T @ KB

    Q = np.zeros((n_dof, 6), dtype=np.float64)
    if n_dof > 3:
        K_ff = 0.5 * (K_qq[3:, 3:] + K_qq[3:, 3:].T)
        c_fac, low = cho_factor(K_ff, lower=True, check_finite=False)
        Q[3:, :] = cho_solve((c_fac, low), -K_qe[3:, :], check_finite=False)

    C_eff = (K_ee + K_qe.T @ Q) / V
    C_eff = 0.5 * (C_eff + C_eff.T)
    rho = float(np.sum(math.pi * radii * radii * lengths) / V)

    if not need_grad or dK_loc_list is None:
        return C_eff, rho, None

    # Exact Envelope-Theorem Adjoint: dC_eff / dr_e = (1/V) (T_e q_e_tot)^T dK_loc_e (T_e q_e_tot)
    dC_dr = np.zeros((n_struts, 6, 6), dtype=np.float64)
    for e in range(n_struts):
        q_tot = Q[dofs_all[e], :] + B_all[e]
        q_loc = T_all[e] @ q_tot
        dC_dr[e] = (q_loc.T @ dK_loc_list[e] @ q_loc) / V
    return C_eff, rho, dC_dr


def solve_fast(payload: dict[str, Any], objectives: dict[str, Any]) -> dict[str, Any]:
    """Sandboxed forward callable for QualificationEngine."""
    geom = _build_geometry(payload)
    radii = np.asarray(payload["radii"], dtype=np.float64).reshape(-1)
    C_eff, rho, _ = _forward_and_dCdr(geom, radii, need_grad=False)
    min_eig = float(np.linalg.eigvalsh(C_eff)[0])

    C_tgt = _extract_target(objectives)
    if C_tgt is not None:
        diff = C_eff - C_tgt
        tgt_norm = max(float(np.linalg.norm(C_tgt, ord="fro")), 1e-12)
        nrmse = float(np.linalg.norm(diff, ord="fro") / tgt_norm)
        denom = np.maximum(np.abs(C_tgt), 0.05 * tgt_norm)
        max_comp = float(np.max(np.abs(diff) / denom))
    else:
        nrmse = 0.0
        max_comp = 0.0

    return {
        "C_eff": C_eff.tolist(),
        "tensor_nrmse": nrmse,
        "max_component_rel_err": max_comp,
        "relative_density": rho,
        "min_eig_C": min_eig,
    }


def solve_fast_grad(payload: dict[str, Any], objectives: dict[str, Any]) -> list[float]:
    """Sandboxed exact adjoint gradient callable d(tensor_nrmse)/d(r_e) for QualificationEngine."""
    geom = _build_geometry(payload)
    radii = np.asarray(payload["radii"], dtype=np.float64).reshape(-1)
    C_eff, _rho, dC_dr = _forward_and_dCdr(geom, radii, need_grad=True)
    assert dC_dr is not None

    C_tgt = _extract_target(objectives)
    if C_tgt is None:
        return [0.0] * len(radii)

    diff = C_eff - C_tgt
    tgt_norm = max(float(np.linalg.norm(C_tgt, ord="fro")), 1e-12)
    diff_norm = float(np.linalg.norm(diff, ord="fro"))
    if diff_norm < 1e-15:
        return [0.0] * len(radii)

    # d(||C - C_tgt||_F / ||C_tgt||_F) / dr_e = <C - C_tgt, dC/dr_e>_F / (||C - C_tgt||_F * ||C_tgt||_F)
    grad = np.einsum("ij,eij->e", diff, dC_dr) / (diff_norm * tgt_norm)
    return grad.tolist()


def optimize_truss_radii(
    template: dict[str, Any],
    target_C: np.ndarray,
    *,
    r_min: float,
    r_max: float,
    max_rho: float,
    dr_frac: float = 0.03,
    robust_weight: float = 0.35,
    n_restarts: int = 3,
    seed: int = 20261126,
) -> dict[str, Any]:
    """Track S robustness-aware adjoint SLSQP optimizer for 3D periodic truss radii."""
    geom = _build_geometry(template)
    lengths = geom["lengths"]
    V = geom["V"]
    n_struts = geom["n_struts"]
    C_tgt = np.asarray(target_C, dtype=np.float64).reshape(6, 6)
    tgt_norm = max(float(np.linalg.norm(C_tgt, ord="fro")), 1e-12)

    def _loss_and_grad(r: np.ndarray) -> tuple[float, np.ndarray]:
        # Nominal scenario
        C0, _rho0, dC0 = _forward_and_dCdr(geom, r, need_grad=True)
        assert dC0 is not None
        diff0 = C0 - C_tgt
        n0 = float(np.linalg.norm(diff0, ord="fro"))
        f0 = n0 / tgt_norm
        g0 = np.einsum("ij,eij->e", diff0, dC0) / (max(n0, 1e-15) * tgt_norm)

        if robust_weight <= 0.0 or dr_frac <= 0.0:
            return f0, g0

        # Smooth worst-case surrogate over +-dr_frac erosion/dilation (log-sum-exp / quadratic blend)
        s_lo = 1.0 - dr_frac
        s_hi = 1.0 + dr_frac
        Clo, _, dClo = _forward_and_dCdr(geom, r * s_lo, need_grad=True)
        Chi, _, dChi = _forward_and_dCdr(geom, r * s_hi, need_grad=True)
        assert dClo is not None and dChi is not None

        dlo = Clo - C_tgt
        nlo = float(np.linalg.norm(dlo, ord="fro"))
        flo = nlo / tgt_norm
        glo = (s_lo * np.einsum("ij,eij->e", dlo, dClo)) / (max(nlo, 1e-15) * tgt_norm)

        dhi = Chi - C_tgt
        nhi = float(np.linalg.norm(dhi, ord="fro"))
        fhi = nhi / tgt_norm
        ghi = (s_hi * np.einsum("ij,eij->e", dhi, dChi)) / (max(nhi, 1e-15) * tgt_norm)

        # Smooth max of (flo, fhi) with temperature beta=25
        beta = 25.0
        m = max(flo, fhi)
        elo = math.exp(beta * (flo - m))
        ehi = math.exp(beta * (fhi - m))
        smax = m + math.log(elo + ehi) / beta
        wlo = elo / (elo + ehi)
        whi = ehi / (elo + ehi)
        gsmax = wlo * glo + whi * ghi

        total_f = (1.0 - robust_weight) * f0 + robust_weight * smax
        total_g = (1.0 - robust_weight) * g0 + robust_weight * gsmax
        return total_f, total_g

    def _rho_con(r: np.ndarray) -> float:
        return max_rho - float(np.sum(math.pi * r * r * lengths) / V)

    def _rho_jac(r: np.ndarray) -> np.ndarray:
        return -(2.0 * math.pi * r * lengths) / V

    bounds = [(r_min, r_max)] * n_struts
    constraints = [{"type": "ineq", "fun": _rho_con, "jac": _rho_jac}]
    rng = np.random.default_rng(seed)

    # Compute uniform radius achieving 0.85 * max_rho for restart 0
    r_unif = math.sqrt((0.85 * max_rho * V) / float(np.sum(math.pi * lengths)))
    r_unif = float(np.clip(r_unif, r_min * 1.05, r_max * 0.95))

    best_r = np.full(n_struts, r_unif, dtype=np.float64)
    best_obj = float("inf")
    total_evals = 0

    for k in range(n_restarts):
        if k == 0:
            x0 = np.full(n_struts, r_unif, dtype=np.float64)
        else:
            x0 = rng.uniform(r_min * 1.1, min(r_max * 0.9, r_unif * 1.35), size=n_struts)
            rho0 = float(np.sum(math.pi * x0 * x0 * lengths) / V)
            if rho0 > max_rho * 0.95:
                x0 = np.maximum(x0 * math.sqrt((max_rho * 0.92) / rho0), r_min * 1.01)

        res = minimize(
            _loss_and_grad,
            x0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 80, "ftol": 1e-8},
        )
        total_evals += int(res.nfev)
        r_cand = np.clip(res.x, r_min, r_max)
        # Enforce strict density cap with tiny safety margin
        rho_cand = float(np.sum(math.pi * r_cand * r_cand * lengths) / V)
        if rho_cand > max_rho:
            r_cand = np.maximum(r_cand * math.sqrt((max_rho * 0.999) / rho_cand), r_min)
        val, _ = _loss_and_grad(r_cand)
        if val < best_obj:
            best_obj = val
            best_r = r_cand.copy()

    return {
        **template,
        "radii": best_r.tolist(),
        "_optimizer_evals": total_evals,
    }
