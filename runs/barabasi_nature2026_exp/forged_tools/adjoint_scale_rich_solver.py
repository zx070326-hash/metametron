"""AI-Forged Fast Differentiable Timoshenko Frame-Network Solver & Adjoint Optimizer.

Provides:
  - `solve_network_fast(payload, objectives)`: fast vectorized Timoshenko frame solver
    (Tier-0/Tier-1 qualifiable) matching the Zone C Reference Oracle without the expensive
    multi-knockout damage loop during screening.
  - `grad_specific_stiffness(payload, objectives)`: exact analytical derivative
    d(specific_stiffness)/d(thicknesses) verified by Tier 0 central finite differences.
  - `optimize_track_s_scale_rich(...)`: exact-adjoint projected-gradient optimizer maximizing
    a composite of specific_stiffness, smooth stress delocalization (mean / p-norm stress),
    and worst-case L5 ligament-knockout stiffness under strict Track S relative-density and
    thickness-bound parity.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _assemble_frame_and_derivs(
    nodes: np.ndarray,
    ligaments: np.ndarray,
    thicknesses: np.ndarray,
    depth: float,
    E: float,
    nu: float,
    kappa: float = 5.0 / 6.0,
) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble K, Le, T, ke, dke_dt, dofs in a single vectorized pass."""
    n_nodes = len(nodes)
    n_elem = len(ligaments)
    ndof = 3 * n_nodes

    i_idx = ligaments[:, 0]
    j_idx = ligaments[:, 1]
    dx = nodes[j_idx, 0] - nodes[i_idx, 0]
    dy = nodes[j_idx, 1] - nodes[i_idx, 1]
    Le = np.hypot(dx, dy)
    if np.any(Le <= 1e-12):
        raise ValueError("Degenerate zero-length ligament.")

    c = dx / Le
    s = dy / Le
    t = thicknesses
    A = depth * t
    I = depth * (t ** 3) / 12.0
    dI_dt = depth * (t ** 2) / 4.0

    G = E / (2.0 * (1.0 + nu))
    c_phi = (2.0 * (1.0 + nu)) / (kappa * (Le ** 2))
    phi = c_phi * (t ** 2)
    dphi_dt = 2.0 * c_phi * t
    D = 1.0 + phi

    I_D = I / D
    d_I_D = (dI_dt * D - I * dphi_dt) / (D ** 2)

    ea_l = E * A / Le
    dea_l = E * depth / Le

    k11 = 12.0 * E * I_D / (Le ** 3)
    k12 = 6.0 * E * I_D / (Le ** 2)
    k22 = (4.0 + phi) * E * I_D / Le
    k25 = (2.0 - phi) * E * I_D / Le

    dk11 = 12.0 * E * d_I_D / (Le ** 3)
    dk12 = 6.0 * E * d_I_D / (Le ** 2)
    dk22 = ((4.0 + phi) * d_I_D + dphi_dt * I_D) * (E / Le)
    dk25 = ((2.0 - phi) * d_I_D - dphi_dt * I_D) * (E / Le)

    ke = np.zeros((n_elem, 6, 6), dtype=np.float64)
    ke[:, 0, 0] = ea_l
    ke[:, 0, 3] = -ea_l
    ke[:, 3, 0] = -ea_l
    ke[:, 3, 3] = ea_l
    ke[:, 1, 1] = k11
    ke[:, 1, 2] = k12
    ke[:, 1, 4] = -k11
    ke[:, 1, 5] = k12
    ke[:, 2, 1] = k12
    ke[:, 2, 2] = k22
    ke[:, 2, 4] = -k12
    ke[:, 2, 5] = k25
    ke[:, 4, 1] = -k11
    ke[:, 4, 2] = -k12
    ke[:, 4, 4] = k11
    ke[:, 4, 5] = -k12
    ke[:, 5, 1] = k12
    ke[:, 5, 2] = k25
    ke[:, 5, 4] = -k12
    ke[:, 5, 5] = k22

    dke = np.zeros((n_elem, 6, 6), dtype=np.float64)
    dke[:, 0, 0] = dea_l
    dke[:, 0, 3] = -dea_l
    dke[:, 3, 0] = -dea_l
    dke[:, 3, 3] = dea_l
    dke[:, 1, 1] = dk11
    dke[:, 1, 2] = dk12
    dke[:, 1, 4] = -dk11
    dke[:, 1, 5] = dk12
    dke[:, 2, 1] = dk12
    dke[:, 2, 2] = dk22
    dke[:, 2, 4] = -dk12
    dke[:, 2, 5] = dk25
    dke[:, 4, 1] = -dk11
    dke[:, 4, 2] = -dk12
    dke[:, 4, 4] = dk11
    dke[:, 4, 5] = -dk12
    dke[:, 5, 1] = dk12
    dke[:, 5, 2] = dk25
    dke[:, 5, 4] = -dk12
    dke[:, 5, 5] = dk22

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
    return K, Le, T, ke, dke, dofs


def _solve_and_analyze(
    payload: dict[str, Any],
    *,
    compute_sdi_grad: bool = False,
    p_norm: float = 8.0,
) -> dict[str, Any]:
    nodes = np.asarray(payload["nodes"], dtype=np.float64)
    ligaments = np.asarray(payload["ligaments"], dtype=np.int64)
    t = np.asarray(payload["thicknesses"], dtype=np.float64)
    depth = float(payload.get("depth", 1.0))
    E = float(payload.get("youngs_modulus", 1.0))
    nu = float(payload.get("poisson_ratio", 0.35))
    box_size = float(payload.get("box_size", 1.0))
    bc_mode = str(payload.get("bc_mode", "uniaxial_compression"))

    ndof = 3 * len(nodes)
    K, Le, T, ke, dke, dofs = _assemble_frame_and_derivs(nodes, ligaments, t, depth, E, nu)

    if bc_mode == "general":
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
        u_f = spla.spsolve(K_ff, f[free_dofs])
        u = np.zeros(ndof, dtype=np.float64)
        u[free_dofs] = u_f
        comp = float(np.dot(f, u))
        rel_density = float(np.sum(Le * t) / max(box_size * box_size, 1e-30))
        return {
            "specific_stiffness": float(1.0 / max(comp * rel_density, 1e-30)),
            "effective_modulus": float(1.0 / max(comp, 1e-30)),
            "compliance": comp,
            "strain_energy": 0.5 * comp,
            "relative_density": rel_density,
            "displacements": u.tolist(),
        }

    # uniaxial_compression
    ys = nodes[:, 1]
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    H = max(y_max - y_min, 1e-12)
    W = box_size
    bottom_nodes = payload.get("bottom_nodes") or [i for i, y in enumerate(ys) if y <= y_min + 1e-6]
    top_nodes = payload.get("top_nodes") or [i for i, y in enumerate(ys) if y >= y_max - 1e-6]
    applied_strain = float(payload.get("applied_strain", 0.01))
    load_angle_deg = float(payload.get("load_angle_deg", 0.0))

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
    lu = None
    if len(free_dofs) > 0:
        K_ff = K[free_dofs][:, free_dofs].tocsc()
        lu = spla.splu(K_ff)
        rhs = -(K[free_dofs][:, presc_dofs] @ u_p)
        u[free_dofs] = lu.solve(rhs)

    ku = K @ u
    strain_energy = 0.5 * float(np.dot(u, ku))
    denom_eff = max(E * (applied_strain ** 2) * W * H * depth, 1e-30)
    eff_mod = float(2.0 * strain_energy / denom_eff)
    rel_density = float(np.sum(Le * t) / max(W * H, 1e-30))
    spec_stiff = float(eff_mod / max(rel_density, 1e-30))

    # Stresses
    u_el = u[dofs]
    u_loc = np.einsum("eij,ej->ei", T, u_el)
    q_loc = np.einsum("eij,ej->ei", ke, u_loc)
    eps_reg = 1e-16
    sig_ax = q_loc[:, 3] / (depth * t)
    sig_b1 = (6.0 * q_loc[:, 2]) / (depth * (t ** 2))
    sig_b2 = (6.0 * q_loc[:, 5]) / (depth * (t ** 2))
    stresses = np.sqrt(sig_ax ** 2 + 0.5 * (sig_b1 ** 2 + sig_b2 ** 2) + eps_reg)

    vols = Le * t * depth
    v_tot = float(np.sum(vols))
    mean_sig = float(np.dot(vols, stresses) / max(v_tot, 1e-30))
    max_sig = float(np.max(stresses))
    sdi = float(mean_sig / max(max_sig, 1e-30))
    p_sig = float((np.dot(vols, stresses ** p_norm) / max(v_tot, 1e-30)) ** (1.0 / p_norm))
    smooth_sdi = float(mean_sig / max(p_sig, 1e-30))

    # Exact self-adjoint gradient of specific_stiffness w.r.t. t_e
    dU_dt = 0.5 * np.einsum("ei,eij,ej->e", u_loc, dke, u_loc)
    deff_dt = 2.0 * dU_dt / denom_eff
    drho_dt = Le / max(W * H, 1e-30)
    dspec_dt = deff_dt / max(rel_density, 1e-30) - (eff_mod / max(rel_density ** 2, 1e-30)) * drho_dt

    out: dict[str, Any] = {
        "specific_stiffness": spec_stiff,
        "effective_modulus": eff_mod,
        "stress_delocalization_index": sdi,
        "stress_concentration_factor": float(1.0 / max(sdi, 1e-30)),
        "smooth_p_norm_stress": p_sig,
        "smooth_sdi": smooth_sdi,
        "relative_density": rel_density,
        "strain_energy": strain_energy,
        "compliance": 2.0 * strain_energy,
        "displacements": u.tolist(),
        "_dspec_dt": dspec_dt,
        "_stresses": stresses,
    }

    if compute_sdi_grad:
        # Exact adjoint gradient of smooth_sdi = mean_sig / p_sig w.r.t. thicknesses t
        # First compute partial derivatives of smooth_sdi w.r.t. (stresses, vols)
        # mean_sig = sum(v_e * s_e) / v_tot
        # p_sig = (sum(v_e * s_e^p) / v_tot)^(1/p)
        dmean_ds = vols / v_tot
        dmean_dv = (stresses - mean_sig) / v_tot

        S_p = float(np.dot(vols, stresses ** p_norm) / v_tot)
        factor_p = (1.0 / p_norm) * (S_p ** (1.0 / p_norm - 1.0))
        dp_ds = factor_p * p_norm * vols * (stresses ** (p_norm - 1.0)) / v_tot
        dp_dv = factor_p * (stresses ** p_norm - S_p) / v_tot

        dsdi_ds = dmean_ds / p_sig - (mean_sig / (p_sig ** 2)) * dp_ds
        dsdi_dv = dmean_dv / p_sig - (mean_sig / (p_sig ** 2)) * dp_dv

        # Partial derivatives of stress s_e w.r.t. q_loc and explicit t_e
        dq_loc_dt = np.einsum("eij,ej->ei", dke, u_loc)
        dsig_ax_dt = (dq_loc_dt[:, 3] * t - q_loc[:, 3]) / (depth * (t ** 2))
        dsig_b1_dt = 6.0 * (dq_loc_dt[:, 2] * t - 2.0 * q_loc[:, 2]) / (depth * (t ** 3))
        dsig_b2_dt = 6.0 * (dq_loc_dt[:, 5] * t - 2.0 * q_loc[:, 5]) / (depth * (t ** 3))
        ds_dt_explicit = (
            sig_ax * dsig_ax_dt + 0.5 * (sig_b1 * dsig_b1_dt + sig_b2 * dsig_b2_dt)
        ) / stresses

        # Partial derivative of L = smooth_sdi w.r.t. u (for adjoint RHS)
        # ds_e / dq_loc_e:
        ds_dq = np.zeros((len(ligaments), 6), dtype=np.float64)
        ds_dq[:, 3] = (sig_ax / stresses) / (depth * t)
        ds_dq[:, 2] = (0.5 * sig_b1 / stresses) * (6.0 / (depth * (t ** 2)))
        ds_dq[:, 5] = (0.5 * sig_b2 / stresses) * (6.0 / (depth * (t ** 2)))

        # dL / du_loc_e = dsdi_ds_e * (ds_dq_e @ ke_e)
        dL_du_loc = np.einsum("e,ei,eij->ej", dsdi_ds, ds_dq, ke)
        dL_du_el = np.einsum("ej,eji->ei", dL_du_loc, T)  # (n_elem, 6)

        dL_du = np.zeros(ndof, dtype=np.float64)
        np.add.at(dL_du, dofs, dL_du_el)

        lam = np.zeros(ndof, dtype=np.float64)
        if lu is not None and len(free_dofs) > 0:
            lam[free_dofs] = lu.solve(dL_du[free_dofs])

        lam_el = lam[dofs]
        lam_loc = np.einsum("eij,ej->ei", T, lam_el)
        implicit_term = -np.einsum("ei,eij,ej->e", lam_loc, dke, u_loc)

        dv_dt = Le * depth
        dsdi_dt = dsdi_dv * dv_dt + dsdi_ds * ds_dt_explicit + implicit_term
        out["_dsdi_dt"] = dsdi_dt

    return out


def solve_network_fast(payload: dict[str, Any], objectives: dict[str, Any]) -> dict[str, Any]:
    """Tier-0/Tier-1 qualifiable fast differentiable Timoshenko frame-network solver."""
    res = _solve_and_analyze(payload, compute_sdi_grad=False)
    return {k: v for k, v in res.items() if not k.startswith("_")}


def grad_specific_stiffness(payload: dict[str, Any], objectives: dict[str, Any]) -> list[float]:
    """Exact analytical gradient d(specific_stiffness)/d(thicknesses) for Tier 0 FD check."""
    res = _solve_and_analyze(payload, compute_sdi_grad=False)
    return res["_dspec_dt"].tolist()


def _project_density_simplex(
    t: np.ndarray,
    lengths: np.ndarray,
    max_area: float,
    min_t: float,
    max_t: float,
) -> np.ndarray:
    """Exact Euclidean projection onto {t : min_t <= t <= max_t, L . t <= max_area}."""
    t_c = np.clip(t, min_t, max_t)
    if float(np.dot(lengths, t_c)) <= max_area:
        return t_c
    lo, hi = 0.0, 1.0
    while float(np.dot(lengths, np.clip(t - hi * lengths, min_t, max_t))) > max_area:
        hi *= 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if float(np.dot(lengths, np.clip(t - mid * lengths, min_t, max_t))) > max_area:
            lo = mid
        else:
            hi = mid
    return np.clip(t - hi * lengths, min_t, max_t)


def optimize_track_s_scale_rich(
    baseline_payload: dict[str, Any],
    *,
    max_relative_density: float,
    min_thickness: float,
    max_thickness: float,
    n_steps: int = 35,
    w_stiff: float = 1.0,
    w_sdi: float = 1.2,
    w_dmg: float = 0.8,
    step_size: float = 0.012,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """Track S strict-parity adjoint optimizer maximizing stiffness + SDI + L5 knockout resilience."""
    nodes = np.asarray(baseline_payload["nodes"], dtype=np.float64)
    ligaments = np.asarray(baseline_payload["ligaments"], dtype=np.int64)
    t = np.asarray(baseline_payload["thicknesses"], dtype=np.float64).copy()
    box_size = float(baseline_payload.get("box_size", 1.0))
    ys = nodes[:, 1]
    H = max(float(np.max(ys) - np.min(ys)), 1e-12)
    lengths = np.hypot(
        nodes[ligaments[:, 1], 0] - nodes[ligaments[:, 0], 0],
        nodes[ligaments[:, 1], 1] - nodes[ligaments[:, 0], 1],
    )
    max_area = max_relative_density * box_size * H * (1.0 - 1e-8)

    base_res = _solve_and_analyze(baseline_payload, compute_sdi_grad=True)
    spec0 = max(base_res["specific_stiffness"], 1e-9)
    sdi0 = max(base_res["smooth_sdi"], 1e-9)

    best_t = t.copy()
    best_score = -1e18
    history: list[dict[str, float]] = []

    # Adam-like normalized momentum for clean convergence across multiscale thicknesses
    m_vec = np.zeros_like(t)
    v_vec = np.zeros_like(t)
    beta1, beta2, eps_adam = 0.8, 0.99, 1e-10

    for step in range(1, n_steps + 1):
        cur_payload = {**baseline_payload, "thicknesses": t.tolist()}
        res = _solve_and_analyze(cur_payload, compute_sdi_grad=True)
        g_spec = res["_dspec_dt"] / spec0
        g_sdi = res["_dsdi_dt"] / sdi0

        # L5 damage-resilience gradient: evaluate top-3 highest-stress ligament knockouts
        # and take the exact quotient-rule gradient of worst-case retention ratio R = E_dmg / E_intact
        stresses = res["_stresses"]
        top3 = np.argsort(-stresses)[:3]
        worst_ret = 1e9
        worst_dmg_res: dict[str, Any] | None = None
        worst_idx = int(top3[0])
        for idx in top3:
            t_dmg = t.copy()
            t_dmg[int(idx)] = min_thickness * 0.02
            d_res = _solve_and_analyze(
                {**baseline_payload, "thicknesses": t_dmg.tolist()}, compute_sdi_grad=False
            )
            ret = d_res["effective_modulus"] / max(res["effective_modulus"], 1e-30)
            if ret < worst_ret:
                worst_ret = ret
                worst_dmg_res = d_res
                worst_idx = int(idx)

        assert worst_dmg_res is not None
        # Quotient-rule gradient of retention ratio R = E_eff_dmg / E_eff_intact:
        # Note d(E_eff)/dt = rel_density * d(E_spec)/dt + E_spec * drho/dt; since rho is fixed on
        # the simplex, we can use exact d(E_eff)/dt directly via _dspec_dt and _eff.
        rho_cur = res["relative_density"]
        rho_dmg = worst_dmg_res["relative_density"]
        drho_dt = lengths / max(box_size * H, 1e-30)
        deff_intact = rho_cur * res["_dspec_dt"] + res["specific_stiffness"] * drho_dt
        deff_dmg = rho_dmg * worst_dmg_res["_dspec_dt"] + worst_dmg_res["specific_stiffness"] * drho_dt
        deff_dmg[worst_idx] = 0.0

        eff_int = max(res["effective_modulus"], 1e-30)
        g_ret = deff_dmg / eff_int - (worst_dmg_res["effective_modulus"] / (eff_int ** 2)) * deff_intact

        grad = w_stiff * g_spec + w_sdi * g_sdi + w_dmg * g_ret
        score = (
            w_stiff * (res["specific_stiffness"] / spec0)
            + w_sdi * (res["smooth_sdi"] / sdi0)
            + w_dmg * worst_ret
        )
        history.append(
            {
                "step": float(step),
                "specific_stiffness": float(res["specific_stiffness"]),
                "sdi": float(res["stress_delocalization_index"]),
                "smooth_sdi": float(res["smooth_sdi"]),
                "dmg_retention_ratio": float(worst_ret),
                "score": float(score),
            }
        )
        if score > best_score:
            best_score = score
            best_t = t.copy()

        m_vec = beta1 * m_vec + (1.0 - beta1) * grad
        v_vec = beta2 * v_vec + (1.0 - beta2) * (grad ** 2)
        m_hat = m_vec / (1.0 - beta1 ** step)
        v_hat = v_vec / (1.0 - beta2 ** step)
        lr = step_size * (0.97 ** (step - 1))
        t_cand = t + lr * m_hat / (np.sqrt(v_hat) + eps_adam)
        t = _project_density_simplex(t_cand, lengths, max_area, min_thickness, max_thickness)

    opt_payload = {
        **baseline_payload,
        "design_name": "TrackS_Adjoint_ScaleRich_Opt",
        "thicknesses": [round(float(x), 12) for x in best_t],
    }
    return opt_payload, history
