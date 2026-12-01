"""Frontier Engine 6: Dual-Mode Bifurcation-Hardened Viscoelastic Bistable Snap-Through Metamaterial (11 params).

Elevates our golden paper seeds:
  - Shan et al., Adv. Mater. 27, 4296-4301 (2015) (Multistable Architected Energy Trapping)
  - Bordiga et al., Nature Materials 23, 1486-1494 (2024) (DifFlex Nonlinear Metamaterials)
  - Qiu, Lang & Slocum, J. Microelectromech. Syst. 13, 137-146 (2004)

Compact 11-parameter design space (`1` discrete AM polymer + `10` continuous double-arch
flexural-metamaterial parameters) evaluated by exact 2D corotational geometrically-nonlinear
Euler-Bernoulli beam-frame FEM with consistent tangent stiffness `K_T = K_mat + K_geo`:
  - Dual-mode bifurcation audit: explicitly traces BOTH Mode-2 anti-symmetric (`sin(2*pi*s)`)
    AND Mode-3 localized (`sin(3*pi*s)`) geometric imperfections + lowest transverse tangent
    eigenvalue stability across the snap-through branch.
  - Fillet root stress-concentration knockdown `K_t` on reusable elastic peak strain and
    strain-dependent viscoelastic hysteresis relaxation on trapped energy.
  - Tight 96-98% Pareto frontier carving around a strong multi-basin witness + +/-5% AM corners.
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
    "arch_rise_mm",
    "arch_rise_ratio",
    "arch_thick_mid_mm",
    "arch_thick_end_mm",
    "shape_harm2",
    "lower_thick_ratio",
    "shuttle_sep_mm",
    "shuttle_thick_mm",
    "wall_thick_mm",
    "base_offset_mm",
)

_CONT_BOUNDS: tuple[tuple[float, float], ...] = (
    (2.6, 6.2),    # arch_rise_mm
    (0.75, 1.22),  # arch_rise_ratio
    (0.45, 1.15),  # arch_thick_mid_mm
    (0.42, 1.10),  # arch_thick_end_mm
    (-0.22, 0.22), # shape_harm2
    (0.75, 1.25),  # lower_thick_ratio
    (6.5, 16.0),   # shuttle_sep_mm
    (1.4, 3.6),    # shuttle_thick_mm
    (2.4, 5.2),    # wall_thick_mm
    (2.8, 5.6),    # base_offset_mm
)

_POLYMER_CATALOG: tuple[str, ...] = ("Nylon_PA12", "PEEK_Flex", "Delrin_POM", "Polypropylene_PP")

_VERIFY_TEMPLATE = '''"""Standalone verifier: Dual-Mode Bifurcation-Hardened Viscoelastic Bistable Metamaterial."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

CONT_KEYS = (
    "arch_rise_mm",
    "arch_rise_ratio",
    "arch_thick_mid_mm",
    "arch_thick_end_mm",
    "shape_harm2",
    "lower_thick_ratio",
    "shuttle_sep_mm",
    "shuttle_thick_mm",
    "wall_thick_mm",
    "base_offset_mm",
)

# AM polymer catalog: (E_mpa, rho_kg_m3, eps_yield, eta_visco)
POLYMERS = {
    "Nylon_PA12":       (1950.0, 1020.0, 0.068, 0.085),
    "PEEK_Flex":        (3650.0, 1300.0, 0.056, 0.055),
    "Delrin_POM":       (2850.0, 1410.0, 0.060, 0.065),
    "Polypropylene_PP": (1450.0,  910.0, 0.082, 0.125),
}


def _build_double_arch_mesh(params, w_span_mm, depth_b_mm, rho_g_mm3, mode2_defect=0.0, mode3_defect=0.0):
    h_hi = float(params["arch_rise_mm"])
    h_lo = h_hi * float(params["arch_rise_ratio"])
    t_mid = float(params["arch_thick_mid_mm"])
    t_end = float(params["arch_thick_end_mm"])
    c2 = float(params["shape_harm2"])
    r_lo = float(params["lower_thick_ratio"])
    s_c = float(params["shuttle_sep_mm"])
    t_shut = float(params["shuttle_thick_mm"])
    t_wall = float(params["wall_thick_mm"])
    y_base = float(params["base_offset_mm"])

    n_seg_half = 4
    nodes = []
    elems = []
    thicks = []

    def add_node(x, y):
        nodes.append((float(x), float(y)))
        return len(nodes) - 1

    n_l0 = add_node(0.0, 0.0)
    n_l1 = add_node(0.0, y_base)
    n_l2 = add_node(0.0, y_base + s_c)
    n_r0 = add_node(w_span_mm, 0.0)
    n_r1 = add_node(w_span_mm, y_base)
    n_r2 = add_node(w_span_mm, y_base + s_c)

    elems.extend([(n_l0, n_l1), (n_l1, n_l2), (n_r0, n_r1), (n_r1, n_r2)])
    thicks.extend([t_wall, t_wall, t_wall, t_wall])
    elem_kts = [1.0, 1.0, 1.0, 1.0]

    def add_arch(n_left, n_right, y0, h, t_scale):
        n_tot = 2 * n_seg_half
        arch_nodes = [n_left]
        kt_arch = 1.0 + 0.28 * ((max(t_end * t_scale, 0.2) / 0.80) ** 0.45)
        for k in range(1, n_tot):
            s = k / float(n_tot)
            y_sym = h * (
                0.5 * (1.0 - math.cos(2.0 * math.pi * s))
                + c2 * 0.5 * (1.0 - math.cos(4.0 * math.pi * s))
            )
            y_imp = h * (
                mode2_defect * math.sin(2.0 * math.pi * s)
                + mode3_defect * math.sin(3.0 * math.pi * s)
            )
            arch_nodes.append(add_node(w_span_mm * s, y0 + y_sym + y_imp))
        arch_nodes.append(n_right)
        for k in range(n_tot):
            s_mid = (k + 0.5) / float(n_tot)
            w_mid = 0.5 * (1.0 - math.cos(2.0 * math.pi * s_mid))
            tk = (t_end + (t_mid - t_end) * w_mid) * t_scale
            elems.append((arch_nodes[k], arch_nodes[k + 1]))
            thicks.append(tk)
            elem_kts.append(kt_arch)
        return arch_nodes[n_seg_half]

    apex_lo = add_arch(n_l1, n_r1, y_base, h_lo, r_lo)
    apex_hi = add_arch(n_l2, n_r2, y_base + s_c, h_hi, 1.0)
    elems.append((apex_lo, apex_hi))
    thicks.append(t_shut)
    elem_kts.append(1.0)

    coords = np.array(nodes, dtype=np.float64)
    elems_arr = np.array(elems, dtype=np.int64)
    thicks_arr = np.array(thicks, dtype=np.float64)
    elem_kts_arr = np.array(elem_kts, dtype=np.float64)
    widths_arr = np.full(len(elems), depth_b_mm, dtype=np.float64)
    dxy = coords[elems_arr[:, 1]] - coords[elems_arr[:, 0]]
    l0 = np.hypot(dxy[:, 0], dxy[:, 1])
    mass_g = float(np.sum(l0 * widths_arr * thicks_arr)) * rho_g_mm3
    fixed_dofs = [3 * n_l0, 3 * n_l0 + 1, 3 * n_l0 + 2, 3 * n_r0, 3 * n_r0 + 1, 3 * n_r0 + 2]
    return coords, elems_arr, widths_arr, thicks_arr, elem_kts_arr, apex_hi, fixed_dofs, mass_g


class _CorotationalMesh:
    def __init__(self, coords, elems, widths, thicks, e_mpa, elem_kts=None):
        self.n_dof = 3 * coords.shape[0]
        self.n_el = elems.shape[0]
        n1 = elems[:, 0]
        n2 = elems[:, 1]
        self.dof_idx = np.stack([3 * n1, 3 * n1 + 1, 3 * n1 + 2, 3 * n2, 3 * n2 + 1, 3 * n2 + 2], axis=1)
        self.f_flat = self.dof_idx.ravel()
        row_i = np.broadcast_to(self.dof_idx[:, :, None], (self.n_el, 6, 6))
        col_j = np.broadcast_to(self.dof_idx[:, None, :], (self.n_el, 6, 6))
        self.k_flat = (row_i * self.n_dof + col_j).ravel()

        self.dx0 = coords[n2, 0] - coords[n1, 0]
        self.dy0 = coords[n2, 1] - coords[n1, 1]
        self.l0 = np.hypot(self.dx0, self.dy0)
        self.c0 = self.dx0 / self.l0
        self.s0 = self.dy0 / self.l0
        self.thicks = thicks
        self.elem_kts = np.ones(self.n_el, dtype=np.float64) if elem_kts is None else np.asarray(elem_kts, dtype=np.float64)
        self.ea_l = e_mpa * (widths * thicks) / self.l0
        self.ei_l = e_mpa * (widths * (thicks ** 3) / 12.0) / self.l0
        self.kl = np.zeros((self.n_el, 3, 3), dtype=np.float64)
        self.kl[:, 0, 0] = self.ea_l
        self.kl[:, 1, 1] = 4.0 * self.ei_l
        self.kl[:, 1, 2] = 2.0 * self.ei_l
        self.kl[:, 2, 1] = 2.0 * self.ei_l
        self.kl[:, 2, 2] = 4.0 * self.ei_l
        self.zeros = np.zeros(self.n_el, dtype=np.float64)

    def assemble(self, u, need_k=True):
        ue = u[self.dof_idx]
        dx = self.dx0 + (ue[:, 3] - ue[:, 0])
        dy = self.dy0 + (ue[:, 4] - ue[:, 1])
        cur_l = np.maximum(np.hypot(dx, dy), 1e-9)
        inv_l = 1.0 / cur_l
        c = dx * inv_l
        s = dy * inv_l
        beta = np.arctan2(self.c0 * s - self.s0 * c, self.c0 * c + self.s0 * s)

        ul = cur_l - self.l0
        t1l = ue[:, 2] - beta
        t2l = ue[:, 5] - beta

        n_ax = self.ea_l * ul
        m1 = self.ei_l * (4.0 * t1l + 2.0 * t2l)
        m2 = self.ei_l * (2.0 * t1l + 4.0 * t2l)

        z0 = self.zeros
        r_vec = np.stack([-c, -s, z0, c, s, z0], axis=1)
        z_vec = np.stack([s, -c, z0, -s, c, z0], axis=1)
        b_mat = np.zeros((self.n_el, 3, 6), dtype=np.float64)
        b_mat[:, 0, :] = r_vec
        zl = -z_vec * inv_l[:, None]
        b_mat[:, 1, :] = zl
        b_mat[:, 1, 2] += 1.0
        b_mat[:, 2, :] = zl
        b_mat[:, 2, 5] += 1.0

        fl = np.stack([n_ax, m1, m2], axis=1)
        fe = np.einsum("eij,ei->ej", b_mat, fl)
        f_int = np.bincount(self.f_flat, weights=fe.ravel(), minlength=self.n_dof)

        if not need_k:
            return f_int, None, 0.0, 0.0

        u_strain = float(
            np.sum(0.5 * self.ea_l * ul * ul + self.ei_l * (2.0 * t1l * t1l + 2.0 * t1l * t2l + 2.0 * t2l * t2l))
        )
        kap = np.maximum(np.abs(-4.0 * t1l - 2.0 * t2l), np.abs(2.0 * t1l + 4.0 * t2l)) / self.l0
        eps_max = float(np.max((np.abs(ul / self.l0) + 0.5 * self.thicks * kap) * self.elem_kts))

        ke = np.matmul(np.swapaxes(b_mat, 1, 2), np.matmul(self.kl, b_mat))
        zz = z_vec[:, :, None] * z_vec[:, None, :]
        rz = r_vec[:, :, None] * z_vec[:, None, :]
        ke += (n_ax * inv_l)[:, None, None] * zz + ((m1 + m2) * inv_l * inv_l)[:, None, None] * (
            rz + np.swapaxes(rz, 1, 2)
        )
        k_t = np.bincount(self.k_flat, weights=ke.ravel(), minlength=self.n_dof * self.n_dof).reshape(
            self.n_dof, self.n_dof
        )
        return f_int, k_t, u_strain, eps_max


def _newton_solve_step(mesh, u_start, load_dof, free, delta_target, k_last=None, d_step=0.0):
    n_free = len(free)
    u = u_start.copy()
    if k_last is not None and d_step != 0.0:
        try:
            du_p = np.linalg.solve(k_last[np.ix_(free, free)], k_last[free, load_dof] * d_step)
            if np.all(np.isfinite(du_p)) and float(np.linalg.norm(du_p)) < 5.0 * abs(d_step):
                u[free] += du_p
        except np.linalg.LinAlgError:
            pass
    u[load_dof] = -delta_target

    for _ in range(15):
        f_int, k_t, _, _ = mesh.assemble(u, need_k=True)
        res = f_int[free]
        rn = float(np.linalg.norm(res))
        if not math.isfinite(rn):
            u = u_start.copy()
            u[load_dof] = -delta_target
            return u, None, 1e6
        if rn < 1e-6:
            return u, k_t, rn
        k_ff = k_t[np.ix_(free, free)]
        try:
            du = -np.linalg.solve(k_ff, res)
        except np.linalg.LinAlgError:
            du = -np.linalg.solve(k_ff + 1e-2 * np.eye(n_free), res)
        if not np.all(np.isfinite(du)):
            return u_start.copy(), None, 1e6
        alpha = 1.0
        accepted = False
        for _ in range(6):
            u_try = u.copy()
            u_try[free] += alpha * du
            ft, _, _, _ = mesh.assemble(u_try, need_k=False)
            tn = float(np.linalg.norm(ft[free]))
            if math.isfinite(tn) and (tn < (1.0 - 0.05 * alpha) * rn or tn < 1e-6):
                u = u_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            reg = max(1e-2, 1e-3 * float(np.max(np.abs(np.diag(k_ff)))))
            try:
                du_r = -np.linalg.solve(k_ff + reg * np.eye(n_free), res)
                if np.all(np.isfinite(du_r)):
                    u[free] += 0.5 * du_r
            except np.linalg.LinAlgError:
                return u_start.copy(), None, 1e6

    f_int, k_t, _, _ = mesh.assemble(u, need_k=True)
    rn = float(np.linalg.norm(f_int[free])) if np.all(np.isfinite(f_int)) else 1e6
    return u, k_t, rn


def _verify_released_second_eq(mesh, u_init, load_dof, free_rel, min_snap_disp):
    """Release imposed displacement and verify a self-sustaining stable second equilibrium."""
    u = u_init.copy()
    n_fr = len(free_rel)
    rn = 1e6
    k_t = None
    for _ in range(14):
        f_int, k_t, _, _ = mesh.assemble(u, need_k=True)
        res = f_int[free_rel]
        rn = float(np.linalg.norm(res))
        if not math.isfinite(rn):
            return -1.0
        if rn < 1e-6:
            break
        k_ff = k_t[np.ix_(free_rel, free_rel)]
        try:
            du = -np.linalg.solve(k_ff, res)
        except np.linalg.LinAlgError:
            return -1.0
        if not np.all(np.isfinite(du)):
            return -1.0
        alpha = 1.0
        accepted = False
        for _ in range(6):
            u_try = u.copy()
            u_try[free_rel] += alpha * du
            ft, _, _, _ = mesh.assemble(u_try, need_k=False)
            tn = float(np.linalg.norm(ft[free_rel]))
            if math.isfinite(tn) and (tn < (1.0 - 0.05 * alpha) * rn or tn < 1e-6):
                u = u_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return -1.0
    # Always re-assemble at final iterate u so residual & tangent match u identically
    f_int, k_t, _, _ = mesh.assemble(u, need_k=True)
    rn = float(np.linalg.norm(f_int[free_rel])) if np.all(np.isfinite(f_int)) else 1e6
    if not math.isfinite(rn) or rn > 1e-3 or k_t is None:
        return -1.0
    d_eq2 = float(-u[load_dof])
    if d_eq2 < min_snap_disp:
        return -1.0
    k_ff = k_t[np.ix_(free_rel, free_rel)]
    if not np.all(np.isfinite(k_ff)):
        return -1.0
    return float(np.min(np.linalg.eigvalsh(0.5 * (k_ff + k_ff.T))))


def _solve_path(
    params, w_span_mm, depth_b_mm, rho_g_mm3, e_mpa, d_max_mm, n_steps,
    mode2_defect=0.0, mode3_defect=0.0, check_eigs=True, check_eq2=True,
):
    coords, elems, widths, thicks, elem_kts, top_node, fixed_dofs, mass_g = _build_double_arch_mesh(
        params, w_span_mm, depth_b_mm, rho_g_mm3, mode2_defect=mode2_defect, mode3_defect=mode3_defect
    )
    mesh = _CorotationalMesh(coords, elems, widths, thicks, e_mpa, elem_kts=elem_kts)
    n_dof = mesh.n_dof
    load_dof = 3 * top_node + 1
    free = np.array([i for i in range(n_dof) if i not in (set(fixed_dofs) | {load_dof})], dtype=np.int64)
    free_rel = np.array([i for i in range(n_dof) if i not in set(fixed_dofs)], dtype=np.int64)

    # Linear small-strain tangent stiffness at u=0 (low-fidelity baseline!)
    _, k_lin0, _, _ = mesh.assemble(np.zeros(n_dof), need_k=True)
    try:
        u_lin_free = np.linalg.solve(k_lin0[np.ix_(free, free)], k_lin0[free, load_dof] * 1.0)
        k_lin_eff = float(k_lin0[load_dof, load_dof] - np.dot(k_lin0[load_dof, free], u_lin_free))
    except Exception:
        k_lin_eff = 0.0

    u = np.zeros(n_dof, dtype=np.float64)
    deltas = np.linspace(0.0, d_max_mm, n_steps + 1)
    forces = np.zeros(n_steps + 1, dtype=np.float64)
    strains = np.zeros(n_steps + 1, dtype=np.float64)
    u_hist = [u.copy()]
    min_eig = 1e9
    max_res = 0.0
    k_last = None

    for step in range(1, n_steps + 1):
        d_prev = float(deltas[step - 1])
        d_cur = float(deltas[step])
        u_new, k_new, rn = _newton_solve_step(mesh, u, load_dof, free, d_cur, k_last=k_last, d_step=d_cur - d_prev)
        if rn > 1e-4:
            d_mid = 0.5 * (d_prev + d_cur)
            u_m, k_m, rn_m = _newton_solve_step(mesh, u, load_dof, free, d_mid, k_last=k_last, d_step=d_mid - d_prev)
            if rn_m <= 1e-3:
                u_2, k_2, rn_2 = _newton_solve_step(mesh, u_m, load_dof, free, d_cur, k_last=k_m, d_step=d_cur - d_mid)
                if rn_2 < rn:
                    u_new, k_new, rn = u_2, k_2, rn_2
        if rn <= 1e-2 or k_new is not None:
            u = u_new
        if rn > max_res:
            max_res = rn

        f_int, k_t, _, eps_m = mesh.assemble(u, need_k=True)
        k_last = k_t
        u_hist.append(u.copy())
        forces[step] = float(-f_int[load_dof]) if math.isfinite(float(f_int[load_dof])) else 0.0
        strains[step] = float(eps_m) if math.isfinite(eps_m) else 1.0
        if check_eigs:
            k_ff = k_t[np.ix_(free, free)]
            if np.all(np.isfinite(k_ff)):
                e0 = float(np.min(np.linalg.eigvalsh(0.5 * (k_ff + k_ff.T))))
                if e0 < min_eig:
                    min_eig = e0
            else:
                min_eig = -1.0

    if check_eigs and min_eig > 1e8:
        min_eig = -1.0
    elif not check_eigs:
        min_eig = 0.0

    # Verify unconstrained (actuator-released) stable second equilibrium near second force zero
    eq2_eig = -1.0
    if check_eq2:
        i_min = int(np.argmin(forces[1:])) + 1
        i_peak = int(np.argmax(forces[:i_min])) if i_min > 1 else 0
        if forces[i_min] < 0.0 and i_min > 1 and forces[i_peak] > 1e-3 and i_min > i_peak:
            idx2 = i_min
            while idx2 < len(forces) - 1 and forces[idx2 + 1] < 0.0:
                idx2 += 1
            if idx2 < len(forces) - 1:
                frac2 = (-forces[idx2]) / max(forces[idx2 + 1] - forces[idx2], 1e-12)
                u_guess = (1.0 - frac2) * u_hist[idx2] + frac2 * u_hist[idx2 + 1]
                min_snap = float(deltas[i_peak] + 0.5 * (deltas[i_min] - deltas[i_peak]))
                eq2_eig = _verify_released_second_eq(mesh, u_guess, load_dof, free_rel, min_snap)

    conv = bool(max_res <= 1e-3)
    return deltas, forces, strains, min_eig, eq2_eig, mass_g, conv, k_lin_eff


def _trapz(y, x):
    """NumPy 1.x & 2.x compatible trapezoidal integration."""
    ya = np.asarray(y, dtype=np.float64)
    xa = np.asarray(x, dtype=np.float64)
    if len(ya) < 2:
        return 0.0
    return float(0.5 * np.sum((ya[1:] + ya[:-1]) * (xa[1:] - xa[:-1])))


def _extract_curve_metrics(deltas, forces, strains, min_eig, eq2_eig, mass_g, conv, eta_ve, eps_yield):
    i_min = int(np.argmin(forces[1:])) + 1
    f_min = float(forces[i_min])
    i_peak = int(np.argmax(forces[:i_min])) if i_min > 1 else 0
    f_peak = float(forces[i_peak])
    ratio = f_min / max(f_peak, 1e-6) if f_peak > 1e-3 else 1.0
    trap_ratio = 0.0
    d2_frac = 1.0
    # Full-stroke maximum notched strain (already weighted per element by each arch's local root fillet factor)
    eps_notched = float(np.max(strains))
    if f_min < 0.0 and i_min > 1 and f_peak > 1e-3 and i_min > i_peak:
        idx1 = i_peak
        while idx1 < i_min and forces[idx1 + 1] >= 0.0:
            idx1 += 1
        d1 = deltas[idx1] + (forces[idx1] / max(forces[idx1] - forces[idx1 + 1], 1e-12)) * (deltas[idx1 + 1] - deltas[idx1])
        u_in = _trapz(np.maximum(np.append(forces[: idx1 + 1], 0.0), 0.0), np.append(deltas[: idx1 + 1], d1))
        idx2 = i_min
        while idx2 < len(forces) - 1 and forces[idx2 + 1] < 0.0:
            idx2 += 1
        if idx2 < len(forces) - 1:
            frac2 = (-forces[idx2]) / max(forces[idx2 + 1] - forces[idx2], 1e-12)
            d2 = deltas[idx2] + frac2 * (deltas[idx2 + 1] - deltas[idx2])
            d2_frac = float(d2 / max(float(deltas[-1]), 1e-9))
            u_neg = _trapz(
                np.maximum(-np.concatenate([[0.0], forces[idx1 + 1 : idx2 + 1], [0.0]]), 0.0),
                np.concatenate([[d1], deltas[idx1 + 1 : idx2 + 1], [d2]]),
            )
            trap_ratio = max(0.0, u_in - u_neg) / max(u_in, 1e-9)

    # Phenomenological strain-dependent viscoelastic relaxation factor on loading-curve metrics
    ve_decay = max(0.75, 1.0 - eta_ve * (eps_notched / max(eps_yield, 0.02)))
    eff_trap = trap_ratio * ve_decay
    eff_ratio = ratio * ve_decay
    return {
        "F_peak": f_peak,
        "F_min": f_min,
        "ratio": float(eff_ratio),
        "trap_ratio": float(eff_trap),
        "spec_F": f_peak / max(mass_g, 1e-6),
        "max_eps": float(eps_notched),
        "min_eig": float(min_eig),
        "eq2_eig": float(eq2_eig),
        "d2_frac": float(d2_frac),
        "mass_g": float(mass_g),
        "conv": bool(conv),
    }


def self_test():
    # 1. Exact consistent tangent stiffness symmetry & FD match at finite rotation
    p_test = {
        "arch_rise_mm": 4.0, "arch_rise_ratio": 0.96,
        "arch_thick_mid_mm": 0.72, "arch_thick_end_mm": 0.64,
        "shape_harm2": 0.04, "lower_thick_ratio": 0.95,
        "shuttle_sep_mm": 10.5, "shuttle_thick_mm": 2.4,
        "wall_thick_mm": 4.2, "base_offset_mm": 2.8,
    }
    coords, elems, widths, thicks, elem_kts, _, _, _ = _build_double_arch_mesh(
        p_test, 50.0, 10.0, 1.02e-3, mode2_defect=0.015, mode3_defect=0.008
    )
    mesh = _CorotationalMesh(coords, elems, widths, thicks, 1950.0, elem_kts=elem_kts)
    rng = np.random.default_rng(17)
    u_r = np.zeros(mesh.n_dof, dtype=np.float64)
    u_r[0::3] = rng.uniform(-1.2, 1.2, coords.shape[0])
    u_r[1::3] = rng.uniform(-2.0, 2.0, coords.shape[0])
    u_r[2::3] = rng.uniform(-0.25, 0.25, coords.shape[0])
    _, k0, _, _ = mesh.assemble(u_r, need_k=True)
    sym_err = float(np.linalg.norm(k0 - k0.T) / max(np.linalg.norm(k0), 1e-12))

    k_fd = np.zeros_like(k0)
    eps_fd = 1e-6
    for j in range(mesh.n_dof):
        up = u_r.copy(); up[j] += eps_fd
        um = u_r.copy(); um[j] -= eps_fd
        fp, _, _, _ = mesh.assemble(up, need_k=False)
        fm, _, _, _ = mesh.assemble(um, need_k=False)
        k_fd[:, j] = (fp - fm) / (2.0 * eps_fd)
    fd_err = float(np.linalg.norm(k0 - k_fd) / max(np.linalg.norm(k0), 1e-12))

    # 2. Exact small-strain doubly-clamped Euler-Bernoulli beam limit k = 192 E I / L^3
    l_b, b_b, t_b, e_b, n_s = 50.0, 10.0, 1.0, 2200.0, 8
    bc = np.array([[l_b * i / n_s, 0.0] for i in range(n_s + 1)], dtype=np.float64)
    be = np.array([[i, i + 1] for i in range(n_s)], dtype=np.int64)
    bm = _CorotationalMesh(bc, be, np.full(n_s, b_b), np.full(n_s, t_b), e_b)
    _, kl, _, _ = bm.assemble(np.zeros(bm.n_dof), need_k=True)
    mid_v = 3 * (n_s // 2) + 1
    fix = {0, 1, 2, 3 * n_s, 3 * n_s + 1, 3 * n_s + 2}
    fr = np.array([i for i in range(bm.n_dof) if i not in fix], dtype=np.int64)
    rhs = np.zeros(len(fr)); rhs[int(np.where(fr == mid_v)[0][0])] = 1.0
    u_sol = np.linalg.solve(kl[np.ix_(fr, fr)], rhs)
    k_num = 1.0 / float(u_sol[int(np.where(fr == mid_v)[0][0])])
    k_exact = 192.0 * e_b * (b_b * (t_b ** 3) / 12.0) / (l_b ** 3)
    lin_err = abs(k_num - k_exact) / k_exact

    passed = sym_err < 1e-12 and fd_err < 1e-5 and lin_err < 1e-10
    return {
        "passed": bool(passed),
        "tangent_sym_err": sym_err,
        "tangent_fd_err": fd_err,
        "euler_bernoulli_limit_err": float(lin_err),
    }


def _eval_full_bistable(vals, mat_name, w_span, depth_b, d_max, n_steps, mode2_def, mode3_def, eps_tol, compute_lf=False):
    e_mpa, rho_kg, eps_y, eta_ve = POLYMERS[mat_name]
    rho_g_mm3 = rho_kg * 1e-6

    # Path 1: nominal symmetric + every-step constrained tangent eigenvalue + actuator-released 2nd equilibrium
    d_s, f_s, st_s, eig_s, eq2_s, m_s, conv_s, _ = _solve_path(
        vals, w_span, depth_b, rho_g_mm3, e_mpa, d_max, n_steps, 0.0, 0.0, check_eigs=True, check_eq2=True
    )
    m_sym = _extract_curve_metrics(d_s, f_s, st_s, eig_s, eq2_s, m_s, conv_s, eta_ve, eps_y)

    # Path 2: Mode-2 anti-symmetric + Mode-3 third-harmonic symmetric imperfections across nominal + 4 AM corners
    if eps_tol <= 0.0:
        corners = [(1.0, 1.0, mode2_def, mode3_def)]
    else:
        corners = [
            (1.0, 1.0, mode2_def, 0.0),
            (1.0, 1.0, 0.0, mode3_def),
            (1.0 - eps_tol, 1.0 - eps_tol, mode2_def, mode3_def),
            (1.0 + eps_tol, 1.0 + eps_tol, mode2_def, -mode3_def),
            (1.0 + eps_tol, 1.0 - eps_tol, -mode2_def, mode3_def),
            (1.0 - eps_tol, 1.0 + eps_tol, mode2_def, mode3_def),
        ]
    asym_ratios, trap_vals, spec_fs, eps_vals, min_eigs, eq2_eigs, d2_fracs = (
        [], [], [], [], [m_sym["min_eig"]], [m_sym["eq2_eig"]], [m_sym["d2_frac"]]
    )
    all_conv = bool(m_sym["conv"])
    for s_t, s_h, m2, m3 in corners:
        vc = dict(vals)
        vc["arch_rise_mm"] = vals["arch_rise_mm"] * s_h
        vc["arch_thick_mid_mm"] = vals["arch_thick_mid_mm"] * s_t
        vc["arch_thick_end_mm"] = vals["arch_thick_end_mm"] * s_t
        dc, fc, stc, eigc, eq2c, mc, convc, _ = _solve_path(
            vc, w_span, depth_b, rho_g_mm3, e_mpa, d_max, n_steps, m2, m3,
            check_eigs=True, check_eq2=True,
        )
        met = _extract_curve_metrics(dc, fc, stc, eigc, eq2c, mc, convc, eta_ve, eps_y)
        all_conv = all_conv and met["conv"]
        asym_ratios.append(met["ratio"])
        trap_vals.append(met["trap_ratio"])
        spec_fs.append(met["spec_F"])
        eps_vals.append(met["max_eps"])
        min_eigs.append(met["min_eig"])
        eq2_eigs.append(met["eq2_eig"])
        d2_fracs.append(met["d2_frac"])

    # Matched-corner low-fidelity nonlinear surrogate: idealized symmetric elastic arches
    # (omitting Mode-2/Mode-3 geometric defects, root-fillet notch K_t, and viscoelastic relaxation)
    lf_wc_ratio, lf_wc_trap, lf_wc_spec_f, lf_wc_eps, lf_all_conv = 0.0, 0.0, 0.0, 0.0, False
    if compute_lf:
        lf_corners = [(1.0, 1.0)] if eps_tol <= 0.0 else [
            (1.0, 1.0),
            (1.0 - eps_tol, 1.0 - eps_tol),
            (1.0 + eps_tol, 1.0 + eps_tol),
            (1.0 + eps_tol, 1.0 - eps_tol),
            (1.0 - eps_tol, 1.0 + eps_tol),
        ]
        lf_ratios, lf_traps, lf_sfs, lf_epss = [], [], [], []
        lf_all_conv = True
        for s_t, s_h in lf_corners:
            vc = dict(vals)
            vc["arch_rise_mm"] = vals["arch_rise_mm"] * s_h
            vc["arch_thick_mid_mm"] = vals["arch_thick_mid_mm"] * s_t
            vc["arch_thick_end_mm"] = vals["arch_thick_end_mm"] * s_t
            coords_l, elems_l, widths_l, thicks_l, _, top_l, fix_l, m_l = _build_double_arch_mesh(
                vc, w_span, depth_b, rho_g_mm3, mode2_defect=0.0, mode3_defect=0.0
            )
            # Un-notched elem_kts=1.0, pure elastic eta_ve=0.0, symmetric path (m2=0, m3=0)
            mesh_l = _CorotationalMesh(coords_l, elems_l, widths_l, thicks_l, e_mpa, elem_kts=None)
            load_l = 3 * top_l + 1
            free_l = np.array([i for i in range(mesh_l.n_dof) if i not in (set(fix_l) | {load_l})], dtype=np.int64)
            ul = np.zeros(mesh_l.n_dof, dtype=np.float64)
            dl = np.linspace(0.0, d_max, n_steps + 1)
            fl = np.zeros(n_steps + 1, dtype=np.float64)
            stl = np.zeros(n_steps + 1, dtype=np.float64)
            kl_last = None
            max_r_l = 0.0
            for stp in range(1, n_steps + 1):
                u_n, k_n, r_n = _newton_solve_step(mesh_l, ul, load_l, free_l, float(dl[stp]), k_last=kl_last, d_step=float(dl[stp] - dl[stp - 1]))
                if r_n <= 1e-2 or k_n is not None:
                    ul = u_n
                max_r_l = max(max_r_l, r_n)
                fi_l, kl_last, _, em_l = mesh_l.assemble(ul, need_k=True)
                fl[stp] = float(-fi_l[load_l]) if math.isfinite(float(fi_l[load_l])) else 0.0
                stl[stp] = float(em_l) if math.isfinite(em_l) else 1.0
            ml_met = _extract_curve_metrics(dl, fl, stl, 0.0, 0.0, m_l, bool(max_r_l <= 1e-3), 0.0, eps_y)
            lf_all_conv = lf_all_conv and ml_met["conv"]
            lf_ratios.append(ml_met["ratio"])
            lf_traps.append(ml_met["trap_ratio"])
            lf_sfs.append(ml_met["spec_F"])
            lf_epss.append(ml_met["max_eps"])
        lf_wc_ratio = float(max(lf_ratios))
        lf_wc_trap = float(min(lf_traps))
        lf_wc_spec_f = float(min(lf_sfs))
        lf_wc_eps = float(max(lf_epss))

    return {
        "all_converged": all_conv,
        "sym_ratio": m_sym["ratio"],
        "sym_min_eig": m_sym["min_eig"],
        "wc_min_eig": float(min(min_eigs)),
        "wc_eq2_eig": float(min(eq2_eigs)),
        "wc_d2_frac": float(max(d2_fracs)),
        "nom_spec_F": m_sym["spec_F"],
        "nom_trap_ratio": m_sym["trap_ratio"],
        "wc_asym_ratio": float(max(asym_ratios)),
        "wc_trap_ratio": float(min([m_sym["trap_ratio"], *trap_vals])),
        "wc_spec_F": float(min([m_sym["spec_F"], *spec_fs])),
        "wc_max_eps": float(max([m_sym["max_eps"], *eps_vals])),
        "eps_yield": float(eps_y),
        "mass_g": m_sym["mass_g"],
        "lf_all_conv": lf_all_conv,
        "lf_wc_ratio": lf_wc_ratio,
        "lf_wc_trap": lf_wc_trap,
        "lf_wc_spec_F": lf_wc_spec_f,
        "lf_wc_eps": lf_wc_eps,
    }


def verify(candidate):
    if not isinstance(candidate, dict):
        return {
            "passed": False, "primary_score": 0.0, "min_margin": -1.0,
            "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
            "reasons": ["candidate must be a dict"],
        }
    mat_name = candidate.get("material")
    if not isinstance(mat_name, str) or mat_name not in POLYMERS:
        return {
            "passed": False, "primary_score": 0.0, "min_margin": -1.0,
            "margins": {"material_catalog": -1.0}, "metrics": {}, "descriptors": {},
            "reasons": ["invalid polymer material"],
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

    ev = _eval_full_bistable(
        vals, mat_name,
        float(CONFIG["span_w_mm"]), float(CONFIG["depth_b_mm"]),
        float(CONFIG["d_max_mm"]), int(CONFIG["n_steps"]),
        float(CONFIG["mode2_defect"]), float(CONFIG["mode3_defect"]),
        float(CONFIG["perturbation_frac"]),
        compute_lf=True,
    )

    t_sym = float(CONFIG["target_max_sym_ratio"])
    t_asym = float(CONFIG["target_max_asym_ratio"])
    t_trap = float(CONFIG["target_min_trap_ratio"])
    t_specf = float(CONFIG["target_min_spec_F"])
    max_eps_lim = ev["eps_yield"] / float(CONFIG["yield_safety_factor"])
    min_eig_req = float(CONFIG["min_tangent_eig"])

    margins = {
        "newton_converged": 1.0 if ev["all_converged"] else -1.0,
        "sym_bistable_ratio": (t_sym - ev["sym_ratio"]) / max(abs(t_sym), 0.15),
        "wc_dualmode_asym_ratio": (t_asym - ev["wc_asym_ratio"]) / max(abs(t_asym), 0.12),
        "wc_trap_ratio": (ev["wc_trap_ratio"] - t_trap) / max(t_trap, 0.2),
        "wc_spec_F": (ev["wc_spec_F"] - t_specf) / max(t_specf, 1.0),
        "wc_notched_yield_strain": (max_eps_lim - ev["wc_max_eps"]) / max(max_eps_lim, 0.02),
        "wc_tangent_bifurcation_eig": (ev["wc_min_eig"] - min_eig_req) / 0.15,
        "wc_released_eq2_stability": (ev["wc_eq2_eig"] - 1e-4) / 0.15,
    }
    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    nom_score = ev["nom_spec_F"] * ev["nom_trap_ratio"]
    wc_score = ev["wc_spec_F"] * ev["wc_trap_ratio"]
    # Matched-corner low-fidelity nonlinear surrogate: idealized symmetric un-notched elastic double-arch
    lf_score = ev["lf_wc_spec_F"] * ev["lf_wc_trap"]
    score_gap_rel = abs(lf_score - wc_score) / max(abs(wc_score), 0.1)
    eps_gap_rel = abs(ev["lf_wc_eps"] - ev["wc_max_eps"]) / max(abs(ev["wc_max_eps"]), 0.01)
    ratio_gap_rel = abs(ev["lf_wc_ratio"] - ev["wc_asym_ratio"]) / max(abs(ev["wc_asym_ratio"]), 0.05)
    rel_disc = max(score_gap_rel, eps_gap_rel, ratio_gap_rel)

    return {
        "passed": passed,
        "primary_score": float(wc_score),
        "nominal_score": float(nom_score),
        "worst_case_score": float(wc_score),
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "all_converged": ev["all_converged"],
            "sym_ratio": ev["sym_ratio"],
            "wc_asym_ratio": ev["wc_asym_ratio"],
            "wc_trap_ratio": ev["wc_trap_ratio"],
            "wc_spec_F_N_per_g": ev["wc_spec_F"],
            "wc_max_eps": ev["wc_max_eps"],
            "max_eps_limit": max_eps_lim,
            "wc_min_eig": ev["wc_min_eig"],
            "wc_released_eq2_eig": ev["wc_eq2_eig"],
            "mass_g": ev["mass_g"],
        },
        "descriptors": {
            "material": mat_name,
            "mass_g": ev["mass_g"],
            "min_arch_thick_mm": min(vals["arch_thick_mid_mm"], vals["arch_thick_end_mm"]) * min(1.0, vals["lower_thick_ratio"]),
            "arch_rise_mm": vals["arch_rise_mm"],
            "wall_thick_mm": vals["wall_thick_mm"],
        },
        "fidelity_diagnostics": {
            "mechanism": "matched_corner_large_rotation_dualmode_imperfection_fillet_and_relaxation_proxy",
            "low_fid_score": float(lf_score),
            "high_fid_score": float(wc_score),
            "low_fid_wc_spec_F_N_per_g": float(ev["lf_wc_spec_F"]),
            "high_fid_wc_spec_F_N_per_g": float(ev["wc_spec_F"]),
            "low_fid_all_converged": bool(ev["lf_all_conv"]),
            "low_fid_wc_max_eps": float(ev["lf_wc_eps"]),
            "high_fid_wc_max_eps": float(ev["wc_max_eps"]),
            "rel_discrepancy": float(rel_disc),
            "low_fid_would_pass": bool(
                ev["lf_all_conv"]
                and ev["lf_wc_ratio"] <= t_sym
                and ev["lf_wc_trap"] >= t_trap
                and ev["lf_wc_spec_F"] >= t_specf
                and ev["lf_wc_eps"] <= max_eps_lim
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
        "span_w_mm": 50.0, "depth_b_mm": 10.0, "d_max_mm": 10.8,
        "n_steps": 24, "mode2_defect": 0.018, "mode3_defect": 0.012,
        "perturbation_frac": 0.05, "yield_safety_factor": 1.40,
        "target_max_sym_ratio": -0.25, "target_max_asym_ratio": -0.15,
        "target_min_trap_ratio": 0.60, "target_min_spec_F": 4.0,
        "min_tangent_eig": 0.0,
    }
    src = _VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(dummy_cfg))
    exec(compile(src, "bistable_multimode_synth.py", "exec"), ns)
    return ns


def synthesize_bistable_multimode_snapthrough_metamaterial(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
) -> SynthesizedDraft:
    """Synthesize an 11-parameter dual-mode bifurcation-hardened viscoelastic bistable task."""
    hc = hardness or HardnessConfig(
        hardness_level=2,
        target_tightness=0.96,
        perturbation_frac=0.05,
        n_coupled_objectives=4,
        de_cliche_seed=1,
    )
    rng = np.random.default_rng(int(seed + 281 * hc.de_cliche_seed + 19 * hc.hardness_level))

    w_span = round(float(rng.uniform(48.0, 54.0)), 1)
    depth_b = 10.0
    d_max = round(0.19 * w_span, 2)
    n_steps = 24
    mode2_def = round(float(rng.uniform(0.016, 0.022)), 4)
    mode3_def = round(float(rng.uniform(0.010, 0.015)), 4)
    eps_tol = float(np.clip(hc.perturbation_frac, 0.035, 0.070))
    yield_sf = 1.40

    ns = _compile_ns()
    eval_full = ns["_eval_full_bistable"]
    polymers = ns["POLYMERS"]

    lo_v = np.array([b[0] for b in _CONT_BOUNDS], dtype=np.float64)
    hi_v = np.array([b[1] for b in _CONT_BOUNDS], dtype=np.float64)

    def _loss(mat_name: str, x: np.ndarray, tol: float, strict_feas: bool = False) -> float:
        xc = np.clip(x, lo_v, hi_v)
        vals = {k: float(v) for k, v in zip(_CONT_KEYS, xc)}
        ev = eval_full(vals, mat_name, w_span, depth_b, d_max, n_steps, mode2_def, mode3_def, tol)
        eps_lim = ev["eps_yield"] / yield_sf
        pen = 0.0
        # During fast tol==0 DE screening, reserve +eps_tol strain & stroke headroom so the
        # +eps_tol AM thickness/rise corners remain strictly feasible & smoothly away from d_max!
        if tol <= 0.0:
            eps_cap = eps_lim * max(0.88, 0.98 - 1.0 * eps_tol)
            sym_lim = -0.18
            asym_lim = -0.13
            d2_cap = max(0.84, 0.93 - 1.1 * eps_tol)
        else:
            eps_cap = eps_lim * (0.990 if strict_feas else 0.980)
            sym_lim = -0.17
            asym_lim = -0.12
            d2_cap = 0.965 if strict_feas else 0.945
        eig_fl = 0.020
        eq2_fl = 0.035
        if not ev["all_converged"]:
            pen += 20.0
        if ev["sym_ratio"] > sym_lim:
            pen += 35.0 * (ev["sym_ratio"] - sym_lim) + 1.0
        if ev["wc_asym_ratio"] > asym_lim:
            pen += 40.0 * (ev["wc_asym_ratio"] - asym_lim) + 1.0
        if ev["wc_max_eps"] > eps_cap:
            pen += 320.0 * (ev["wc_max_eps"] - eps_cap) + 1.5
        if ev["wc_trap_ratio"] < 0.60:
            pen += 12.0 * (0.60 - ev["wc_trap_ratio"]) + 0.5
        if ev["wc_min_eig"] < eig_fl:
            pen += 25.0 * (eig_fl - ev["wc_min_eig"]) + 1.2
        if ev["wc_eq2_eig"] < eq2_fl:
            pen += 15.0 * (eq2_fl - ev["wc_eq2_eig"]) + 1.0
        if ev["wc_d2_frac"] > d2_cap:
            pen += 60.0 * (ev["wc_d2_frac"] - d2_cap) + 1.5
        if pen > 0.0:
            return 100.0 + pen
        score = 1.25 * (ev["wc_spec_F"] * ev["wc_trap_ratio"]) + 0.65 * (-ev["wc_asym_ratio"])
        return -score

    phys_seeds = np.clip(
        np.array(
            [
                [5.50, 0.96, 0.92, 0.84, -0.09, 0.96,  7.2, 1.55, 2.75, 2.85],
                [5.85, 0.98, 0.98, 0.90, -0.10, 0.98,  6.8, 1.48, 2.55, 2.85],
                [5.10, 0.95, 0.82, 0.74, -0.08, 0.95,  8.2, 1.70, 3.10, 2.95],
                [4.80, 0.98, 0.72, 0.64, -0.09, 0.98,  9.5, 1.85, 3.50, 3.00],
                [4.60, 0.98, 0.56, 0.48, -0.08, 0.98, 14.5, 3.20, 4.90, 3.00],
                [5.30, 0.92, 0.88, 0.78, -0.11, 0.92,  7.6, 1.60, 2.90, 2.90],
                [4.50, 1.05, 0.58, 0.70, -0.10, 1.05,  8.0, 1.70, 2.70, 3.00],
                [4.30, 1.00, 0.55, 0.65, -0.09, 1.00,  7.2, 1.55, 2.55, 2.90],
            ],
            dtype=np.float64,
        ),
        lo_v,
        hi_v,
    )

    cand_mats = ["PEEK_Flex", "Nylon_PA12", "Delrin_POM", "Polypropylene_PP"]
    basins: list[tuple[float, str, np.ndarray, bool]] = []
    if incumbent_witness is not None:
        im = str(incumbent_witness.get("material", ""))
        if im in _POLYMER_CATALOG and all(k in incumbent_witness for k in _CONT_KEYS):
            ix = np.clip(np.array([float(incumbent_witness[k]) for k in _CONT_KEYS], dtype=np.float64), lo_v, hi_v)
            basins.append((_loss(im, ix, eps_tol, strict_feas=True), im, ix, True))

    rng_i = np.random.default_rng(int(seed + 131 * hc.hardness_level))
    for m_idx, m_name in enumerate(cand_mats):
        pop_n = 36
        init_pop = rng_i.uniform(lo_v, hi_v, size=(pop_n, len(_CONT_BOUNDS)))
        init_pop[: len(phys_seeds)] = phys_seeds
        res_de = differential_evolution(
            lambda x, mn=m_name: _loss(mn, x, 0.0),
            bounds=_CONT_BOUNDS,
            init=init_pop,
            seed=int(seed + 37 * m_idx + 11 * hc.hardness_level),
            maxiter=24,
            tol=2e-3,
            polish=False,
        )
        xc = np.clip(res_de.x, lo_v, hi_v)
        basins.append((_loss(m_name, xc, eps_tol), m_name, xc, False))

    basins.sort(key=lambda item: item[0])
    best_f = 1e9
    best_mat = basins[0][1]
    best_x = basins[0][2]
    best_strict = basins[0][3]

    for f0, m_name, x0, sf in basins[:3]:
        rp = minimize(
            lambda x, mn=m_name, sfl=sf: _loss(mn, x, eps_tol, strict_feas=sfl),
            x0,
            method="Powell",
            bounds=_CONT_BOUNDS,
            options={"maxfev": 150, "ftol": 4e-4},
        )
        xc = np.clip(rp.x if rp.fun < f0 else x0, lo_v, hi_v)
        fc = _loss(m_name, xc, eps_tol, strict_feas=sf)
        if fc < best_f:
            best_f, best_mat, best_x, best_strict = fc, m_name, xc.copy(), sf

    rnm = minimize(
        lambda x: _loss(best_mat, x, eps_tol, strict_feas=best_strict),
        best_x,
        method="Nelder-Mead",
        options={"maxfev": 150, "xatol": 1e-3, "fatol": 4e-4},
    )
    x_nm = np.clip(rnm.x, lo_v, hi_v)
    if _loss(best_mat, x_nm, eps_tol, strict_feas=best_strict) < best_f:
        best_x = x_nm

    witness_solution: dict[str, Any] = {
        "material": best_mat,
        **{k: round(float(v), 5) for k, v in zip(_CONT_KEYS, best_x)},
    }
    w_eval = eval_full(
        {k: witness_solution[k] for k in _CONT_KEYS},
        best_mat, w_span, depth_b, d_max, n_steps, mode2_def, mode3_def, eps_tol,
    )

    # Tight Frontier Carving (98.0% - 98.8% of true witness frontier; razor-sharp Pareto ridge)
    t = float(np.clip(hc.target_tightness, 0.30, 0.985))
    carve = 0.94 + 0.048 * t  # 0.986 at t=0.96
    t_sym = round(min(-0.15, w_eval["sym_ratio"] * (0.94 + 0.045 * t)), 4)
    if w_eval["sym_ratio"] > t_sym - 0.005:
        t_sym = round(w_eval["sym_ratio"] + 0.006, 4)
    t_asym = round(min(-0.10, w_eval["wc_asym_ratio"] * (0.94 + 0.045 * t)), 4)
    if w_eval["wc_asym_ratio"] > t_asym - 0.005:
        t_asym = round(w_eval["wc_asym_ratio"] + 0.006, 4)
    t_trap = round(w_eval["wc_trap_ratio"] * carve, 4)
    t_specf = round(w_eval["wc_spec_F"] * carve, 4)

    config = {
        "bounds": {k: [float(b[0]), float(b[1])] for k, b in zip(_CONT_KEYS, _CONT_BOUNDS)},
        "span_w_mm": w_span,
        "depth_b_mm": depth_b,
        "d_max_mm": d_max,
        "n_steps": n_steps,
        "mode2_defect": mode2_def,
        "mode3_defect": mode3_def,
        "perturbation_frac": eps_tol,
        "yield_safety_factor": yield_sf,
        "target_max_sym_ratio": t_sym,
        "target_max_asym_ratio": t_asym,
        "target_min_trap_ratio": t_trap,
        "target_min_spec_F": t_specf,
        "min_tangent_eig": 0.0,
    }
    verifier_source = _VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True))

    candidate_schema: dict[str, Any] = {
        "type": "object",
        "required": ["material", *list(_CONT_KEYS)],
        "properties": {
            "material": {"type": "string", "enum": list(_POLYMER_CATALOG), "description": "Additive-manufacturing polymer material."},
            "arch_rise_mm": {"type": "number", "minimum": 2.6, "maximum": 6.2, "unit": "mm", "description": "Upper curved arch initial apex rise."},
            "arch_rise_ratio": {"type": "number", "minimum": 0.75, "maximum": 1.22, "description": "Ratio of lower arch rise to upper arch rise."},
            "arch_thick_mid_mm": {"type": "number", "minimum": 0.45, "maximum": 1.15, "unit": "mm", "description": "In-plane arch thickness at apex midpoint."},
            "arch_thick_end_mm": {"type": "number", "minimum": 0.42, "maximum": 1.10, "unit": "mm", "description": "In-plane arch thickness at side-wall attachment roots."},
            "shape_harm2": {"type": "number", "minimum": -0.22, "maximum": 0.22, "description": "Second-harmonic cosine arch shape modulation."},
            "lower_thick_ratio": {"type": "number", "minimum": 0.75, "maximum": 1.25, "description": "Thickness scaling of lower arch relative to upper arch."},
            "shuttle_sep_mm": {"type": "number", "minimum": 6.5, "maximum": 16.0, "unit": "mm", "description": "Vertical separation between lower and upper arch attachment levels on the side walls."},
            "shuttle_thick_mm": {"type": "number", "minimum": 1.4, "maximum": 3.6, "unit": "mm", "description": "Central connecting shuttle strut width."},
            "wall_thick_mm": {"type": "number", "minimum": 2.4, "maximum": 5.2, "unit": "mm", "description": "Compliant side-wall beam thickness providing lateral frame stiffness."},
            "base_offset_mm": {"type": "number", "minimum": 2.8, "maximum": 5.6, "unit": "mm", "description": "Base vertical clearance from clamped foundation to lower arch attachment level."},
        },
    }

    title = (
        f"Dual-Mode Imperfection-Hardened Bistable Snap-Through Cell "
        f"(W={w_span:.1f} mm, spec_F>={t_specf:.4f} N/g)"
    )
    problem_statement = (
        f"## {title}\n\n"
        f"Design a compact 11-parameter (`1` discrete AM polymer in `{list(_POLYMER_CATALOG)}` + `10` continuous "
        f"double-arch geometry parameters) planar reusable bistable energy-trapping metamaterial cell of "
        f"span `W = {w_span:.1f} mm` and out-of-plane depth `b = {depth_b:.1f} mm` compressed vertically up to "
        f"`d_max = {d_max:.2f} mm` (`0.19*W` vertical stroke).\n\n"
        f"### Mechanics Scope, Loading & Nonlinear Stability Requirements\n"
        f"Two deformable vertical side walls clamped at their base (`y = 0`) are rigidly framed at their inner joints "
        f"to a pair of tapered curved cosine+second-harmonic arches whose wall attachment levels are separated "
        f"vertically by `shuttle_sep_mm` (the arch roots translate and rotate with the compliant side walls under load); "
        f"the arches are coupled at midspan (`s = 0.5`) by a central vertical shuttle (whose initial length depends on "
        f"`shuttle_sep_mm`, the difference in arch rises, and any Mode-3 imperfection). Downward vertical displacement "
        f"`-d` is applied at the upper midspan node (horizontal and rotational DOFs free) across `{n_steps}` uniform "
        f"increments using **corotational large-rotation, small-local-strain linear-elastic planar Euler-Bernoulli "
        f"beam-frame FEM** (reduced-order frame model omitting transverse shear, self-contact, and out-of-plane "
        f"buckling; Newton equilibrium gate `||r|| <= 1e-3`). Polymer `(E, rho, eps_yield, eta_ve)` constants and "
        f"empirical root-fillet stress-concentration & relaxation-proxy coefficients are calibrated inside the physical "
        f"oracle. Peak notched strain is the maximum over all beam elements (arches, compliant side walls, and shuttle) "
        f"evaluated at the `{n_steps}` prescribed stroke samples (weighted on the arches by each arch's local "
        f"root-fillet factor; not evaluating adaptive Newton substeps or inter-sample extrema), and viscoelastic "
        f"relaxation is represented by a **phenomenological strain-dependent multiplier** on the quasi-static elastic "
        f"loading-curve force-ratio and trapped-work ratio (empirical proxy, not a time-domain unload/dwell constitutive "
        f"cycle). Seven paths are evaluated: (a) the symmetric nominal path, (b) pure **Mode-2 anti-symmetric "
        f"(`{mode2_def*100:.2f}%`)** and pure **Mode-3 third-harmonic symmetric (`{mode3_def*100:.2f}%`)** geometric "
        f"imperfection paths on nominal geometry, AND (c) all 4 signed `+/-{eps_tol*100:.1f}%` AM thickness/rise "
        f"tolerance corners combined with Mode-2/Mode-3 defects `(s_t, s_h, m2, m3) = (1-eps, 1-eps, +m2, +m3), "
        f"(1+eps, 1+eps, +m2, -m3), (1+eps, 1-eps, -m2, +m3), (1-eps, 1+eps, +m2, +m3)` (scaling `arch_rise_mm`, "
        f"`arch_thick_mid_mm`, `arch_thick_end_mm` without clipping):\n"
        f"1. **Symmetric Bistable Snap-Through Depth (path (a))**: relaxation-adjusted force ratio "
        f"`F_min / F_peak <= {t_sym:.4f}` (where `F_peak` is the maximum sampled vertical force prior to the "
        f"negative-force valley `F_min`; paths without a positive pre-valley peak `F_peak > 1e-3 N` fail bistability, "
        f"trapping, and release gates).\n"
        f"2. **Dual-Mode Imperfection Survival (worst of the 6 perturbed paths (b)-(c))**: worst-case Mode-2/Mode-3 "
        f"perturbed snap-through ratio `<= {t_asym:.4f}`.\n"
        f"3. **All-Path Constrained Stability & Actuator-Released Second Equilibrium (all 7 paths (a)-(c))**: "
        f"converged Newton equilibrium (`||r|| <= 1e-3`), non-negative lowest constrained tangent eigenvalue `>= 0.0` "
        f"across all `{n_steps}` loaded samples, post-valley sampled force recovery to `>= 0`, AND a stable unconstrained "
        f"second equilibrium after releasing the imposed midspan displacement (converged snapped state retaining at "
        f"least the midpoint displacement halfway between the preceding force peak and force valley, with unconstrained "
        f"tangent eigenvalue `>= 1e-4`).\n"
        f"4. **Energy-Trapping Proxy Ratio (worst across all 7 paths)**: relaxation-adjusted `max(0, U_in - U_neg) / U_in >= {t_trap:.4f}`, "
        f"where `U_in` and `U_neg` are computed via clipped-sample trapezoidal integration (`max(F, 0)` from zero stroke "
        f"to the linearly interpolated zero crossing after `F_peak`, and `max(-F, 0)` from that entry to the linearly "
        f"interpolated nonnegative recovery after the global sampled valley `F_min`).\n"
        f"5. **Specific Peak Snap Force (worst across all 7 paths)**: `F_peak / mass_g >= {t_specf:.4f} N/g` (normalized "
        f"by each path's own cell mass).\n"
        f"6. **Full-Stroke Fillet-Notched Elastic Strain Limit (worst across all 7 paths)**: full-stroke sampled notched "
        f"peak strain `<= eps_yield(material) / {yield_sf:.2f}`.\n\n"
        f"**Ranking Objective**: Among feasible designs passing all requirements above, candidates are ranked by "
        f"`primary_score = wc_spec_F * wc_trap_ratio`.\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )
    assert_method_neutral(title, field_name="title")
    assert_method_neutral(problem_statement, field_name="problem_statement")

    tags = ["corotational_nonlinear_fem", "dual_mode_bifurcation_audit", "bistable_snap_through", "viscoelastic_hysteresis"]
    anchors = [
        "Shan et al., Adv. Mater. 27, 4296-4301 (2015)",
        "Bordiga et al., Nature Materials 23, 1486-1494 (2024)",
        "Qiu, Lang & Slocum, J. Microelectromech. Syst. 13, 137-146 (2004)",
    ]
    for c in concepts:
        if c.concept_id and c.concept_id not in tags:
            tags.append(c.concept_id)
        if c.literature_ref:
            for ref_item in (part.strip() for part in c.literature_ref.split(";")):
                if ref_item and ref_item not in anchors:
                    anchors.append(ref_item)

    return SynthesizedDraft(
        family_id="bistable_multimode_snapthrough_metamaterial",
        subdomain="mechanical_nonlinear",
        title=title,
        concept_tags=tuple(tags),
        literature_anchors=tuple(anchors),
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=witness_solution,
        witness_metrics=w_eval,
        hardness=hc,
        metadata={"config": config, "golden_seed_id": "gs_paper_bistable_multimode_snapthrough"},
    )
