"""Frontier Engine 1: Self-Consistent Photothermal-Detuned Full-Wave RCWA Metagrating (12 params).

Couples exact 1D Fourier Modal Method (RCWA with Li's inverse-rule TM factorization and
Redheffer star-product scattering matrices) with:
  1. Discrete refractory plasmonic (TiN / ZrN / TaN / W) and dielectric (TiO2 / Si3N4 / HfO2 / Ta2O5)
     material selection with realistic dispersive optical constants and thermo-optic coefficients.
  2. Self-consistent steady-state nonlinear photothermal fixed-point coupling: absorbed high-flux
     irradiance heats the metagrating (Delta_T), shifting refractive indices (dn/dT), electron-phonon
     damping gamma(T), and layer heights via thermal expansion (CTE) until self-consistent equilibrium.
  3. Interfacial Debye-Waller roughness scattering loss across oblique TE & TM incidence.
  4. Worst-case lithographic +/-CD and +/-etch-depth corners + CD / aspect-ratio manufacturability.

Emits standardized `descriptors` (T2 taste observables) and `fidelity_diagnostics` (T1 isothermal
smooth-interface surrogate vs. exact photothermal rough-interface full-wave discrepancy).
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
    "period_um",
    "h_top_um",
    "f1_top",
    "f2_top",
    "gap_top",
    "h_sp1_um",
    "h_mid_um",
    "f_mid",
    "shift_mid",
    "h_wg_um",
)

_CONT_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.58, 1.32),   # period_um
    (0.09, 0.48),   # h_top_um
    (0.11, 0.39),   # f1_top
    (0.11, 0.39),   # f2_top
    (0.08, 0.38),   # gap_top
    (0.05, 0.40),   # h_sp1_um
    (0.018, 0.13),  # h_mid_um
    (0.18, 0.84),   # f_mid
    (0.00, 0.50),   # shift_mid
    (0.03, 0.28),   # h_wg_um
)

_REFRACTORY_METALS: tuple[str, ...] = ("TiN", "ZrN", "TaN", "W")
_TOP_DIELECTRICS: tuple[str, ...] = ("TiO2", "Si3N4", "HfO2", "Ta2O5")

_VERIFY_TEMPLATE = '''"""Standalone verifier: Self-Consistent Photothermal Full-Wave RCWA Metagrating."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

CONT_KEYS = (
    "period_um",
    "h_top_um",
    "f1_top",
    "f2_top",
    "gap_top",
    "h_sp1_um",
    "h_mid_um",
    "f_mid",
    "shift_mid",
    "h_wg_um",
)

DIELECTRIC_DB = {
    # (A, B, lam0_sq, k_loss, dn_dT_per_K, cte_per_K)
    "TiO2":  (5.913, 0.2441, 0.0803, 1.5e-4, -1.8e-4, 8.5e-6),
    "Si3N4": (3.890, 0.1450, 0.0420, 1.0e-4,  4.2e-5, 3.2e-6),
    "HfO2":  (3.650, 0.1120, 0.0380, 1.2e-4,  2.8e-5, 6.0e-6),
    "Ta2O5": (4.240, 0.1680, 0.0540, 1.4e-4,  5.5e-5, 4.4e-6),
}

METAL_DB = {
    # (eps_inf, wp_ev, gamma_ev, f_lor, w0_ev, g_lor_ev, beta_T, cte_per_K)
    "TiN": (4.65, 6.85, 0.55, 2.80, 3.65, 1.45, 0.42, 9.4e-6),
    "ZrN": (4.35, 7.60, 0.44, 2.35, 3.95, 1.35, 0.36, 7.2e-6),
    "TaN": (5.10, 6.20, 0.72, 3.10, 3.30, 1.60, 0.48, 6.5e-6),
    "W":   (3.90, 6.50, 0.38, 4.20, 2.55, 1.85, 0.52, 4.5e-6),
}


def _eps_sio2(lam_um, dT=0.0):
    lam2 = lam_um * lam_um
    e0 = (
        1.0
        + 0.6961663 * lam2 / (lam2 - 0.0684043 ** 2)
        + 0.4079426 * lam2 / (lam2 - 0.1162414 ** 2)
        + 0.8974794 * lam2 / (lam2 - 9.896161 ** 2)
    )
    n_t = np.sqrt(np.maximum(e0, 1.0)) + 1.1e-5 * dT
    return (n_t * n_t + 1e-5j).astype(np.complex128)


def _eps_dielectric(name, lam_um, dT=0.0):
    a, b, l0sq, kl, dn_dt, _ = DIELECTRIC_DB[name]
    lam2 = lam_um * lam_um
    e_real = np.maximum(1.2, a + b / np.maximum(lam2 - l0sq, 0.02))
    n0 = np.sqrt(e_real)
    n_t = np.maximum(1.1, n0 + dn_dt * dT)
    return (n_t * n_t + 2.0j * n_t * kl * (1.0 + 6e-4 * abs(dT))).astype(np.complex128)


def _eps_metal(name, lam_um, dT=0.0):
    e_inf, wp, gam, f_l, w0, g_l, beta_t, _ = METAL_DB[name]
    e_ev = 1.23984198 / np.maximum(lam_um, 1e-6)
    gam_t = gam * (1.0 + beta_t * max(0.0, dT) / 300.0)
    wp_t = wp * (1.0 - 0.045 * max(0.0, dT) / 300.0)
    return (
        e_inf
        - (wp_t * wp_t) / (e_ev * e_ev + 1j * gam_t * e_ev)
        + (f_l * w0 * w0) / (w0 * w0 - e_ev * e_ev - 1j * g_l * e_ev)
    ).astype(np.complex128)


def _eps_ag(lam_um, dT=0.0):
    e_ev = 1.23984198 / np.maximum(lam_um, 1e-6)
    gam_t = 0.028 * (1.0 + 0.55 * max(0.0, dT) / 300.0)
    return (
        3.70
        - (9.01 ** 2) / (e_ev * e_ev + 1j * gam_t * e_ev)
        + (0.85 * 4.18 ** 2) / (4.18 ** 2 - e_ev * e_ev - 1j * 0.45 * e_ev)
    ).astype(np.complex128)


def _sqrt_branch(z):
    q = np.sqrt(z.astype(np.complex128))
    flip = (np.imag(q) < 0.0) | ((np.imag(q) == 0.0) & (np.real(q) < 0.0))
    return np.where(flip, -q, q)


def _redheffer_batch(sa, sb):
    s11a, s12a, s21a, s22a = sa
    s11b, s12b, s21b, s22b = sb
    eye = np.eye(s11a.shape[-1], dtype=np.complex128)
    m1 = eye - s11b @ s22a
    m2 = eye - s22a @ s11b
    return (
        s11a + s12a @ np.linalg.solve(m1, s11b @ s21a),
        s12a @ np.linalg.solve(m1, s12b),
        s21b @ np.linalg.solve(m2, s21a),
        s22b + s21b @ np.linalg.solve(m2, s22a @ s12b),
    )


def _redheffer_diag_right(sa, s11_d, s21_d):
    s11a, s12a, s21a, s22a = sa
    n_ord = s11a.shape[-1]
    eye = np.eye(n_ord, dtype=np.complex128)
    m1 = eye - s11_d[:, :, None] * s22a
    m2 = eye - s22a * s11_d[:, None, :]
    s11 = s11a + s12a @ np.linalg.solve(m1, s11_d[:, :, None] * s21a)
    s12 = s12a @ (np.linalg.solve(m1, np.broadcast_to(eye, m1.shape)) * s21_d[:, None, :])
    s21 = s21_d[:, :, None] * np.linalg.solve(m2, s21a)
    s22 = np.einsum("bi,ij->bij", s11_d, eye) + s21_d[:, :, None] * (
        np.linalg.solve(m2, s22a) * s21_d[:, None, :]
    )
    return s11, s12, s21, s22


def _fourier_toeplitz_batch(eps_bg, ridges, m_harm):
    n_lam = len(eps_bg)
    n_ord = 2 * m_harm + 1
    ks = np.arange(-2 * m_harm, 2 * m_harm + 1, dtype=np.float64)
    c_eps = np.zeros((n_lam, len(ks)), dtype=np.complex128)
    c_inv = np.zeros((n_lam, len(ks)), dtype=np.complex128)
    c_eps[:, 2 * m_harm] = eps_bg
    c_inv[:, 2 * m_harm] = 1.0 / eps_bg
    for eps_r, width, ctr in ridges:
        if width <= 0.0:
            continue
        kernel = (width * np.sinc(ks * width) * np.exp(-2j * np.pi * ks * ctr))[None, :]
        c_eps += (eps_r - eps_bg)[:, None] * kernel
        c_inv += (1.0 / eps_r - 1.0 / eps_bg)[:, None] * kernel
    idx = np.arange(n_ord)
    diff = idx[:, None] - idx[None, :] + 2 * m_harm
    return c_eps[:, diff], c_inv[:, diff]


def _layer_smatrix_patterned_batch(e_toep, a_inv_toep, d_um, lam_um, kx, pol):
    n_lam, n_ord, _ = e_toep.shape
    k0d = (2.0 * math.pi * d_um / lam_um)[:, None]
    eye = np.eye(n_ord, dtype=np.complex128)
    idx = np.arange(n_ord)
    if pol == "TE":
        q_mat = e_toep.copy()
        q_mat[:, idx, idx] -= kx * kx
        eigvals, w_mat = np.linalg.eig(q_mat)
        lam = _sqrt_branch(eigvals)
        v_mat = w_mat * lam[:, None, :]
    else:
        kx_mat = np.zeros((n_lam, n_ord, n_ord), dtype=np.complex128)
        kx_mat[:, idx, idx] = kx
        q_mat = eye - kx[:, :, None] * np.linalg.solve(e_toep, kx_mat)
        pq_mat = np.linalg.solve(a_inv_toep, q_mat)
        eigvals, w_mat = np.linalg.eig(pq_mat)
        lam = _sqrt_branch(eigvals)
        v_mat = a_inv_toep @ (w_mat * lam[:, None, :])

    a_mat = w_mat + v_mat
    b_mat = w_mat - v_mat
    x_prop = np.exp(1j * lam * k0d)
    aib = np.linalg.solve(a_mat, b_mat)
    aibx = aib * x_prop[:, None, :]
    d_mat = a_mat - (b_mat * x_prop[:, None, :]) @ aibx
    num11 = b_mat - (a_mat * x_prop[:, None, :]) @ aibx
    num21 = (a_mat - b_mat @ aib) * x_prop[:, None, :]
    dt = np.swapaxes(d_mat, 1, 2)
    s11 = np.swapaxes(np.linalg.solve(dt, np.swapaxes(num11, 1, 2)), 1, 2)
    s21 = np.swapaxes(np.linalg.solve(dt, np.swapaxes(num21, 1, 2)), 1, 2)
    return s11, s21, s21, s11


def _uniform_diag_s(eps_val, d_um, lam_um, kx, pol):
    k0d = (2.0 * math.pi * d_um / lam_um)[:, None]
    kz = _sqrt_branch(eps_val[:, None] - kx * kx)
    v = kz if pol == "TE" else kz / eps_val[:, None]
    r = (1.0 - v) / (1.0 + v)
    x_prop = np.exp(1j * kz * k0d)
    denom = 1.0 - (r * x_prop) ** 2
    return r * (1.0 - x_prop * x_prop) / denom, (1.0 - r * r) * x_prop / denom


def _rcwa_solve_batch(
    lam_um, period_um, theta_deg, pol, stack, eps_sup, eps_sub,
    m_harm=5, compute_t=False, sigma_rms_um=0.0,
):
    n_ord = 2 * m_harm + 1
    m_idx = np.arange(-m_harm, m_harm + 1, dtype=np.float64)[None, :]
    n_sup = np.sqrt(np.real(eps_sup))
    kx = n_sup[:, None] * math.sin(math.radians(theta_deg)) + m_idx * (lam_um[:, None] / period_um)

    eye = np.eye(n_ord, dtype=np.complex128)
    kz_sup = _sqrt_branch(eps_sup[:, None] - kx * kx)
    v_sup = kz_sup if pol == "TE" else kz_sup / eps_sup[:, None]
    a_sup = 1.0 + v_sup
    b_sup = 1.0 - v_sup
    s_cur = (
        np.einsum("bi,ij->bij", -b_sup / a_sup, eye),
        np.einsum("bi,ij->bij", 2.0 / a_sup, eye),
        np.einsum("bi,ij->bij", 2.0 * v_sup / a_sup, eye),
        np.einsum("bi,ij->bij", b_sup / a_sup, eye),
    )

    for lay in stack:
        if lay[0] == "uniform":
            s11_d, s21_d = _uniform_diag_s(lay[1], lay[2], lam_um, kx, pol)
            s_cur = _redheffer_diag_right(s_cur, s11_d, s21_d)
        else:
            e_t, a_t = _fourier_toeplitz_batch(lay[1], lay[2], m_harm)
            s_cur = _redheffer_batch(
                s_cur, _layer_smatrix_patterned_batch(e_t, a_t, lay[3], lam_um, kx, pol)
            )

    kz_sub = _sqrt_branch(eps_sub[:, None] - kx * kx)
    v_sub = kz_sub if pol == "TE" else kz_sub / eps_sub[:, None]
    a_sub = 1.0 + v_sub
    b_sub = 1.0 - v_sub
    s_trn = (
        np.einsum("bi,ij->bij", b_sub / a_sub, eye),
        np.einsum("bi,ij->bij", 2.0 * v_sub / a_sub, eye),
        np.einsum("bi,ij->bij", 2.0 / a_sub, eye),
        np.einsum("bi,ij->bij", -b_sub / a_sub, eye),
    )
    s_tot = _redheffer_batch(s_cur, s_trn)

    r_vec = s_tot[0][:, :, m_harm]
    kz0 = np.real(kz_sup[:, m_harm])
    r_ord = np.where(np.real(kz_sup) > 1e-12, (np.real(kz_sup) / kz0[:, None]) * (np.abs(r_vec) ** 2), 0.0)

    # Strictly conservative Debye-Waller interfacial roughness power partition on specular reflection:
    # r_scat = r0_ideal * (1 - dw) splits cleanly into 0.75 * r_scat diffuse reflection + 0.25 * r_scat
    # incoherent rough-surface absorption, preserving r0 + r_diff == r_tot <= sum(r_ord) <= 1.0 identically.
    r_ord_sum = np.sum(r_ord, axis=1)
    r0_ideal = r_ord[:, m_harm]
    r_higher = np.maximum(0.0, r_ord_sum - r0_ideal)
    if sigma_rms_um > 0.0:
        cos_t = np.clip(kz0 / np.maximum(n_sup, 1e-6), 0.1, 1.0)
        dw = np.exp(-((4.0 * math.pi * sigma_rms_um * cos_t / np.maximum(lam_um, 1e-6)) ** 2))
        r0 = r0_ideal * dw
        r_scat = r0_ideal * (1.0 - dw)
        r_diff = r_higher + 0.75 * r_scat
        r_tot = r0 + r_diff
    else:
        r0 = r0_ideal
        r_diff = r_higher
        r_tot = r_ord_sum

    if not compute_t:
        a_tot = np.clip(1.0 - r_tot, 0.0, 1.0)
        return r_tot, r0, r_diff, a_tot

    t_vec = s_tot[2][:, :, m_harm]
    if pol == "TE":
        t_fac = np.real(kz_sub) / kz0[:, None]
    else:
        t_fac = np.real(kz_sub / eps_sub[:, None]) / (kz0 / np.real(eps_sup))[:, None]
    t_ord = np.where(t_fac > 1e-12, t_fac * (np.abs(t_vec) ** 2), 0.0)
    t_tot = np.sum(t_ord, axis=1)
    return r_tot, t_tot, r0, r_ord


def _airy_fresnel_slab(lam_um, eps1, eps2, eps3, d_um, theta_deg, pol):
    kx = math.sqrt(float(np.real(eps1))) * math.sin(math.radians(theta_deg))
    kz1 = complex(_sqrt_branch(np.array([eps1 - kx * kx]))[0])
    kz2 = complex(_sqrt_branch(np.array([eps2 - kx * kx]))[0])
    kz3 = complex(_sqrt_branch(np.array([eps3 - kx * kx]))[0])
    v1, v2, v3 = (kz1, kz2, kz3) if pol == "TE" else (kz1 / eps1, kz2 / eps2, kz3 / eps3)
    r12 = (v1 - v2) / (v1 + v2)
    r23 = (v2 - v3) / (v2 + v3)
    t12 = 2.0 * v1 / (v1 + v2)
    t23 = 2.0 * v2 / (v2 + v3)
    phi = np.exp(1j * (2.0 * math.pi * d_um / lam_um) * kz2)
    r_eff = (r12 + r23 * phi * phi) / (1.0 + r12 * r23 * phi * phi)
    t_eff = (t12 * t23 * phi) / (1.0 + r12 * r23 * phi * phi)
    return float(abs(r_eff) ** 2), float((np.real(v3) / np.real(v1)) * (abs(t_eff) ** 2))


def _solve_photothermal_state(
    lam_all, n_a, period, h_top, f1, f2, gap, h_sp1, h_mid, f_mid, shift_mid, h_sp2, h_wg,
    diel_name, metal_name, angles, m_harm, flux_w_m2, h_conv, sigma_rms_um,
    dT_init=None, n_fp_iters=10, compute_cold=True,
):
    """Solve coupled RCWA + verified steady-state photothermal equilibrium (Delta_T)."""
    e_air = np.ones_like(lam_all, dtype=np.complex128)
    cte_d = DIELECTRIC_DB[diel_name][5]
    cte_m = METAL_DB[metal_name][7]
    cte_sio2 = 0.55e-6
    c1 = 0.5 * f1
    c2 = f1 + gap + 0.5 * f2
    t_amb = 300.0
    sigma_sb = 5.670374419e-8

    def _solve_eq_dT(a_fl, dT_guess=0.0):
        q_abs = flux_w_m2 * a_fl
        eps_rad = 0.32 + 0.18 * a_fl
        t_cur = t_amb + max(0.0, dT_guess)
        for _ in range(8):
            f_val = h_conv * (t_cur - t_amb) + eps_rad * sigma_sb * (t_cur ** 4 - t_amb ** 4) - q_abs
            df_val = h_conv + 4.0 * eps_rad * sigma_sb * (t_cur ** 3)
            t_cur = max(t_amb, t_cur - f_val / max(df_val, 1e-6))
        return float(np.clip(t_cur - t_amb, 0.0, 950.0))

    def _eval_at_dT(dT_val, use_rough):
        e_d = _eps_dielectric(diel_name, lam_all, dT_val)
        e_s = _eps_sio2(lam_all, dT_val)
        e_m = _eps_metal(metal_name, lam_all, dT_val)
        e_ag = _eps_ag(lam_all, dT_val)
        exp_d = 1.0 + cte_d * dT_val
        exp_s = 1.0 + cte_sio2 * dT_val
        exp_m = 1.0 + cte_m * dT_val
        shift_eff = float(np.clip(shift_mid + 4.5e-5 * dT_val, 0.0, 0.5))
        stack = [
            ("patterned", e_air, [(e_d, f1, c1), (e_d, f2, c2)], h_top * exp_d),
            ("uniform", e_s, h_sp1 * exp_s),
            ("patterned", e_s, [(e_m, f_mid, shift_eff)], h_mid * exp_m),
            ("uniform", e_s, h_sp2 * exp_s),
            ("uniform", e_d, h_wg * exp_d),
        ]
        sig = sigma_rms_um if use_rough else 0.0
        a_list, r_list, rd_list, pg_list, flux_a_list = [], [], [], [], []
        for ang in angles:
            rt_te, _, rd_te, a_te = _rcwa_solve_batch(
                lam_all, period * (1.0 + 3e-6 * dT_val), ang, "TE", stack, e_air, e_ag, m_harm=m_harm, sigma_rms_um=sig
            )
            rt_tm, _, rd_tm, a_tm = _rcwa_solve_batch(
                lam_all, period * (1.0 + 3e-6 * dT_val), ang, "TM", stack, e_air, e_ag, m_harm=m_harm, sigma_rms_um=sig
            )
            aa_te = float(np.mean(a_te[:n_a]))
            aa_tm = float(np.mean(a_tm[:n_a]))
            rb_te = float(np.mean(rt_te[n_a:]))
            rb_tm = float(np.mean(rt_tm[n_a:]))
            a_list.append(min(aa_te, aa_tm))
            r_list.append(min(rb_te, rb_tm))
            rd_list.append(max(float(np.mean(rd_te[n_a:])), float(np.mean(rd_tm[n_a:]))))
            pg_list.append(abs(aa_te - aa_tm))
            flux_a_list.append(0.35 * (aa_te + aa_tm) + 0.15 * (2.0 - rb_te - rb_tm))
        return (
            float(min(a_list)),
            float(min(r_list)),
            float(max(rd_list)),
            float(max(pg_list)),
            float(np.mean(flux_a_list)),
        )

    cold_a, cold_r, cold_rd, cold_pg = 0.0, 0.0, 0.0, 0.0
    a_flux = 0.5
    if flux_w_m2 <= 0.0:
        if compute_cold:
            cold_a, cold_r, cold_rd, cold_pg, _ = _eval_at_dT(0.0, False)
        amb_a, amb_r, amb_rd, amb_pg, _ = _eval_at_dT(0.0, sigma_rms_um > 0.0)
        return amb_a, amb_r, amb_rd, amb_pg, 0.0, cold_a, cold_r, cold_rd, cold_pg, 0.0, 0.0
    if compute_cold:
        cold_a, cold_r, cold_rd, cold_pg, a_flux = _eval_at_dT(0.0, False)
    if dT_init is not None:
        dT = float(dT_init)
        hot_a, hot_r, hot_rd, hot_pg, a_flux = _eval_at_dT(dT, True)
    else:
        dT = _solve_eq_dT(a_flux, 0.0)
        hot_a, hot_r, hot_rd, hot_pg, a_flux = _eval_at_dT(dT, True)

    dT_eq_post = _solve_eq_dT(a_flux, dT)
    res_K = abs(dT_eq_post - dT)
    for _ in range(max(1, int(n_fp_iters))):
        if res_K <= 0.15:
            break
        dT = 0.72 * dT_eq_post + 0.28 * dT
        hot_a, hot_r, hot_rd, hot_pg, a_flux = _eval_at_dT(dT, True)
        dT_eq_post = _solve_eq_dT(a_flux, dT)
        res_K = abs(dT_eq_post - dT)
    # Centered bracketing stability check across [dT - 0.5 K, dT + 0.5 K]:
    # restoring net heating requires f(dT - 0.5) = dT_eq(dT - 0.5) - (dT - 0.5) > 0
    # and f(dT + 0.5) = dT_eq(dT + 0.5) - (dT + 0.5) < 0 (certifies locally stable equilibrium even near cutoffs).
    dT_lo = max(0.0, dT - 0.5)
    dT_hi = dT + 0.5
    _, _, _, _, a_fl_lo = _eval_at_dT(dT_lo, True)
    _, _, _, _, a_fl_hi = _eval_at_dT(dT_hi, True)
    f_lo = _solve_eq_dT(a_fl_lo, dT_lo) - dT_lo
    f_hi = _solve_eq_dT(a_fl_hi, dT_hi) - dT_hi
    stab_margin = min(f_lo, -f_hi) if dT > 0.5 else (-f_hi)
    return hot_a, hot_r, hot_rd, hot_pg, dT, cold_a, cold_r, cold_rd, cold_pg, float(res_K), float(stab_margin)


def self_test():
    lam = np.array([0.92, 1.12], dtype=np.float64)
    e_sup = np.full(2, 1.0 + 0j, dtype=np.complex128)
    e_sub = np.full(2, 2.25 + 0j, dtype=np.complex128)
    e_hi = np.full(2, 6.25 + 0j, dtype=np.complex128)
    e_mid = np.full(2, 2.10 + 0j, dtype=np.complex128)

    stack_lossless = [
        ("patterned", e_sup, [(e_hi, 0.30, 0.25), (e_hi, 0.22, 0.72)], 0.31),
        ("uniform", e_mid, 0.20),
    ]
    cons_errs = {}
    fresnel_errs = {}
    for pol in ("TE", "TM"):
        r_tot, t_tot, _, _ = _rcwa_solve_batch(
            lam, 0.88, 28.0, pol, stack_lossless, e_sup, e_sub, m_harm=5, compute_t=True, sigma_rms_um=0.0
        )
        cons_errs[pol] = float(np.max(np.abs(r_tot + t_tot - 1.0)))
        max_fe = 0.0
        for f_lim, eps_slab in ((0.0, 1.0 + 0j), (1.0, 6.25 + 0j)):
            st_lim = [("patterned", e_sup, [(e_hi, f_lim, 0.5)], 0.25)]
            rp, tp, _, _ = _rcwa_solve_batch(
                lam[:1], 0.85, 28.0, pol, st_lim, e_sup[:1], e_sub[:1], m_harm=5, compute_t=True, sigma_rms_um=0.0
            )
            ra, ta = _airy_fresnel_slab(float(lam[0]), 1.0 + 0j, eps_slab, 2.25 + 0j, 0.25, 28.0, pol)
            max_fe = max(max_fe, abs(float(rp[0]) - ra), abs(float(tp[0]) - ta))
        fresnel_errs[pol] = max_fe

    # 2. Conservative Debye-Waller roughness partition & passivity check on opaque Ag reflector (sigma_rms_um = 0.010 um)
    e_ag_test = _eps_ag(lam, 0.0)
    rt_r, r0_r, rd_r, a_r = _rcwa_solve_batch(
        lam, 0.88, 28.0, "TE", stack_lossless, e_sup, e_ag_test, m_harm=5, compute_t=False, sigma_rms_um=0.010
    )
    rough_part_err = float(max(np.max(np.abs(r0_r + rd_r - rt_r)), np.max(np.abs(rt_r + a_r - 1.0))))
    rough_passive = bool(np.all(r0_r >= -1e-12) and np.all(rd_r >= -1e-12) and np.all(rt_r <= 1.0 + 1e-9) and np.all(a_r >= -1e-12))

    # 3. Lossy patterned refractory-metal stack passivity & harmonic-truncation check (TE & TM, M=4 vs M=6)
    e_d_t = _eps_dielectric("TiO2", lam, 150.0)
    e_s_t = _eps_sio2(lam, 150.0)
    e_m_t = _eps_metal("TiN", lam, 150.0)
    e_ag_h = _eps_ag(lam, 150.0)
    stack_lossy = [
        ("patterned", e_sup, [(e_d_t, 0.20, 0.10), (e_d_t, 0.20, 0.55)], 0.24),
        ("uniform", e_s_t, 0.22),
        ("patterned", e_s_t, [(e_m_t, 0.55, 0.25)], 0.035),
        ("uniform", e_s_t, 0.18),
        ("uniform", e_d_t, 0.06),
    ]
    lossy_passive = True
    harm_delta = 0.0
    for pol in ("TE", "TM"):
        rt4, r04, rd4, a4 = _rcwa_solve_batch(lam, 0.76, 33.0, pol, stack_lossy, e_sup, e_ag_h, m_harm=4, compute_t=False, sigma_rms_um=0.008)
        rt6, _, _, a6 = _rcwa_solve_batch(lam, 0.76, 33.0, pol, stack_lossy, e_sup, e_ag_h, m_harm=6, compute_t=False, sigma_rms_um=0.008)
        if not (np.all(rt4 >= -1e-9) and np.all(rt4 <= 1.0 + 1e-9) and np.all(a4 >= -1e-9) and np.all(np.abs(r04 + rd4 - rt4) < 1e-11)):
            lossy_passive = False
        harm_delta = max(harm_delta, float(np.max(np.abs(a4 - a6))), float(np.max(np.abs(rt4 - rt6))))

    # 4. Zero-flux photothermal limit recovers exact ambient-temperature response continuously (including static roughness)
    ha, hr, _, _, dT0, ca, cr, _, _, res0, sl0 = _solve_photothermal_state(
        np.array([1.20, 0.80]), 1, 0.80, 0.25, 0.20, 0.20, 0.20, 0.18, 0.04, 0.50, 0.25, 0.18, 0.10,
        "TiO2", "TiN", [0.0], 3, 0.0, 65.0, 0.0
    )
    ha_r0, hr_r0, _, _, dT_r0, _, _, _, _, _, _ = _solve_photothermal_state(
        np.array([1.20, 0.80]), 1, 0.80, 0.25, 0.20, 0.20, 0.20, 0.18, 0.04, 0.50, 0.25, 0.18, 0.10,
        "TiO2", "TiN", [0.0], 3, 0.0, 65.0, 0.010
    )
    ha_rt, hr_rt, _, _, dT_rt, _, _, _, _, _, _ = _solve_photothermal_state(
        np.array([1.20, 0.80]), 1, 0.80, 0.25, 0.20, 0.20, 0.20, 0.18, 0.04, 0.50, 0.25, 0.18, 0.10,
        "TiO2", "TiN", [0.0], 3, 1e-6, 65.0, 0.010
    )
    iso_err = max(abs(ha - ca), abs(hr - cr), abs(dT0), abs(res0), abs(sl0))
    zero_flux_cont_err = max(abs(ha_r0 - ha_rt), abs(hr_r0 - hr_rt), abs(dT_r0 - dT_rt))

    passed = (
        max(cons_errs.values()) < 1e-8
        and max(fresnel_errs.values()) < 1e-8
        and rough_part_err < 1e-12
        and rough_passive
        and lossy_passive
        and harm_delta < 0.08
        and iso_err < 1e-12
        and zero_flux_cont_err < 1e-6
    )
    return {
        "passed": bool(passed),
        "conservation_err_te": cons_errs["TE"],
        "conservation_err_tm": cons_errs["TM"],
        "fresnel_limit_err_te": fresnel_errs["TE"],
        "fresnel_limit_err_tm": fresnel_errs["TM"],
        "roughness_partition_err": rough_part_err,
        "roughness_passive": rough_passive,
        "lossy_stack_passive": lossy_passive,
        "lossy_m4_vs_m6_delta": harm_delta,
        "zero_flux_isothermal_err": float(iso_err),
        "zero_flux_rough_continuity_err": float(zero_flux_cont_err),
    }


def verify(candidate):
    if not isinstance(candidate, dict):
        return {
            "passed": False,
            "primary_score": 0.0,
            "min_margin": -1.0,
            "margins": {"schema": -1.0},
            "metrics": {},
            "descriptors": {},
            "reasons": ["candidate must be a dict"],
        }

    metal_name = candidate.get("refractory_metal")
    diel_name = candidate.get("top_dielectric")
    if (
        not isinstance(metal_name, str)
        or not isinstance(diel_name, str)
        or metal_name not in METAL_DB
        or diel_name not in DIELECTRIC_DB
    ):
        return {
            "passed": False,
            "primary_score": 0.0,
            "min_margin": -1.0,
            "margins": {"material_catalog": -1.0},
            "metrics": {},
            "descriptors": {},
            "reasons": ["invalid refractory_metal or top_dielectric"],
        }

    bounds = CONFIG["bounds"]
    vals = {}
    bound_margin = 1e9
    for k in CONT_KEYS:
        if k not in candidate:
            return {
                "passed": False,
                "primary_score": 0.0,
                "min_margin": -1.0,
                "margins": {"schema": -1.0},
                "metrics": {},
                "descriptors": {},
                "reasons": [f"missing key: {k}"],
            }
        raw = candidate[k]
        if not isinstance(raw, (int, float)) or isinstance(raw, bool):
            return {
                "passed": False,
                "primary_score": 0.0,
                "min_margin": -1.0,
                "margins": {"schema": -1.0},
                "metrics": {},
                "descriptors": {},
                "reasons": [f"non-numeric value for {k}"],
            }
        try:
            v = float(raw)
        except OverflowError:
            v = float("inf")
        if not math.isfinite(v):
            return {
                "passed": False,
                "primary_score": 0.0,
                "min_margin": -1.0,
                "margins": {"schema": -1.0},
                "metrics": {},
                "descriptors": {},
                "reasons": [f"non-finite value for {k}"],
            }
        lo, hi = float(bounds[k][0]), float(bounds[k][1])
        bm = max(-1e6, min(v - lo, hi - v) / max(hi - lo, 1e-9))
        if not math.isfinite(bm):
            bm = -1e6
        if bm < bound_margin:
            bound_margin = bm
        vals[k] = v

    if bound_margin < 0.0:
        return {
            "passed": False,
            "primary_score": 0.0,
            "min_margin": float(bound_margin),
            "margins": {"bounds": float(bound_margin)},
            "metrics": {},
            "descriptors": {},
            "reasons": ["parameter out of schema bounds"],
        }

    period = vals["period_um"]
    h_top = vals["h_top_um"]
    f1 = vals["f1_top"]
    f2 = vals["f2_top"]
    gap = vals["gap_top"]
    h_sp1 = vals["h_sp1_um"]
    h_mid = vals["h_mid_um"]
    f_mid = vals["f_mid"]
    shift_mid = vals["shift_mid"]
    h_wg = vals["h_wg_um"]
    h_sp2 = float(CONFIG["fixed_h_sp2_um"])

    gap2 = 1.0 - f1 - f2 - gap
    min_cd = period * min(f1, f2, gap, gap2, f_mid, 1.0 - f_mid)
    max_ar = h_top / max(period * min(f1, f2), 1e-6)
    total_h_um = h_top + h_sp1 + h_mid + h_sp2 + h_wg
    descriptors = {
        "refractory_metal": metal_name,
        "top_dielectric": diel_name,
        "min_cd_um": float(min_cd),
        "max_aspect_ratio": float(max_ar),
        "total_thickness_um": float(total_h_um),
        "period_um": float(period),
    }

    if gap2 < 0.04:
        m_g = (gap2 - 0.04) / 0.10
        return {
            "passed": False,
            "primary_score": 0.0,
            "nominal_score": 0.0,
            "worst_case_score": 0.0,
            "min_margin": float(m_g),
            "margins": {"non_overlap_gap": float(m_g)},
            "metrics": {"min_cd_um": float(min_cd), "max_aspect_ratio": float(max_ar)},
            "descriptors": descriptors,
            "reasons": ["top grating ridges overlap or violate minimum edge clearance"],
        }

    lam_a = np.linspace(float(CONFIG["band_a_lo_um"]), float(CONFIG["band_a_hi_um"]), int(CONFIG["n_lam_a"]))
    lam_b = np.linspace(float(CONFIG["band_b_lo_um"]), float(CONFIG["band_b_hi_um"]), int(CONFIG["n_lam_b"]))
    lam_all = np.concatenate([lam_a, lam_b])
    n_a = len(lam_a)
    m_harm = int(CONFIG["m_harmonics"])
    eps_tol = float(CONFIG["perturbation_frac"])
    angles = [0.0, float(CONFIG["theta_oblique_deg"])]
    flux = float(CONFIG["incident_flux_w_m2"])
    h_conv = float(CONFIG["h_conv_w_m2k"])
    sigma_rms = float(CONFIG["sigma_rms_um"])

    corners = [
        (1.0, 1.0),
        (1.0 - eps_tol, 1.0 - eps_tol),
        (1.0 + eps_tol, 1.0 + eps_tol),
        (1.0 + eps_tol, 1.0 - eps_tol),
        (1.0 - eps_tol, 1.0 + eps_tol),
    ]

    hot_as, hot_rs, hot_rds, hot_pgs, dTs, res_ks, fp_slopes, drift_vals = [], [], [], [], [], [], [], []
    cold_as, cold_rs, cold_rds, cold_pgs = [], [], [], []
    dT_nom_ref = None
    for idx_c, (s_cd, s_h) in enumerate(corners):
        f1c = float(np.clip(f1 * s_cd, 0.04, 0.45))
        f2c = float(np.clip(f2 * s_cd, 0.04, 0.45))
        fmc = float(np.clip(f_mid * s_cd, 0.05, 0.93))
        if f1c + f2c + gap > 0.99:
            m_gc = (0.99 - (f1c + f2c + gap)) / 0.10
            return {
                "passed": False,
                "primary_score": 0.0,
                "nominal_score": 0.0,
                "worst_case_score": 0.0,
                "min_margin": float(m_gc),
                "margins": {"non_overlap_gap_corner": float(m_gc)},
                "metrics": {"min_cd_um": float(min_cd), "max_aspect_ratio": float(max_ar)},
                "descriptors": descriptors,
                "reasons": ["top grating ridges overlap at positive CD fabrication corner"],
            }
        ha, hr, hrd, hpg, dT, ca, cr, crd, cpg, res_k, stab_m = _solve_photothermal_state(
            lam_all, n_a, period, h_top * s_h, f1c, f2c, gap, h_sp1 * s_h, h_mid * s_h, fmc,
            shift_mid, h_sp2 * s_h, h_wg * s_h, diel_name, metal_name, angles, m_harm,
            flux, h_conv, sigma_rms,
            dT_init=None if idx_c == 0 else dT_nom_ref,
            n_fp_iters=14 if idx_c == 0 else 10,
            compute_cold=True,
        )
        if idx_c == 0:
            dT_nom_ref = dT
        drift_vals.append(max(abs(ha - ca), abs(hr - cr)))
        hot_as.append(ha)
        hot_rs.append(hr)
        hot_rds.append(hrd)
        hot_pgs.append(hpg)
        dTs.append(dT)
        res_ks.append(res_k)
        fp_slopes.append(stab_m)
        cold_as.append(ca)
        cold_rs.append(cr)
        cold_rds.append(crd)
        cold_pgs.append(cpg)

    nom_a, nom_r = hot_as[0], hot_rs[0]
    wc_a = float(min(hot_as))
    wc_r = float(min(hot_rs))
    wc_rd = float(max(hot_rds))
    wc_pg = float(max(hot_pgs))
    max_dT = float(max(dTs))
    max_res_k = float(max(res_ks))
    min_stab_margin = float(min(fp_slopes))
    max_drift = float(max(drift_vals))
    cold_wc_a = float(min(cold_as))
    cold_wc_r = float(min(cold_rs))
    cold_wc_rd = float(max(cold_rds))
    cold_wc_pg = float(max(cold_pgs))

    t_a = float(CONFIG["target_min_A_bandA"])
    t_r = float(CONFIG["target_min_R_bandB"])
    t_rd = float(CONFIG["target_max_Rdiff_bandB"])
    t_pg = float(CONFIG["target_max_pol_gap"])
    t_dt = float(CONFIG["target_max_dT_K"])
    cd_req = float(CONFIG["min_cd_um"])
    ar_req = float(CONFIG["max_aspect_ratio"])

    margins = {
        "thermal_eq_residual_K": (0.25 - max_res_k) / 0.25,
        "thermal_eq_stability": (min_stab_margin - 0.05) / 0.45,
        "wc_hot_A_bandA": (wc_a - t_a) / max(t_a, 0.1),
        "wc_hot_R_bandB": (wc_r - t_r) / max(t_r, 0.1),
        "wc_Rdiff_bandB": (t_rd - wc_rd) / max(t_rd, 0.05),
        "wc_pol_gap": (t_pg - wc_pg) / max(t_pg, 0.08),
        "max_temp_rise_K": (t_dt - max_dT) / max(t_dt, 50.0),
        "min_cd_um": (min_cd - cd_req) / max(cd_req, 0.05),
        "max_aspect_ratio": (ar_req - max_ar) / max(ar_req, 1.0),
    }

    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    nom_score = 0.5 * (nom_a + nom_r)
    wc_score = 0.5 * (wc_a + wc_r)
    low_fid_score = 0.5 * (cold_wc_a + cold_wc_r)
    score_gap_rel = abs(low_fid_score - wc_score) / max(abs(wc_score), 0.1)
    band_gap_rel = max(
        abs(cold_wc_a - wc_a) / max(abs(wc_a), 0.1),
        abs(cold_wc_r - wc_r) / max(abs(wc_r), 0.1),
    )
    rel_disc = max(score_gap_rel, band_gap_rel)

    descriptors["max_temp_rise_K"] = max_dT
    return {
        "passed": passed,
        "primary_score": float(wc_score),
        "nominal_score": float(nom_score),
        "worst_case_score": float(wc_score),
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "nom_hot_A_bandA": nom_a,
            "wc_hot_A_bandA": wc_a,
            "nom_hot_R_bandB": nom_r,
            "wc_hot_R_bandB": wc_r,
            "wc_Rdiff_bandB": wc_rd,
            "wc_pol_gap": wc_pg,
            "max_temp_rise_K": max_dT,
            "max_thermal_residual_K": max_res_k,
            "min_thermal_stability_margin_K": min_stab_margin,
            "hot_rough_vs_cold_smooth_delta": max_drift,
            "min_cd_um": float(min_cd),
            "max_aspect_ratio": float(max_ar),
        },
        "descriptors": descriptors,
        "fidelity_diagnostics": {
            "mechanism": "matched_corner_photothermal_fixed_point_and_debye_waller_roughness",
            "low_fid_score": float(low_fid_score),
            "high_fid_score": float(wc_score),
            "low_fid_wc_A_bandA": cold_wc_a,
            "high_fid_wc_A_bandA": wc_a,
            "low_fid_wc_R_bandB": cold_wc_r,
            "high_fid_wc_R_bandB": wc_r,
            "rel_discrepancy": float(rel_disc),
            "low_fid_would_pass": bool(
                cold_wc_a >= t_a
                and cold_wc_r >= t_r
                and cold_wc_rd <= t_rd
                and cold_wc_pg <= t_pg
                and min_cd >= cd_req
                and max_ar <= ar_req
            ),
            "high_fid_passed": passed,
        },
        "reasons": reasons,
    }
'''


def _compile_helper_ns() -> dict[str, Any]:
    ns: dict[str, Any] = {}
    dummy_cfg = {
        "bounds": {k: list(b) for k, b in zip(_CONT_KEYS, _CONT_BOUNDS)},
        "band_a_lo_um": 1.12, "band_a_hi_um": 1.38,
        "band_b_lo_um": 0.70, "band_b_hi_um": 0.95,
        "n_lam_a": 5, "n_lam_b": 5, "theta_oblique_deg": 33.0,
        "m_harmonics": 5, "perturbation_frac": 0.05,
        "fixed_h_sp2_um": 0.19, "incident_flux_w_m2": 185000.0,
        "h_conv_w_m2k": 145.0, "sigma_rms_um": 0.0085,
        "target_min_A_bandA": 0.7, "target_min_R_bandB": 0.6,
        "target_max_Rdiff_bandB": 0.08, "target_max_pol_gap": 0.08,
        "target_max_dT_K": 600.0, "min_cd_um": 0.072, "max_aspect_ratio": 4.2,
    }
    src = _VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(dummy_cfg))
    exec(compile(src, "photothermal_rcwa_synth.py", "exec"), ns)
    return ns


def synthesize_photothermal_diffractive_metagrating(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
) -> SynthesizedDraft:
    """Synthesize a 12-parameter photothermal-coupled full-wave RCWA metagrating frontier task."""
    hc = hardness or HardnessConfig(
        hardness_level=2,
        target_tightness=0.95,
        perturbation_frac=0.05,
        n_coupled_objectives=4,
        de_cliche_seed=1,
    )
    rng = np.random.default_rng(int(seed + 137 * hc.de_cliche_seed + 19 * hc.hardness_level))

    shift_lam = float(rng.uniform(-0.04, 0.06))
    band_b_lo = round(0.70 + shift_lam, 3)
    band_b_hi = round(0.95 + shift_lam, 3)
    band_a_lo = round(1.12 + shift_lam, 3)
    band_a_hi = round(1.37 + shift_lam, 3)
    theta_oblique = round(float(rng.uniform(31.0, 38.0)), 1)
    eps_tol = float(np.clip(hc.perturbation_frac, 0.035, 0.075))
    fixed_h_sp2 = round(float(rng.uniform(0.16, 0.24)), 3)
    incident_flux = round(float(rng.uniform(225000.0, 275000.0)), 1)
    h_conv = round(float(rng.uniform(130.0, 160.0)), 1)
    sigma_rms_um = round(float(rng.uniform(0.0105, 0.0135)), 4)

    n_lam_a = 5
    n_lam_b = 5
    m_harm = 4
    lam_a = np.linspace(band_a_lo, band_a_hi, n_lam_a)
    lam_b = np.linspace(band_b_lo, band_b_hi, n_lam_b)
    lam_all = np.concatenate([lam_a, lam_b])
    angles = [0.0, theta_oblique]
    lo_vec = np.array([b[0] for b in _CONT_BOUNDS], dtype=np.float64)
    hi_vec = np.array([b[1] for b in _CONT_BOUNDS], dtype=np.float64)

    ns = _compile_helper_ns()
    solve_pt = ns["_solve_photothermal_state"]

    cd_floor = 0.076
    ar_cap = 4.0

    def _eval_vec(diel_name: str, metal_name: str, x: np.ndarray, tol: float, m_ord: int) -> dict[str, float] | None:
        p, ht, f1, f2, gap, h1, hm, fm, sh, hwg = [float(v) for v in x]
        gap2 = 1.0 - f1 - f2 - gap
        if gap2 < 0.045 or (f1 + f2) * (1.0 + max(tol, 0.0)) + gap > 0.98:
            return None
        min_cd = p * min(f1, f2, gap, gap2, fm, 1.0 - fm)
        max_ar = ht / max(p * min(f1, f2), 1e-6)
        corners = [(1.0, 1.0)] if tol <= 0.0 else [
            (1.0, 1.0),
            (1.0 - tol, 1.0 - tol),
            (1.0 + tol, 1.0 + tol),
            (1.0 + tol, 1.0 - tol),
            (1.0 - tol, 1.0 + tol),
        ]
        has, hrs, hrds, hpgs, dTs, res_ks = [], [], [], [], [], []
        dT_ref = None
        for idx_c, (s_cd, s_h) in enumerate(corners):
            f1c = float(np.clip(f1 * s_cd, 0.04, 0.45))
            f2c = float(np.clip(f2 * s_cd, 0.04, 0.45))
            fmc = float(np.clip(fm * s_cd, 0.05, 0.93))
            if f1c + f2c + gap > 0.99:
                return None
            ha, hr, hrd, hpg, dT, _, _, _, _, res_k, stab_m = solve_pt(
                lam_all, n_lam_a, p, ht * s_h, f1c, f2c, gap, h1 * s_h, hm * s_h, fmc,
                sh, fixed_h_sp2 * s_h, hwg * s_h, diel_name, metal_name, angles, m_ord,
                incident_flux, h_conv, sigma_rms_um,
                dT_init=(180.0 if tol <= 0.0 else (None if idx_c == 0 else dT_ref)),
                n_fp_iters=(2 if tol <= 0.0 else (12 if idx_c == 0 else 8)),
                compute_cold=(tol > 0.0 and idx_c == 0),
            )
            if idx_c == 0:
                dT_ref = dT
            has.append(ha)
            hrs.append(hr)
            hrds.append(hrd)
            hpgs.append(hpg)
            dTs.append(dT)
            res_ks.append(res_k)
            if tol > 0.0 and stab_m <= 0.05:
                return None
        return {
            "wc_a": float(min(has)),
            "wc_r": float(min(hrs)),
            "wc_rd": float(max(hrds)),
            "wc_pg": float(max(hpgs)),
            "max_dT": float(max(dTs)),
            "max_res_k": float(max(res_ks)),
            "min_cd": float(min_cd),
            "max_ar": float(max_ar),
        }

    def _loss(diel_name: str, metal_name: str, x: np.ndarray, tol: float, m_ord: int) -> float:
        xc = np.clip(x, lo_vec, hi_vec)
        ev = _eval_vec(diel_name, metal_name, xc, tol, m_ord)
        if ev is None:
            gap2 = 1.0 - xc[2] - xc[3] - xc[4]
            return 25.0 + 40.0 * max(0.0, 0.05 - gap2)
        pen = 0.0
        if tol > 0.0 and ev["max_res_k"] > 0.20:
            pen += 4.0 * (ev["max_res_k"] - 0.20) + 0.5
        if ev["min_cd"] < cd_floor:
            pen += 22.0 * (cd_floor - ev["min_cd"]) + 0.5
        if ev["max_ar"] > ar_cap:
            pen += 2.0 * (ev["max_ar"] - ar_cap) + 0.5
        score = (
            0.48 * ev["wc_a"]
            + 0.52 * ev["wc_r"]
            + 0.60 * min(ev["wc_a"], ev["wc_r"])
            - 0.65 * ev["wc_rd"]
            - 0.70 * ev["wc_pg"]
            - 0.00025 * ev["max_dT"]
        )
        return (10.0 + pen - 0.1 * score) if pen > 0.0 else -score

    # Screen strong (dielectric, metal) pairs with fast nominal DE + exact 5-corner polish
    candidate_pairs = [
        ("TiO2", "TiN"),
        ("TiO2", "ZrN"),
        ("Ta2O5", "TiN"),
        ("Ta2O5", "ZrN"),
        ("HfO2", "TiN"),
        ("Si3N4", "W"),
    ]
    if incumbent_witness is not None:
        inc_d = str(incumbent_witness.get("top_dielectric", ""))
        inc_m = str(incumbent_witness.get("refractory_metal", ""))
        if inc_d in _TOP_DIELECTRICS and inc_m in _REFRACTORY_METALS:
            if (inc_d, inc_m) not in candidate_pairs:
                candidate_pairs.insert(0, (inc_d, inc_m))

    best_f = 1e9
    best_pair = candidate_pairs[0]
    best_x = np.array([0.69, 0.25, 0.17, 0.17, 0.30, 0.30, 0.028, 0.70, 0.32, 0.05], dtype=np.float64)

    pair_basins: list[tuple[float, tuple[str, str], np.ndarray]] = []
    if incumbent_witness is not None:
        inc_d = str(incumbent_witness.get("top_dielectric", best_pair[0]))
        inc_m = str(incumbent_witness.get("refractory_metal", best_pair[1]))
        if inc_d in _TOP_DIELECTRICS and inc_m in _REFRACTORY_METALS and all(k in incumbent_witness for k in _CONT_KEYS):
            ix = np.clip(np.array([float(incumbent_witness[k]) for k in _CONT_KEYS], dtype=np.float64), lo_vec, hi_vec)
            pair_basins.append((_loss(inc_d, inc_m, ix, eps_tol, m_harm), (inc_d, inc_m), ix))

    rng_i = np.random.default_rng(int(seed + 97 * hc.hardness_level))
    phys_seed = np.clip(
        np.array([0.69, 0.26, 0.17, 0.17, 0.30, 0.31, 0.025, 0.72, 0.33, 0.045], dtype=np.float64),
        lo_vec,
        hi_vec,
    )
    for p_idx, (d_name, m_name) in enumerate(candidate_pairs):
        init_pop = rng_i.uniform(lo_vec, hi_vec, size=(24, len(_CONT_BOUNDS)))
        init_pop[0] = phys_seed
        res_de = differential_evolution(
            lambda x, dn=d_name, mn=m_name: _loss(dn, mn, x, 0.0, 3),
            bounds=_CONT_BOUNDS,
            init=init_pop,
            seed=int(seed + 53 * p_idx + 7 * hc.hardness_level),
            maxiter=16,
            tol=2e-3,
            polish=False,
        )
        xc = np.clip(res_de.x, lo_vec, hi_vec)
        fc = _loss(d_name, m_name, xc, eps_tol, m_harm)
        pair_basins.append((fc, (d_name, m_name), xc))

    pair_basins.sort(key=lambda item: item[0])
    # Exact 5-corner M=4 Powell + Nelder-Mead polish on top 2 material-pair basins
    for f0, (d_name, m_name), x0 in pair_basins[:2]:
        rp = minimize(
            lambda x, dn=d_name, mn=m_name: _loss(dn, mn, x, eps_tol, m_harm),
            x0,
            method="Powell",
            bounds=_CONT_BOUNDS,
            options={"maxfev": 110, "ftol": 4e-4},
        )
        xc = np.clip(rp.x if rp.fun < f0 else x0, lo_vec, hi_vec)
        fc = _loss(d_name, m_name, xc, eps_tol, m_harm)
        if fc < best_f:
            best_f = fc
            best_pair = (d_name, m_name)
            best_x = xc

    rnm = minimize(
        lambda x: _loss(best_pair[0], best_pair[1], x, eps_tol, m_harm),
        best_x,
        method="Nelder-Mead",
        options={"maxfev": 90, "xatol": 1.5e-3, "fatol": 4e-4},
    )
    x_nm = np.clip(rnm.x, lo_vec, hi_vec)
    if _loss(best_pair[0], best_pair[1], x_nm, eps_tol, m_harm) < best_f:
        best_x = x_nm

    witness_solution: dict[str, Any] = {
        "top_dielectric": best_pair[0],
        "refractory_metal": best_pair[1],
        **{k: round(float(v), 5) for k, v in zip(_CONT_KEYS, best_x)},
    }
    w_eval = _eval_vec(
        best_pair[0], best_pair[1],
        np.array([witness_solution[k] for k in _CONT_KEYS], dtype=np.float64),
        eps_tol, m_harm,
    )
    if w_eval is None:
        # Guard against 5-decimal rounding nudging past corner clearance or stability margin
        witness_solution = {
            "top_dielectric": best_pair[0],
            "refractory_metal": best_pair[1],
            **{k: float(v) for k, v in zip(_CONT_KEYS, best_x)},
        }
        w_eval = _eval_vec(best_pair[0], best_pair[1], best_x, eps_tol, m_harm)
    assert w_eval is not None

    # Tight Frontier Carving (98.0% - 98.8% of true witness frontier; razor-sharp Pareto ridge)
    t = float(np.clip(hc.target_tightness, 0.30, 0.985))
    carve = 0.94 + 0.048 * t  # 0.986 at t=0.95 -> ~1.4% margin
    target_min_a = round(w_eval["wc_a"] * carve, 4)
    target_min_r = round(w_eval["wc_r"] * carve, 4)
    target_max_rd = round(w_eval["wc_rd"] + max(0.005, 0.0055 + 0.020 * (1.0 - t)), 4)
    target_max_pg = round(w_eval["wc_pg"] + max(0.006, 0.0065 + 0.024 * (1.0 - t)), 4)
    target_max_dt = round(w_eval["max_dT"] + max(10.0, 12.0 + 35.0 * (1.0 - t)), 1)
    min_cd_req = round(min(0.072, w_eval["min_cd"] * 0.95), 4)
    max_ar_req = round(max(4.2, w_eval["max_ar"] * 1.06), 2)

    config = {
        "bounds": {k: [float(b[0]), float(b[1])] for k, b in zip(_CONT_KEYS, _CONT_BOUNDS)},
        "band_a_lo_um": band_a_lo,
        "band_a_hi_um": band_a_hi,
        "band_b_lo_um": band_b_lo,
        "band_b_hi_um": band_b_hi,
        "n_lam_a": n_lam_a,
        "n_lam_b": n_lam_b,
        "theta_oblique_deg": theta_oblique,
        "m_harmonics": m_harm,
        "perturbation_frac": eps_tol,
        "fixed_h_sp2_um": fixed_h_sp2,
        "incident_flux_w_m2": incident_flux,
        "h_conv_w_m2k": h_conv,
        "sigma_rms_um": sigma_rms_um,
        "target_min_A_bandA": target_min_a,
        "target_min_R_bandB": target_min_r,
        "target_max_Rdiff_bandB": target_max_rd,
        "target_max_pol_gap": target_max_pg,
        "target_max_dT_K": target_max_dt,
        "min_cd_um": min_cd_req,
        "max_aspect_ratio": max_ar_req,
    }
    verifier_source = _VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True))

    candidate_schema: dict[str, Any] = {
        "type": "object",
        "required": ["top_dielectric", "refractory_metal", *list(_CONT_KEYS)],
        "properties": {
            "top_dielectric": {
                "type": "string",
                "enum": list(_TOP_DIELECTRICS),
                "description": "High-index dielectric material for the top dual-ridge grating and bottom slab.",
            },
            "refractory_metal": {
                "type": "string",
                "enum": list(_REFRACTORY_METALS),
                "description": "Refractory plasmonic metal for the buried lossy nanostrip.",
            },
            "period_um": {"type": "number", "minimum": 0.58, "maximum": 1.32, "unit": "um", "description": "Grating period Lambda."},
            "h_top_um": {"type": "number", "minimum": 0.09, "maximum": 0.48, "unit": "um", "description": "Top dual-ridge grating height."},
            "f1_top": {"type": "number", "minimum": 0.11, "maximum": 0.39, "description": "Fill fraction of top ridge 1."},
            "f2_top": {"type": "number", "minimum": 0.11, "maximum": 0.39, "description": "Fill fraction of top ridge 2."},
            "gap_top": {"type": "number", "minimum": 0.08, "maximum": 0.38, "description": "Normalized air gap between top ridges."},
            "h_sp1_um": {"type": "number", "minimum": 0.05, "maximum": 0.40, "unit": "um", "description": "Upper planar SiO2 spacer height."},
            "h_mid_um": {"type": "number", "minimum": 0.018, "maximum": 0.13, "unit": "um", "description": "Buried refractory metal strip thickness."},
            "f_mid": {"type": "number", "minimum": 0.18, "maximum": 0.84, "description": "Fill fraction of buried refractory strip."},
            "shift_mid": {"type": "number", "minimum": 0.0, "maximum": 0.50, "description": "Normalized lateral offset of buried strip."},
            "h_wg_um": {"type": "number", "minimum": 0.03, "maximum": 0.28, "unit": "um", "description": "Bottom dielectric phase-matching slab height."},
        },
    }

    title = (
        f"Photothermal-Detuned Full-Wave Diffractive Metagrating "
        f"({band_b_lo:.3f}-{band_b_hi:.3f} / {band_a_lo:.3f}-{band_a_hi:.3f} um)"
    )
    problem_statement = (
        f"## {title}\n\n"
        f"Design a compact 12-parameter (2 discrete materials + 10 continuous geometry parameters) "
        f"1D periodic dual-layer refractory photonic metagrating operating under concentrated high-flux "
        f"illumination (`I_0 = {incident_flux:.1f} W/m^2`, ambient `300 K`, convective heat transfer "
        f"`h_conv = {h_conv:.1f} W/(m^2*K)`). Using shared period coordinate `x in [0, 1)` from air superstrate to "
        f"opaque Ag back reflector (with positive oblique incidence `+theta_oblique`, `k_x = sin(theta) + m*lam/period`):\n"
        f"1. Top dual-ridge dielectric grating (permitting symmetric or asymmetric ridge widths; `top_dielectric` in `{list(_TOP_DIELECTRICS)}`, "
        f"height `h_top_um`, Ridge 1 width `f1_top` centered at `0.5*f1_top`, Ridge 2 width `f2_top` centered at "
        f"`f1_top + gap_top + 0.5*f2_top`, with `f1_top + f2_top + gap_top <= 0.96`).\n"
        f"2. Upper planar SiO2 spacer (`h_sp1_um`).\n"
        f"3. Buried patterned refractory plasmonic nanostrip (`refractory_metal` in `{list(_REFRACTORY_METALS)}`, "
        f"height `h_mid_um`, width `f_mid`, nominal center `shift_mid`) embedded in SiO2.\n"
        f"4. Fixed `{fixed_h_sp2:.3f} um` lower SiO2 cavity spacer and bottom `top_dielectric` slab (`h_wg_um`) "
        f"above an opaque Ag reflector.\n\n"
        f"### Coupled High-Fidelity Physics & Worst-Case Fabrication Requirements\n"
        f"Materials use benchmark empirical Sellmeier / Drude-Lorentz optical, thermo-optic, and CTE models calibrated "
        f"inside the physical oracle. Optical response is evaluated by a fixed-order 1D Fourier Modal Method "
        f"(RCWA, `M={m_harm}` harmonics -> `{2*m_harm+1}` orders) in the **coupled steady-state hot operating state**: "
        f"for each fabrication corner, a single steady-state temperature rise `Delta_T` is solved under a dual-band "
        f"incident heating load (`70%` Band A + `30%` Band B, equally weighted across both incidence angles and TE/TM "
        f"polarizations) balanced against convective (`h_conv`) + gray radiative cooling to steady-state residual "
        f"`|Delta_T_eq - Delta_T| <= 0.25 K`, gated by a strictly positive centered restoring-sign thermal bracket at "
        f"`Delta_T +/- 0.5 K` (`min(f(dT-0.5), -f(dT+0.5)) >= 0.05 K`, where `f(T) = dT_eq(T) - T`, dropping the lower "
        f"endpoint and evaluating `-f(dT+0.5) >= 0.05 K` alone when `Delta_T <= 0.5 K`). Heating induces dielectric "
        f"`dn/dT` and weak thermal loss growth, refractory-metal thermal damping and plasma-frequency softening, "
        f"temperature-dependent Ag reflector damping, CTE expansion of layer heights and grating period, and a "
        f"thermally induced buried-strip lateral shift. With temperature-independent rms roughness parameter "
        f"`{sigma_rms_um * 1000.0:.1f} nm`, every scored optical evaluation also applies a post-processing "
        f"**Debye-Waller interfacial rms roughness scattering proxy** on the outgoing specular zero order, splitting "
        f"removed specular power into diffuse reflection plus rough-surface absorption (which also feeds back into the "
        f"photothermal heating load; exact empirical thermal-coupling and roughness coefficients are calibrated inside "
        f"the oracle). Band metrics take the arithmetic mean over `{n_lam_a}` (Band A) / `{n_lam_b}` (Band B) "
        f"endpoint-inclusive uniform wavelengths separately for each `(angle, polarization, corner)` before taking "
        f"worst-case extrema across normal (`0 deg`) & oblique (`{theta_oblique:.1f} deg`) incidence, individual TE/TM "
        f"polarizations, and corners; `|A_TE - A_TM|` is computed after wavelength averaging, and Band B `R_diff` "
        f"combines propagating nonzero reflected orders with diffuse roughness scatter. Requirements (1)-(5) plus "
        f"the thermal residual and restoring-bracket gates must hold across nominal `(1, 1)` and all 4 signed lithographic "
        f"corners `(s_CD, s_h) = (1-eps, 1-eps), (1+eps, 1+eps), (1+eps, 1-eps), (1-eps, 1+eps)` (`eps = {eps_tol*100:.1f}%`, "
        f"scaling ridge/strip widths by `s_CD` at fixed `gap_top` with non-overlapping ridges `f1_c + f2_c + gap_top <= 0.99` "
        f"and scaling all layer heights including the lower spacer by `s_h`); nominal lithographic CD & aspect-ratio "
        f"checks (6) apply strictly to nominal geometry (where `min_CD` is the minimum width across both top ridges, "
        f"both top air gaps including the periodic wrap-around gap `1 - f1_top - f2_top - gap_top`, the buried strip "
        f"`f_mid`, and its complementary spacer `1 - f_mid`):\n"
        f"1. **Hot-State Absorption Band A** (`{band_a_lo:.3f}-{band_a_hi:.3f} um`): worst-case `A_bandA >= {target_min_a:.4f}`.\n"
        f"2. **Hot-State Reflection Band B** (`{band_b_lo:.3f}-{band_b_hi:.3f} um`): worst-case `R_bandB >= {target_min_r:.4f}`.\n"
        f"3. **Non-Specular Diffraction & Roughness Scatter Loss in Band B**: worst-case `R_diff_bandB <= {target_max_rd:.4f}`.\n"
        f"4. **Polarization Symmetry in Band A**: worst-case `|A_TE - A_TM| <= {target_max_pg:.4f}`.\n"
        f"5. **Thermal Operating Ceiling**: worst-case steady-state temperature rise `Delta_T <= {target_max_dt:.1f} K`.\n"
        f"6. **Lithographic Manufacturability**: `min_CD >= {min_cd_req:.4f} um` and top-ridge aspect ratio `<= {max_ar_req:.2f}`.\n\n"
        f"**Ranking Objective**: Among feasible designs passing all requirements above, candidates are ranked by "
        f"`primary_score = 0.5 * (wc_hot_A_bandA + wc_hot_R_bandB)`.\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )
    assert_method_neutral(title, field_name="title")
    assert_method_neutral(problem_statement, field_name="problem_statement")

    tags = ["rcwa_fourier_modal", "photothermal_fixed_point", "debye_waller_roughness", "discrete_refractory_catalog"]
    anchors = [
        "Li, J. Opt. Soc. Am. A 13, 1870-1876 (1996)",
        "Fan et al., J. Opt. Soc. Am. A 20, 569 (2003)",
        "Refractory Photothermal Metasurfaces (Nat. Photonics / Adv. Mater. 2024-2025)",
    ]
    for c in concepts:
        if c.concept_id and c.concept_id not in tags:
            tags.append(c.concept_id)
        if c.literature_ref:
            for ref_item in (part.strip() for part in c.literature_ref.split(";")):
                if ref_item and ref_item not in anchors:
                    anchors.append(ref_item)

    return SynthesizedDraft(
        family_id="photothermal_diffractive_metagrating",
        subdomain="photonic_diffractive",
        title=title,
        concept_tags=tuple(tags),
        literature_anchors=tuple(anchors),
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=witness_solution,
        witness_metrics=w_eval,
        hardness=hc,
        metadata={"config": config, "golden_seed_id": "gs_paper_photothermal_rcwa_metagrating"},
    )
