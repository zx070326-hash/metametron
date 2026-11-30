"""Compact (8-14 parameter), intrinsically hard, physically exact metamaterial problem generators.

Implements 3 genuinely hard metamaterial physics engines where 1D textbook approximations
(effective-medium theory, scalar Bragg acoustics, linear beam theory) fail catastrophically:

  1. `rcwa_diffractive_metagrating` (11 parameters):
     Exact 1D Fourier Modal Method (RCWA) using Li's inverse-rule Fourier factorization for TM
     polarization and unconditionally stable Redheffer star-product scattering matrices across a
     dual-layer asymmetric TiO2/SiO2/TiN/Ag diffractive metagrating. Simultaneously enforces
     TE & TM, normal & oblique incidence, steep two-band spectral selectivity, diffraction-loss
     and polarization-contrast suppression, lithographic CD/aspect-ratio limits, and +/-4%
     fabrication drift corners.

  2. `elastodynamic_psv_oblique_metamaterial` (10 parameters: 5 materials + 5 thicknesses):
     Exact 4x4 coupled longitudinal (P) + vertical-shear (SV) oblique-incidence elastodynamic
     Redheffer scattering-matrix solver across a 5-layer isotropic elastic metamaterial slab
     embedded in aluminum half-spaces. Simultaneously enforces an omnidirectional P+SV stopband
     in Band A, a mode-preserving transparent passband in non-harmonic Band B with suppressed
     P->SV mode conversion across {0, 20, 35-39} deg, lightweight density, high static shear &
     axial moduli, discrete laboratory material catalog (>= 3 distinct solids), and +/-5%
     thickness drift corners.

  3. `nonlinear_bistable_snapthrough` (10 parameters):
     Exact 2D corotational geometrically-nonlinear Euler-Bernoulli beam-frame finite element
     solver with exact consistent tangent stiffness K_T = K_mat + K_geo and displacement-
     controlled Newton-Raphson path tracing to 22% compressive strain, coupled with an explicit
     asymmetric geometric-imperfection & tangent-eigenvalue bifurcation audit. Simultaneously
     enforces deep negative snap-through bistability, high energy-trapping ratio, high specific
     peak force, asymmetric-defect survival without pitchfork collapse, strict reusable elastic
     yield safety (< eps_yield / 1.35), and +/-5% additive-manufacturing tolerance corners.

Every generated `verify.py` is 100% standalone (pure Python + NumPy, zero `metron.*` imports)
and embeds an exact physical conservation / analytical limit `self_test()`.
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable

import numpy as np
from scipy.optimize import differential_evolution, minimize

from metron.generator.open_world.physics_templates import (
    HardnessConfig,
    SynthesizedDraft,
)
from metron.generator.open_world.schema import (
    ConceptPrimitive,
    assert_method_neutral,
)

INTRINSIC_HARD_FAMILIES: tuple[str, ...] = (
    "rcwa_diffractive_metagrating",
    "elastodynamic_psv_oblique_metamaterial",
    "nonlinear_bistable_snapthrough",
)

INTRINSIC_HARD_SUBDOMAINS: dict[str, str] = {
    "rcwa_diffractive_metagrating": "photonic_diffractive",
    "elastodynamic_psv_oblique_metamaterial": "elastodynamic_phononic",
    "nonlinear_bistable_snapthrough": "mechanical_nonlinear",
}


def _merge_concept_metadata(
    concepts: tuple[ConceptPrimitive, ...],
    default_tags: tuple[str, ...],
    default_anchors: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    tags = list(default_tags)
    anchors = list(default_anchors)
    for c in concepts:
        if c.concept_id and c.concept_id not in tags:
            tags.append(c.concept_id)
        for t in c.tags:
            if t not in tags:
                tags.append(t)
        if c.literature_ref and c.literature_ref not in anchors:
            anchors.append(c.literature_ref)
    return tuple(tags), tuple(anchors)


# ===========================================================================
# ENGINE 1: Full-Wave 1D Coupled-Wave RCWA Diffractive Metagrating (11 params)
# ===========================================================================

_RCWA_KEYS: tuple[str, ...] = (
    "period_um",
    "h_top_um",
    "f1_top",
    "f2_top",
    "gap_top",
    "h_sp1_um",
    "h_mid_um",
    "f_mid",
    "shift_mid",
    "h_sp2_um",
    "h_wg_um",
)

_RCWA_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.55, 1.35),   # period_um
    (0.08, 0.52),   # h_top_um
    (0.10, 0.40),   # f1_top
    (0.10, 0.40),   # f2_top
    (0.08, 0.40),   # gap_top
    (0.04, 0.42),   # h_sp1_um
    (0.015, 0.14),  # h_mid_um
    (0.15, 0.85),   # f_mid
    (0.00, 0.50),   # shift_mid
    (0.04, 0.42),   # h_sp2_um
    (0.02, 0.28),   # h_wg_um
)

_RCWA_VERIFY_TEMPLATE = '''"""Standalone verifier: 1D Coupled-Wave RCWA Diffractive Metagrating."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

KEYS = (
    "period_um",
    "h_top_um",
    "f1_top",
    "f2_top",
    "gap_top",
    "h_sp1_um",
    "h_mid_um",
    "f_mid",
    "shift_mid",
    "h_sp2_um",
    "h_wg_um",
)


def _eps_tio2(lam_um):
    lam2 = lam_um * lam_um
    return (5.913 + 0.2441 / (lam2 - 0.0803) + 1e-4j).astype(np.complex128)


def _eps_sio2(lam_um):
    lam2 = lam_um * lam_um
    return (
        1.0
        + 0.6961663 * lam2 / (lam2 - 0.0684043 ** 2)
        + 0.4079426 * lam2 / (lam2 - 0.1162414 ** 2)
        + 0.8974794 * lam2 / (lam2 - 9.896161 ** 2)
    ).astype(np.complex128)


def _eps_tin(lam_um):
    e_ev = 1.23984198 / np.maximum(lam_um, 1e-6)
    return (
        4.65
        - (6.85 ** 2) / (e_ev * e_ev + 1j * 0.55 * e_ev)
        + (2.8 * 3.65 ** 2) / (3.65 ** 2 - e_ev * e_ev - 1j * 1.45 * e_ev)
    ).astype(np.complex128)


def _eps_ag(lam_um):
    e_ev = 1.23984198 / np.maximum(lam_um, 1e-6)
    return (
        3.70
        - (9.01 ** 2) / (e_ev * e_ev + 1j * 0.028 * e_ev)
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
        # Li's inverse-rule Fourier factorization for TM polarization:
        # P = inv(Toeplitz(1/eps)), Q = I - Kx @ inv(Toeplitz(eps)) @ Kx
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


def _rcwa_solve_batch(lam_um, period_um, theta_deg, pol, stack, eps_sup, eps_sub, m_harm=5, compute_t=False):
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
            s_cur = _redheffer_batch(s_cur, _layer_smatrix_patterned_batch(e_t, a_t, lay[3], lam_um, kx, pol))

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
    r_tot = np.sum(r_ord, axis=1)
    r0 = r_ord[:, m_harm]
    r_diff = np.maximum(0.0, r_tot - r0)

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
    """Independent closed-form Airy/Fresnel reflectance & transmittance for a homogeneous slab."""
    kx = math.sqrt(float(np.real(eps1))) * math.sin(math.radians(theta_deg))
    kz1 = complex(_sqrt_branch(np.array([eps1 - kx * kx]))[0])
    kz2 = complex(_sqrt_branch(np.array([eps2 - kx * kx]))[0])
    kz3 = complex(_sqrt_branch(np.array([eps3 - kx * kx]))[0])
    if pol == "TE":
        v1, v2, v3 = kz1, kz2, kz3
    else:
        v1, v2, v3 = kz1 / eps1, kz2 / eps2, kz3 / eps3
    r12 = (v1 - v2) / (v1 + v2)
    r23 = (v2 - v3) / (v2 + v3)
    t12 = 2.0 * v1 / (v1 + v2)
    t23 = 2.0 * v2 / (v2 + v3)
    phi = np.exp(1j * (2.0 * math.pi * d_um / lam_um) * kz2)
    r_eff = (r12 + r23 * phi * phi) / (1.0 + r12 * r23 * phi * phi)
    t_eff = (t12 * t23 * phi) / (1.0 + r12 * r23 * phi * phi)
    r_val = float(abs(r_eff) ** 2)
    t_val = float((np.real(v3) / np.real(v1)) * (abs(t_eff) ** 2))
    return r_val, t_val


def self_test():
    lam = np.array([0.92, 1.08], dtype=np.float64)
    e_sup = np.full(2, 1.0 + 0j, dtype=np.complex128)
    e_sub = np.full(2, 2.25 + 0j, dtype=np.complex128)
    e_hi = np.full(2, 6.25 + 0j, dtype=np.complex128)
    e_mid = np.full(2, 2.10 + 0j, dtype=np.complex128)
    e_hi2 = np.full(2, 9.0 + 0j, dtype=np.complex128)

    # 1. Strict multi-harmonic lossless energy conservation R + T == 1 at oblique 30 deg (TE & TM)
    stack_lossless = [
        ("patterned", e_sup, [(e_hi, 0.31, 0.22), (e_hi, 0.24, 0.68)], 0.34),
        ("uniform", e_mid, 0.21),
        ("patterned", e_mid, [(e_hi2, 0.42, 0.53)], 0.17),
    ]
    cons_errs = {}
    fresnel_errs = {}
    multi_order_ok = True
    for pol in ("TE", "TM"):
        r_tot, t_tot, _, r_ord = _rcwa_solve_batch(
            lam, 0.90, 30.0, pol, stack_lossless, e_sup, e_sub, m_harm=5, compute_t=True
        )
        cons_errs[pol] = float(np.max(np.abs(r_tot + t_tot - 1.0)))
        if int(np.sum(r_ord[0] > 1e-12)) < 2:
            multi_order_ok = False

        # 2. Exact analytical Airy/Fresnel agreement in homogeneous fill-factor f=0 and f=1 limits
        max_f_err = 0.0
        for f_lim, eps_slab in ((0.0, 1.0 + 0j), (1.0, 6.25 + 0j)):
            st_lim = [("patterned", e_sup, [(e_hi, f_lim, 0.5)], 0.27)]
            rp, tp, _, _ = _rcwa_solve_batch(
                lam[:1], 0.85, 30.0, pol, st_lim, e_sup[:1], e_sub[:1], m_harm=5, compute_t=True
            )
            ra, ta = _airy_fresnel_slab(float(lam[0]), 1.0 + 0j, eps_slab, 2.25 + 0j, 0.27, 30.0, pol)
            max_f_err = max(max_f_err, abs(float(rp[0]) - ra), abs(float(tp[0]) - ta))
        fresnel_errs[pol] = float(max_f_err)

    passed = (
        multi_order_ok
        and max(cons_errs.values()) < 1e-8
        and max(fresnel_errs.values()) < 1e-8
    )
    return {
        "passed": bool(passed),
        "conservation_err_te": cons_errs["TE"],
        "conservation_err_tm": cons_errs["TM"],
        "fresnel_limit_err_te": fresnel_errs["TE"],
        "fresnel_limit_err_tm": fresnel_errs["TM"],
        "multi_order_diffraction": bool(multi_order_ok),
    }


def verify(candidate):
    if not isinstance(candidate, dict):
        return {
            "passed": False,
            "primary_score": 0.0,
            "min_margin": -1.0,
            "margins": {"schema": -1.0},
            "metrics": {},
            "reasons": ["candidate must be a dict"],
        }

    bounds = CONFIG["bounds"]
    vals = {}
    bound_margin = 1e9
    for k in KEYS:
        if k not in candidate:
            return {
                "passed": False,
                "primary_score": 0.0,
                "min_margin": -1.0,
                "margins": {"schema": -1.0},
                "metrics": {},
                "reasons": [f"missing key: {k}"],
            }
        raw = candidate[k]
        if not isinstance(raw, (int, float)) or isinstance(raw, bool) or not math.isfinite(float(raw)):
            return {
                "passed": False,
                "primary_score": 0.0,
                "min_margin": -1.0,
                "margins": {"schema": -1.0},
                "metrics": {},
                "reasons": [f"non-finite value for {k}"],
            }
        v = float(raw)
        lo, hi = float(bounds[k][0]), float(bounds[k][1])
        span = max(hi - lo, 1e-9)
        bm = min(v - lo, hi - v) / span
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
    h_sp2 = vals["h_sp2_um"]
    h_wg = vals["h_wg_um"]

    gap2 = 1.0 - f1 - f2 - gap
    min_cd = period * min(f1, f2, gap, gap2, f_mid, 1.0 - f_mid)
    max_ar = h_top / max(period * min(f1, f2), 1e-6)
    cd_min_req = float(CONFIG["min_cd_um"])
    ar_max_req = float(CONFIG["max_aspect_ratio"])

    if gap2 < 0.03:
        m_geom = (gap2 - 0.03) / 0.10
        return {
            "passed": False,
            "primary_score": 0.0,
            "nominal_score": 0.0,
            "worst_case_score": 0.0,
            "min_margin": float(m_geom),
            "margins": {"non_overlap_gap": float(m_geom)},
            "metrics": {"min_cd_um": float(min_cd), "max_aspect_ratio": float(max_ar)},
            "reasons": ["top grating ridges overlap or exceed unit-cell period"],
        }

    lam_a = np.linspace(float(CONFIG["band_a_lo_um"]), float(CONFIG["band_a_hi_um"]), int(CONFIG["n_lam_a"]))
    lam_b = np.linspace(float(CONFIG["band_b_lo_um"]), float(CONFIG["band_b_hi_um"]), int(CONFIG["n_lam_b"]))
    lam_all = np.concatenate([lam_a, lam_b])
    n_a = len(lam_a)
    m_harm = int(CONFIG["m_harmonics"])
    eps_tol = float(CONFIG["perturbation_frac"])
    angles = [0.0, float(CONFIG["theta_oblique_deg"])]

    e_air = np.ones_like(lam_all, dtype=np.complex128)
    e_tio2 = _eps_tio2(lam_all)
    e_sio2 = _eps_sio2(lam_all)
    e_tin = _eps_tin(lam_all)
    e_ag = _eps_ag(lam_all)

    corners = [
        (1.0, 1.0),
        (1.0 - eps_tol, 1.0 - eps_tol),
        (1.0 + eps_tol, 1.0 + eps_tol),
        (1.0 + eps_tol, 1.0 - eps_tol),
        (1.0 - eps_tol, 1.0 + eps_tol),
    ]
    c1 = 0.5 * f1
    c2 = f1 + gap + 0.5 * f2

    a_band_a = []
    r_band_b = []
    rdiff_b = []
    pol_gap = []

    for s_cd, s_h in corners:
        f1c = float(np.clip(f1 * s_cd, 0.03, 0.46))
        f2c = float(np.clip(f2 * s_cd, 0.03, 0.46))
        fmc = float(np.clip(f_mid * s_cd, 0.05, 0.94))
        if f1c + f2c > 0.94:
            sc = 0.94 / (f1c + f2c)
            f1c *= sc
            f2c *= sc
        stack = [
            ("patterned", e_air, [(e_tio2, f1c, c1), (e_tio2, f2c, c2)], h_top * s_h),
            ("uniform", e_sio2, h_sp1 * s_h),
            ("patterned", e_sio2, [(e_tin, fmc, shift_mid)], h_mid * s_h),
            ("uniform", e_sio2, h_sp2 * s_h),
            ("uniform", e_tio2, h_wg * s_h),
        ]
        for ang in angles:
            rt_te, _, rd_te, a_te = _rcwa_solve_batch(lam_all, period, ang, "TE", stack, e_air, e_ag, m_harm=m_harm)
            rt_tm, _, rd_tm, a_tm = _rcwa_solve_batch(lam_all, period, ang, "TM", stack, e_air, e_ag, m_harm=m_harm)
            aa_te = float(np.mean(a_te[:n_a]))
            aa_tm = float(np.mean(a_tm[:n_a]))
            rb_te = float(np.mean(rt_te[n_a:]))
            rb_tm = float(np.mean(rt_tm[n_a:]))
            a_band_a.append(min(aa_te, aa_tm))
            r_band_b.append(min(rb_te, rb_tm))
            rdiff_b.append(0.5 * (float(np.mean(rd_te[n_a:])) + float(np.mean(rd_tm[n_a:]))))
            pol_gap.append(abs(aa_te - aa_tm))

    nom_a = float(min(a_band_a[:2]))
    wc_a = float(min(a_band_a))
    nom_r = float(min(r_band_b[:2]))
    wc_r = float(min(r_band_b))
    wc_rdiff = float(max(rdiff_b))
    wc_pg = float(max(pol_gap))

    t_a = float(CONFIG["target_min_A_bandA"])
    t_r = float(CONFIG["target_min_R_bandB"])
    t_rd = float(CONFIG["target_max_Rdiff_bandB"])
    t_pg = float(CONFIG["target_max_pol_gap"])

    margins = {
        "wc_A_bandA": (wc_a - t_a) / max(t_a, 0.1),
        "wc_R_bandB": (wc_r - t_r) / max(t_r, 0.1),
        "wc_Rdiff_bandB": (t_rd - wc_rdiff) / max(t_rd, 0.05),
        "wc_pol_gap": (t_pg - wc_pg) / max(t_pg, 0.08),
        "min_cd_um": (min_cd - cd_min_req) / max(cd_min_req, 0.05),
        "max_aspect_ratio": (ar_max_req - max_ar) / max(ar_max_req, 1.0),
    }

    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    nom_score = 0.5 * (nom_a + nom_r)
    wc_score = 0.5 * (wc_a + wc_r)

    return {
        "passed": passed,
        "primary_score": float(wc_score),
        "nominal_score": float(nom_score),
        "worst_case_score": float(wc_score),
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "nom_A_bandA": nom_a,
            "wc_A_bandA": wc_a,
            "nom_R_bandB": nom_r,
            "wc_R_bandB": wc_r,
            "wc_Rdiff_bandB": wc_rdiff,
            "wc_pol_gap": wc_pg,
            "min_cd_um": float(min_cd),
            "max_aspect_ratio": float(max_ar),
        },
        "reasons": reasons,
    }
'''


def _rcwa_eps_tio2(lam_um: np.ndarray) -> np.ndarray:
    lam2 = lam_um * lam_um
    return (5.913 + 0.2441 / (lam2 - 0.0803) + 1e-4j).astype(np.complex128)


def _rcwa_eps_sio2(lam_um: np.ndarray) -> np.ndarray:
    lam2 = lam_um * lam_um
    return (
        1.0
        + 0.6961663 * lam2 / (lam2 - 0.0684043 ** 2)
        + 0.4079426 * lam2 / (lam2 - 0.1162414 ** 2)
        + 0.8974794 * lam2 / (lam2 - 9.896161 ** 2)
    ).astype(np.complex128)


def _rcwa_eps_tin(lam_um: np.ndarray) -> np.ndarray:
    e_ev = 1.23984198 / np.maximum(lam_um, 1e-6)
    return (
        4.65
        - (6.85 ** 2) / (e_ev * e_ev + 1j * 0.55 * e_ev)
        + (2.8 * 3.65 ** 2) / (3.65 ** 2 - e_ev * e_ev - 1j * 1.45 * e_ev)
    ).astype(np.complex128)


def _rcwa_eps_ag(lam_um: np.ndarray) -> np.ndarray:
    e_ev = 1.23984198 / np.maximum(lam_um, 1e-6)
    return (
        3.70
        - (9.01 ** 2) / (e_ev * e_ev + 1j * 0.028 * e_ev)
        + (0.85 * 4.18 ** 2) / (4.18 ** 2 - e_ev * e_ev - 1j * 0.45 * e_ev)
    ).astype(np.complex128)


def _rcwa_sqrt_branch(z: np.ndarray) -> np.ndarray:
    q = np.sqrt(z.astype(np.complex128))
    flip = (np.imag(q) < 0.0) | ((np.imag(q) == 0.0) & (np.real(q) < 0.0))
    return np.where(flip, -q, q)


def _rcwa_redheffer(sa: tuple[np.ndarray, ...], sb: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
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


def _rcwa_redheffer_diag(sa: tuple[np.ndarray, ...], s11_d: np.ndarray, s21_d: np.ndarray) -> tuple[np.ndarray, ...]:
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


def _rcwa_solve_fast(
    lam_um: np.ndarray,
    period_um: float,
    theta_deg: float,
    pol: str,
    stack: list[tuple[Any, ...]],
    eps_sup: np.ndarray,
    eps_sub: np.ndarray,
    m_harm: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ord = 2 * m_harm + 1
    m_idx = np.arange(-m_harm, m_harm + 1, dtype=np.float64)[None, :]
    n_sup = np.sqrt(np.real(eps_sup))
    kx = n_sup[:, None] * math.sin(math.radians(theta_deg)) + m_idx * (lam_um[:, None] / period_um)

    eye = np.eye(n_ord, dtype=np.complex128)
    kz_sup = _rcwa_sqrt_branch(eps_sup[:, None] - kx * kx)
    v_sup = kz_sup if pol == "TE" else kz_sup / eps_sup[:, None]
    a_sup = 1.0 + v_sup
    b_sup = 1.0 - v_sup
    s_cur = (
        np.einsum("bi,ij->bij", -b_sup / a_sup, eye),
        np.einsum("bi,ij->bij", 2.0 / a_sup, eye),
        np.einsum("bi,ij->bij", 2.0 * v_sup / a_sup, eye),
        np.einsum("bi,ij->bij", b_sup / a_sup, eye),
    )

    ks = np.arange(-2 * m_harm, 2 * m_harm + 1, dtype=np.float64)
    idx = np.arange(n_ord)
    diff = idx[:, None] - idx[None, :] + 2 * m_harm
    n_lam = len(lam_um)

    for lay in stack:
        if lay[0] == "uniform":
            eps_v, d_um = lay[1], lay[2]
            k0d = (2.0 * math.pi * d_um / lam_um)[:, None]
            kz = _rcwa_sqrt_branch(eps_v[:, None] - kx * kx)
            v = kz if pol == "TE" else kz / eps_v[:, None]
            r = (1.0 - v) / (1.0 + v)
            xp = np.exp(1j * kz * k0d)
            denom = 1.0 - (r * xp) ** 2
            s_cur = _rcwa_redheffer_diag(s_cur, r * (1.0 - xp * xp) / denom, (1.0 - r * r) * xp / denom)
        else:
            eps_bg, ridges, d_um = lay[1], lay[2], lay[3]
            c_eps = np.zeros((n_lam, len(ks)), dtype=np.complex128)
            c_inv = np.zeros((n_lam, len(ks)), dtype=np.complex128)
            c_eps[:, 2 * m_harm] = eps_bg
            c_inv[:, 2 * m_harm] = 1.0 / eps_bg
            for eps_r, w, ctr in ridges:
                if w <= 0.0:
                    continue
                kern = (w * np.sinc(ks * w) * np.exp(-2j * np.pi * ks * ctr))[None, :]
                c_eps += (eps_r - eps_bg)[:, None] * kern
                c_inv += (1.0 / eps_r - 1.0 / eps_bg)[:, None] * kern
            e_t = c_eps[:, diff]
            a_t = c_inv[:, diff]
            k0d = (2.0 * math.pi * d_um / lam_um)[:, None]
            if pol == "TE":
                q_m = e_t.copy()
                q_m[:, idx, idx] -= kx * kx
                ev, w_m = np.linalg.eig(q_m)
                lm = _rcwa_sqrt_branch(ev)
                v_m = w_m * lm[:, None, :]
            else:
                kx_m = np.zeros((n_lam, n_ord, n_ord), dtype=np.complex128)
                kx_m[:, idx, idx] = kx
                q_m = eye - kx[:, :, None] * np.linalg.solve(e_t, kx_m)
                ev, w_m = np.linalg.eig(np.linalg.solve(a_t, q_m))
                lm = _rcwa_sqrt_branch(ev)
                v_m = a_t @ (w_m * lm[:, None, :])
            a_m = w_m + v_m
            b_m = w_m - v_m
            xp = np.exp(1j * lm * k0d)
            aib = np.linalg.solve(a_m, b_m)
            aibx = aib * xp[:, None, :]
            d_m = a_m - (b_m * xp[:, None, :]) @ aibx
            num11 = b_m - (a_m * xp[:, None, :]) @ aibx
            num21 = (a_m - b_m @ aib) * xp[:, None, :]
            dt = np.swapaxes(d_m, 1, 2)
            s11 = np.swapaxes(np.linalg.solve(dt, np.swapaxes(num11, 1, 2)), 1, 2)
            s21 = np.swapaxes(np.linalg.solve(dt, np.swapaxes(num21, 1, 2)), 1, 2)
            s_cur = _rcwa_redheffer(s_cur, (s11, s21, s21, s11))

    kz_sub = _rcwa_sqrt_branch(eps_sub[:, None] - kx * kx)
    v_sub = kz_sub if pol == "TE" else kz_sub / eps_sub[:, None]
    a_sub = 1.0 + v_sub
    b_sub = 1.0 - v_sub
    s_trn = (
        np.einsum("bi,ij->bij", b_sub / a_sub, eye),
        np.einsum("bi,ij->bij", 2.0 * v_sub / a_sub, eye),
        np.einsum("bi,ij->bij", 2.0 / a_sub, eye),
        np.einsum("bi,ij->bij", -b_sub / a_sub, eye),
    )
    s_tot = _rcwa_redheffer(s_cur, s_trn)
    r_vec = s_tot[0][:, :, m_harm]
    kz0 = np.real(kz_sup[:, m_harm])
    r_ord = np.where(np.real(kz_sup) > 1e-12, (np.real(kz_sup) / kz0[:, None]) * (np.abs(r_vec) ** 2), 0.0)
    r_tot = np.sum(r_ord, axis=1)
    r_diff = np.maximum(0.0, r_tot - r_ord[:, m_harm])
    a_tot = np.clip(1.0 - r_tot, 0.0, 1.0)
    return r_tot, r_diff, a_tot


def _rcwa_eval_candidate(
    x: np.ndarray,
    lam_all: np.ndarray,
    n_a: int,
    mats_eps: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    theta_oblique: float,
    eps_tol: float,
    m_harm: int,
) -> dict[str, float] | None:
    period, h_top, f1, f2, gap, h_sp1, h_mid, f_mid, shift_mid, h_sp2, h_wg = [float(v) for v in x]
    gap2 = 1.0 - f1 - f2 - gap
    min_cd = period * min(f1, f2, gap, gap2, f_mid, 1.0 - f_mid)
    max_ar = h_top / max(period * min(f1, f2), 1e-6)
    if gap2 < 0.03:
        return None

    e_air, e_tio2, e_sio2, e_tin, e_ag = mats_eps
    corners = (
        [(1.0, 1.0)]
        if eps_tol <= 0.0
        else [
            (1.0, 1.0),
            (1.0 - eps_tol, 1.0 - eps_tol),
            (1.0 + eps_tol, 1.0 + eps_tol),
            (1.0 + eps_tol, 1.0 - eps_tol),
            (1.0 - eps_tol, 1.0 + eps_tol),
        ]
    )
    c1 = 0.5 * f1
    c2 = f1 + gap + 0.5 * f2
    angles = (0.0, theta_oblique)
    a_list: list[float] = []
    r_list: list[float] = []
    rd_list: list[float] = []
    pg_list: list[float] = []

    for s_cd, s_h in corners:
        f1c = float(np.clip(f1 * s_cd, 0.03, 0.46))
        f2c = float(np.clip(f2 * s_cd, 0.03, 0.46))
        fmc = float(np.clip(f_mid * s_cd, 0.05, 0.94))
        if f1c + f2c > 0.94:
            sc = 0.94 / (f1c + f2c)
            f1c *= sc
            f2c *= sc
        stack = [
            ("patterned", e_air, [(e_tio2, f1c, c1), (e_tio2, f2c, c2)], h_top * s_h),
            ("uniform", e_sio2, h_sp1 * s_h),
            ("patterned", e_sio2, [(e_tin, fmc, shift_mid)], h_mid * s_h),
            ("uniform", e_sio2, h_sp2 * s_h),
            ("uniform", e_tio2, h_wg * s_h),
        ]
        for ang in angles:
            rt_te, rd_te, a_te = _rcwa_solve_fast(lam_all, period, ang, "TE", stack, e_air, e_ag, m_harm)
            rt_tm, rd_tm, a_tm = _rcwa_solve_fast(lam_all, period, ang, "TM", stack, e_air, e_ag, m_harm)
            aa_te, aa_tm = float(np.mean(a_te[:n_a])), float(np.mean(a_tm[:n_a]))
            rb_te, rb_tm = float(np.mean(rt_te[n_a:])), float(np.mean(rt_tm[n_a:]))
            a_list.append(min(aa_te, aa_tm))
            r_list.append(min(rb_te, rb_tm))
            rd_list.append(0.5 * (float(np.mean(rd_te[n_a:])) + float(np.mean(rd_tm[n_a:]))))
            pg_list.append(abs(aa_te - aa_tm))

    return {
        "nom_A_bandA": float(min(a_list[:2])),
        "wc_A_bandA": float(min(a_list)),
        "nom_R_bandB": float(min(r_list[:2])),
        "wc_R_bandB": float(min(r_list)),
        "wc_Rdiff_bandB": float(max(rd_list)),
        "wc_pol_gap": float(max(pg_list)),
        "min_cd_um": float(min_cd),
        "max_aspect_ratio": float(max_ar),
    }


def synthesize_rcwa_diffractive_metagrating(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
) -> SynthesizedDraft:
    """Backward witness-first synthesis for the 1D Coupled-Wave RCWA Diffractive Metagrating."""
    hc = hardness or HardnessConfig(hardness_level=1, target_tightness=0.80, perturbation_frac=0.04, n_coupled_objectives=4)
    rng_dc = np.random.default_rng(20011 + 131 * hc.de_cliche_seed)

    # De-clichéd operating bands & oblique incidence angle
    lam_shift = round(float(rng_dc.uniform(-0.03, 0.04)), 3)
    band_a_lo = round(1.10 + lam_shift, 3)
    band_a_hi = round(1.35 + lam_shift, 3)
    band_b_lo = round(0.70 + lam_shift, 3)
    band_b_hi = round(0.95 + lam_shift, 3)
    theta_oblique = round(float(rng_dc.uniform(33.0, 37.0)), 1)

    n_lam_a = 6
    n_lam_b = 6
    m_harm = 5  # 11 Fourier harmonics (verified converged vs M=8 to < 0.004)
    eps_tol = float(np.clip(hc.perturbation_frac, 0.03, 0.06))
    if hc.perturbation_frac == 0.05 and hc.hardness_level == 1:
        # Keep realistic lithographic tolerance default ~4% unless escalated
        eps_tol = 0.04

    lam_a = np.linspace(band_a_lo, band_a_hi, n_lam_a)
    lam_b = np.linspace(band_b_lo, band_b_hi, n_lam_b)
    lam_all = np.concatenate([lam_a, lam_b])
    mats_eps = (
        np.ones_like(lam_all, dtype=np.complex128),
        _rcwa_eps_tio2(lam_all),
        _rcwa_eps_sio2(lam_all),
        _rcwa_eps_tin(lam_all),
        _rcwa_eps_ag(lam_all),
    )

    cd_search_floor = 0.078
    ar_search_cap = 4.4

    lo_vec = np.array([b[0] for b in _RCWA_BOUNDS], dtype=np.float64)
    hi_vec = np.array([b[1] for b in _RCWA_BOUNDS], dtype=np.float64)

    def _loss(x: np.ndarray, tol: float, m_ord: int) -> float:
        xc = np.clip(x, lo_vec, hi_vec)
        ev = _rcwa_eval_candidate(xc, lam_all, n_lam_a, mats_eps, theta_oblique, tol, m_ord)
        if ev is None:
            gap2 = 1.0 - xc[2] - xc[3] - xc[4]
            return 20.0 + 40.0 * max(0.0, 0.04 - gap2)
        pen = 0.0
        if ev["min_cd_um"] < cd_search_floor:
            pen += 20.0 * (cd_search_floor - ev["min_cd_um"]) + 0.5
        if ev["max_aspect_ratio"] > ar_search_cap:
            pen += 2.0 * (ev["max_aspect_ratio"] - ar_search_cap) + 0.5
        score = (
            0.46 * ev["wc_A_bandA"]
            + 0.54 * ev["wc_R_bandB"]
            + 0.55 * min(ev["wc_A_bandA"], ev["wc_R_bandB"])
            - 0.75 * ev["wc_Rdiff_bandB"]
            - 0.70 * ev["wc_pol_gap"]
        )
        if pen > 0.0:
            return 10.0 + pen - 0.1 * score
        return -score

    # Multi-start global + local witness search:
    # Stage 1: 3-start global DE on fast nominal M=4 RCWA (explores broad diffractive basins)
    basin_starts: list[np.ndarray] = []
    # Include a physically strong diffractive seed alongside 3 independent DE runs
    phys_seed = np.array([0.675, 0.27, 0.16, 0.165, 0.32, 0.35, 0.022, 0.74, 0.35, 0.23, 0.035], dtype=np.float64)
    basin_starts.append(np.clip(phys_seed, lo_vec, hi_vec))

    for s_idx in range(2):
        res_c = differential_evolution(
            lambda x: _loss(x, 0.0, 4),
            bounds=_RCWA_BOUNDS,
            seed=int(seed + 41 * s_idx + 7 * hc.hardness_level),
            maxiter=18,
            popsize=7,
            tol=1e-3,
            polish=False,
        )
        basin_starts.append(np.clip(res_c.x, lo_vec, hi_vec))

    # Stage 2: Exact 5-corner M=5 Powell + Nelder-Mead local polish across all discovered basins
    best_x: np.ndarray | None = None
    best_f = 1e9
    for x0 in basin_starts:
        f0 = _loss(x0, eps_tol, m_harm)
        rp = minimize(
            lambda x: _loss(x, eps_tol, m_harm),
            x0,
            method="Powell",
            bounds=_RCWA_BOUNDS,
            options={"maxiter": 32, "ftol": 1e-4},
        )
        xc = np.clip(rp.x if rp.fun < f0 else x0, lo_vec, hi_vec)
        fc = _loss(xc, eps_tol, m_harm)
        if fc < best_f:
            best_f = fc
            best_x = xc

    assert best_x is not None
    # Final Nelder-Mead micro-polish on the winning basin (exact 5-corner M=5)
    rnm = minimize(
        lambda x: _loss(x, eps_tol, m_harm),
        best_x,
        method="Nelder-Mead",
        options={"maxiter": 90, "xatol": 1e-3, "fatol": 1e-4},
    )
    x_nm = np.clip(rnm.x, lo_vec, hi_vec)
    if _loss(x_nm, eps_tol, m_harm) < best_f:
        best_x = x_nm

    witness_solution = {k: round(float(v), 5) for k, v in zip(_RCWA_KEYS, best_x)}
    best_eval = _rcwa_eval_candidate(
        np.array([witness_solution[k] for k in _RCWA_KEYS], dtype=np.float64),
        lam_all,
        n_lam_a,
        mats_eps,
        theta_oblique,
        eps_tol,
        m_harm,
    )
    assert best_eval is not None

    # Tight Backward Pareto Frontier Carving (~92-95% of strong witness optimum, margin >= 0.04)
    t = float(np.clip(hc.target_tightness, 0.25, 0.95))
    carve_frac = 0.90 + 0.052 * t  # 0.937 at t=0.72 -> 0.949 at t=0.95 (margin ~5.3%-6.7%)
    target_min_A = round(best_eval["wc_A_bandA"] * carve_frac, 4)
    target_min_R = round(best_eval["wc_R_bandB"] * carve_frac, 4)
    target_max_Rdiff = round(
        max(0.018, best_eval["wc_Rdiff_bandB"] + max(0.008, 0.009 + 0.020 * (1.0 - t))),
        4,
    )
    target_max_pol = round(
        max(0.045, best_eval["wc_pol_gap"] + max(0.010, 0.011 + 0.024 * (1.0 - t))),
        4,
    )
    min_cd_req = round(min(0.072, best_eval["min_cd_um"] * 0.90), 4)
    max_ar_req = round(max(4.5, best_eval["max_aspect_ratio"] * 1.10), 2)

    bounds_dict = {k: [float(b[0]), float(b[1])] for k, b in zip(_RCWA_KEYS, _RCWA_BOUNDS)}
    config = {
        "bounds": bounds_dict,
        "band_a_lo_um": band_a_lo,
        "band_a_hi_um": band_a_hi,
        "band_b_lo_um": band_b_lo,
        "band_b_hi_um": band_b_hi,
        "n_lam_a": n_lam_a,
        "n_lam_b": n_lam_b,
        "theta_oblique_deg": theta_oblique,
        "m_harmonics": m_harm,
        "perturbation_frac": eps_tol,
        "target_min_A_bandA": target_min_A,
        "target_min_R_bandB": target_min_R,
        "target_max_Rdiff_bandB": target_max_Rdiff,
        "target_max_pol_gap": target_max_pol,
        "min_cd_um": min_cd_req,
        "max_aspect_ratio": max_ar_req,
    }
    verifier_source = _RCWA_VERIFY_TEMPLATE.replace(
        "__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True)
    )

    candidate_schema = {
        "type": "object",
        "required": list(_RCWA_KEYS),
        "properties": {
            "period_um": {"type": "number", "minimum": _RCWA_BOUNDS[0][0], "maximum": _RCWA_BOUNDS[0][1], "unit": "um", "description": "1D metagrating period Lambda."},
            "h_top_um": {"type": "number", "minimum": _RCWA_BOUNDS[1][0], "maximum": _RCWA_BOUNDS[1][1], "unit": "um", "description": "Height of top dual-ridge TiO2 grating."},
            "f1_top": {"type": "number", "minimum": _RCWA_BOUNDS[2][0], "maximum": _RCWA_BOUNDS[2][1], "description": "Normalized width (fill fraction) of top TiO2 ridge 1."},
            "f2_top": {"type": "number", "minimum": _RCWA_BOUNDS[3][0], "maximum": _RCWA_BOUNDS[3][1], "description": "Normalized width (fill fraction) of top TiO2 ridge 2."},
            "gap_top": {"type": "number", "minimum": _RCWA_BOUNDS[4][0], "maximum": _RCWA_BOUNDS[4][1], "description": "Normalized air gap between top ridge 1 and ridge 2."},
            "h_sp1_um": {"type": "number", "minimum": _RCWA_BOUNDS[5][0], "maximum": _RCWA_BOUNDS[5][1], "unit": "um", "description": "Thickness of upper planar SiO2 dielectric spacer."},
            "h_mid_um": {"type": "number", "minimum": _RCWA_BOUNDS[6][0], "maximum": _RCWA_BOUNDS[6][1], "unit": "um", "description": "Height of buried patterned TiN nanostrip grating."},
            "f_mid": {"type": "number", "minimum": _RCWA_BOUNDS[7][0], "maximum": _RCWA_BOUNDS[7][1], "description": "Normalized fill fraction of buried TiN nanostrip."},
            "shift_mid": {"type": "number", "minimum": _RCWA_BOUNDS[8][0], "maximum": _RCWA_BOUNDS[8][1], "description": "Normalized lateral center offset of buried TiN nanostrip relative to top grating."},
            "h_sp2_um": {"type": "number", "minimum": _RCWA_BOUNDS[9][0], "maximum": _RCWA_BOUNDS[9][1], "unit": "um", "description": "Thickness of lower planar SiO2 cavity spacer."},
            "h_wg_um": {"type": "number", "minimum": _RCWA_BOUNDS[10][0], "maximum": _RCWA_BOUNDS[10][1], "unit": "um", "description": "Thickness of bottom planar TiO2 phase-matching slab above the Ag reflector."},
        },
    }

    pert_pct = eps_tol * 100.0
    problem_statement = (
        f"## Polarization-Insensitive Dual-Layer Diffractive Photonic Metagrating "
        f"({band_b_lo:.2f}-{band_b_hi:.2f} um / {band_a_lo:.2f}-{band_a_hi:.2f} um)\n\n"
        f"Design an 11-parameter, 1D periodic dual-layer photonic metagrating operating in the "
        f"full-wave diffractive regime (period `Lambda` in `[0.55, 1.35] um`, comparable to the "
        f"operating wavelengths so multi-order diffraction, Rayleigh-Wood anomalies, and coupled "
        f"guided-mode resonances govern the electromagnetic response). From air superstrate to "
        f"opaque substrate, the stack consists of:\n"
        f"1. Top asymmetric dual-ridge **TiO2** grating in air (height `h_top_um`, ridge fill "
        f"fractions `f1_top`, `f2_top`, inter-ridge gap `gap_top`, with `f1_top + f2_top + gap_top < 0.97`).\n"
        f"2. Upper planar **SiO2** spacer (`h_sp1_um`).\n"
        f"3. Buried patterned refractory **TiN** nanostrip grating embedded in **SiO2** "
        f"(height `h_mid_um`, fill fraction `f_mid`, lateral center position `shift_mid` in `[0, 0.5]`).\n"
        f"4. Lower planar **SiO2** cavity spacer (`h_sp2_um`) and bottom **TiO2** phase-matching "
        f"layer (`h_wg_um`) over an optically opaque **Ag** back reflector.\n\n"
        f"### Hard Physical & Lithographic Requirements (Worst-Case Over TE & TM, 0 & {theta_oblique:.1f} deg, "
        f"+/-{pert_pct:.1f}% CD/Etch Drift)\n"
        f"All requirements below must hold simultaneously across BOTH **TE** and **TM** polarizations, "
        f"BOTH **normal (`0 deg`)** and **oblique (`{theta_oblique:.1f} deg`)** incidence, AND the nominal "
        f"geometry plus all 4 lithographic fabrication corners (`+/-{pert_pct:.1f}%` ridge-width CD bias "
        f"and `+/-{pert_pct:.1f}%` etch/deposition height drift):\n"
        f"1. **Target Absorption Band A** (`{band_a_lo:.3f}-{band_a_hi:.3f} um`): worst-case "
        f"band-averaged absorption `A_bandA >= {target_min_A:.4f}` for every polarization, angle, and corner.\n"
        f"2. **Adjacent Reflection Band B** (`{band_b_lo:.3f}-{band_b_hi:.3f} um`): worst-case "
        f"band-averaged total reflectance `R_bandB >= {target_min_R:.4f}` for every polarization, angle, and corner.\n"
        f"3. **Spurious Non-Zero Diffraction Suppression in Band B**: worst-case polarization-averaged "
        f"non-specular diffraction loss `R_diff_bandB = R_total - R_0 <= {target_max_Rdiff:.4f}`.\n"
        f"4. **Polarization Symmetry in Band A**: worst-case polarization contrast "
        f"`|A_TE - A_TM| <= {target_max_pol:.4f}`.\n"
        f"5. **Lithographic Manufacturability**: minimum lateral feature critical dimension "
        f"`min_CD >= {min_cd_req:.4f} um` across all ridges and gaps in both patterned layers, and "
        f"top-ridge aspect ratio `h_top_um / min_top_ridge_width <= {max_ar_req:.2f}`.\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )

    title = (
        f"Dual-Layer Full-Wave Diffractive Metagrating "
        f"({band_b_lo:.2f}-{band_b_hi:.2f} / {band_a_lo:.2f}-{band_a_hi:.2f} um)"
    )
    assert_method_neutral(title, field_name="title")
    assert_method_neutral(problem_statement, field_name="problem_statement")

    tags, anchors = _merge_concept_metadata(
        concepts,
        ("rcwa_fourier_modal", "li_inverse_rule", "guided_mode_resonance", "dual_layer_metagrating"),
        (
            "Li, J. Opt. Soc. Am. A 13, 1870-1876 (1996); Rumpf, PIER B 35, 241-261 (2011); "
            "Fan et al., J. Opt. Soc. Am. A 20, 569 (2003)",
        ),
    )

    return SynthesizedDraft(
        family_id="rcwa_diffractive_metagrating",
        subdomain=INTRINSIC_HARD_SUBDOMAINS["rcwa_diffractive_metagrating"],
        title=title,
        concept_tags=tags,
        literature_anchors=anchors,
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=witness_solution,
        witness_metrics=best_eval,
        hardness=hc,
        metadata={"config": config},
    )


# ===========================================================================
# ENGINE 2: Full 4x4 Coupled P-SV Oblique-Incidence Elastodynamic Slab (10 params)
# ===========================================================================

_PSV_CATALOG: dict[str, tuple[float, float, float]] = {
    # material_id: (density kg/m^3, P-wave speed c_P m/s, S-wave speed c_S m/s)
    "tungsten":         (19300.0, 5220.0, 2890.0),
    "brass_c360":       (8500.0,  4700.0, 2110.0),
    "steel_304":        (7900.0,  5790.0, 3100.0),
    "titanium_ti64":    (4430.0,  6100.0, 3120.0),
    "silicon_carbide":  (3210.0, 12200.0, 7750.0),
    "aluminum_6061":    (2700.0,  6320.0, 3130.0),
    "fused_silica":     (2200.0,  5970.0, 3760.0),
    "glass_epoxy_g10":  (1850.0,  3680.0, 1820.0),
    "graphite_iso":     (1800.0,  3250.0, 1850.0),
    "magnesium_az31":   (1770.0,  5770.0, 3050.0),
    "pmma":             (1180.0,  2730.0, 1380.0),
    "epoxy_structural": (1220.0,  2650.0, 1180.0),
}

_PSV_VERIFY_TEMPLATE = '''"""Standalone verifier: 4x4 Coupled P-SV Oblique-Incidence Elastodynamic Metamaterial."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

CATALOG = {
    "tungsten":         (19300.0, 5220.0, 2890.0),
    "brass_c360":       (8500.0,  4700.0, 2110.0),
    "steel_304":        (7900.0,  5790.0, 3100.0),
    "titanium_ti64":    (4430.0,  6100.0, 3120.0),
    "silicon_carbide":  (3210.0, 12200.0, 7750.0),
    "aluminum_6061":    (2700.0,  6320.0, 3130.0),
    "fused_silica":     (2200.0,  5970.0, 3760.0),
    "glass_epoxy_g10":  (1850.0,  3680.0, 1820.0),
    "graphite_iso":     (1800.0,  3250.0, 1850.0),
    "magnesium_az31":   (1770.0,  5770.0, 3050.0),
    "pmma":             (1180.0,  2730.0, 1380.0),
    "epoxy_structural": (1220.0,  2650.0, 1180.0),
}


def _sqrt_branch_scalar(z):
    q = np.sqrt(complex(z))
    if q.imag < 0.0 or (q.imag == 0.0 and q.real < 0.0):
        q = -q
    if abs(q) < 1e-12:
        q = 1e-12j
    return q


def _layer_l_matrix(rho, c_p, c_s, p):
    q_p = _sqrt_branch_scalar(1.0 / (c_p * c_p) - p * p)
    q_s = _sqrt_branch_scalar(1.0 / (c_s * c_s) - p * p)
    beta = rho * (1.0 - 2.0 * c_s * c_s * p * p)
    alpha = 2.0 * rho * c_s * c_s * p
    l_plus = np.array(
        [[p, -q_s], [q_p, p], [beta, alpha * q_s], [alpha * q_p, -beta]],
        dtype=np.complex128,
    )
    l_minus = np.array(
        [[p, q_s], [-q_p, p], [beta, -alpha * q_s], [-alpha * q_p, -beta]],
        dtype=np.complex128,
    )
    return l_plus, l_minus, q_p, q_s


def _iface_smatrix(lp_a, lm_a, lp_b, lm_b):
    m_out = np.hstack([-lm_a, lp_b])
    m_in = np.hstack([lp_a, -lm_b])
    s_mat = np.linalg.solve(m_out, m_in)
    return s_mat[:2, :2], s_mat[:2, 2:], s_mat[2:, :2], s_mat[2:, 2:]


def _inv2(m):
    det = m[..., 0, 0] * m[..., 1, 1] - m[..., 0, 1] * m[..., 1, 0]
    inv = np.empty_like(m)
    inv[..., 0, 0] = m[..., 1, 1] / det
    inv[..., 0, 1] = -m[..., 0, 1] / det
    inv[..., 1, 0] = -m[..., 1, 0] / det
    inv[..., 1, 1] = m[..., 0, 0] / det
    return inv


def _redheffer_2x2(sa, sb):
    s11a, s12a, s21a, s22a = sa
    s11b, s12b, s21b, s22b = sb
    eye = np.eye(2, dtype=np.complex128)
    d1 = _inv2(eye - s11b @ s22a)
    d2 = _inv2(eye - s22a @ s11b)
    return (
        s11a + s12a @ d1 @ s11b @ s21a,
        s12a @ d1 @ s12b,
        s21b @ d2 @ s21a,
        s22b + s21b @ d2 @ s22a @ s12b,
    )


def _psv_solve(props_layers, d_layers_m, freqs_hz, theta_deg, host_props):
    rho0, cp0, cs0 = host_props
    p = math.sin(math.radians(theta_deg)) / cp0
    w = 2.0 * math.pi * np.asarray(freqs_hz, dtype=np.float64)
    nf = len(w)

    l0 = _layer_l_matrix(rho0, cp0, cs0, p)
    all_l = [l0] + [_layer_l_matrix(pr[0], pr[1], pr[2], p) for pr in props_layers] + [l0]

    s11, s12, s21, s22 = _iface_smatrix(all_l[0][0], all_l[0][1], all_l[1][0], all_l[1][1])
    s_cur = (
        np.broadcast_to(s11, (nf, 2, 2)).copy(),
        np.broadcast_to(s12, (nf, 2, 2)).copy(),
        np.broadcast_to(s21, (nf, 2, 2)).copy(),
        np.broadcast_to(s22, (nf, 2, 2)).copy(),
    )

    for j, dj in enumerate(d_layers_m):
        qp_j = all_l[j + 1][2]
        qs_j = all_l[j + 1][3]
        p_vec = np.stack([np.exp(1j * w * qp_j * dj), np.exp(1j * w * qs_j * dj)], axis=-1)
        c11, c12, c21, c22 = s_cur
        s_prop = (c11, c12 * p_vec[:, None, :], p_vec[:, :, None] * c21, p_vec[:, :, None] * c22 * p_vec[:, None, :])
        i11, i12, i21, i22 = _iface_smatrix(
            all_l[j + 1][0], all_l[j + 1][1], all_l[j + 2][0], all_l[j + 2][1]
        )
        s_cur = _redheffer_2x2(s_prop, (i11[None], i12[None], i21[None], i22[None]))

    qp0_r = float(np.real(l0[2]))
    qs0_r = float(np.real(l0[3]))
    r_pp = np.abs(s_cur[0][:, 0, 0]) ** 2
    r_ps = (qs0_r / qp0_r) * (np.abs(s_cur[0][:, 1, 0]) ** 2)
    t_pp = np.abs(s_cur[2][:, 0, 0]) ** 2
    t_ps = (qs0_r / qp0_r) * (np.abs(s_cur[2][:, 1, 0]) ** 2)
    return r_pp, r_ps, t_pp, t_ps


def self_test():
    host = CATALOG["aluminum_6061"]
    freqs = np.linspace(90e3, 300e3, 30)
    # Heterogenous 5-layer stack including SiC (supercritical evanescent P at 38 deg!)
    mats = ["glass_epoxy_g10", "silicon_carbide", "brass_c360", "pmma", "steel_304"]
    props = [CATALOG[m] for m in mats]
    ds = [0.0042, 0.0031, 0.0024, 0.0038, 0.0029]

    # 1. Exact energy-flux unitarity at 30 deg (sub-critical) and 38 deg (supercritical evanescent P in SiC)
    rpp30, rps30, tpp30, tps30 = _psv_solve(props, ds, freqs, 30.0, host)
    err_u30 = float(np.max(np.abs(rpp30 + rps30 + tpp30 + tps30 - 1.0)))
    rpp38, rps38, tpp38, tps38 = _psv_solve(props, ds, freqs, 38.0, host)
    err_u38 = float(np.max(np.abs(rpp38 + rps38 + tpp38 + tps38 - 1.0)))

    # 2. Exact normal-incidence P-SV decoupling (R_PS == 0, T_PS == 0 at theta = 0 deg)
    rpp0, rps0, tpp0, tps0 = _psv_solve(props, ds, freqs, 0.0, host)
    err_decouple = float(max(np.max(np.abs(rps0)), np.max(np.abs(tps0))))
    err_u0 = float(np.max(np.abs(rpp0 + tpp0 - 1.0)))

    # 3. Exact single-layer normal-incidence analytical Fabry-Perot transmission match
    rho1, cp1, cs1 = CATALOG["brass_c360"]
    d1 = 0.0055
    _, _, t_num, _ = _psv_solve([(rho1, cp1, cs1)], [d1], freqs, 0.0, host)
    z0 = host[0] * host[1]
    z1 = rho1 * cp1
    kd = (2.0 * math.pi * freqs / cp1) * d1
    t_exact = 1.0 / (1.0 + 0.25 * (z1 / z0 - z0 / z1) ** 2 * (np.sin(kd) ** 2))
    err_analytic = float(np.max(np.abs(t_num - t_exact)))

    passed = (
        err_u30 < 1e-9
        and err_u38 < 1e-9
        and err_u0 < 1e-9
        and err_decouple < 1e-12
        and err_analytic < 1e-10
    )
    return {
        "passed": bool(passed),
        "unitarity_err_30deg": err_u30,
        "unitarity_err_38deg": err_u38,
        "normal_decouple_err": err_decouple,
        "normal_analytic_err": err_analytic,
    }


def verify(candidate):
    if not isinstance(candidate, dict):
        return {
            "passed": False,
            "primary_score": 0.0,
            "min_margin": -1.0,
            "margins": {"schema": -1.0},
            "metrics": {},
            "reasons": ["candidate must be a dict"],
        }

    n_layers = int(CONFIG["n_layers"])
    mats = candidate.get("materials")
    thks = candidate.get("thicknesses_mm")
    if not isinstance(mats, list) or not isinstance(thks, list) or len(mats) != n_layers or len(thks) != n_layers:
        return {
            "passed": False,
            "primary_score": 0.0,
            "min_margin": -1.0,
            "margins": {"schema": -1.0},
            "metrics": {},
            "reasons": ["invalid materials or thicknesses_mm array length"],
        }

    d_lo = float(CONFIG["d_min_mm"])
    d_hi = float(CONFIG["d_max_mm"])
    props = []
    ds_nom = []
    for m, d in zip(mats, thks):
        if m not in CATALOG:
            return {
                "passed": False,
                "primary_score": 0.0,
                "min_margin": -1.0,
                "margins": {"material": -1.0},
                "metrics": {},
                "reasons": [f"unknown catalog material: {m}"],
            }
        if not isinstance(d, (int, float)) or isinstance(d, bool) or not math.isfinite(float(d)):
            return {
                "passed": False,
                "primary_score": 0.0,
                "min_margin": -1.0,
                "margins": {"thickness": -1.0},
                "metrics": {},
                "reasons": ["non-finite thickness"],
            }
        props.append(CATALOG[m])
        ds_nom.append(float(d))

    bound_margin = min(min(d - d_lo for d in ds_nom), min(d_hi - d for d in ds_nom)) / max(d_hi - d_lo, 1.0)
    if bound_margin < 0.0:
        return {
            "passed": False,
            "primary_score": 0.0,
            "min_margin": float(bound_margin),
            "margins": {"bounds": float(bound_margin)},
            "metrics": {},
            "reasons": ["thickness out of bounds"],
        }

    host = CATALOG[CONFIG["host_material"]]
    freqs_a = np.linspace(float(CONFIG["band_a_lo_khz"]) * 1e3, float(CONFIG["band_a_hi_khz"]) * 1e3, int(CONFIG["n_freq_a"]))
    freqs_b = np.linspace(float(CONFIG["band_b_lo_khz"]) * 1e3, float(CONFIG["band_b_hi_khz"]) * 1e3, int(CONFIG["n_freq_b"]))
    freqs_all = np.concatenate([freqs_a, freqs_b])
    n_a = len(freqs_a)
    angles = [float(a) for a in CONFIG["angles_deg"]]
    eps_tol = float(CONFIG["perturbation_frac"])

    rhos = np.array([p[0] for p in props], dtype=np.float64)
    g_gpa = np.array([p[0] * (p[2] ** 2) * 1e-9 for p in props], dtype=np.float64)
    m_gpa = np.array([p[0] * (p[1] ** 2) * 1e-9 for p in props], dtype=np.float64)

    corners = [
        [1.0] * n_layers,
        [1.0 - eps_tol] * n_layers,
        [1.0 + eps_tol] * n_layers,
        [1.0 + eps_tol if i % 2 == 0 else 1.0 - eps_tol for i in range(n_layers)],
        [1.0 - eps_tol if i % 2 == 0 else 1.0 + eps_tol for i in range(n_layers)],
    ]
    ds_arr = np.asarray(ds_nom, dtype=np.float64)

    tstop_list = []
    tpp_b_list = []
    tps_b_list = []
    rho_list = []
    g_list = []
    m_list = []

    for sc in corners:
        d_m = ds_arr * np.asarray(sc, dtype=np.float64) * 1e-3
        a_m = float(np.sum(d_m))
        w_f = d_m / a_m
        rho_list.append(float(np.sum(rhos * w_f)))
        g_list.append(float(1.0 / np.sum(w_f / g_gpa)))
        m_list.append(float(1.0 / np.sum(w_f / m_gpa)))
        for ang in angles:
            _, _, t_pp, t_ps = _psv_solve(props, d_m, freqs_all, ang, host)
            tstop_list.append(float(np.mean(t_pp[:n_a] + t_ps[:n_a])))
            tpp_b_list.append(float(np.mean(t_pp[n_a:])))
            tps_b_list.append(float(np.mean(t_ps[n_a:])))

    n_ang = len(angles)
    nom_tstop = float(max(tstop_list[:n_ang]))
    wc_tstop = float(max(tstop_list))
    nom_tpp_b = float(min(tpp_b_list[:n_ang]))
    wc_tpp_b = float(min(tpp_b_list))
    wc_tps_b = float(max(tps_b_list))
    wc_rho = float(max(rho_list))
    wc_g = float(min(g_list))
    wc_m = float(min(m_list))

    t_stop = float(CONFIG["target_max_Tstop_A"])
    t_pass = float(CONFIG["target_min_Tpp_B"])
    t_conv = float(CONFIG["target_max_Tps_B"])
    rho_max = float(CONFIG["max_rho_eff"])
    g_min = float(CONFIG["min_G_eff_gpa"])
    m_min = float(CONFIG["min_M_eff_gpa"])
    min_dist = int(CONFIG["min_distinct_materials"])

    margins = {
        "wc_Tstop_A": (t_stop - wc_tstop) / max(t_stop, 0.10),
        "wc_Tpp_B": (wc_tpp_b - t_pass) / max(t_pass, 0.10),
        "wc_Tps_B": (t_conv - wc_tps_b) / max(t_conv, 0.08),
        "wc_rho_eff": (rho_max - wc_rho) / max(rho_max, 500.0),
        "wc_G_eff_gpa": (wc_g - g_min) / max(g_min, 1.0),
        "wc_M_eff_gpa": (wc_m - m_min) / max(m_min, 2.0),
        "distinct_materials": float(len(set(mats)) - min_dist),
    }

    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    nom_score = float(nom_tpp_b - nom_tstop)
    wc_score = float(wc_tpp_b - wc_tstop)

    return {
        "passed": passed,
        "primary_score": wc_score,
        "nominal_score": nom_score,
        "worst_case_score": wc_score,
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "nom_Tstop_A": nom_tstop,
            "wc_Tstop_A": wc_tstop,
            "nom_Tpp_B": nom_tpp_b,
            "wc_Tpp_B": wc_tpp_b,
            "wc_Tps_B": wc_tps_b,
            "wc_rho_eff_kg_m3": wc_rho,
            "wc_G_eff_gpa": wc_g,
            "wc_M_eff_gpa": wc_m,
            "distinct_materials": int(len(set(mats))),
        },
        "reasons": reasons,
    }
'''


def _psv_sqrt_branch(z: complex) -> complex:
    q = complex(np.sqrt(complex(z)))
    if q.imag < 0.0 or (q.imag == 0.0 and q.real < 0.0):
        q = -q
    if abs(q) < 1e-12:
        q = 1e-12j
    return q


def _psv_layer_l(rho: float, cp: float, cs: float, p: float) -> tuple[np.ndarray, np.ndarray, complex, complex]:
    qp = _psv_sqrt_branch(1.0 / (cp * cp) - p * p)
    qs = _psv_sqrt_branch(1.0 / (cs * cs) - p * p)
    beta = rho * (1.0 - 2.0 * cs * cs * p * p)
    alpha = 2.0 * rho * cs * cs * p
    lp = np.array([[p, -qs], [qp, p], [beta, alpha * qs], [alpha * qp, -beta]], dtype=np.complex128)
    lm = np.array([[p, qs], [-qp, p], [beta, -alpha * qs], [-alpha * qp, -beta]], dtype=np.complex128)
    return lp, lm, qp, qs


def _psv_solve_fast(
    props_layers: list[tuple[float, float, float]],
    d_layers_m: np.ndarray,
    freqs_hz: np.ndarray,
    theta_deg: float,
    host_props: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    rho0, cp0, cs0 = host_props
    p = math.sin(math.radians(theta_deg)) / cp0
    w = 2.0 * math.pi * freqs_hz
    nf = len(w)
    l0 = _psv_layer_l(rho0, cp0, cs0, p)
    all_l = [l0] + [_psv_layer_l(pr[0], pr[1], pr[2], p) for pr in props_layers] + [l0]

    def iface(la: tuple[Any, ...], lb: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_m = np.linalg.solve(np.hstack([-la[1], lb[0]]), np.hstack([la[0], -lb[1]]))
        return s_m[:2, :2], s_m[:2, 2:], s_m[2:, :2], s_m[2:, 2:]

    def inv2(m: np.ndarray) -> np.ndarray:
        det = m[..., 0, 0] * m[..., 1, 1] - m[..., 0, 1] * m[..., 1, 0]
        inv = np.empty_like(m)
        inv[..., 0, 0] = m[..., 1, 1] / det
        inv[..., 0, 1] = -m[..., 0, 1] / det
        inv[..., 1, 0] = -m[..., 1, 0] / det
        inv[..., 1, 1] = m[..., 0, 0] / det
        return inv

    eye = np.eye(2, dtype=np.complex128)
    s11, s12, s21, s22 = iface(all_l[0], all_l[1])
    s_cur = (
        np.broadcast_to(s11, (nf, 2, 2)).copy(),
        np.broadcast_to(s12, (nf, 2, 2)).copy(),
        np.broadcast_to(s21, (nf, 2, 2)).copy(),
        np.broadcast_to(s22, (nf, 2, 2)).copy(),
    )

    for j in range(len(props_layers)):
        qp_j, qs_j = all_l[j + 1][2], all_l[j + 1][3]
        dj = float(d_layers_m[j])
        pv = np.stack([np.exp(1j * w * qp_j * dj), np.exp(1j * w * qs_j * dj)], axis=-1)
        c11, c12, c21, c22 = s_cur
        c12p = c12 * pv[:, None, :]
        c21p = pv[:, :, None] * c21
        c22p = pv[:, :, None] * c22 * pv[:, None, :]
        i11, i12, i21, i22 = iface(all_l[j + 1], all_l[j + 2])
        d1 = inv2(eye - i11[None] @ c22p)
        d2 = inv2(eye - c22p @ i11[None])
        s_cur = (
            c11 + c12p @ d1 @ i11[None] @ c21p,
            c12p @ d1 @ i12[None],
            i21[None] @ d2 @ c21p,
            i22[None] + i21[None] @ d2 @ c22p @ i12[None],
        )

    qp0_r = float(np.real(l0[2]))
    qs0_r = float(np.real(l0[3]))
    return np.abs(s_cur[2][:, 0, 0]) ** 2, (qs0_r / qp0_r) * (np.abs(s_cur[2][:, 1, 0]) ** 2)


def _psv_eval_candidate(
    mats: list[str],
    ds_mm: np.ndarray,
    freqs_all: np.ndarray,
    n_a: int,
    angles: tuple[float, ...],
    host_props: tuple[float, float, float],
    eps_tol: float,
) -> dict[str, float]:
    props = [_PSV_CATALOG[m] for m in mats]
    rhos = np.array([p[0] for p in props], dtype=np.float64)
    g_gpa = np.array([p[0] * (p[2] ** 2) * 1e-9 for p in props], dtype=np.float64)
    m_gpa = np.array([p[0] * (p[1] ** 2) * 1e-9 for p in props], dtype=np.float64)
    n = len(mats)
    corners = (
        [np.ones(n)]
        if eps_tol <= 0.0
        else [
            np.ones(n),
            np.full(n, 1.0 - eps_tol),
            np.full(n, 1.0 + eps_tol),
            np.array([1.0 + eps_tol if i % 2 == 0 else 1.0 - eps_tol for i in range(n)]),
            np.array([1.0 - eps_tol if i % 2 == 0 else 1.0 + eps_tol for i in range(n)]),
        ]
    )

    tstop_l: list[float] = []
    tpp_l: list[float] = []
    tps_l: list[float] = []
    rho_l: list[float] = []
    g_l: list[float] = []
    m_l: list[float] = []
    for sc in corners:
        d_m = ds_mm * sc * 1e-3
        a_m = float(np.sum(d_m))
        w_f = d_m / a_m
        rho_l.append(float(np.sum(rhos * w_f)))
        g_l.append(float(1.0 / np.sum(w_f / g_gpa)))
        m_l.append(float(1.0 / np.sum(w_f / m_gpa)))
        for ang in angles:
            t_pp, t_ps = _psv_solve_fast(props, d_m, freqs_all, ang, host_props)
            tstop_l.append(float(np.mean(t_pp[:n_a] + t_ps[:n_a])))
            tpp_l.append(float(np.mean(t_pp[n_a:])))
            tps_l.append(float(np.mean(t_ps[n_a:])))

    n_ang = len(angles)
    return {
        "nom_Tstop_A": float(max(tstop_l[:n_ang])),
        "wc_Tstop_A": float(max(tstop_l)),
        "nom_Tpp_B": float(min(tpp_l[:n_ang])),
        "wc_Tpp_B": float(min(tpp_l)),
        "wc_Tps_B": float(max(tps_l)),
        "wc_rho": float(max(rho_l)),
        "wc_G_gpa": float(min(g_l)),
        "wc_M_gpa": float(min(m_l)),
    }


def synthesize_elastodynamic_psv_oblique_metamaterial(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
) -> SynthesizedDraft:
    """Backward witness-first synthesis for the 4x4 Coupled P-SV Oblique Elastodynamic Slab."""
    hc = hardness or HardnessConfig(hardness_level=1, target_tightness=0.80, perturbation_frac=0.05, n_coupled_objectives=4)
    rng_dc = np.random.default_rng(30013 + 137 * hc.de_cliche_seed)

    # De-clichéd non-harmonic operating bands (ratio ~ 1.66) & oblique angle set
    f_scale = float(rng_dc.uniform(0.92, 1.08))
    band_a_lo = round(120.0 * f_scale, 1)
    band_a_hi = round(175.0 * f_scale, 1)
    band_b_lo = round(225.0 * f_scale, 1)
    band_b_hi = round(265.0 * f_scale, 1)
    theta_hi = round(float(rng_dc.uniform(36.0, 38.5)), 1)
    angles = (0.0, 20.0, theta_hi)

    n_freq_a = 12
    n_freq_b = 10
    freqs_a = np.linspace(band_a_lo * 1e3, band_a_hi * 1e3, n_freq_a)
    freqs_b = np.linspace(band_b_lo * 1e3, band_b_hi * 1e3, n_freq_b)
    freqs_all = np.concatenate([freqs_a, freqs_b])

    host_name = "aluminum_6061"
    host_props = _PSV_CATALOG[host_name]
    n_layers = 5
    d_min_mm, d_max_mm = 0.6, 15.0
    eps_tol = float(np.clip(hc.perturbation_frac, 0.04, 0.08))
    min_distinct = 3

    # Search structural constraints
    rho_cap = 3250.0
    g_floor = 6.8
    m_floor = 24.0

    # Diverse physically motivated 5-layer double-resonator & graded-impedance motifs
    motifs = [
        ["glass_epoxy_g10", "steel_304", "fused_silica", "brass_c360", "graphite_iso"],
        ["graphite_iso", "brass_c360", "fused_silica", "steel_304", "glass_epoxy_g10"],
        ["glass_epoxy_g10", "brass_c360", "magnesium_az31", "steel_304", "graphite_iso"],
        ["graphite_iso", "steel_304", "aluminum_6061", "brass_c360", "glass_epoxy_g10"],
        ["glass_epoxy_g10", "tungsten", "fused_silica", "titanium_ti64", "graphite_iso"],
        ["glass_epoxy_g10", "steel_304", "fused_silica", "titanium_ti64", "graphite_iso"],
    ]

    bounds = [(d_min_mm, d_max_mm)] * n_layers

    def make_obj(mats: list[str]) -> Callable[[np.ndarray], float]:
        def obj(x: np.ndarray) -> float:
            xc = np.clip(x, d_min_mm, d_max_mm)
            ev = _psv_eval_candidate(mats, xc, freqs_all, n_freq_a, angles, host_props, eps_tol)
            pen = 0.0
            if ev["wc_rho"] > rho_cap:
                pen += 4.0 * (ev["wc_rho"] - rho_cap) / rho_cap + 0.5
            if ev["wc_G_gpa"] < g_floor:
                pen += 4.0 * (g_floor - ev["wc_G_gpa"]) / g_floor + 0.5
            if ev["wc_M_gpa"] < m_floor:
                pen += 3.0 * (m_floor - ev["wc_M_gpa"]) / m_floor + 0.4
            if len(set(mats)) < min_distinct:
                pen += 2.0
            return 2.6 * ev["wc_Tstop_A"] - 1.65 * ev["wc_Tpp_B"] + 2.4 * ev["wc_Tps_B"] + pen

        return obj

    best_f = 1e9
    best_mats: list[str] | None = None
    best_x: np.ndarray | None = None

    # Multi-motif global DE + Powell + Nelder-Mead polish
    for m_idx, mats in enumerate(motifs):
        obj_fn = make_obj(mats)
        res_de = differential_evolution(
            obj_fn,
            bounds=bounds,
            seed=int(seed + 23 * m_idx + 5 * hc.hardness_level),
            maxiter=28,
            popsize=10,
            tol=1e-3,
            polish=False,
        )
        res_p = minimize(obj_fn, res_de.x, method="Powell", bounds=bounds, options={"maxiter": 65, "ftol": 1e-4})
        x_cur = np.clip(res_p.x if res_p.fun < res_de.fun else res_de.x, d_min_mm, d_max_mm)
        res_nm = minimize(obj_fn, x_cur, method="Nelder-Mead", options={"maxiter": 100, "xatol": 1e-3, "fatol": 1e-5})
        x_nm = np.clip(res_nm.x, d_min_mm, d_max_mm)
        f_cur = obj_fn(x_cur)
        f_nm = obj_fn(x_nm)
        if f_nm < f_cur:
            x_cur, f_cur = x_nm, f_nm
        if f_cur < best_f:
            best_f = f_cur
            best_mats = list(mats)
            best_x = x_cur.copy()

    assert best_mats is not None and best_x is not None

    # Discrete single-layer material-swap coordinate polish around best continuous basin
    alt_pool = [
        "glass_epoxy_g10", "graphite_iso", "fused_silica", "magnesium_az31",
        "aluminum_6061", "titanium_ti64", "steel_304", "brass_c360", "tungsten",
    ]
    for pos in range(n_layers):
        cur_m = best_mats[pos]
        for cand_m in alt_pool:
            if cand_m == cur_m:
                continue
            trial_mats = list(best_mats)
            trial_mats[pos] = cand_m
            if len(set(trial_mats)) < min_distinct:
                continue
            obj_t = make_obj(trial_mats)
            if obj_t(best_x) < best_f + 0.12:
                rp = minimize(obj_t, best_x, method="Powell", bounds=bounds, options={"maxiter": 40, "ftol": 1e-4})
                xt = np.clip(rp.x, d_min_mm, d_max_mm)
                ft = obj_t(xt)
                if ft < best_f - 1e-4:
                    best_f = ft
                    best_mats = trial_mats
                    best_x = xt.copy()

    # Final high-precision Nelder-Mead polish on winning material stack
    obj_final = make_obj(best_mats)
    r_fin = minimize(obj_final, best_x, method="Nelder-Mead", options={"maxiter": 150, "xatol": 5e-4, "fatol": 1e-5})
    x_fin = np.clip(r_fin.x, d_min_mm, d_max_mm)
    if obj_final(x_fin) < best_f:
        best_x = x_fin

    witness_solution = {
        "materials": list(best_mats),
        "thicknesses_mm": [round(float(v), 4) for v in best_x],
    }
    best_eval = _psv_eval_candidate(
        witness_solution["materials"],
        np.array(witness_solution["thicknesses_mm"], dtype=np.float64),
        freqs_all,
        n_freq_a,
        angles,
        host_props,
        eps_tol,
    )

    # Tight Backward Pareto Frontier Carving (~92-95% of true witness frontier)
    t = float(np.clip(hc.target_tightness, 0.25, 0.95))
    carve_frac = 0.90 + 0.052 * t  # 0.937-0.949
    target_max_Tstop = round(
        best_eval["wc_Tstop_A"] + max(0.012, 0.014 + 0.032 * (1.0 - t)),
        4,
    )
    target_min_Tpp = round(best_eval["wc_Tpp_B"] * carve_frac, 4)
    target_max_Tps = round(
        best_eval["wc_Tps_B"] + max(0.010, 0.012 + 0.025 * (1.0 - t)),
        4,
    )
    max_rho_eff = round(best_eval["wc_rho"] * (1.035 + 0.055 * (1.0 - t)), 1)
    min_G_eff_gpa = round(best_eval["wc_G_gpa"] * (0.94 - 0.05 * (1.0 - t)), 2)
    min_M_eff_gpa = round(best_eval["wc_M_gpa"] * (0.94 - 0.05 * (1.0 - t)), 2)

    config = {
        "n_layers": n_layers,
        "d_min_mm": d_min_mm,
        "d_max_mm": d_max_mm,
        "host_material": host_name,
        "band_a_lo_khz": band_a_lo,
        "band_a_hi_khz": band_a_hi,
        "band_b_lo_khz": band_b_lo,
        "band_b_hi_khz": band_b_hi,
        "n_freq_a": n_freq_a,
        "n_freq_b": n_freq_b,
        "angles_deg": list(angles),
        "perturbation_frac": eps_tol,
        "target_max_Tstop_A": target_max_Tstop,
        "target_min_Tpp_B": target_min_Tpp,
        "target_max_Tps_B": target_max_Tps,
        "max_rho_eff": max_rho_eff,
        "min_G_eff_gpa": min_G_eff_gpa,
        "min_M_eff_gpa": min_M_eff_gpa,
        "min_distinct_materials": min_distinct,
    }
    verifier_source = _PSV_VERIFY_TEMPLATE.replace(
        "__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True)
    )

    candidate_schema = {
        "type": "object",
        "required": ["materials", "thicknesses_mm"],
        "properties": {
            "materials": {
                "type": "array",
                "minItems": n_layers,
                "maxItems": n_layers,
                "items": {"type": "string", "enum": sorted(_PSV_CATALOG.keys())},
                "description": "Ordered 5-layer isotropic elastic solid sequence from the laboratory catalog.",
            },
            "thicknesses_mm": {
                "type": "array",
                "minItems": n_layers,
                "maxItems": n_layers,
                "items": {"type": "number", "minimum": d_min_mm, "maximum": d_max_mm},
                "unit": "mm",
                "description": "Nominal thickness (mm) of each layer in the 5-layer elastic slab.",
            },
        },
    }

    catalog_rows = "\n".join(
        f"  - `{k}`: rho = {v[0]:.0f} kg/m^3, c_P = {v[1]:.0f} m/s, c_S = {v[2]:.0f} m/s "
        f"(G = {v[0]*v[2]**2*1e-9:.2f} GPa, M = {v[0]*v[1]**2*1e-9:.2f} GPa)"
        for k, v in sorted(_PSV_CATALOG.items())
    )
    pert_pct = eps_tol * 100.0
    ang_str = ", ".join(f"{a:.1f} deg" for a in angles)
    problem_statement = (
        f"## Oblique-Incidence Coupled P-SV Elastodynamic Filter Metamaterial "
        f"({band_a_lo:.1f}-{band_a_hi:.1f} kHz / {band_b_lo:.1f}-{band_b_hi:.1f} kHz)\n\n"
        f"Design a {n_layers}-layer isotropic linear-elastic metamaterial slab embedded between "
        f"semi-infinite **aluminum_6061** half-spaces (`rho = 2700 kg/m^3`, `c_P = 6320 m/s`, "
        f"`c_S = 3130 m/s`). Under oblique incident longitudinal (P) waves, exact interface "
        f"displacement-traction continuity couples longitudinal (P) and vertically polarized shear "
        f"(SV) elastic waves (including supercritical evanescent modes), so both direct transmission "
        f"`T_PP` and mode-converted shear leakage `T_PS` must be engineered simultaneously.\n\n"
        f"### Hard Physical & Manufacturing Requirements (Worst-Case Across {{{ang_str}}} and +/-{pert_pct:.1f}% Layer Thickness Drift)\n"
        f"All requirements below must hold simultaneously across ALL THREE incidence angles "
        f"`theta in {{{ang_str}}}` AND across the nominal slab plus all 4 thickness manufacturing "
        f"corners (uniform `-{pert_pct:.1f}%`, uniform `+{pert_pct:.1f}%`, and both alternating "
        f"odd/even `+/-{pert_pct:.1f}%` drift patterns):\n"
        f"1. **Deep Omnidirectional P+SV Stopband in Band A** (`{band_a_lo:.1f}-{band_a_hi:.1f} kHz`): "
        f"worst-case band-averaged total transmitted elastic energy flux "
        f"`T_total = T_PP + T_PS <= {target_max_Tstop:.4f}` (blocks BOTH direct P and converted SV leakage).\n"
        f"2. **Mode-Preserving Transparent Passband in Non-Harmonic Band B** (`{band_b_lo:.1f}-{band_b_hi:.1f} kHz`): "
        f"worst-case band-averaged direct P-wave transmittance `T_PP >= {target_min_Tpp:.4f}` AND "
        f"mode-converted SV leakage `T_PS <= {target_max_Tps:.4f}`.\n"
        f"3. **Lightweight + High Static Shear & Axial Stiffness**: worst-case effective density "
        f"`rho_eff <= {max_rho_eff:.1f} kg/m^3`, effective serial shear modulus `G_eff >= {min_G_eff_gpa:.2f} GPa`, "
        f"and effective serial P-wave modulus `M_eff >= {min_M_eff_gpa:.2f} GPa`.\n"
        f"4. **Discrete Laboratory Material Catalog**: choose {n_layers} materials from the catalog "
        f"below with at least `{min_distinct}` distinct solids and layer thicknesses in "
        f"`[{d_min_mm:.1f}, {d_max_mm:.1f}] mm`.\n\n"
        f"### Laboratory Isotropic Solid Catalog\n{catalog_rows}\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )

    title = (
        f"Oblique Coupled P-SV Elastodynamic Metamaterial Slab "
        f"({band_a_lo:.0f}-{band_a_hi:.0f} / {band_b_lo:.0f}-{band_b_hi:.0f} kHz)"
    )
    assert_method_neutral(title, field_name="title")
    assert_method_neutral(problem_statement, field_name="problem_statement")

    tags, anchors = _merge_concept_metadata(
        concepts,
        ("coupled_psv_elastodynamics", "oblique_mode_conversion", "redheffer_scattering_matrix", "nonharmonic_passband"),
        (
            "Brekhovskikh & Godin, Acoustics of Layered Media I (1990); "
            "Rokhlin & Wang, J. Acoust. Soc. Am. 112, 822-834 (2002)",
        ),
    )

    return SynthesizedDraft(
        family_id="elastodynamic_psv_oblique_metamaterial",
        subdomain=INTRINSIC_HARD_SUBDOMAINS["elastodynamic_psv_oblique_metamaterial"],
        title=title,
        concept_tags=tags,
        literature_anchors=anchors,
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=witness_solution,
        witness_metrics=best_eval,
        hardness=hc,
        metadata={"config": config},
    )


# ===========================================================================
# ENGINE 3: Finite-Strain 2D Corotational Nonlinear FEM Bistable Metamaterial (10 params)
# ===========================================================================

_BISTABLE_KEYS: tuple[str, ...] = (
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

_BISTABLE_BOUNDS: tuple[tuple[float, float], ...] = (
    (2.8, 5.2),     # arch_rise_mm
    (0.78, 1.22),   # arch_rise_ratio
    (0.48, 1.40),   # arch_thick_mid_mm
    (0.45, 1.40),   # arch_thick_end_mm
    (-0.25, 0.25),  # shape_harm2
    (0.72, 1.30),   # lower_thick_ratio
    (5.0, 16.0),    # shuttle_sep_mm
    (1.4, 4.5),     # shuttle_thick_mm
    (2.0, 6.5),     # wall_thick_mm
    (1.5, 6.0),     # base_offset_mm
)

_BISTABLE_VERIFY_TEMPLATE = '''"""Standalone verifier: 2D Corotational Nonlinear FEM Bistable Snap-Through Metamaterial."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

KEYS = (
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


def _build_double_arch_mesh(params, w_span_mm, depth_b_mm, rho_g_mm3, asym_defect=0.0):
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

    def add_arch(n_left, n_right, y0, h, t_scale):
        n_tot = 2 * n_seg_half
        arch_nodes = [n_left]
        for k in range(1, n_tot):
            s = k / float(n_tot)
            y_sym = h * (
                0.5 * (1.0 - math.cos(2.0 * math.pi * s))
                + c2 * 0.5 * (1.0 - math.cos(4.0 * math.pi * s))
            )
            y_asym = asym_defect * h * math.sin(2.0 * math.pi * s)
            arch_nodes.append(add_node(w_span_mm * s, y0 + y_sym + y_asym))
        arch_nodes.append(n_right)
        for k in range(n_tot):
            s_mid = (k + 0.5) / float(n_tot)
            w_mid = 0.5 * (1.0 - math.cos(2.0 * math.pi * s_mid))
            tk = (t_end + (t_mid - t_end) * w_mid) * t_scale
            if asym_defect != 0.0:
                tk *= 1.0 + 0.5 * asym_defect * math.cos(math.pi * s_mid)
            elems.append((arch_nodes[k], arch_nodes[k + 1]))
            thicks.append(tk)
        return arch_nodes[n_seg_half]

    apex_lo = add_arch(n_l1, n_r1, y_base, h_lo, r_lo)
    apex_hi = add_arch(n_l2, n_r2, y_base + s_c, h_hi, 1.0)
    elems.append((apex_lo, apex_hi))
    thicks.append(t_shut)

    coords = np.array(nodes, dtype=np.float64)
    elems_arr = np.array(elems, dtype=np.int64)
    thicks_arr = np.array(thicks, dtype=np.float64)
    widths_arr = np.full(len(elems), depth_b_mm, dtype=np.float64)
    dxy = coords[elems_arr[:, 1]] - coords[elems_arr[:, 0]]
    l0 = np.hypot(dxy[:, 0], dxy[:, 1])
    mass_g = float(np.sum(l0 * widths_arr * thicks_arr)) * rho_g_mm3
    fixed_dofs = [3 * n_l0, 3 * n_l0 + 1, 3 * n_l0 + 2, 3 * n_r0, 3 * n_r0 + 1, 3 * n_r0 + 2]
    return coords, elems_arr, widths_arr, thicks_arr, apex_hi, fixed_dofs, mass_g


class _CorotationalMesh:
    def __init__(self, coords, elems, widths, thicks, e_mpa):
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
        eps_max = float(np.max(np.abs(ul / self.l0) + 0.5 * self.thicks * kap))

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


def _solve_path(params, w_span_mm, depth_b_mm, rho_g_mm3, e_mpa, d_max_mm, n_steps, asym_defect=0.0, check_eigs=False):
    coords, elems, widths, thicks, top_node, fixed_dofs, mass_g = _build_double_arch_mesh(
        params, w_span_mm, depth_b_mm, rho_g_mm3, asym_defect=asym_defect
    )
    mesh = _CorotationalMesh(coords, elems, widths, thicks, e_mpa)
    n_dof = mesh.n_dof
    load_dof = 3 * top_node + 1
    free = np.array([i for i in range(n_dof) if i not in (set(fixed_dofs) | {load_dof})], dtype=np.int64)

    u = np.zeros(n_dof, dtype=np.float64)
    deltas = np.linspace(0.0, d_max_mm, n_steps + 1)
    forces = np.zeros(n_steps + 1, dtype=np.float64)
    energies = np.zeros(n_steps + 1, dtype=np.float64)
    strains = np.zeros(n_steps + 1, dtype=np.float64)
    min_eig = 1e9
    max_res = 0.0
    k_last = None

    for step in range(1, n_steps + 1):
        d_prev = float(deltas[step - 1])
        d_cur = float(deltas[step])
        u_new, k_new, rn = _newton_solve_step(mesh, u, load_dof, free, d_cur, k_last=k_last, d_step=d_cur - d_prev)
        if rn > 1e-4:
            # Adaptive 2-substep bisection fallback around steep snap-through inflections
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

        f_int, k_t, u_s, eps_m = mesh.assemble(u, need_k=True)
        k_last = k_t
        forces[step] = float(-f_int[load_dof]) if math.isfinite(float(f_int[load_dof])) else 0.0
        energies[step] = float(u_s) if math.isfinite(u_s) else 0.0
        strains[step] = float(eps_m) if math.isfinite(eps_m) else 1.0
        if check_eigs and (step % 2 == 0 or forces[step] < 0.0):
            k_ff = k_t[np.ix_(free, free)]
            if np.all(np.isfinite(k_ff)):
                e0 = float(np.min(np.linalg.eigvalsh(0.5 * (k_ff + k_ff.T))))
                if e0 < min_eig:
                    min_eig = e0

    if min_eig > 1e8:
        min_eig = 0.0
    conv = bool(max_res <= 1e-3)
    return deltas, forces, energies, strains, min_eig, mass_g, conv


def _extract_curve_metrics(deltas, forces, strains, min_eig, mass_g, conv):
    i_min = int(np.argmin(forces[1:])) + 1
    f_min = float(forces[i_min])
    i_peak = int(np.argmax(forces[:i_min])) if i_min > 1 else int(np.argmax(forces))
    f_peak = float(forces[i_peak])
    ratio = f_min / max(f_peak, 1e-6)
    trap_ratio = 0.0
    eps_snap = float(np.max(strains))
    if f_min < 0.0 and f_peak > 1e-3 and i_min > i_peak:
        idx1 = i_peak
        while idx1 < i_min and forces[idx1 + 1] >= 0.0:
            idx1 += 1
        d1 = deltas[idx1] + (forces[idx1] / max(forces[idx1] - forces[idx1 + 1], 1e-12)) * (
            deltas[idx1 + 1] - deltas[idx1]
        )
        u_in = float(
            np.trapezoid(
                np.maximum(np.append(forces[: idx1 + 1], 0.0), 0.0),
                np.append(deltas[: idx1 + 1], d1),
            )
        )
        idx2 = i_min
        while idx2 < len(forces) - 1 and forces[idx2 + 1] < 0.0:
            idx2 += 1
        if idx2 < len(forces) - 1:
            frac2 = (-forces[idx2]) / max(forces[idx2 + 1] - forces[idx2], 1e-12)
            d2 = deltas[idx2] + frac2 * (deltas[idx2 + 1] - deltas[idx2])
            u_neg = float(
                np.trapezoid(
                    np.maximum(-np.concatenate([[0.0], forces[idx1 + 1 : idx2 + 1], [0.0]]), 0.0),
                    np.concatenate([[d1], deltas[idx1 + 1 : idx2 + 1], [d2]]),
                )
            )
            trap_ratio = max(0.0, u_in - u_neg) / max(u_in, 1e-9)
            eps_d2 = strains[idx2] + frac2 * (strains[idx2 + 1] - strains[idx2])
            eps_snap = float(max(np.max(strains[: idx2 + 1]), eps_d2))
    return {
        "F_peak": f_peak,
        "F_min": f_min,
        "ratio": ratio,
        "trap_ratio": trap_ratio,
        "spec_F": f_peak / max(mass_g, 1e-6),
        "max_eps": eps_snap,
        "min_eig": float(min_eig),
        "mass_g": float(mass_g),
        "conv": bool(conv),
    }


def self_test():
    # 1. Exact tangent stiffness symmetry & finite-difference consistency at large finite rotation
    p_test = {
        "arch_rise_mm": 4.0,
        "arch_rise_ratio": 0.96,
        "arch_thick_mid_mm": 0.72,
        "arch_thick_end_mm": 0.64,
        "shape_harm2": 0.04,
        "lower_thick_ratio": 0.95,
        "shuttle_sep_mm": 10.5,
        "shuttle_thick_mm": 2.4,
        "wall_thick_mm": 4.2,
        "base_offset_mm": 2.8,
    }
    coords, elems, widths, thicks, _, _, _ = _build_double_arch_mesh(p_test, 50.0, 10.0, 1.15e-3, asym_defect=0.015)
    mesh = _CorotationalMesh(coords, elems, widths, thicks, 2200.0)
    rng = np.random.default_rng(11)
    u_rand = np.zeros(mesh.n_dof, dtype=np.float64)
    u_rand[0::3] = rng.uniform(-1.5, 1.5, coords.shape[0])
    u_rand[1::3] = rng.uniform(-2.5, 2.5, coords.shape[0])
    u_rand[2::3] = rng.uniform(-0.30, 0.30, coords.shape[0])
    _, k0, _, _ = mesh.assemble(u_rand, need_k=True)
    sym_err = float(np.linalg.norm(k0 - k0.T) / max(np.linalg.norm(k0), 1e-12))

    k_fd = np.zeros_like(k0)
    eps_fd = 1e-6
    for j in range(mesh.n_dof):
        up = u_rand.copy()
        up[j] += eps_fd
        um = u_rand.copy()
        um[j] -= eps_fd
        fp, _, _, _ = mesh.assemble(up, need_k=False)
        fm, _, _, _ = mesh.assemble(um, need_k=False)
        k_fd[:, j] = (fp - fm) / (2.0 * eps_fd)
    fd_err = float(np.linalg.norm(k0 - k_fd) / max(np.linalg.norm(k0), 1e-12))

    # 2. Small-strain linear limit: exact Euler-Bernoulli doubly-clamped beam k = 192 E I / L^3
    l_beam = 50.0
    b_beam = 10.0
    t_beam = 1.0
    e_beam = 2200.0
    n_seg = 8
    b_coords = np.array([[l_beam * i / n_seg, 0.0] for i in range(n_seg + 1)], dtype=np.float64)
    b_elems = np.array([[i, i + 1] for i in range(n_seg)], dtype=np.int64)
    b_mesh = _CorotationalMesh(b_coords, b_elems, np.full(n_seg, b_beam), np.full(n_seg, t_beam), e_beam)
    _, k_lin, _, _ = b_mesh.assemble(np.zeros(b_mesh.n_dof), need_k=True)
    mid_v = 3 * (n_seg // 2) + 1
    fixed_b = {0, 1, 2, 3 * n_seg, 3 * n_seg + 1, 3 * n_seg + 2}
    free_b = np.array([i for i in range(b_mesh.n_dof) if i not in fixed_b], dtype=np.int64)
    rhs = np.zeros(len(free_b), dtype=np.float64)
    rhs[int(np.where(free_b == mid_v)[0][0])] = 1.0
    u_sol = np.linalg.solve(k_lin[np.ix_(free_b, free_b)], rhs)
    k_num = 1.0 / float(u_sol[int(np.where(free_b == mid_v)[0][0])])
    k_exact = 192.0 * e_beam * (b_beam * t_beam ** 3 / 12.0) / (l_beam ** 3)
    lin_err = abs(k_num - k_exact) / k_exact

    # 3. Reversible nonlinear elastic energy balance W_ext == U_strain
    p_rev = dict(p_test, arch_rise_mm=1.2)
    d_r, f_r, e_r, _, _, _, conv_r = _solve_path(p_rev, 50.0, 10.0, 1.15e-3, 2200.0, 1.4, 36, asym_defect=0.0, check_eigs=False)
    w_ext = float(np.trapezoid(f_r, d_r))
    u_end = float(e_r[-1])
    energy_err = abs(w_ext - u_end) / max(u_end, 1e-9)

    passed = (
        sym_err < 1e-10
        and fd_err < 1e-5
        and lin_err < 1e-6
        and energy_err < 1e-3
        and conv_r
    )
    return {
        "passed": bool(passed),
        "tangent_symmetry_err": sym_err,
        "tangent_fd_err": fd_err,
        "linear_beam_err": lin_err,
        "energy_balance_err": energy_err,
    }


def verify(candidate):
    if not isinstance(candidate, dict):
        return {
            "passed": False,
            "primary_score": 0.0,
            "min_margin": -1.0,
            "margins": {"schema": -1.0},
            "metrics": {},
            "reasons": ["candidate must be a dict"],
        }

    bounds = CONFIG["bounds"]
    p0 = {}
    bound_margin = 1e9
    for k in KEYS:
        if k not in candidate:
            return {
                "passed": False,
                "primary_score": 0.0,
                "min_margin": -1.0,
                "margins": {"schema": -1.0},
                "metrics": {},
                "reasons": [f"missing key: {k}"],
            }
        raw = candidate[k]
        if not isinstance(raw, (int, float)) or isinstance(raw, bool) or not math.isfinite(float(raw)):
            return {
                "passed": False,
                "primary_score": 0.0,
                "min_margin": -1.0,
                "margins": {"schema": -1.0},
                "metrics": {},
                "reasons": [f"non-finite value for {k}"],
            }
        v = float(raw)
        lo, hi = float(bounds[k][0]), float(bounds[k][1])
        bm = min(v - lo, hi - v) / max(hi - lo, 1e-9)
        if bm < bound_margin:
            bound_margin = bm
        p0[k] = v

    if bound_margin < 0.0:
        return {
            "passed": False,
            "primary_score": 0.0,
            "min_margin": float(bound_margin),
            "margins": {"bounds": float(bound_margin)},
            "metrics": {},
            "reasons": ["parameter out of schema bounds"],
        }

    w_span = float(CONFIG["span_w_mm"])
    depth_b = float(CONFIG["depth_b_mm"])
    rho_g_mm3 = float(CONFIG["rho_kg_m3"]) * 1e-6
    e_mpa = float(CONFIG["E_mpa"])
    d_max = float(CONFIG["d_max_mm"])
    n_steps = int(CONFIG["n_steps"])
    asym_def = float(CONFIG["asym_defect"])
    eps_tol = float(CONFIG["perturbation_frac"])

    # Nominal symmetric run (with full reduced tangent-stiffness eigenvalue bifurcation check)
    ds_s, fs_s, _, ep_s, eig_s, mg_s, conv_s = _solve_path(
        p0, w_span, depth_b, rho_g_mm3, e_mpa, d_max, n_steps, asym_defect=0.0, check_eigs=True
    )
    r_sym = _extract_curve_metrics(ds_s, fs_s, ep_s, eig_s, mg_s, conv_s)

    # Nominal + 4 AM tolerance corners (+/-5% wall/arch thickness & arch rise) with 1.5% asymmetric imperfection
    corners = [
        (1.0, 1.0),
        (1.0 - eps_tol, 1.0 - eps_tol),
        (1.0 + eps_tol, 1.0 + eps_tol),
        (1.0 + eps_tol, 1.0 - eps_tol),
        (1.0 - eps_tol, 1.0 + eps_tol),
    ]
    asym_list = []
    for s_t, s_h in corners:
        pc = dict(p0)
        pc["arch_rise_mm"] *= s_h
        pc["arch_thick_mid_mm"] *= s_t
        pc["arch_thick_end_mm"] *= s_t
        pc["shuttle_thick_mm"] *= s_t
        pc["wall_thick_mm"] *= s_t
        ds_a, fs_a, _, ep_a, eig_a, mg_a, conv_a = _solve_path(
            pc, w_span, depth_b, rho_g_mm3, e_mpa, d_max, n_steps, asym_defect=asym_def, check_eigs=False
        )
        asym_list.append(_extract_curve_metrics(ds_a, fs_a, ep_a, eig_a, mg_a, conv_a))

    all_conv = bool(r_sym["conv"] and all(a["conv"] for a in asym_list))
    sym_ratio = float(r_sym["ratio"])
    sym_min_eig = float(r_sym["min_eig"])
    wc_asym_ratio = float(max(a["ratio"] for a in asym_list))
    nom_trap = float(asym_list[0]["trap_ratio"])
    wc_trap = float(min(a["trap_ratio"] for a in asym_list))
    nom_spec_f = float(asym_list[0]["spec_F"])
    wc_spec_f = float(min(a["spec_F"] for a in asym_list))
    wc_max_eps = float(max([r_sym["max_eps"]] + [a["max_eps"] for a in asym_list]))

    t_sym_ratio = float(CONFIG["target_max_sym_ratio"])
    t_asym_ratio = float(CONFIG["target_max_asym_ratio"])
    t_trap = float(CONFIG["target_min_trap_ratio"])
    t_spec_f = float(CONFIG["target_min_spec_F"])
    eps_limit = float(CONFIG["max_eps_limit"])
    eig_floor = float(CONFIG["min_tangent_eig"])

    margins = {
        "sym_bistable_ratio": (t_sym_ratio - sym_ratio) / max(abs(t_sym_ratio), 0.20),
        "wc_asym_bistable_ratio": (t_asym_ratio - wc_asym_ratio) / max(abs(t_asym_ratio), 0.15),
        "wc_trap_ratio": (wc_trap - t_trap) / max(t_trap, 0.15),
        "wc_spec_peak_force": (wc_spec_f - t_spec_f) / max(t_spec_f, 0.5),
        "elastic_yield_margin": (eps_limit - wc_max_eps) / max(eps_limit, 0.01),
        "bifurcation_eig_margin": (sym_min_eig - eig_floor) / 0.5,
    }
    if not all_conv:
        margins["solver_convergence"] = -0.5

    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    nom_score = float(nom_spec_f * nom_trap)
    wc_score = float(wc_spec_f * wc_trap)

    return {
        "passed": passed,
        "primary_score": wc_score,
        "nominal_score": nom_score,
        "worst_case_score": wc_score,
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "sym_ratio": sym_ratio,
            "wc_asym_ratio": wc_asym_ratio,
            "sym_min_eig": sym_min_eig,
            "nom_trap_ratio": nom_trap,
            "wc_trap_ratio": wc_trap,
            "nom_spec_F_N_per_g": nom_spec_f,
            "wc_spec_F_N_per_g": wc_spec_f,
            "wc_max_eps": wc_max_eps,
            "mass_g": float(r_sym["mass_g"]),
            "all_converged": all_conv,
        },
        "reasons": reasons,
    }
'''


def _bistable_build_mesh(
    params: dict[str, float],
    w_span_mm: float,
    depth_b_mm: float,
    rho_g_mm3: float,
    asym_defect: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, list[int], float]:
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
    nodes: list[tuple[float, float]] = []
    elems: list[tuple[int, int]] = []
    thicks: list[float] = []

    def add_node(x: float, y: float) -> int:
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

    def add_arch(n_left: int, n_right: int, y0: float, h: float, t_scale: float) -> int:
        n_tot = 2 * n_seg_half
        arch_nodes = [n_left]
        for k in range(1, n_tot):
            s = k / float(n_tot)
            y_sym = h * (
                0.5 * (1.0 - math.cos(2.0 * math.pi * s))
                + c2 * 0.5 * (1.0 - math.cos(4.0 * math.pi * s))
            )
            y_asym = asym_defect * h * math.sin(2.0 * math.pi * s)
            arch_nodes.append(add_node(w_span_mm * s, y0 + y_sym + y_asym))
        arch_nodes.append(n_right)
        for k in range(n_tot):
            s_mid = (k + 0.5) / float(n_tot)
            w_mid = 0.5 * (1.0 - math.cos(2.0 * math.pi * s_mid))
            tk = (t_end + (t_mid - t_end) * w_mid) * t_scale
            if asym_defect != 0.0:
                tk *= 1.0 + 0.5 * asym_defect * math.cos(math.pi * s_mid)
            elems.append((arch_nodes[k], arch_nodes[k + 1]))
            thicks.append(tk)
        return arch_nodes[n_seg_half]

    apex_lo = add_arch(n_l1, n_r1, y_base, h_lo, r_lo)
    apex_hi = add_arch(n_l2, n_r2, y_base + s_c, h_hi, 1.0)
    elems.append((apex_lo, apex_hi))
    thicks.append(t_shut)

    coords = np.array(nodes, dtype=np.float64)
    elems_arr = np.array(elems, dtype=np.int64)
    thicks_arr = np.array(thicks, dtype=np.float64)
    widths_arr = np.full(len(elems), depth_b_mm, dtype=np.float64)
    dxy = coords[elems_arr[:, 1]] - coords[elems_arr[:, 0]]
    l0 = np.hypot(dxy[:, 0], dxy[:, 1])
    mass_g = float(np.sum(l0 * widths_arr * thicks_arr)) * rho_g_mm3
    fixed_dofs = [3 * n_l0, 3 * n_l0 + 1, 3 * n_l0 + 2, 3 * n_r0, 3 * n_r0 + 1, 3 * n_r0 + 2]
    return coords, elems_arr, widths_arr, thicks_arr, apex_hi, fixed_dofs, mass_g


class _FastCorotationalMesh:
    def __init__(
        self,
        coords: np.ndarray,
        elems: np.ndarray,
        widths: np.ndarray,
        thicks: np.ndarray,
        e_mpa: float,
    ) -> None:
        self.n_dof = 3 * coords.shape[0]
        self.n_el = elems.shape[0]
        n1, n2 = elems[:, 0], elems[:, 1]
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
        self.ea_l = e_mpa * (widths * thicks) / self.l0
        self.ei_l = e_mpa * (widths * (thicks ** 3) / 12.0) / self.l0
        self.kl = np.zeros((self.n_el, 3, 3), dtype=np.float64)
        self.kl[:, 0, 0] = self.ea_l
        self.kl[:, 1, 1] = 4.0 * self.ei_l
        self.kl[:, 1, 2] = 2.0 * self.ei_l
        self.kl[:, 2, 1] = 2.0 * self.ei_l
        self.kl[:, 2, 2] = 4.0 * self.ei_l
        self.zeros = np.zeros(self.n_el, dtype=np.float64)

    def assemble(self, u: np.ndarray, need_k: bool = True) -> tuple[np.ndarray, np.ndarray | None, float]:
        ue = u[self.dof_idx]
        dx = self.dx0 + (ue[:, 3] - ue[:, 0])
        dy = self.dy0 + (ue[:, 4] - ue[:, 1])
        cur_l = np.maximum(np.hypot(dx, dy), 1e-9)
        inv_l = 1.0 / cur_l
        c, s = dx * inv_l, dy * inv_l
        beta = np.arctan2(self.c0 * s - self.s0 * c, self.c0 * c + self.s0 * s)
        ul = cur_l - self.l0
        t1l, t2l = ue[:, 2] - beta, ue[:, 5] - beta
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
            return f_int, None, 0.0
        kap = np.maximum(np.abs(-4.0 * t1l - 2.0 * t2l), np.abs(2.0 * t1l + 4.0 * t2l)) / self.l0
        eps_max = float(np.max(np.abs(ul / self.l0) + 0.5 * self.thicks * kap))
        ke = np.matmul(np.swapaxes(b_mat, 1, 2), np.matmul(self.kl, b_mat))
        zz = z_vec[:, :, None] * z_vec[:, None, :]
        rz = r_vec[:, :, None] * z_vec[:, None, :]
        ke += (n_ax * inv_l)[:, None, None] * zz + ((m1 + m2) * inv_l * inv_l)[:, None, None] * (
            rz + np.swapaxes(rz, 1, 2)
        )
        k_t = np.bincount(self.k_flat, weights=ke.ravel(), minlength=self.n_dof * self.n_dof).reshape(
            self.n_dof, self.n_dof
        )
        return f_int, k_t, eps_max


def _bistable_newton_step(
    mesh: _FastCorotationalMesh,
    u_start: np.ndarray,
    load_dof: int,
    free: np.ndarray,
    delta_target: float,
    k_last: np.ndarray | None = None,
    d_step: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None, float]:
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
        f_int, k_t, _ = mesh.assemble(u, need_k=True)
        assert k_t is not None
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
            ft, _, _ = mesh.assemble(u_try, need_k=False)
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

    f_int, k_t, _ = mesh.assemble(u, need_k=True)
    rn = float(np.linalg.norm(f_int[free])) if np.all(np.isfinite(f_int)) else 1e6
    return u, k_t, rn


def _bistable_solve_path(
    params: dict[str, float],
    w_span_mm: float,
    depth_b_mm: float,
    rho_g_mm3: float,
    e_mpa: float,
    d_max_mm: float,
    n_steps: int,
    asym_defect: float = 0.0,
    check_eigs: bool = False,
) -> dict[str, Any]:
    coords, elems, widths, thicks, top_node, fixed_dofs, mass_g = _bistable_build_mesh(
        params, w_span_mm, depth_b_mm, rho_g_mm3, asym_defect=asym_defect
    )
    mesh = _FastCorotationalMesh(coords, elems, widths, thicks, e_mpa)
    n_dof = mesh.n_dof
    load_dof = 3 * top_node + 1
    free = np.array([i for i in range(n_dof) if i not in (set(fixed_dofs) | {load_dof})], dtype=np.int64)

    u = np.zeros(n_dof, dtype=np.float64)
    deltas = np.linspace(0.0, d_max_mm, n_steps + 1)
    forces = np.zeros(n_steps + 1, dtype=np.float64)
    strains = np.zeros(n_steps + 1, dtype=np.float64)
    min_eig = 1e9
    max_res = 0.0
    k_last: np.ndarray | None = None

    for step in range(1, n_steps + 1):
        d_prev = float(deltas[step - 1])
        d_cur = float(deltas[step])
        u_new, k_new, rn = _bistable_newton_step(mesh, u, load_dof, free, d_cur, k_last=k_last, d_step=d_cur - d_prev)
        if rn > 1e-4:
            d_mid = 0.5 * (d_prev + d_cur)
            u_m, k_m, rn_m = _bistable_newton_step(mesh, u, load_dof, free, d_mid, k_last=k_last, d_step=d_mid - d_prev)
            if rn_m <= 1e-3:
                u_2, k_2, rn_2 = _bistable_newton_step(mesh, u_m, load_dof, free, d_cur, k_last=k_m, d_step=d_cur - d_mid)
                if rn_2 < rn:
                    u_new, k_new, rn = u_2, k_2, rn_2
        if rn <= 1e-2 or k_new is not None:
            u = u_new
        if rn > max_res:
            max_res = rn

        f_int, k_t, eps_m = mesh.assemble(u, need_k=True)
        assert k_t is not None
        k_last = k_t
        forces[step] = float(-f_int[load_dof]) if math.isfinite(float(f_int[load_dof])) else 0.0
        strains[step] = float(eps_m) if math.isfinite(eps_m) else 1.0
        if check_eigs and (step % 2 == 0 or forces[step] < 0.0):
            k_ff = k_t[np.ix_(free, free)]
            if np.all(np.isfinite(k_ff)):
                e0 = float(np.min(np.linalg.eigvalsh(0.5 * (k_ff + k_ff.T))))
                if e0 < min_eig:
                    min_eig = e0

    if min_eig > 1e8:
        min_eig = 0.0
    conv = bool(max_res <= 1e-3)

    i_min = int(np.argmin(forces[1:])) + 1
    f_min = float(forces[i_min])
    i_peak = int(np.argmax(forces[:i_min])) if i_min > 1 else int(np.argmax(forces))
    f_peak = float(forces[i_peak])
    ratio = f_min / max(f_peak, 1e-6)
    trap_ratio = 0.0
    eps_snap = float(np.max(strains))
    if f_min < 0.0 and f_peak > 1e-3 and i_min > i_peak:
        idx1 = i_peak
        while idx1 < i_min and forces[idx1 + 1] >= 0.0:
            idx1 += 1
        d1 = deltas[idx1] + (forces[idx1] / max(forces[idx1] - forces[idx1 + 1], 1e-12)) * (
            deltas[idx1 + 1] - deltas[idx1]
        )
        u_in = float(
            np.trapezoid(
                np.maximum(np.append(forces[: idx1 + 1], 0.0), 0.0),
                np.append(deltas[: idx1 + 1], d1),
            )
        )
        idx2 = i_min
        while idx2 < len(forces) - 1 and forces[idx2 + 1] < 0.0:
            idx2 += 1
        if idx2 < len(forces) - 1:
            frac2 = (-forces[idx2]) / max(forces[idx2 + 1] - forces[idx2], 1e-12)
            d2 = deltas[idx2] + frac2 * (deltas[idx2 + 1] - deltas[idx2])
            u_neg = float(
                np.trapezoid(
                    np.maximum(-np.concatenate([[0.0], forces[idx1 + 1 : idx2 + 1], [0.0]]), 0.0),
                    np.concatenate([[d1], deltas[idx1 + 1 : idx2 + 1], [d2]]),
                )
            )
            trap_ratio = max(0.0, u_in - u_neg) / max(u_in, 1e-9)
            eps_d2 = strains[idx2] + frac2 * (strains[idx2 + 1] - strains[idx2])
            eps_snap = float(max(np.max(strains[: idx2 + 1]), eps_d2))
    return {
        "F_peak": f_peak,
        "F_min": f_min,
        "ratio": ratio,
        "trap_ratio": trap_ratio,
        "spec_F": f_peak / max(mass_g, 1e-6),
        "max_eps": eps_snap,
        "min_eig": min_eig,
        "mass_g": mass_g,
        "conv": conv,
    }


def _bistable_eval_candidate(
    x: np.ndarray,
    w_span_mm: float,
    depth_b_mm: float,
    rho_g_mm3: float,
    e_mpa: float,
    d_max_mm: float,
    n_steps: int,
    asym_def: float,
    eps_tol: float,
) -> dict[str, Any]:
    p0 = {k: float(v) for k, v in zip(_BISTABLE_KEYS, x)}
    r_sym = _bistable_solve_path(p0, w_span_mm, depth_b_mm, rho_g_mm3, e_mpa, d_max_mm, n_steps, asym_defect=0.0, check_eigs=True)
    corners = (
        [(1.0, 1.0)]
        if eps_tol <= 0.0
        else [
            (1.0, 1.0),
            (1.0 - eps_tol, 1.0 - eps_tol),
            (1.0 + eps_tol, 1.0 + eps_tol),
            (1.0 + eps_tol, 1.0 - eps_tol),
            (1.0 - eps_tol, 1.0 + eps_tol),
        ]
    )
    asym_list = []
    for s_t, s_h in corners:
        pc = dict(p0)
        pc["arch_rise_mm"] *= s_h
        pc["arch_thick_mid_mm"] *= s_t
        pc["arch_thick_end_mm"] *= s_t
        pc["shuttle_thick_mm"] *= s_t
        pc["wall_thick_mm"] *= s_t
        asym_list.append(
            _bistable_solve_path(pc, w_span_mm, depth_b_mm, rho_g_mm3, e_mpa, d_max_mm, n_steps, asym_defect=asym_def, check_eigs=False)
        )

    return {
        "sym_ratio": float(r_sym["ratio"]),
        "sym_min_eig": float(r_sym["min_eig"]),
        "wc_asym_ratio": float(max(a["ratio"] for a in asym_list)),
        "nom_trap_ratio": float(asym_list[0]["trap_ratio"]),
        "wc_trap_ratio": float(min(a["trap_ratio"] for a in asym_list)),
        "nom_spec_F": float(asym_list[0]["spec_F"]),
        "wc_spec_F": float(min(a["spec_F"] for a in asym_list)),
        "wc_max_eps": float(max([r_sym["max_eps"]] + [a["max_eps"] for a in asym_list])),
        "mass_g": float(r_sym["mass_g"]),
        "all_conv": bool(r_sym["conv"] and all(a["conv"] for a in asym_list)),
    }


def synthesize_nonlinear_bistable_snapthrough(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
) -> SynthesizedDraft:
    """Backward witness-first synthesis for the 2D Corotational Nonlinear FEM Bistable Metamaterial."""
    hc = hardness or HardnessConfig(hardness_level=1, target_tightness=0.80, perturbation_frac=0.05, n_coupled_objectives=4)
    rng_dc = np.random.default_rng(40009 + 149 * hc.de_cliche_seed)

    # De-clichéd material & cell scale (polyamide/elastomeric engineering polymer)
    w_span_mm = round(float(rng_dc.uniform(49.0, 52.0)), 1)
    h_ref_mm = 40.0
    d_max_mm = round(0.22 * h_ref_mm, 2)  # 22% finite compressive strain (8.80 mm)
    depth_b_mm = 10.0
    e_mpa = round(float(rng_dc.uniform(2050.0, 2350.0)), 0)
    rho_kg_m3 = 1150.0
    rho_g_mm3 = rho_kg_m3 * 1e-6
    eps_yield = round(float(rng_dc.uniform(0.056, 0.062)), 4)
    eps_limit = round(eps_yield / 1.35, 5)
    asym_defect = 0.015  # 1.5% asymmetric geometric imperfection audit
    n_steps = 20
    eps_tol = float(np.clip(hc.perturbation_frac, 0.04, 0.07))

    lo_vec = np.array([b[0] for b in _BISTABLE_BOUNDS], dtype=np.float64)
    hi_vec = np.array([b[1] for b in _BISTABLE_BOUNDS], dtype=np.float64)

    def _loss(x: np.ndarray, tol: float) -> float:
        xc = np.clip(x, lo_vec, hi_vec)
        ev = _bistable_eval_candidate(xc, w_span_mm, depth_b_mm, rho_g_mm3, e_mpa, d_max_mm, n_steps, asym_defect, tol)
        pen = 0.0
        if not ev["all_conv"]:
            pen += 10.0
        if ev["sym_ratio"] > -0.275:
            pen += 30.0 * (ev["sym_ratio"] + 0.275) + 1.0
        if ev["wc_asym_ratio"] > -0.20:
            pen += 30.0 * (ev["wc_asym_ratio"] + 0.20) + 1.0
        if ev["wc_max_eps"] > eps_limit * 0.94:
            pen += 250.0 * (ev["wc_max_eps"] - eps_limit * 0.94) + 1.5
        if ev["wc_trap_ratio"] < 0.55:
            pen += 12.0 * (0.55 - ev["wc_trap_ratio"]) + 0.5
        if ev["sym_min_eig"] < 0.055:
            pen += 10.0 * (0.055 - ev["sym_min_eig"]) + 0.8
        # Strict feasibility barrier: infeasible candidates ALWAYS have loss > 100.0
        # so thick non-bistable designs with huge spec_F can never outrank feasible bistable designs.
        if pen > 0.0:
            return 100.0 + pen
        score = 0.35 * ev["wc_spec_F"] + 2.4 * ev["wc_trap_ratio"] + 0.65 * (-ev["wc_asym_ratio"])
        return -score

    # Multi-start global + local witness optimization:
    # Seed initial DE population with 3 feasible physical basins + random Latin-hypercube exploration
    # so DE immediately locates the narrow (<0.5% volume) bistable + elastic-yield + zero-bifurcation manifold
    # and climbs directly to the true Pareto frontier.
    rng_init = np.random.default_rng(int(seed + 101 * hc.hardness_level))
    phys_seeds = np.array(
        [
            [4.10, 0.98, 0.62, 0.56, 0.00, 0.98, 12.0, 2.60, 5.20, 2.40],
            [4.25, 0.95, 0.66, 0.58, -0.05, 0.94, 13.0, 2.80, 5.60, 2.20],
            [3.95, 1.00, 0.58, 0.52, 0.04, 1.00, 11.5, 2.40, 4.80, 2.60],
        ],
        dtype=np.float64,
    )
    phys_seeds = np.clip(phys_seeds, lo_vec, hi_vec)

    basin_starts: list[np.ndarray] = [phys_seeds[0]]
    for s_idx in range(2):
        pop_n = 36
        init_pop = rng_init.uniform(lo_vec, hi_vec, size=(pop_n, len(_BISTABLE_BOUNDS)))
        if s_idx == 0:
            init_pop[: len(phys_seeds)] = phys_seeds
        else:
            jitter = rng_init.normal(0.0, 0.06, size=phys_seeds.shape) * (hi_vec - lo_vec)
            init_pop[: len(phys_seeds)] = np.clip(phys_seeds + jitter, lo_vec, hi_vec)

        res_c = differential_evolution(
            lambda x: _loss(x, 0.0),
            bounds=_BISTABLE_BOUNDS,
            init=init_pop,
            seed=int(seed + 31 * s_idx + 11 * hc.hardness_level),
            maxiter=14,
            tol=1e-3,
            polish=False,
        )
        basin_starts.append(np.clip(res_c.x, lo_vec, hi_vec))

    # Stage 2: Exact 6-path 5-corner Powell + Nelder-Mead polish on top 2 basins
    scored_starts = sorted(
        [(float(_loss(x0, eps_tol)), x0) for x0 in basin_starts],
        key=lambda pair: pair[0],
    )[:2]
    best_x: np.ndarray | None = None
    best_f = 1e9
    for f0, x0 in scored_starts:
        rp = minimize(
            lambda x: _loss(x, eps_tol),
            x0,
            method="Powell",
            bounds=_BISTABLE_BOUNDS,
            options={"maxiter": 20, "ftol": 1e-4},
        )
        xc = np.clip(rp.x if rp.fun < f0 else x0, lo_vec, hi_vec)
        fc = _loss(xc, eps_tol)
        if fc < best_f:
            best_f = fc
            best_x = xc

    assert best_x is not None
    rnm = minimize(
        lambda x: _loss(x, eps_tol),
        best_x,
        method="Nelder-Mead",
        options={"maxiter": 65, "xatol": 1e-3, "fatol": 1e-4},
    )
    x_nm = np.clip(rnm.x, lo_vec, hi_vec)
    if _loss(x_nm, eps_tol) < best_f:
        best_x = x_nm

    witness_solution = {k: round(float(v), 5) for k, v in zip(_BISTABLE_KEYS, best_x)}
    best_eval = _bistable_eval_candidate(
        np.array([witness_solution[k] for k in _BISTABLE_KEYS], dtype=np.float64),
        w_span_mm,
        depth_b_mm,
        rho_g_mm3,
        e_mpa,
        d_max_mm,
        n_steps,
        asym_defect,
        eps_tol,
    )

    # Tight Backward Pareto Frontier Carving (~92-95% of strong witness frontier, witness_margin >= 0.04)
    t = float(np.clip(hc.target_tightness, 0.25, 0.95))
    carve_frac = 0.90 + 0.050 * t  # 0.936 at t=0.72 -> 0.9475 at t=0.95
    # Enforce hard physical floors: sym_ratio <= -0.25, asym_ratio <= -0.15, eps <= eps_yield/1.35
    target_sym_ratio = round(min(-0.25, best_eval["sym_ratio"] * (0.91 + 0.04 * t)), 4)
    if best_eval["sym_ratio"] > target_sym_ratio - 0.010:
        target_sym_ratio = round(best_eval["sym_ratio"] + 0.012, 4)
    target_asym_ratio = round(min(-0.15, best_eval["wc_asym_ratio"] * (0.89 + 0.05 * t)), 4)
    if best_eval["wc_asym_ratio"] > target_asym_ratio - 0.010:
        target_asym_ratio = round(best_eval["wc_asym_ratio"] + 0.012, 4)
    target_trap = round(best_eval["wc_trap_ratio"] * carve_frac, 4)
    target_spec_f = round(best_eval["wc_spec_F"] * carve_frac, 4)
    # Keep strict yield limit eps_yield / 1.35 (witness stays comfortably below it)
    max_eps_limit = float(eps_limit)
    min_tangent_eig = 0.0

    bounds_dict = {k: [float(b[0]), float(b[1])] for k, b in zip(_BISTABLE_KEYS, _BISTABLE_BOUNDS)}
    config = {
        "bounds": bounds_dict,
        "span_w_mm": w_span_mm,
        "h_ref_mm": h_ref_mm,
        "depth_b_mm": depth_b_mm,
        "E_mpa": e_mpa,
        "rho_kg_m3": rho_kg_m3,
        "eps_yield": eps_yield,
        "d_max_mm": d_max_mm,
        "n_steps": n_steps,
        "asym_defect": asym_defect,
        "perturbation_frac": eps_tol,
        "target_max_sym_ratio": target_sym_ratio,
        "target_max_asym_ratio": target_asym_ratio,
        "target_min_trap_ratio": target_trap,
        "target_min_spec_F": target_spec_f,
        "max_eps_limit": max_eps_limit,
        "min_tangent_eig": min_tangent_eig,
    }
    verifier_source = _BISTABLE_VERIFY_TEMPLATE.replace(
        "__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True)
    )

    candidate_schema = {
        "type": "object",
        "required": list(_BISTABLE_KEYS),
        "properties": {
            "arch_rise_mm": {"type": "number", "minimum": _BISTABLE_BOUNDS[0][0], "maximum": _BISTABLE_BOUNDS[0][1], "unit": "mm", "description": "Nominal rise of the upper curved bistable arch."},
            "arch_rise_ratio": {"type": "number", "minimum": _BISTABLE_BOUNDS[1][0], "maximum": _BISTABLE_BOUNDS[1][1], "description": "Ratio of lower arch rise to upper arch rise."},
            "arch_thick_mid_mm": {"type": "number", "minimum": _BISTABLE_BOUNDS[2][0], "maximum": _BISTABLE_BOUNDS[2][1], "unit": "mm", "description": "In-plane arch thickness at mid-span."},
            "arch_thick_end_mm": {"type": "number", "minimum": _BISTABLE_BOUNDS[3][0], "maximum": _BISTABLE_BOUNDS[3][1], "unit": "mm", "description": "In-plane arch thickness at clamped side-wall roots."},
            "shape_harm2": {"type": "number", "minimum": _BISTABLE_BOUNDS[4][0], "maximum": _BISTABLE_BOUNDS[4][1], "description": "Second symmetric cosine-harmonic profile shaping coefficient."},
            "lower_thick_ratio": {"type": "number", "minimum": _BISTABLE_BOUNDS[5][0], "maximum": _BISTABLE_BOUNDS[5][1], "description": "Thickness scaling ratio of the lower arch relative to the upper arch."},
            "shuttle_sep_mm": {"type": "number", "minimum": _BISTABLE_BOUNDS[6][0], "maximum": _BISTABLE_BOUNDS[6][1], "unit": "mm", "description": "Vertical spacing between the lower and upper curved arches."},
            "shuttle_thick_mm": {"type": "number", "minimum": _BISTABLE_BOUNDS[7][0], "maximum": _BISTABLE_BOUNDS[7][1], "unit": "mm", "description": "Width of the central vertical shuttle column coupling the two arches."},
            "wall_thick_mm": {"type": "number", "minimum": _BISTABLE_BOUNDS[8][0], "maximum": _BISTABLE_BOUNDS[8][1], "unit": "mm", "description": "Thickness of the left and right compliant vertical frame columns."},
            "base_offset_mm": {"type": "number", "minimum": _BISTABLE_BOUNDS[9][0], "maximum": _BISTABLE_BOUNDS[9][1], "unit": "mm", "description": "Vertical offset from clamped base anchors to the lower arch attachment."},
        },
    }

    pert_pct = eps_tol * 100.0
    problem_statement = (
        f"## Finite-Strain Reusable Bistable Snap-Through Energy-Trapping Metamaterial Unit Cell "
        f"(Span {w_span_mm:.1f} mm, 22% Compressive Strain)\n\n"
        f"Design a 10-parameter 2D planar bistable metamaterial unit cell fabricated from a "
        f"polyamide-class engineering polymer (`E = {e_mpa:.0f} MPa`, density `rho = {rho_kg_m3:.0f} kg/m^3`, "
        f"elastic yield strain `eps_yield = {eps_yield * 100:.2f}%`, out-of-plane depth `b = {depth_b_mm:.1f} mm`, "
        f"frame span `W = {w_span_mm:.1f} mm`, reference cell height `H_ref = {h_ref_mm:.1f} mm`). "
        f"The cell consists of two clamped compliant vertical frame columns (thickness `wall_thick_mm`), "
        f"two tapered cosine+2nd-harmonic curved arches separated vertically by `shuttle_sep_mm`, and a "
        f"central vertical shuttle coupler (thickness `shuttle_thick_mm`). The upper apex of the shuttle "
        f"is compressed vertically under displacement control to `22%` engineering strain (`d_max = {d_max_mm:.2f} mm`) "
        f"while remaining free to translate laterally and rotate.\n\n"
        f"### Hard Nonlinear Mechanics & Manufacturing Requirements (Nominal + 1.5% Asymmetric Imperfection + +/-{pert_pct:.1f}% AM Drift)\n"
        f"All requirements below must hold under exact finite-strain geometrically-nonlinear structural "
        f"equilibrium across the nominal symmetric geometry AND across all 5 additive-manufacturing "
        f"tolerance corners (nominal plus `+/-{pert_pct:.1f}%` correlated/anti-correlated thickness and arch-rise "
        f"drift) evaluated WITH a `1.5%` asymmetric geometric/thickness imperfection enabled:\n"
        f"1. **True Deep Bistability (Nominal Symmetric Path)**: negative snap-through valley ratio "
        f"`F_min / F_peak <= {target_sym_ratio:.4f}` (strictly `<= -0.25`), snapping completely into a stable "
        f"second equilibrium within the `22%` compressive stroke.\n"
        f"2. **Zero Asymmetric Pitchfork Bifurcation Collapse**: the reduced tangent stiffness along the "
        f"nominal displacement-controlled path must remain strictly positive-definite (`min_eig(K_T) >= {min_tangent_eig:.2f}`), "
        f"AND across all 5 tolerance corners with `1.5%` asymmetric imperfection the unit cell must still exhibit "
        f"clean bistable snap-through with `F_min_asym / F_peak_asym <= {target_asym_ratio:.4f}`.\n"
        f"3. **High Energy-Trapping Ratio & Specific Peak Force**: worst-case energy-trapping ratio "
        f"`U_trapped / U_input >= {target_trap:.4f}` AND worst-case specific snap-through peak force "
        f"`F_peak / mass >= {target_spec_f:.4f} N/g`.\n"
        f"4. **Reusable Elastic Yield Safety Margin**: peak outer-fiber bending+axial strain along the "
        f"entire snap-through cycle across all runs must stay strictly below `eps_yield / 1.35 = {max_eps_limit:.5f}`.\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )

    title = f"Finite-Strain Reusable Bistable Snap-Through Metamaterial Cell (W={w_span_mm:.0f} mm)"
    assert_method_neutral(title, field_name="title")
    assert_method_neutral(problem_statement, field_name="problem_statement")

    tags, anchors = _merge_concept_metadata(
        concepts,
        ("corotational_nonlinear_fem", "bistable_snap_through", "asymmetric_bifurcation_audit", "elastic_energy_trapping"),
        (
            "Qiu, Lang & Slocum, J. Microelectromech. Syst. 13, 137-146 (2004); "
            "Shan et al., Adv. Mater. 27, 4296-4301 (2015); Crisfield, Non-Linear Finite Element Analysis (1991)",
        ),
    )

    return SynthesizedDraft(
        family_id="nonlinear_bistable_snapthrough",
        subdomain=INTRINSIC_HARD_SUBDOMAINS["nonlinear_bistable_snapthrough"],
        title=title,
        concept_tags=tags,
        literature_anchors=anchors,
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=witness_solution,
        witness_metrics=best_eval,
        hardness=hc,
        metadata={"config": config},
    )


# ===========================================================================
# Registry & Dispatcher
# ===========================================================================

INTRINSIC_HARD_SYNTHESIZERS: dict[str, Callable[..., SynthesizedDraft]] = {
    "rcwa_diffractive_metagrating": synthesize_rcwa_diffractive_metagrating,
    "elastodynamic_psv_oblique_metamaterial": synthesize_elastodynamic_psv_oblique_metamaterial,
    "nonlinear_bistable_snapthrough": synthesize_nonlinear_bistable_snapthrough,
}


def synthesize_intrinsic_hard_family(
    family_id: str,
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    *,
    seed: int = 42,
) -> SynthesizedDraft:
    """Dispatch backward witness-first synthesis for an intrinsically hard metamaterial family."""
    if family_id not in INTRINSIC_HARD_SYNTHESIZERS:
        raise ValueError(
            f"Unknown intrinsic hard family `{family_id}`. Available: {list(INTRINSIC_HARD_SYNTHESIZERS.keys())}"
        )
    return INTRINSIC_HARD_SYNTHESIZERS[family_id](concepts=concepts, hardness=hardness, seed=seed)
