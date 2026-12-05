"""Frontier Engine 2: Ultra-Broadband 4-Regime Photonic-Thermal-RF Metasurface (12 params).

Directly elevates the Human Scientist Golden Seed (`multiband_photonic_emc`) into a compact
12-parameter (6 discrete lab materials + 6 thicknesses), 100% standalone method-neutral
frontier metamaterial design challenge spanning 5 orders of magnitude in wavelength:
  1. Visible Structural Color & Angular Stability (0.40-0.72 um, 0-45 deg TE/TM, CIE Lab DeltaE_ab)
  2. Near-Infrared Solar Rejection (0.78-2.40 um, AM1.5G weighted R_NIR)
  3. Atmospheric-Window LWIR Radiative Cooling (8-13 um, Planck 310 K hemispherical emissivity)
  4. RF/Microwave EMI Shielding (0.5-6.0 GHz, exact Maxwell complex-impedance S-matrix)

High-Fidelity T1 Physics:
  - Fuchs-Sondheimer thickness-dependent electron surface scattering in ultrathin metal films
    (`Ag`, `Al`, `TiN`, `ITO`), coupling film thickness simultaneously to optical Drude damping
    AND RF sheet conductivity (naive bulk-constant models produce severe Surrogate Mirages!).
  - Dispersive Reststrahlen phonon-polariton bands (`SiO2`, `Si3N4`, `Al2O3`, `SiC`).
  - Worst-case +/-5% sputtering thickness drift corners + total thickness & parsimony bounds.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from scipy.optimize import differential_evolution, minimize

from metron.generator.engines.base import (
    HardnessConfig,
    SynthesizedDraft,
)
from metron.generator.schema import (
    TRACK_WHITEBOX_MULTIFIDELITY,
    ConceptPrimitive,
    assert_method_neutral,
)
from metron.packs import load_pack_script

_MAT_LIB = load_pack_script("metamaterials", "materials_lib.py")
export_public_materials_json = _MAT_LIB.export_public_materials_json
render_public_materials_python_literal = _MAT_LIB.render_public_materials_python_literal

_MATERIAL_CATALOG: tuple[str, ...] = (
    "SiO2",
    "TiO2",
    "Si3N4",
    "Al2O3",
    "HfO2",
    "SiC",
    "ITO",
    "Ag",
    "Al",
    "TiN",
)

_VERIFY_TEMPLATE = '''"""Standalone verifier: 4-Regime Photonic-Thermal-RF Metasurface with Fuchs-Sondheimer Physics."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

MATERIALS = (
    "SiO2",
    "TiO2",
    "Si3N4",
    "Al2O3",
    "HfO2",
    "SiC",
    "ITO",
    "Ag",
    "Al",
    "TiN",
)

# Metal bulk parameters: (eps_inf, wp_ev, gamma_ev, sigma_dc_S_m, mfp_nm, p_spec, f_lor, w0_ev, g_lor_ev)
METAL_PARAMS = {
    "Ag":  (3.70, 9.01, 0.025, 6.10e7, 52.0, 0.25, 0.85, 4.18, 0.45),
    "Al":  (1.00, 14.8, 0.140, 3.55e7, 16.0, 0.20, 2.20, 1.54, 0.34),
    "TiN": (4.65, 6.85, 0.550, 4.20e6, 12.0, 0.15, 2.80, 3.65, 1.45),
    "ITO": (3.85, 1.95, 0.120, 9.50e5,  8.0, 0.20, 0.20, 4.20, 0.60),
}

# Dielectric Sellmeier + LWIR phonon-polariton oscillators:
# (eps_inf, uv_s, uv_lam_um, ir_oscillators: [(s, lam_um, gamma_um), ...])
DIELECTRIC_PARAMS = {
    "SiO2":  (2.10, 0.012, 0.11, [(0.82, 9.25, 0.72), (0.35, 12.45, 0.95)]),
    "TiO2":  (5.55, 0.240, 0.28, [(0.45, 14.80, 1.40)]),
    "Si3N4": (3.92, 0.110, 0.18, [(1.15, 11.35, 1.25), (0.48, 9.80, 1.15)]),
    "Al2O3": (3.08, 0.055, 0.13, [(0.92, 12.10, 1.10), (0.55, 15.80, 1.20)]),
    "HfO2":  (3.85, 0.095, 0.17, [(0.30, 16.50, 1.60)]),
    "SiC":   (6.52, 0.210, 0.24, [(2.85, 10.60, 0.42), (0.55, 12.50, 0.65)]),
}

Z0_OHM = 376.730313668


def _fuchs_sondheimer_factor(mat, d_nm, use_fs=True):
    """Empirical Fuchs-Sondheimer surface + grain-boundary scattering multiplier for ultrathin films."""
    if not use_fs or mat not in METAL_PARAMS:
        return 1.0
    _, _, _, _, mfp_nm, p_spec, _, _, _ = METAL_PARAMS[mat]
    d_eff = max(float(d_nm), 1.5)
    # Surface scattering + grain-boundary enhancement in sputtered ultrathin films (<35 nm)
    return 1.0 + 0.375 * (1.0 - p_spec) * (mfp_nm / d_eff) + 0.18 * (mfp_nm / d_eff) ** 1.25


def _eps_layer(mat, lam_um, d_nm, use_fs=True, lossless_dielectric=False):
    lam_arr = np.asarray(lam_um, dtype=np.float64)
    if mat in METAL_PARAMS:
        e_inf, wp, gam, _, _, _, f_l, w0, g_l = METAL_PARAMS[mat]
        fs = _fuchs_sondheimer_factor(mat, d_nm, use_fs=use_fs)
        gam_eff = gam * fs
        e_ev = 1.239841984 / np.maximum(lam_arr, 1e-6)
        eps = (
            e_inf
            - (wp * wp) / (e_ev * e_ev + 1j * gam_eff * e_ev)
            + (f_l * w0 * w0) / (w0 * w0 - e_ev * e_ev - 1j * g_l * e_ev)
        )
        return eps.astype(np.complex128)
    e_inf, uv_s, uv_l, ir_oscs = DIELECTRIC_PARAMS[mat]
    lam2 = lam_arr * lam_arr
    if lossless_dielectric:
        return (e_inf + uv_s / np.maximum(lam2 - uv_l * uv_l, 0.025) + 0.0j).astype(np.complex128)
    eps = (e_inf + uv_s / np.maximum(lam2 - uv_l * uv_l, 0.025) + 1.5e-4j).astype(np.complex128)
    for s_ir, l0, g0 in ir_oscs:
        # Causal Lorentz phonon oscillator in wavelength space
        w = 1.0 / np.maximum(lam_arr, 1e-6)
        w0 = 1.0 / l0
        gam = g0 / (l0 * l0)
        eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam * w)
    return eps


def _sqrt_pos(z):
    q = np.sqrt(z.astype(np.complex128))
    return np.where(np.imag(q) < 0.0, -q, q)


def _tmm_rt(lam_um, mats, d_nm_list, theta_deg, pol, n_sub=1.46, use_fs=True, lossless_dielectric=False, raw=False):
    """Unconditionally stable 2x2 transfer-matrix optical reflectance & transmittance."""
    lam = np.asarray(lam_um, dtype=np.float64)
    n_w = len(lam)
    sin_t = math.sin(math.radians(theta_deg))
    n0 = np.ones(n_w, dtype=np.complex128)
    ns = np.full(n_w, complex(n_sub, 0.0), dtype=np.complex128)

    # Layer complex refractive indices
    n_list = [n0]
    for m, d_nm in zip(mats, d_nm_list):
        n_list.append(_sqrt_pos(_eps_layer(m, lam, d_nm, use_fs=use_fs, lossless_dielectric=lossless_dielectric)))
    n_list.append(ns)

    # Compute admittances and phase factors; propagate reflection & transmission via S-matrix
    kz_list = []
    q_list = []
    for nl in n_list:
        kz = _sqrt_pos(nl * nl - sin_t * sin_t)
        kz_list.append(kz)
        # TE: q = kz (E-field); TM: q = kz / n^2 (H-field) -> unified exact Poynting flux Re(q_s)/Re(q_0)*|s21|^2
        q_list.append(kz if pol == "TE" else kz / np.where(np.abs(nl * nl) < 1e-12, 1e-12 + 0j, nl * nl))

    # Redheffer S-matrix across layers (zero exponential overflow for lossy thick films!)
    s11 = np.zeros(n_w, dtype=np.complex128)
    s12 = np.ones(n_w, dtype=np.complex128)
    s21 = np.ones(n_w, dtype=np.complex128)
    s22 = np.zeros(n_w, dtype=np.complex128)

    n_int = len(n_list) - 1
    for i in range(n_int):
        qa, qb = q_list[i], q_list[i + 1]
        r_ab = (qa - qb) / (qa + qb)
        t_ab = 2.0 * qa / (qa + qb)
        t_ba = 2.0 * qb / (qa + qb)
        r_ba = -r_ab
        # Combine interface S with running S
        denom = 1.0 - s22 * r_ab
        n_s11 = s11 + (s12 * r_ab * s21) / denom
        n_s12 = (s12 * t_ba) / denom
        n_s21 = (t_ab * s21) / denom
        n_s22 = r_ba + (t_ab * s22 * t_ba) / denom
        s11, s12, s21, s22 = n_s11, n_s12, n_s21, n_s22

        # Propagate through interior layer i+1 if not substrate
        if i < len(d_nm_list):
            d_um = float(d_nm_list[i]) * 1e-3
            phi = np.exp(1j * (2.0 * math.pi * d_um / lam) * kz_list[i + 1])
            s12 = s12 * phi
            s21 = s21 * phi
            s22 = s22 * phi * phi

    r_pow = np.real(np.abs(s11) ** 2)
    t_fac = np.real(q_list[-1]) / np.maximum(np.real(q_list[0]), 1e-12)
    t_pow = np.real(np.maximum(0.0, t_fac) * (np.abs(s21) ** 2))
    if raw:
        return r_pow, t_pow
    return np.clip(r_pow, 0.0, 1.0), np.clip(t_pow, 0.0, 1.0)


def _rf_shielding_db(freqs_ghz, mats, d_nm_list, use_fs=True):
    """Exact Maxwell 2x2 wave-impedance transmission-line EMI shielding effectiveness (dB)."""
    freqs = np.asarray(freqs_ghz, dtype=np.float64) * 1e9
    omega = 2.0 * math.pi * freqs
    eps0 = 8.8541878128e-12
    mu0 = 4.0e-7 * math.pi
    c0 = 299792458.0

    # ABCD cascade (numerically exact across 0.5-6 GHz and nm-to-um layers)
    a11 = np.ones_like(omega, dtype=np.complex128)
    a12 = np.zeros_like(omega, dtype=np.complex128)
    a21 = np.zeros_like(omega, dtype=np.complex128)
    a22 = np.ones_like(omega, dtype=np.complex128)

    for m, d_nm in zip(mats, d_nm_list):
        d_m = float(d_nm) * 1e-9
        if m in METAL_PARAMS:
            sigma_dc = METAL_PARAMS[m][3]
            fs = _fuchs_sondheimer_factor(m, d_nm, use_fs=use_fs)
            sigma = sigma_dc / fs
            # Complex propagation constant gamma = sqrt(i * omega * mu0 * (sigma + i*omega*eps0))
            gamma = np.sqrt(1j * omega * mu0 * (sigma + 1j * omega * eps0))
            eta = np.sqrt(1j * omega * mu0 / (sigma + 1j * omega * eps0))
        else:
            eps_r = DIELECTRIC_PARAMS[m][0]
            gamma = 1j * (omega / c0) * math.sqrt(eps_r)
            eta = np.full_like(omega, Z0_OHM / math.sqrt(eps_r), dtype=np.complex128)

        gd = gamma * d_m
        ch = np.cosh(gd)
        sh = np.sinh(gd)
        b11 = ch
        b12 = eta * sh
        b21 = sh / eta
        b22 = ch
        na11 = a11 * b11 + a12 * b21
        na12 = a11 * b12 + a12 * b22
        na21 = a21 * b11 + a22 * b21
        na22 = a21 * b12 + a22 * b22
        a11, a12, a21, a22 = na11, na12, na21, na22

    # Free-space transmission coefficient S21 = 2 / (A + B/Z0 + C*Z0 + D)
    s21 = 2.0 / (a11 + a12 / Z0_OHM + a21 * Z0_OHM + a22)
    se_db = -20.0 * np.log10(np.maximum(np.abs(s21), 1e-12))
    return np.real(se_db)


def _cie_lab_from_spectrum(lam_vis, r_spec):
    """Compact CIE 1931 2-deg Gaussian color-matching approximation -> CIELAB (L*, a*, b*)."""
    # Standard Wyman-Sloan-Shirley analytical CIE 1931 XYZ basis functions (nm)
    lam_nm = lam_vis * 1000.0
    x_bar = (
        1.056 * np.exp(-0.5 * ((lam_nm - 599.8) / np.where(lam_nm < 599.8, 37.9, 31.0)) ** 2)
        + 0.362 * np.exp(-0.5 * ((lam_nm - 442.0) / np.where(lam_nm < 442.0, 16.0, 26.7)) ** 2)
        - 0.065 * np.exp(-0.5 * ((lam_nm - 501.1) / np.where(lam_nm < 501.1, 20.4, 26.2)) ** 2)
    )
    y_bar = (
        0.821 * np.exp(-0.5 * ((lam_nm - 568.8) / np.where(lam_nm < 568.8, 46.9, 40.5)) ** 2)
        + 0.286 * np.exp(-0.5 * ((lam_nm - 530.9) / np.where(lam_nm < 530.9, 16.3, 31.1)) ** 2)
    )
    z_bar = (
        1.217 * np.exp(-0.5 * ((lam_nm - 437.0) / np.where(lam_nm < 437.0, 11.8, 36.0)) ** 2)
        + 0.681 * np.exp(-0.5 * ((lam_nm - 459.0) / np.where(lam_nm < 459.0, 26.0, 13.8)) ** 2)
    )
    # D65-like smooth daylight spectral weighting with exact self-consistent reference white point
    d65 = 1.0 - 0.18 * ((lam_nm - 540.0) / 200.0) ** 2
    yn = float(np.sum(y_bar * d65))
    xn = float(np.sum(x_bar * d65)) / max(yn, 1e-9)
    yn0 = 1.0
    zn = float(np.sum(z_bar * d65)) / max(yn, 1e-9)

    X = float(np.sum(r_spec * x_bar * d65)) / max(yn, 1e-9)
    Y = float(np.sum(r_spec * y_bar * d65)) / max(yn, 1e-9)
    Z = float(np.sum(r_spec * z_bar * d65)) / max(yn, 1e-9)

    def _f(t):
        return (t ** (1.0 / 3.0)) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(max(X / xn, 0.0)), _f(max(Y / yn0, 0.0)), _f(max(Z / zn, 0.0))
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return L, a, b


def _eval_multiband(mats, d_nm, use_fs=True):
    lam_vis = np.linspace(0.40, 0.72, 17)
    lam_nir = np.linspace(0.78, 2.40, 16)
    lam_ir = np.linspace(8.0, 13.0, 14)
    freqs_rf = np.linspace(0.5, 6.0, 8)

    # AM1.5G approximate spectral weight over NIR (0.78-2.40 um)
    w_nir = np.exp(-1.15 * (lam_nir - 0.78))
    w_nir = w_nir / np.sum(w_nir)

    # Planck 310 K spectral weight over 8-13 um
    c2 = 14387.77
    w_ir = (lam_ir ** -5.0) / np.expm1(c2 / (lam_ir * 310.0))
    w_ir = w_ir / np.sum(w_ir)

    # 1. Visible structural color across 0, 30, 45 deg
    labs = []
    r_vis_0 = None
    for ang in (0.0, 30.0, 45.0):
        rte, _ = _tmm_rt(lam_vis, mats, d_nm, ang, "TE", use_fs=use_fs)
        rtm, _ = _tmm_rt(lam_vis, mats, d_nm, ang, "TM", use_fs=use_fs)
        ru = 0.5 * (rte + rtm)
        if ang == 0.0:
            r_vis_0 = ru
        labs.append(_cie_lab_from_spectrum(lam_vis, ru))

    L0, a0, b0 = labs[0]
    chroma_c = math.hypot(a0, b0)
    delta_e_ang = max(
        math.sqrt((L - L0) ** 2 + (a - a0) ** 2 + (b - b0) ** 2)
        for L, a, b in labs[1:]
    )
    # Target hue alignment (angle in a*-b* plane)
    hue_deg = (math.degrees(math.atan2(b0, a0)) + 360.0) % 360.0
    t_hue = float(CONFIG["target_hue_deg"])
    hue_err = abs(((hue_deg - t_hue + 180.0) % 360.0) - 180.0)

    # 2. Solar NIR reflectance (average 0 & 30 deg)
    r_nir_vals = []
    for ang in (0.0, 30.0):
        rte, _ = _tmm_rt(lam_nir, mats, d_nm, ang, "TE", use_fs=use_fs)
        rtm, _ = _tmm_rt(lam_nir, mats, d_nm, ang, "TM", use_fs=use_fs)
        r_nir_vals.append(float(np.sum(0.5 * (rte + rtm) * w_nir)))
    r_nir = float(min(r_nir_vals))

    # 3. Hemispherical LWIR thermal emissivity (0, 30, 55 deg weighted by sin*cos)
    ir_angs = (0.0, 30.0, 55.0)
    ir_wts = (0.25, 0.45, 0.30)
    eps_hemi = 0.0
    for ang, wt in zip(ir_angs, ir_wts):
        rte, tte = _tmm_rt(lam_ir, mats, d_nm, ang, "TE", use_fs=use_fs)
        rtm, ttm = _tmm_rt(lam_ir, mats, d_nm, ang, "TM", use_fs=use_fs)
        a_u = np.clip(1.0 - 0.5 * (rte + rtm) - 0.5 * (tte + ttm), 0.0, 1.0)
        eps_hemi += wt * float(np.sum(a_u * w_ir))

    # 4. RF/Microwave EMI shielding minimum over 0.5-6 GHz
    se_db = float(np.min(_rf_shielding_db(freqs_rf, mats, d_nm, use_fs=use_fs)))

    return {
        "chroma": float(chroma_c),
        "hue_err_deg": float(hue_err),
        "delta_e_ang": float(delta_e_ang),
        "r_nir": float(r_nir),
        "eps_lwir": float(eps_hemi),
        "se_db": float(se_db),
        "L_star": float(L0),
    }


def self_test():
    # 1. Exact lossless oblique Fresnel energy conservation R + T == 1 (unclipped raw TE & TM)
    lam = np.array([0.55, 1.20], dtype=np.float64)
    r_te0, t_te0 = _tmm_rt(lam, ["SiO2", "TiO2"], [120.0, 95.0], 35.0, "TE", n_sub=1.50, lossless_dielectric=True, raw=True)
    r_tm0, t_tm0 = _tmm_rt(lam, ["SiO2", "TiO2"], [120.0, 95.0], 35.0, "TM", n_sub=1.50, lossless_dielectric=True, raw=True)
    lossless_cons_err = float(max(np.max(np.abs(r_te0 + t_te0 - 1.0)), np.max(np.abs(r_tm0 + t_tm0 - 1.0))))

    # 1b. Raw unclipped passivity check on lossy dispersive metal+dielectric stack (0 <= R, 0 <= T, R + T <= 1)
    r_l_te, t_l_te = _tmm_rt(np.array([0.55, 10.0]), ["SiO2", "Ag", "TiO2"], [400.0, 12.0, 120.0], 35.0, "TE", n_sub=1.46, use_fs=True, raw=True)
    r_l_tm, t_l_tm = _tmm_rt(np.array([0.55, 10.0]), ["SiO2", "Ag", "TiO2"], [400.0, 12.0, 120.0], 35.0, "TM", n_sub=1.46, use_fs=True, raw=True)
    passivity_ok = bool(
        np.all(r_l_te >= -1e-12) and np.all(t_l_te >= -1e-12) and np.all(r_l_te + t_l_te <= 1.0 + 1e-12)
        and np.all(r_l_tm >= -1e-12) and np.all(t_l_tm >= -1e-12) and np.all(r_l_tm + t_l_tm <= 1.0 + 1e-12)
    )

    # 2. Exact Brewster angle zero-reflection check (air -> n_sub=1.50, empty stack)
    theta_b = math.degrees(math.atan(1.50))
    rb_tm, tb_tm = _tmm_rt(np.array([0.60]), [], [], theta_b, "TM", n_sub=1.50, raw=True)
    brewster_err = float(abs(rb_tm[0]))
    brewster_cons = abs(float(rb_tm[0] + tb_tm[0]) - 1.0)

    # 3. Exact Schelkunoff thin-metal RF shielding limit (use_fs=False bulk limit)
    d_test_nm = 20.0
    se_num = float(_rf_shielding_db(np.array([1.0]), ["Ag"], [d_test_nm], use_fs=False)[0])
    sigma_ag = METAL_PARAMS["Ag"][3]
    se_schelk = 20.0 * math.log10(abs(1.0 + 0.5 * Z0_OHM * sigma_ag * (d_test_nm * 1e-9)))
    rf_err = abs(se_num - se_schelk)

    # 4. Thick-film empirical surface+grain scattering model recovers bulk factor -> 1.0
    fs_thick = _fuchs_sondheimer_factor("Ag", 1e6, use_fs=True)
    fs_err = abs(fs_thick - 1.0)

    # 5. Self-consistent CIELAB perfect reflector neutrality: R(lam) == 1 -> (L*, a*, b*) == (100, 0, 0)
    L_w, a_w, b_w = _cie_lab_from_spectrum(np.linspace(0.40, 0.72, 17), np.ones(17, dtype=np.float64))
    white_err = max(abs(L_w - 100.0), abs(a_w), abs(b_w))

    passed = (
        lossless_cons_err < 1e-11
        and passivity_ok
        and brewster_err < 1e-12
        and brewster_cons < 1e-12
        and rf_err < 1e-3
        and fs_err < 1e-3
        and white_err < 1e-10
    )
    return {
        "passed": bool(passed),
        "lossless_conservation_err": lossless_cons_err,
        "lossy_raw_passivity_ok": passivity_ok,
        "brewster_err": brewster_err,
        "brewster_cons_err": brewster_cons,
        "schelkunoff_rf_err_db": float(rf_err),
        "fuchs_sondheimer_thick_err": float(fs_err),
        "cielab_white_point_err": float(white_err),
    }


def verify(candidate):
    if not isinstance(candidate, dict):
        return {
            "passed": False, "primary_score": 0.0, "min_margin": -1.0,
            "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
            "reasons": ["candidate must be a dict"],
        }
    mats = candidate.get("materials")
    thks = candidate.get("thicknesses_nm")
    n_lay = int(CONFIG["n_layers"])
    if not isinstance(mats, list) or len(mats) != n_lay or not isinstance(thks, list) or len(thks) != n_lay:
        return {
            "passed": False, "primary_score": 0.0, "min_margin": -1.0,
            "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
            "reasons": [f"expected materials and thicknesses_nm lists of length {n_lay}"],
        }
    d_min = float(CONFIG["d_min_nm"])
    d_max = float(CONFIG["d_max_nm"])
    d_vals = []
    for m, d in zip(mats, thks):
        if not isinstance(m, str) or m not in MATERIALS:
            return {
                "passed": False, "primary_score": 0.0, "min_margin": -1.0,
                "margins": {"material_catalog": -1.0}, "metrics": {}, "descriptors": {},
                "reasons": ["unsupported or invalid material entry"],
            }
        if not isinstance(d, (int, float)) or isinstance(d, bool):
            return {
                "passed": False, "primary_score": 0.0, "min_margin": -1.0,
                "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
                "reasons": ["non-numeric thickness"],
            }
        try:
            dv = float(d)
        except OverflowError:
            dv = float("inf")
        if not math.isfinite(dv):
            return {
                "passed": False, "primary_score": 0.0, "min_margin": -1.0,
                "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
                "reasons": ["non-finite thickness"],
            }
        if dv < d_min or dv > d_max:
            m_b = max(-1e6, min(dv - d_min, d_max - dv) / max(d_max - d_min, 1.0))
            if not math.isfinite(m_b):
                m_b = -1e6
            return {
                "passed": False, "primary_score": 0.0, "min_margin": float(m_b),
                "margins": {"bounds": float(m_b)}, "metrics": {}, "descriptors": {},
                "reasons": ["thickness out of bounds"],
            }
        d_vals.append(dv)

    total_thk_um = sum(d_vals) * 1e-3
    total_metal_nm = sum(d for m, d in zip(mats, d_vals) if m in METAL_PARAMS)
    n_distinct = len(set(mats))
    n_metals = sum(1 for m in mats if m in METAL_PARAMS)
    eps_tol = float(CONFIG["perturbation_frac"])

    # Nominal + 4 correlated/alternating sputtering tolerance corners
    corners = [
        [1.0] * n_lay,
        [1.0 - eps_tol] * n_lay,
        [1.0 + eps_tol] * n_lay,
        [1.0 + eps_tol if i % 2 == 0 else 1.0 - eps_tol for i in range(n_lay)],
        [1.0 - eps_tol if i % 2 == 0 else 1.0 + eps_tol for i in range(n_lay)],
    ]
    evals = [_eval_multiband(mats, [d * s for d, s in zip(d_vals, sc)], use_fs=True) for sc in corners]
    low_fid_evals = [_eval_multiband(mats, [d * s for d, s in zip(d_vals, sc)], use_fs=False) for sc in corners]

    nom = evals[0]
    wc_chroma = min(e["chroma"] for e in evals)
    wc_hue_err = max(e["hue_err_deg"] for e in evals)
    wc_de = max(e["delta_e_ang"] for e in evals)
    wc_rnir = min(e["r_nir"] for e in evals)
    wc_eps = min(e["eps_lwir"] for e in evals)
    wc_se = min(e["se_db"] for e in evals)

    lf_wc_chroma = min(e["chroma"] for e in low_fid_evals)
    lf_wc_hue_err = max(e["hue_err_deg"] for e in low_fid_evals)
    lf_wc_de = max(e["delta_e_ang"] for e in low_fid_evals)
    lf_wc_rnir = min(e["r_nir"] for e in low_fid_evals)
    lf_wc_eps = min(e["eps_lwir"] for e in low_fid_evals)
    lf_wc_se = min(e["se_db"] for e in low_fid_evals)

    t_ch = float(CONFIG["target_min_chroma"])
    t_hue_err = float(CONFIG["target_max_hue_err_deg"])
    t_de = float(CONFIG["target_max_delta_e_ang"])
    t_rnir = float(CONFIG["target_min_r_nir"])
    t_eps = float(CONFIG["target_min_eps_lwir"])
    t_se = float(CONFIG["target_min_se_db"])
    max_thk_um = float(CONFIG["max_total_thickness_um"])
    max_metal_nm = float(CONFIG["max_total_metal_nm"])
    min_dist = int(CONFIG["min_distinct_materials"])

    margins = {
        "wc_chroma": (wc_chroma - t_ch) / max(t_ch, 10.0),
        "wc_hue_err_deg": (t_hue_err - wc_hue_err) / max(t_hue_err, 15.0),
        "wc_delta_e_ang": (t_de - wc_de) / max(t_de, 5.0),
        "wc_r_nir": (wc_rnir - t_rnir) / max(t_rnir, 0.2),
        "wc_eps_lwir": (wc_eps - t_eps) / max(t_eps, 0.2),
        "wc_se_db": (wc_se - t_se) / max(t_se, 10.0),
        "max_total_thickness_um": (max_thk_um - total_thk_um) / max(max_thk_um, 1.0),
        "max_total_metal_nm": (max_metal_nm - total_metal_nm) / max(max_metal_nm, 10.0),
        "min_distinct_materials": (
            (float(n_distinct - min_dist) + 0.25) / max(float(min_dist), 1.0)
            if n_distinct >= min_dist
            else float(n_distinct - min_dist) / max(float(min_dist), 1.0)
        ),
    }
    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    nom_score = (
        0.30 * nom["r_nir"]
        + 0.30 * nom["eps_lwir"]
        + 0.20 * min(nom["se_db"] / 50.0, 1.2)
        + 0.20 * min(nom["chroma"] / 45.0, 1.2)
    )
    wc_score = (
        0.30 * wc_rnir
        + 0.30 * wc_eps
        + 0.20 * min(wc_se / 50.0, 1.2)
        + 0.20 * min(wc_chroma / 45.0, 1.2)
    )
    lf_score = (
        0.30 * lf_wc_rnir
        + 0.30 * lf_wc_eps
        + 0.20 * min(lf_wc_se / 50.0, 1.2)
        + 0.20 * min(lf_wc_chroma / 45.0, 1.2)
    )
    se_gap_rel = abs(lf_wc_se - wc_se) / max(abs(wc_se), 5.0)
    score_gap_rel = abs(lf_score - wc_score) / max(abs(wc_score), 0.1)

    return {
        "passed": passed,
        "primary_score": float(wc_score),
        "nominal_score": float(nom_score),
        "worst_case_score": float(wc_score),
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "wc_chroma": float(wc_chroma),
            "wc_hue_err_deg": float(wc_hue_err),
            "wc_delta_e_ang": float(wc_de),
            "wc_r_nir": float(wc_rnir),
            "wc_eps_lwir": float(wc_eps),
            "wc_se_db": float(wc_se),
            "total_thickness_um": float(total_thk_um),
            "nominal_total_metal_nm": float(total_metal_nm),
            "distinct_materials": int(n_distinct),
        },
        "descriptors": {
            "total_thickness_um": float(total_thk_um),
            "nominal_total_metal_nm": float(total_metal_nm),
            "distinct_materials": int(n_distinct),
            "metal_layer_count": int(n_metals),
            "min_layer_thickness_nm": float(min(d_vals)),
            "materials": list(mats),
        },
        "fidelity_diagnostics": {
            "mechanism": "matched_corner_fuchs_sondheimer_ultrathin_metal_scattering",
            "low_fid_score": float(lf_score),
            "high_fid_score": float(wc_score),
            "low_fid_wc_se_db": float(lf_wc_se),
            "high_fid_wc_se_db": float(wc_se),
            "rel_discrepancy": float(max(se_gap_rel, score_gap_rel)),
            "low_fid_would_pass": bool(
                lf_wc_se >= t_se
                and lf_wc_rnir >= t_rnir
                and lf_wc_eps >= t_eps
                and lf_wc_chroma >= t_ch
                and lf_wc_hue_err <= t_hue_err
                and lf_wc_de <= t_de
                and total_thk_um <= max_thk_um
                and total_metal_nm <= max_metal_nm
                and n_distinct >= min_dist
            ),
            "high_fid_passed": passed,
        },
        "reasons": reasons,
    }
'''


def _compile_ns(target_hue_deg: float) -> dict[str, Any]:
    ns: dict[str, Any] = {}
    dummy_cfg = {
        "n_layers": 6, "d_min_nm": 6.0, "d_max_nm": 2200.0,
        "perturbation_frac": 0.05, "target_hue_deg": target_hue_deg,
        "target_min_chroma": 15.0, "target_max_hue_err_deg": 45.0,
        "target_max_delta_e_ang": 12.0, "target_min_r_nir": 0.70,
        "target_min_eps_lwir": 0.70, "target_min_se_db": 25.0,
        "max_total_thickness_um": 3.8, "max_total_metal_nm": 35.0, "min_distinct_materials": 4,
    }
    src = _VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(dummy_cfg))
    exec(compile(src, "multiband_emc_synth.py", "exec"), ns)
    return ns


def synthesize_multiband_photonic_thermal_rf_metasurface(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
) -> SynthesizedDraft:
    """Synthesize a 12-parameter 4-regime Photonic-Thermal-RF metasurface frontier task."""
    hc = hardness or HardnessConfig(
        hardness_level=2,
        target_tightness=0.95,
        perturbation_frac=0.05,
        n_coupled_objectives=4,
        de_cliche_seed=1,
    )
    rng = np.random.default_rng(int(seed + 193 * hc.de_cliche_seed + 23 * hc.hardness_level))

    # Pick a non-trivial target chromatic hue (cyan-blue / emerald / gold-amber)
    hue_choices = [215.0, 155.0, 48.0, 265.0]
    target_hue = float(hue_choices[int(rng.integers(0, len(hue_choices)))]) + float(rng.uniform(-8.0, 8.0))
    target_hue = round(target_hue % 360.0, 1)
    eps_tol = float(np.clip(hc.perturbation_frac, 0.035, 0.075))
    n_layers = 6
    d_min_nm = 6.0
    d_max_nm = 2200.0
    max_total_thk_um = round(float(rng.uniform(3.2, 3.8)), 2)
    max_total_metal_nm = round(float(rng.uniform(28.0, 38.0)), 1)
    min_distinct = 4

    ns = _compile_ns(target_hue)
    eval_mb = ns["_eval_multiband"]
    metal_set = set(ns["METAL_PARAMS"].keys())

    # Physically strong 4-band architectures: IR phonon emitter + Fabry-Perot structural color cavity + ultrathin metal RF shield
    motifs: list[list[str]] = [
        ["SiO2", "Si3N4", "TiO2", "Ag", "Al2O3", "Ag"],
        ["Si3N4", "SiO2", "HfO2", "Ag", "SiO2", "Al"],
        ["SiO2", "Al2O3", "TiO2", "TiN", "SiO2", "Ag"],
        ["SiO2", "SiC", "TiO2", "Ag", "Si3N4", "Ag"],
        ["Al2O3", "SiO2", "TiO2", "Ag", "SiO2", "Al"],
        ["Si3N4", "SiC", "SiO2", "Ag", "TiO2", "Ag"],
        ["SiO2", "TiO2", "Si3N4", "Ag", "SiC", "Ag"],
        ["SiC", "SiO2", "TiO2", "Ag", "Al2O3", "Al"],
        ["SiO2", "SiC", "HfO2", "Ag", "SiO2", "Ag"],
        ["Si3N4", "TiO2", "SiO2", "Ag", "SiC", "Al"],
    ]
    if incumbent_witness is not None:
        im = incumbent_witness.get("materials")
        if isinstance(im, list) and len(im) == n_layers and all(m in _MATERIAL_CATALOG for m in im):
            if im not in motifs:
                motifs.insert(0, list(im))

    # Log-space thickness optimization across [6 nm, 2200 nm] for smooth multi-scale search
    log_bounds = [(math.log(d_min_nm), math.log(d_max_nm))] * n_layers
    lo_log = np.array([b[0] for b in log_bounds], dtype=np.float64)
    hi_log = np.array([b[1] for b in log_bounds], dtype=np.float64)

    corners = [
        [1.0] * n_layers,
        [1.0 - eps_tol] * n_layers,
        [1.0 + eps_tol] * n_layers,
        [1.0 + eps_tol if i % 2 == 0 else 1.0 - eps_tol for i in range(n_layers)],
        [1.0 - eps_tol if i % 2 == 0 else 1.0 + eps_tol for i in range(n_layers)],
    ]

    def _eval_wc(mats: list[str], d_nm: list[float], tol_mode: bool = True) -> dict[str, float]:
        cs = corners if tol_mode else [corners[0]]
        evs = [eval_mb(mats, [d * s for d, s in zip(d_nm, sc)], use_fs=True) for sc in cs]
        return {
            "wc_chroma": float(min(e["chroma"] for e in evs)),
            "wc_hue_err": float(max(e["hue_err_deg"] for e in evs)),
            "wc_de": float(max(e["delta_e_ang"] for e in evs)),
            "wc_rnir": float(min(e["r_nir"] for e in evs)),
            "wc_eps": float(min(e["eps_lwir"] for e in evs)),
            "wc_se": float(min(e["se_db"] for e in evs)),
            "total_um": float(sum(d_nm) * 1e-3),
        }

    def _make_loss(mats: list[str], tol_mode: bool = True, strict_feas: bool = False):
        def _loss(u: np.ndarray) -> float:
            uc = np.clip(u, lo_log, hi_log)
            d_nm = [float(math.exp(v)) for v in uc]
            ev = _eval_wc(mats, d_nm, tol_mode=tol_mode)
            pen = 0.0
            total_metal = sum(d for m, d in zip(mats, d_nm) if m in metal_set)
            thk_lim = max_total_thk_um * (0.994 if strict_feas else 0.985)
            met_lim = max_total_metal_nm * (0.994 if strict_feas else 0.985)
            if ev["total_um"] > thk_lim:
                pen += 12.0 * (ev["total_um"] - thk_lim) + 0.5
            if total_metal > met_lim:
                pen += 0.55 * (total_metal - met_lim) + 0.6
            if ev["wc_hue_err"] > 24.0:
                pen += 0.09 * (ev["wc_hue_err"] - 24.0) + 0.4
            if ev["wc_se"] < 35.0:
                pen += 0.16 * (35.0 - ev["wc_se"]) + 0.4
            if ev["wc_chroma"] < 24.0:
                pen += 0.14 * (24.0 - ev["wc_chroma"]) + 0.3
            eps_fl = 0.50 if strict_feas else 0.64
            rnir_fl = 0.60 if strict_feas else 0.72
            de_cap = 18.0 if strict_feas else 14.5
            if ev["wc_eps"] < eps_fl:
                pen += 12.0 * (eps_fl - ev["wc_eps"]) + 0.5
            if ev["wc_rnir"] < rnir_fl:
                pen += 10.0 * (rnir_fl - ev["wc_rnir"]) + 0.4
            if ev["wc_de"] > de_cap:
                pen += 0.20 * (ev["wc_de"] - de_cap) + 0.3
            if len(set(mats)) < min_distinct:
                pen += 2.0
            # Multi-band Pareto score closely aligned with primary_score + tight angular/hue stability
            score = (
                1.55 * ev["wc_rnir"]
                + 1.55 * ev["wc_eps"]
                + 0.028 * min(ev["wc_se"], 60.0)
                + 0.032 * min(ev["wc_chroma"], 62.0)
                - 0.072 * ev["wc_de"]
                - 0.016 * ev["wc_hue_err"]
            )
            return (12.0 + pen - 0.1 * score) if pen > 0.0 else -score
        return _loss

    best_f = 1e9
    best_mats = motifs[0]
    best_u = np.log(np.array([900.0, 550.0, 120.0, 14.0, 95.0, 26.0], dtype=np.float64))
    best_strict = False

    if incumbent_witness is not None:
        im = incumbent_witness.get("materials")
        it = incumbent_witness.get("thicknesses_nm")
        if isinstance(im, list) and isinstance(it, list) and len(im) == n_layers and len(it) == n_layers:
            if all(m in _MATERIAL_CATALOG for m in im):
                iu = np.clip(np.log(np.maximum(np.array([float(v) for v in it]), d_min_nm)), lo_log, hi_log)
                fi = _make_loss(list(im), True, strict_feas=True)(iu)
                if fi < best_f:
                    best_f, best_mats, best_u, best_strict = fi, list(im), iu, True

    # Global DE across all 10 motifs + exact 5-corner Powell + discrete layer polish + Nelder-Mead
    motif_results: list[tuple[float, list[str], np.ndarray]] = []
    for m_idx, mats in enumerate(motifs):
        res_de = differential_evolution(
            _make_loss(mats, tol_mode=False),
            bounds=log_bounds,
            seed=int(seed + 37 * m_idx + 11 * hc.hardness_level),
            maxiter=28,
            popsize=11,
            tol=1e-3,
            polish=False,
        )
        u0 = np.clip(res_de.x, lo_log, hi_log)
        f_wc = _make_loss(mats, tol_mode=True)(u0)
        motif_results.append((f_wc, list(mats), u0))

    motif_results.sort(key=lambda item: item[0])
    for f0, mats, u0 in motif_results[:3]:
        loss_wc = _make_loss(mats, tol_mode=True)
        rp = minimize(loss_wc, u0, method="Powell", bounds=log_bounds, options={"maxfev": 180, "ftol": 4e-4})
        uc = np.clip(rp.x if rp.fun < f0 else u0, lo_log, hi_log)
        fc = loss_wc(uc)
        if fc < best_f:
            best_f, best_mats, best_u, best_strict = fc, list(mats), uc, False

    # Discrete single-layer material coordinate polish (screens fast nominal, polishes exact 5-corner)
    for pos in range(n_layers):
        cur_m = best_mats[pos]
        best_nom_cur = _make_loss(best_mats, tol_mode=False, strict_feas=best_strict)(best_u)
        for cand_m in _MATERIAL_CATALOG:
            if cand_m == cur_m:
                continue
            trial = list(best_mats)
            trial[pos] = cand_m
            if len(set(trial)) < min_distinct:
                continue
            if _make_loss(trial, tol_mode=False, strict_feas=best_strict)(best_u) < best_nom_cur + 0.18:
                loss_t = _make_loss(trial, tol_mode=True, strict_feas=best_strict)
                rp = minimize(loss_t, best_u, method="Powell", bounds=log_bounds, options={"maxfev": 85, "ftol": 5e-4})
                ut = np.clip(rp.x, lo_log, hi_log)
                ft = loss_t(ut)
                if ft < best_f - 1e-4:
                    best_f, best_mats, best_u = ft, trial, ut.copy()
                    best_nom_cur = _make_loss(best_mats, tol_mode=False, strict_feas=best_strict)(best_u)

    loss_best = _make_loss(best_mats, tol_mode=True, strict_feas=best_strict)
    rnm = minimize(loss_best, best_u, method="Nelder-Mead", options={"maxfev": 180, "xatol": 1e-3, "fatol": 1e-4})
    u_nm = np.clip(rnm.x, lo_log, hi_log)
    if loss_best(u_nm) < best_f:
        best_u = u_nm

    best_d_nm = [round(float(math.exp(v)), 2) for v in best_u]
    witness_solution = {"materials": list(best_mats), "thicknesses_nm": best_d_nm}
    w_eval = _eval_wc(best_mats, best_d_nm, tol_mode=True)

    # Tight Frontier Carving (razor-sharp Pareto ridge; preserves smooth margin >= 0.011)
    t = float(np.clip(hc.target_tightness, 0.30, 0.985))
    carve = 0.94 + 0.048 * t  # 0.986 at t=0.95 -> ~1.4% margin
    target_min_chroma = round(max(12.0, w_eval["wc_chroma"] * (carve - 0.008)), 2)
    target_max_hue_err = round(max(w_eval["wc_hue_err"] + max(2.2, 2.5 + 10.0 * (1.0 - t)), 6.0), 1)
    target_max_de = round(w_eval["wc_de"] + max(0.7, 0.8 + 3.5 * (1.0 - t)), 2)
    target_min_rnir = round(w_eval["wc_rnir"] * carve, 4)
    target_min_eps = round(w_eval["wc_eps"] * carve, 4)
    target_min_se = round(w_eval["wc_se"] - max(0.8, 0.95 + 4.5 * (1.0 - t)), 2)

    config = {
        "n_layers": n_layers,
        "d_min_nm": d_min_nm,
        "d_max_nm": d_max_nm,
        "perturbation_frac": eps_tol,
        "target_hue_deg": target_hue,
        "target_min_chroma": target_min_chroma,
        "target_max_hue_err_deg": target_max_hue_err,
        "target_max_delta_e_ang": target_max_de,
        "target_min_r_nir": target_min_rnir,
        "target_min_eps_lwir": target_min_eps,
        "target_min_se_db": target_min_se,
        "max_total_thickness_um": max_total_thk_um,
        "max_total_metal_nm": max_total_metal_nm,
        "min_distinct_materials": min_distinct,
    }
    verifier_source = _VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True))

    candidate_schema: dict[str, Any] = {
        "type": "object",
        "required": ["materials", "thicknesses_nm"],
        "properties": {
            "materials": {
                "type": "array",
                "minItems": n_layers,
                "maxItems": n_layers,
                "items": {"type": "string", "enum": list(_MATERIAL_CATALOG)},
                "description": "Ordered 6-layer material sequence from air (index 0) to glass substrate (index 5).",
            },
            "thicknesses_nm": {
                "type": "array",
                "minItems": n_layers,
                "maxItems": n_layers,
                "items": {"type": "number", "minimum": d_min_nm, "maximum": d_max_nm},
                "unit": "nm",
                "description": "Nominal film thickness (nm) for each of the 6 layers.",
            },
        },
    }

    title = (
        f"4-Regime Photonic-Thermal-RF Selective Metasurface "
        f"(Hue={target_hue:.1f} deg, SE>={target_min_se:.2f} dB)"
    )
    problem_statement = (
        f"## {title}\n\n"
        f"Design a compact 12-parameter (`6` discrete materials + `6` continuous thicknesses in "
        f"`[{d_min_nm:.1f}, {d_max_nm:.1f}] nm`, ordered from air-facing layer `index 0` to substrate-adjacent "
        f"layer `index 5`) planar coherent multilayer thin-film metamaterial stack (laterally uniform, homogeneous "
        f"isotropic films with parallel interfaces) evaluated optically under air-side incidence on a semi-infinite "
        f"lossless silica substrate (`n = 1.46`) and in the microwave band under normal incidence with free-space "
        f"ports (`Z_0 = 376.73 Ohm`), operating simultaneously across **four electromagnetic spectral regimes spanning "
        f"over six orders of magnitude in wavelength** (Visible `0.40-0.72 um`, Solar NIR `0.78-2.40 um`, "
        f"Atmospheric-Window LWIR `8.0-13.0 um`, and Microwave/RF `0.5-6.0 GHz`, up to `0.60 m`).\n\n"
        f"### High-Fidelity Ultrathin-Film Multiphysics & Worst-Case Fabrication Requirements\n"
        f"Materials are represented by passive band-specific empirical models assuming continuous films (without "
        f"percolation or island morphology; exact laboratory optical and RF material constants are calibrated inside "
        f"the physical oracle). In the optical bands, dielectrics (`SiO2`, `Si3N4`, `Al2O3`, `SiC`, `TiO2`, `HfO2`) "
        f"combine Sellmeier dispersion, weak background loss, and causal Lorentz IR phonon oscillators (evaluated "
        f"across all optical wavelengths), while ultrathin metals (`Ag`, `Al`, `TiN`, `ITO`) use Drude-Lorentz "
        f"dispersion with an **empirical Fuchs-Sondheimer + grain-boundary thickness-dependent electron scattering "
        f"multiplier**. In the RF band (`0.5-6.0 GHz`, normal-incidence transmission-line cascade), metals use "
        f"frequency-independent thickness-reduced conductivity with vacuum displacement response and dielectrics are "
        f"modeled as lossless nonmagnetic layers with constant catalog permittivity. Optical and thermal spectral "
        f"averages (visible, NIR, and LWIR) use equal-weight endpoint-inclusive discrete sums with normalized "
        f"spectral weights, whereas RF shielding takes the minimum across its 8-frequency uniform grid (Req 5). "
        f"Optical, thermal, and RF requirements "
        f"(1)-(5) below must hold simultaneously across the nominal stack AND all 4 signed `+/-{eps_tol*100:.1f}%` "
        f"sputtering deposition thickness corners (uniform `-eps`, uniform `+eps`, alternating "
        f"`(+eps, -eps, +eps, -eps, +eps, -eps)`, and alternating `(-eps, +eps, -eps, +eps, -eps, +eps)`); nominal "
        f"fabrication parsimony limits (6) apply strictly to the nominal design thicknesses:\n"
        f"1. **Visible Chromatic Structural Color (`0 deg` unpolarized `0.5*(R_TE+R_TM)`, `17` points in `0.40-0.72 um`, "
        f"using the oracle's smooth Gaussian CIE 1931 2-deg color-matching and smooth daylight-illuminant proxy "
        f"normalized to perfect-reflector white `(100, 0, 0)`)**: "
        f"worst-case CIELAB chroma `C* >= {target_min_chroma:.2f}` at target hue angle `{target_hue:.1f} deg` "
        f"(worst-case shortest circular hue distance `<= {target_max_hue_err:.1f} deg`).\n"
        f"2. **Angular Color Stability (`0->30 deg` & `0->45 deg` unpolarized)**: worst-case max CIELAB shift "
        f"`DeltaE_ab = max(DeltaE(0->30), DeltaE(0->45)) <= {target_max_de:.2f}`.\n"
        f"3. **Solar Near-Infrared Rejection (`0.78-2.40 um`, `16` points weighted by the oracle's smooth solar "
        f"spectrum proxy, equal-weight TE/TM average "
        f"at each angle before taking `min(R_0deg, R_30deg)`)**: worst-case `R_NIR >= {target_min_rnir:.4f}`.\n"
        f"4. **LWIR Thermal Emissivity Proxy (`8-13 um`, `14` Planck-310 K weighted points; air-side equally "
        f"TE/TM-weighted film absorptance `A = clip(1 - R - T, 0, 1)` where `T` is power flux into the lossless "
        f"`n=1.46` substrate, aggregated via 3-angle weights `0.25/0.45/0.30` at `0/30/55 deg`; band emissivity proxy "
        f"only, no full thermal balance)**: worst-case `eps_LWIR >= {target_min_eps:.4f}`.\n"
        f"5. **RF/Microwave EMI Shielding (`0.5-6.0 GHz`, `8` endpoint-inclusive uniform frequencies, normal incidence, "
        f"minimum SE over grid)**: worst-case `SE_min >= {target_min_se:.2f} dB`.\n"
        f"6. **Nominal Fabrication Parsimony & Ultrathin Metal Budget (Nominal Thicknesses Only)**: nominal total "
        f"stack thickness `<= {max_total_thk_um:.2f} um`, nominal combined metallic layer thickness (sum over `Ag`, "
        f"`Al`, `TiN`, `ITO`) `<= {max_total_metal_nm:.1f} nm`, and at least `{min_distinct}` distinct laboratory "
        f"materials from `{list(_MATERIAL_CATALOG)}`.\n\n"
        f"**Ranking Objective**: Among feasible designs passing all requirements above, candidates are ranked by "
        f"`primary_score = 0.30*wc_r_nir + 0.30*wc_eps_lwir + 0.20*min(wc_se_db/50, 1.2) + 0.20*min(wc_chroma/45, 1.2)`.\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )
    assert_method_neutral(title, field_name="title")
    assert_method_neutral(problem_statement, field_name="problem_statement")

    tags = ["multiband_photonic_rf", "fuchs_sondheimer_thin_metal", "radiative_cooling", "structural_color_ciede"]
    anchors = [
        "Raman et al., Nature 515, 540-544 (2014)",
        "Fan & Li, Nature Photonics 16, 182-190 (2022)",
        "Fuchs (1938) & Sondheimer (1952) Thin-Film Electron Surface Scattering",
    ]
    for c in concepts:
        if c.concept_id and c.concept_id not in tags:
            tags.append(c.concept_id)
        if c.literature_ref:
            for ref_item in (part.strip() for part in c.literature_ref.split(";")):
                if ref_item and ref_item not in anchors:
                    anchors.append(ref_item)

    return SynthesizedDraft(
        family_id="multiband_photonic_thermal_rf_metasurface",
        subdomain="multiphysics_photonic_emc",
        title=title,
        concept_tags=tuple(tags),
        literature_anchors=tuple(anchors),
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=witness_solution,
        witness_metrics=w_eval,
        hardness=hc,
        metadata={"config": config, "golden_seed_id": "gs_human_multiband_photonic_emc"},
    )


_LOW_FID_BASELINE_TEMPLATE = '''"""Track A Low-Fidelity Baseline: Bulk-Drude Normal-Incidence Nominal 4-Regime Model.

Uses the EXACT same public literature material constants (`public_materials.json`) as the
high-fidelity reference evaluator, but makes standard textbook simplifications:
  1. Bulk metal constants ONLY (omits Fuchs-Sondheimer ultrathin surface/grain scattering)
  2. Normal-incidence (0 deg) optical TMM only (omits 30/45 deg angular color shift & 30/55 deg oblique LWIR)
  3. Nominal thicknesses only (omits +/-5% sputtering fabrication tolerance corners)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

__PUBLIC_MATERIALS_LITERAL__

CONFIG = __CONFIG_JSON__
Z0_OHM = 376.730313668


def _sqrt_pos(z: np.ndarray) -> np.ndarray:
    q = np.sqrt(z.astype(np.complex128))
    return np.where(np.imag(q) < 0.0, -q, q)


def _eps_bulk(mat: str, lam_um: np.ndarray) -> np.ndarray:
    props = PUBLIC_MATERIALS[mat]["properties"]
    if props["model"] == "drude_lorentz_metal":
        e_ev = 1.239841984 / np.maximum(lam_um, 1e-6)
        eps = np.full_like(lam_um, complex(props["eps_inf"], 0.0), dtype=np.complex128)
        wp = float(props["wp_ev"])
        gam = float(props["gamma_ev"])  # Bulk damping ONLY (no Fuchs-Sondheimer!)
        eps = eps - (wp * wp) / (e_ev * e_ev + 1j * gam * e_ev)
        for osc in props.get("lorentz_oscillators", ()):
            f_l, w0, g_l = float(osc["f"]), float(osc["w0_ev"]), float(osc["g_ev"])
            eps = eps + (f_l * w0 * w0) / (w0 * w0 - e_ev * e_ev - 1j * g_l * e_ev)
        return eps
    lam2 = lam_um * lam_um
    eps = (
        float(props["eps_inf"])
        + float(props["uv_s"]) / np.maximum(lam2 - float(props["uv_lam_um"]) ** 2, 0.025)
        + float(props.get("k_bg", 1.5e-4)) * 1j
    ).astype(np.complex128)
    for ir in props.get("ir_oscillators", ()):
        w = 1.0 / np.maximum(lam_um, 1e-6)
        l0 = float(ir["lam_um"])
        w0 = 1.0 / l0
        gam = float(ir["gamma_um"]) / (l0 * l0)
        eps = eps + (float(ir["s"]) * w0 * w0) / (w0 * w0 - w * w - 1j * gam * w)
    return eps


def _tmm_normal(lam_um: np.ndarray, mats: list[str], d_nm_list: list[float], n_sub: float = 1.46) -> tuple[np.ndarray, np.ndarray]:
    n_w = len(lam_um)
    n_list = [np.ones(n_w, dtype=np.complex128)]
    for m in mats:
        n_list.append(_sqrt_pos(_eps_bulk(m, lam_um)))
    n_list.append(np.full(n_w, complex(n_sub, 0.0), dtype=np.complex128))
    s11 = np.zeros(n_w, dtype=np.complex128)
    s12 = np.ones(n_w, dtype=np.complex128)
    s21 = np.ones(n_w, dtype=np.complex128)
    s22 = np.zeros(n_w, dtype=np.complex128)
    for i in range(len(n_list) - 1):
        qa, qb = n_list[i], n_list[i + 1]
        r_ab = (qa - qb) / (qa + qb)
        t_ab = 2.0 * qa / (qa + qb)
        t_ba = 2.0 * qb / (qa + qb)
        r_ba = -r_ab
        denom = 1.0 - s22 * r_ab
        s11, s12, s21, s22 = (
            s11 + (s12 * r_ab * s21) / denom,
            (s12 * t_ba) / denom,
            (t_ab * s21) / denom,
            r_ba + (t_ab * s22 * t_ba) / denom,
        )
        if i < len(d_nm_list):
            phi = np.exp(1j * (2.0 * math.pi * float(d_nm_list[i]) * 1e-3 / lam_um) * n_list[i + 1])
            s12, s21, s22 = s12 * phi, s21 * phi, s22 * phi * phi
    r_pow = np.clip(np.real(np.abs(s11) ** 2), 0.0, 1.0)
    t_pow = np.clip(np.real((n_sub / 1.0) * np.abs(s21) ** 2), 0.0, 1.0)
    return r_pow, t_pow


def _rf_se_bulk_db(freqs_ghz: np.ndarray, mats: list[str], d_nm_list: list[float]) -> np.ndarray:
    omega = 2.0 * math.pi * freqs_ghz * 1e9
    eps0, mu0, c0 = 8.8541878128e-12, 4.0e-7 * math.pi, 299792458.0
    a11, a12 = np.ones_like(omega, dtype=np.complex128), np.zeros_like(omega, dtype=np.complex128)
    a21, a22 = np.zeros_like(omega, dtype=np.complex128), np.ones_like(omega, dtype=np.complex128)
    for m, d_nm in zip(mats, d_nm_list):
        props = PUBLIC_MATERIALS[m]["properties"]
        d_m = float(d_nm) * 1e-9
        if props["model"] == "drude_lorentz_metal":
            sigma = float(props["sigma_dc_S_m"])  # Bulk conductivity ONLY (no Fuchs-Sondheimer!)
            gamma = np.sqrt(1j * omega * mu0 * (sigma + 1j * omega * eps0))
            eta = np.sqrt(1j * omega * mu0 / (sigma + 1j * omega * eps0))
        else:
            er = float(props["eps_inf"])
            gamma = 1j * (omega / c0) * math.sqrt(er)
            eta = np.full_like(omega, Z0_OHM / math.sqrt(er), dtype=np.complex128)
        gd = gamma * d_m
        ch, sh = np.cosh(gd), np.sinh(gd)
        a11, a12, a21, a22 = (
            a11 * ch + a12 * (sh / eta),
            a11 * (eta * sh) + a12 * ch,
            a21 * ch + a22 * (sh / eta),
            a21 * (eta * sh) + a22 * ch,
        )
    s21 = 2.0 / (a11 + a12 / Z0_OHM + a21 * Z0_OHM + a22)
    return np.real(-20.0 * np.log10(np.maximum(np.abs(s21), 1e-12)))


def _cie_lab(lam_vis: np.ndarray, r_spec: np.ndarray) -> tuple[float, float, float]:
    lam_nm = lam_vis * 1000.0
    x_bar = (
        1.056 * np.exp(-0.5 * ((lam_nm - 599.8) / np.where(lam_nm < 599.8, 37.9, 31.0)) ** 2)
        + 0.362 * np.exp(-0.5 * ((lam_nm - 442.0) / np.where(lam_nm < 442.0, 16.0, 26.7)) ** 2)
        - 0.065 * np.exp(-0.5 * ((lam_nm - 501.1) / np.where(lam_nm < 501.1, 20.4, 26.2)) ** 2)
    )
    y_bar = (
        0.821 * np.exp(-0.5 * ((lam_nm - 568.8) / np.where(lam_nm < 568.8, 46.9, 40.5)) ** 2)
        + 0.286 * np.exp(-0.5 * ((lam_nm - 530.9) / np.where(lam_nm < 530.9, 16.3, 31.1)) ** 2)
    )
    z_bar = (
        1.217 * np.exp(-0.5 * ((lam_nm - 437.0) / np.where(lam_nm < 437.0, 11.8, 36.0)) ** 2)
        + 0.681 * np.exp(-0.5 * ((lam_nm - 459.0) / np.where(lam_nm < 459.0, 26.0, 13.8)) ** 2)
    )
    d65 = 1.0 - 0.18 * ((lam_nm - 540.0) / 200.0) ** 2
    yn = float(np.sum(y_bar * d65))
    xn, zn = float(np.sum(x_bar * d65)) / max(yn, 1e-9), float(np.sum(z_bar * d65)) / max(yn, 1e-9)
    X = float(np.sum(r_spec * x_bar * d65)) / max(yn, 1e-9)
    Y = float(np.sum(r_spec * y_bar * d65)) / max(yn, 1e-9)
    Z = float(np.sum(r_spec * z_bar * d65)) / max(yn, 1e-9)
    f = lambda t: (t ** (1.0 / 3.0)) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)
    fx, fy, fz = f(max(X / xn, 0.0)), f(max(Y, 0.0)), f(max(Z / zn, 0.0))
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def evaluate_low_fidelity(candidate: dict[str, Any]) -> dict[str, Any]:
    """Fast textbook bulk-Drude normal-incidence baseline evaluator."""
    mats = list(candidate["materials"])
    d_nm = [float(x) for x in candidate["thicknesses_nm"]]
    lam_vis = np.linspace(0.40, 0.72, 17)
    lam_nir = np.linspace(0.78, 2.40, 16)
    lam_ir = np.linspace(8.0, 13.0, 14)
    freqs_rf = np.linspace(0.5, 6.0, 8)
    w_nir = np.exp(-1.15 * (lam_nir - 0.78)); w_nir /= np.sum(w_nir)
    w_ir = (lam_ir ** -5.0) / np.expm1(14387.77 / (lam_ir * 310.0)); w_ir /= np.sum(w_ir)

    r_vis, _ = _tmm_normal(lam_vis, mats, d_nm)
    L0, a0, b0 = _cie_lab(lam_vis, r_vis)
    chroma = math.hypot(a0, b0)
    hue_deg = (math.degrees(math.atan2(b0, a0)) + 360.0) % 360.0
    hue_err = abs(((hue_deg - float(CONFIG["target_hue_deg"]) + 180.0) % 360.0) - 180.0)

    r_nir_spec, _ = _tmm_normal(lam_nir, mats, d_nm)
    r_nir = float(np.sum(r_nir_spec * w_nir))

    r_ir, t_ir = _tmm_normal(lam_ir, mats, d_nm)
    eps_lwir = float(np.sum(np.clip(1.0 - r_ir - t_ir, 0.0, 1.0) * w_ir))
    se_db = float(np.min(_rf_se_bulk_db(freqs_rf, mats, d_nm)))
    score = 0.30 * r_nir + 0.30 * eps_lwir + 0.20 * min(se_db / 50.0, 1.2) + 0.20 * min(chroma / 45.0, 1.2)
    return {
        "model": "low_fidelity_bulk_drude_normal_nominal",
        "primary_score_est": round(float(score), 6),
        "chroma": round(float(chroma), 4),
        "hue_err_deg": round(float(hue_err), 4),
        "r_nir": round(float(r_nir), 5),
        "eps_lwir": round(float(eps_lwir), 5),
        "se_db": round(float(se_db), 4),
        "note": "Omits Fuchs-Sondheimer ultrathin scattering, oblique TE/TM angles, and +/-tol corners.",
    }


if __name__ == "__main__":
    p = Path("candidate.json")
    if p.is_file():
        print(json.dumps(evaluate_low_fidelity(json.loads(p.read_text(encoding="utf-8"))), indent=2))
'''


def upgrade_multiband_emc_to_track_a(draft: SynthesizedDraft) -> SynthesizedDraft:
    """Upgrade a `multiband_photonic_thermal_rf_metasurface` draft to 100% transparent Track A (`whitebox_multifidelity`)."""
    config = dict((draft.metadata or {}).get("config", {}))
    pub_mats = export_public_materials_json(_MATERIAL_CATALOG)
    pub_lit = render_public_materials_python_literal(_MATERIAL_CATALOG, var_name="PUBLIC_MATERIALS")
    low_fid_src = (
        _LOW_FID_BASELINE_TEMPLATE
        .replace("__PUBLIC_MATERIALS_LITERAL__", pub_lit.strip())
        .replace("__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True))
    )

    wb_appendix = (
        "\n\n### Track A Transparent White-Box Physical Model Specification (Zero Hidden Constants)\n"
        "All material parameters are provided verbatim in `/app/public_materials.json` (optical bands use physics `exp(-i*omega*t)` convention with `Im(eps) >= 0`, while the microwave RF ABCD cascade uses standard electrical-engineering `exp(+j*omega*t)` phasors, which yield identical `|S21|` and `SE_dB`). "
        "The high-fidelity reference evaluator uses:\n"
        "- **Photon energy**: `E_eV = 1.239841984 / max(lambda_um, 1e-6)` (matches `public_materials.json` verbatim in both verifier and low-fidelity baseline).\n"
        "- **Metal Drude-Lorentz + Fuchs-Sondheimer scattering** (`Ag`, `Al`, `TiN`, `ITO`): "
        "`fs(d_nm) = 1.0 + 0.375*(1 - p_spec)*(mfp_nm / d_eff) + 0.18*(mfp_nm / d_eff)^1.25` with `d_eff = max(d_nm, 1.5)`; "
        "`gamma_eff = gamma_ev * fs`, `sigma_eff = sigma_dc_S_m / fs`, and "
        "`eps(E) = eps_inf - wp^2/(E^2 + i*gamma_eff*E) + f_l*w0^2/(w0^2 - E^2 - i*g_l*E)`.\n"
        "- **Dielectric Sellmeier + Causal IR Phonons** (`SiO2`, `TiO2`, `Si3N4`, `Al2O3`, `HfO2`, `SiC`): "
        "`eps(lam) = eps_inf + uv_s / max(lam^2 - uv_lam_um^2, 0.025) + 1.5e-4j + sum_j s_j*w0_j^2/(w0_j^2 - w^2 - i*gam_j*w)` "
        "where `w = 1/lam_um`, `w0_j = 1/lam0_j`, `gam_j = gamma_um_j / lam0_j^2`.\n"
        "- **Optical TMM (Redheffer S-Matrix)**: Air incidence `n_0 = 1`, substrate `n_sub = 1.46`, `kz = sqrt(n^2 - sin^2(theta))` (`Im(kz) >= 0`), "
        "`q_TE = kz`, `q_TM = kz / n^2`; interface amplitudes `r_ab = (q_a - q_b)/(q_a + q_b)`, `t_ab = 2*q_a/(q_a + q_b)`, `t_ba = 2*q_b/(q_a + q_b)`, `r_ba = -r_ab`; "
        "Redheffer interface update `denom = 1 - s22*r_ab`, `s11' = s11 + s12*r_ab*s21/denom`, `s12' = s12*t_ba/denom`, `s21' = t_ab*s21/denom`, `s22' = r_ba + t_ab*s22*t_ba/denom`; "
        "interior propagation `phi = exp(i*2*pi*d_um*kz/lam)` (`s12*=phi`, `s21*=phi`, `s22*=phi^2`); "
        "power reflectance `R = clip(|s11|^2, 0, 1)` and transmittance `T = clip(max(0, Re(q_s)/max(Re(q_0), 1e-12))*|s21|^2, 0, 1)`.\n"
        "- **CIE 1931 2-deg & CIELAB Equations** (with `lam_nm = 1000*lam_um`):\n"
        "  - `x_bar = 1.056*exp(-0.5*((lam_nm-599.8)/(37.9 if <599.8 else 31.0))^2) + 0.362*exp(-0.5*((lam_nm-442.0)/(16.0 if <442.0 else 26.7))^2) - 0.065*exp(-0.5*((lam_nm-501.1)/(20.4 if <501.1 else 26.2))^2)`\n"
        "  - `y_bar = 0.821*exp(-0.5*((lam_nm-568.8)/(46.9 if <568.8 else 40.5))^2) + 0.286*exp(-0.5*((lam_nm-530.9)/(16.3 if <530.9 else 31.1))^2)`\n"
        "  - `z_bar = 1.217*exp(-0.5*((lam_nm-437.0)/(11.8 if <437.0 else 36.0))^2) + 0.681*exp(-0.5*((lam_nm-459.0)/(26.0 if <459.0 else 13.8))^2)`\n"
        "  - Smooth daylight `d65 = 1 - 0.18*((lam_nm - 540)/200)^2`, `yn = sum(y_bar*d65)`, white point `(xn, 1, zn) = (sum(x_bar*d65)/yn, 1, sum(z_bar*d65)/yn)`, "
        "`(X, Y, Z) = (sum(R*x_bar*d65), sum(R*y_bar*d65), sum(R*z_bar*d65))/yn`, piecewise `f(t) = t^(1/3)` if `t > 0.008856` else `7.787*t + 16/116`, "
        "`L* = 116*f(Y) - 16`, `a* = 500*(f(X/xn) - f(Y))`, `b* = 200*(f(Y) - f(Z/zn))`.\n"
        "- **NIR & LWIR Weights**: `w_nir ~ exp(-1.15*(lam - 0.78))`; Planck 310 K `w_ir ~ lam^-5 / expm1(14387.77 / (lam * 310.0))`.\n"
        "- **RF Transmission-Line Cascade (`0.5-6.0 GHz`, standard EE `exp(+j*omega*t)` phasor convention)**: Free-space `Z_0 = 376.730313668 Ohm`, per-layer ABCD matrix `[[cosh(g*d), eta*sinh(g*d)], [sinh(g*d)/eta, cosh(g*d)]]` "
        "with metal `gamma = sqrt(+j*omega*mu_0*(sigma_eff + j*omega*eps_0))`, `eta = sqrt(+j*omega*mu_0/(sigma_eff + j*omega*eps_0))`, "
        "dielectric lossless `gamma = +j*(omega/c_0)*sqrt(eps_inf)`, `eta = Z_0 / sqrt(eps_inf)`, and `SE_dB = -20*log10(max(|2/(A + B/Z_0 + C*Z_0 + D)|, 1e-12))`.\n"
        "- **Low-Fidelity Baseline**: `/app/low_fidelity_baseline.py` uses the exact same `public_materials.json` constants with bulk Drude damping/conductivity (no Fuchs-Sondheimer), normal incidence only, and nominal thicknesses only.\n"
    )
    wb_statement = draft.problem_statement.replace(
        "(without percolation or island morphology; exact laboratory optical and RF material constants are calibrated inside the physical oracle)",
        "(without percolation or island morphology; exact literature material constants are provided in `public_materials.json`)",
    ) + wb_appendix
    assert_method_neutral(wb_statement, field_name="problem_statement")

    meta = dict(draft.metadata)
    meta["public_material_ids"] = list(_MATERIAL_CATALOG)
    meta["track"] = TRACK_WHITEBOX_MULTIFIDELITY
    meta["track_b_problem_statement"] = draft.problem_statement
    return SynthesizedDraft(
        family_id=draft.family_id,
        subdomain=draft.subdomain,
        title=draft.title,
        concept_tags=draft.concept_tags,
        literature_anchors=draft.literature_anchors,
        problem_statement=wb_statement,
        candidate_schema=draft.candidate_schema,
        verifier_source=draft.verifier_source,
        witness_solution=draft.witness_solution,
        witness_metrics=draft.witness_metrics,
        hardness=draft.hardness,
        metadata=meta,
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_material_ids=_MATERIAL_CATALOG,
        public_materials=pub_mats,
        low_fidelity_baseline_source=low_fid_src,
    )
