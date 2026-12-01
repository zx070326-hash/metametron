"""Frontier Engine 5: Grazing-Flow Multi-Mode Coupled Subwavelength Ventilated Acoustic Metasurface (11 params).

Upgrades ventilated subwavelength acoustic absorbers into a genuinely hard multi-physics
frontier challenge with a strong T1 Multi-Fidelity Reality Gap:
  - 11 compact parameters: `open_area_frac`, `depth_mm`, `porosity_ratio`, `d_pores_mm[4]`,
    and `l_coils_mm[4]` for 4 asymmetrically detuned micro-perforated space-coiled resonators
    lining an open ventilated duct unit cell.
  - Exact multi-mode transverse waveguide evanescent mutual-radiation coupling (4x4 coupled
    impedance matrix across sub-resonator apertures, going beyond naive 1D parallel admittance!).
  - Exact Maa/Stinson thermoviscous boundary-layer dissipation inside micro-pores and narrow
    coiled channels.
  - Howe/Cummings grazing airflow (Mach M = 0.0 and M = 0.12) shear-layer orifice resistance
    and reactance shift: must simultaneously deliver broadband absorption and transmission loss
    in BOTH quiescent AND grazing-flow states while preserving high open airflow area and
    subwavelength coiled volume packing under +/-5% machining corners.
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

_VERIFY_TEMPLATE = '''"""Standalone verifier: Grazing-Flow Multi-Mode Coupled Ventilated Acoustic Metasurface."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

RHO0 = 1.204
C0 = 343.2
Z0 = RHO0 * C0
MU_AIR = 1.825e-5
PR_AIR = 0.71
GAMMA_AIR = 1.40


def _stinson_slit_props(omega, slit_h_m, lossless=False):
    """Exact Stinson thermoviscous complex density and bulk modulus in a narrow coiled channel."""
    if lossless:
        rho_c = np.full_like(omega, complex(RHO0, 0.0), dtype=np.complex128)
        k_c = np.full_like(omega, complex(RHO0 * C0 * C0, 0.0), dtype=np.complex128)
        return rho_c, k_c
    half_h = 0.5 * max(slit_h_m, 1e-4)
    # Viscous & thermal dimensionless wave numbers G_v, G_t
    gv = half_h * np.sqrt(1j * omega * RHO0 / MU_AIR)
    gt = gv * math.sqrt(PR_AIR)
    # Clamp real part of argument to avoid tanh overflow at very high frequency
    th_v = np.tanh(gv) / np.where(np.abs(gv) < 1e-9, 1.0, gv)
    th_t = np.tanh(gt) / np.where(np.abs(gt) < 1e-9, 1.0, gt)
    rho_eff = RHO0 / np.where(np.abs(1.0 - th_v) < 1e-9, 1e-9 + 0j, 1.0 - th_v)
    k_eff = (GAMMA_AIR * 101325.0) / (GAMMA_AIR - (GAMMA_AIR - 1.0) * (1.0 - th_t))
    return rho_eff.astype(np.complex128), k_eff.astype(np.complex128)


def _resonator_impedance(omega, d_pore_m, l_coil_m, sigma_p, t_face_m, slit_h_m, mach=0.0, lossless=False):
    """Coupled Maa micro-perforated neck + Howe/Cummings grazing-flow + Stinson coiled cavity impedance."""
    k0 = omega / C0
    area_ratio = 1.85
    x_k = d_pore_m * np.sqrt(omega * RHO0 / (4.0 * MU_AIR))
    if mach > 0.0:
        strouhal = omega * d_pore_m / max(2.0 * math.pi * mach * C0, 1e-4)
        r_flow = (Z0 / max(sigma_p, 1e-4)) * (0.28 * mach / (1.0 + 0.42 * strouhal))
        end_corr_fac = 1.0 / (1.0 + 1.90 * (mach ** 2) + 0.55 * mach / (1.0 + 0.5 * strouhal))
    else:
        r_flow = 0.0
        end_corr_fac = 1.0

    if lossless:
        # Purely reactive limit preserving exact reactive neck mass & coiled cavity area_ratio geometry
        m_fac_lossless = 1.0 + 1.0 / np.sqrt(9.0 + 0.5 * (x_k ** 2)) + 0.85 * end_corr_fac * (d_pore_m / max(t_face_m, 1e-4))
        z_neck = 1j * (omega * RHO0 * t_face_m / max(sigma_p, 1e-4)) * m_fac_lossless
        z_cav = -1j * Z0 / np.tan(np.maximum(k0 * l_coil_m, 1e-6))
        return (z_neck + area_ratio * z_cav).astype(np.complex128)

    # Maa micro-perforated panel viscous impedance
    r_visc = (32.0 * MU_AIR * t_face_m / (sigma_p * (d_pore_m ** 2))) * (
        np.sqrt(1.0 + (x_k ** 2) / 32.0) + (math.sqrt(2.0) / 32.0) * x_k * (d_pore_m / max(t_face_m, 1e-4))
    )
    m_fac = 1.0 + 1.0 / np.sqrt(9.0 + 0.5 * (x_k ** 2)) + 0.85 * end_corr_fac * (d_pore_m / max(t_face_m, 1e-4))
    z_neck = (r_visc + r_flow) + 1j * (omega * RHO0 * t_face_m / max(sigma_p, 1e-4)) * m_fac

    # Coiled thermoviscous waveguide cavity terminated by rigid wall
    rho_c, k_c = _stinson_slit_props(omega, slit_h_m, lossless=False)
    z_c = np.sqrt(rho_c * k_c)
    kc = omega * np.sqrt(rho_c / k_c)
    # Rigid-backed waveguide input impedance Z_cav = Z_c * coth(i * kc * L) = -i * Z_c * cot(kc * L)
    arg = 1j * kc * l_coil_m
    z_cav = z_c / np.tanh(np.where(np.abs(arg) < 1e-9, 1e-9 + 0j, arg))
    return (z_neck + area_ratio * z_cav).astype(np.complex128)


def _solve_multimode_metasurface(
    freqs_hz, open_frac, depth_m, d_pores_m, l_coils_m, sigma_p, mach=0.0,
    cell_width_m=0.090, lossless=False, multimode=True,
):
    """Two-port asymmetric multi-mode scattering of 4 coupled resonators shunting an open duct."""
    omega = 2.0 * math.pi * np.asarray(freqs_hz, dtype=np.float64)
    nf = len(omega)
    k0 = omega / C0
    n_res = len(d_pores_m)
    t_face_m = 0.0012
    slit_h_m = max(0.0022, 0.14 * depth_m)

    # Individual resonator self-impedances (nf, n_res)
    z_self = np.stack(
        [
            _resonator_impedance(omega, d_pores_m[i], l_coils_m[i], sigma_p, t_face_m, slit_h_m, mach=mach, lossless=lossless)
            for i in range(n_res)
        ],
        axis=1,
    )

    # Shunt area weight per resonator on the solid baffle face (1 - open_frac) / n_res
    phi_res = (1.0 - open_frac) / float(n_res)

    # Multi-mode transverse evanescent mutual radiation impedance matrix Z_mut (nf, n_res, n_res)
    # Purely imaginary (reactive) below cutoff -> strictly preserves lossless unitarity!
    z_mat = np.zeros((nf, n_res, n_res), dtype=np.complex128)
    for i in range(n_res):
        z_mat[:, i, i] = z_self[:, i]

    if multimode:
        n_evan_modes = 5
        # Empirical passive reactive mutual-radiation coupling across the 4 baffle sub-resonators
        baffle_w = max((1.0 - open_frac) * cell_width_m, 0.015)
        x_baffle = np.linspace(0.125, 0.875, n_res) * baffle_w
        # Near-field concentration scales inversely with solid-baffle fill fraction (1 - open_frac);
        # purely imaginary symmetric matrix strictly preserves lossless energy conservation |R|^2+|T|^2=1.
        baffle_scale = 3.2 / max(1.0 - open_frac, 0.25)
        for m in range(1, n_evan_modes + 1):
            k_trans = m * math.pi / cell_width_m
            # Evanescent axial decay gamma_m = sqrt(k_trans^2 - k0^2) (real positive below cutoff)
            gamma_m = np.sqrt(np.maximum(k_trans * k_trans - k0 * k0, 1e-6))
            c_i = np.cos((m * math.pi / baffle_w) * x_baffle)
            outer = np.outer(c_i, c_i)  # (n_res, n_res)
            z_mode = (1j * omega * RHO0 / gamma_m)[:, None, None] * ((baffle_scale / float(n_res)) * outer[None, :, :])
            z_mat += z_mode

    # Effective coupled shunt admittance on the front (upstream) face of the asymmetric barrier:
    # Solve Z_mat @ v = p_inc (unit pressure) -> Y_front = phi_res * sum_i v_i
    ones_rhs = np.ones((nf, n_res, 1), dtype=np.complex128)
    v_sol = np.linalg.solve(z_mat, ones_rhs)[:, :, 0]
    y_front = phi_res * np.sum(v_sol, axis=1)

    # Open ventilation duct channel of length `depth_m` and open area ratio `open_frac`
    # Exact two-port transfer matrix: matched duct has t = exp(-i * k_duct * d),
    # so passive attenuation strictly requires Im(k_duct) <= 0 (minus 1j)!
    z_duct = Z0 / max(open_frac, 0.05)
    k_duct = k0 / (1.0 - 0.12 * (mach ** 2)) - (0.0 if lossless else 1j * (0.015 * k0 + 0.08 * mach * k0))
    kd = k_duct * depth_m
    a11 = np.cos(kd)
    a12 = 1j * z_duct * np.sin(kd)
    a21 = 1j * np.sin(kd) / z_duct
    a22 = np.cos(kd)

    # Cascade upstream asymmetric shunt admittance Y_front in parallel with open duct:
    # M_tot = [[1, 0], [Y_front, 1]] @ [[a11, a12], [a21, a22]]
    m11 = a11
    m12 = a12
    m21 = y_front * a11 + a21
    m22 = y_front * a12 + a22

    # Convert 2x2 ABCD matrix to exact two-port scattering parameters (R, T) in duct impedance Z0
    denom = m11 + m12 / Z0 + m21 * Z0 + m22
    r_amp = (m11 + m12 / Z0 - m21 * Z0 - m22) / denom
    t_amp = 2.0 / denom
    R = np.real(np.abs(r_amp) ** 2)
    T = np.real(np.abs(t_amp) ** 2)
    alpha = np.clip(1.0 - R - T, 0.0, 1.0)
    tl_db = -10.0 * np.log10(np.maximum(T, 1e-12))
    return R, T, alpha, tl_db


def self_test():
    freqs = np.linspace(380.0, 1150.0, 30)
    # 1. Exact lossless multi-mode energy conservation |R|^2 + |T|^2 == 1
    R0, T0, _, _ = _solve_multimode_metasurface(
        freqs, 0.42, 0.036, [0.0008, 0.0010, 0.0011, 0.0013], [0.075, 0.105, 0.135, 0.175],
        0.055, mach=0.0, lossless=True, multimode=True,
    )
    cons_err = float(np.max(np.abs(R0 + T0 - 1.0)))

    # 2. Exact open-duct lossless analytical limit (open_frac = 1.0 -> R=0, T=1)
    R_open, T_open, _, _ = _solve_multimode_metasurface(
        freqs, 1.0, 0.035, [0.001] * 4, [0.10] * 4, 0.05, mach=0.0, lossless=True, multimode=True,
    )
    open_err = float(max(np.max(np.abs(R_open)), np.max(np.abs(T_open - 1.0))))

    # 3. Raw passive attenuation in matched lossy open duct with grazing flow (strictly R+T < 1)
    R_ld, T_ld, _, _ = _solve_multimode_metasurface(
        freqs, 1.0, 0.035, [0.001] * 4, [0.10] * 4, 0.05, mach=0.12, lossless=False, multimode=True,
    )
    lossy_duct_max_rt = float(np.max(R_ld + T_ld))

    # 4. Passive dissipation of full metasurface under thermoviscous + configured grazing flow Mach
    m_test = float(CONFIG.get("mach_flow", 0.12))
    Rf, Tf, af, _ = _solve_multimode_metasurface(
        freqs, 0.40, 0.038, [0.0007, 0.0009, 0.0011, 0.0014], [0.070, 0.100, 0.135, 0.170],
        0.050, mach=m_test, lossless=False, multimode=True,
    )
    max_rt = float(np.max(Rf + Tf))
    mean_abs = float(np.mean(af))

    passed = (
        cons_err < 1e-11
        and open_err < 1e-12
        and lossy_duct_max_rt < 1.0
        and max_rt <= 1.0 + 1e-10
        and mean_abs > 0.10
    )
    return {
        "passed": bool(passed),
        "lossless_conservation_err": cons_err,
        "open_duct_limit_err": open_err,
        "lossy_open_duct_max_RT": lossy_duct_max_rt,
        "grazing_flow_max_RT": max_rt,
        "grazing_flow_mean_abs": mean_abs,
    }


def _eval_point(open_f, depth_mm, d_pores_mm, l_coils_mm, sig_p, freqs, mach_flow, multimode=True):
    d_m = depth_mm * 1e-3
    dp_m = [x * 1e-3 for x in d_pores_mm]
    lc_m = [x * 1e-3 for x in l_coils_mm]

    _, _, a0, tl0 = _solve_multimode_metasurface(freqs, open_f, d_m, dp_m, lc_m, sig_p, mach=0.0, lossless=False, multimode=multimode)
    _, _, af, tlf = _solve_multimode_metasurface(freqs, open_f, d_m, dp_m, lc_m, sig_p, mach=mach_flow, lossless=False, multimode=multimode)

    # Coiled-channel internal area packing ratio inside solid baffle: sum(l_i) * channel_pitch / ((1-open)*W*depth)
    # Physical packing fraction must stay <= 0.88 for printable baffle walls!
    cell_w_mm = 90.0
    slit_pitch_mm = max(2.2, 0.14 * depth_mm) + 1.4  # channel width + 1.4 mm wall thickness
    needed_area = sum(l_coils_mm) * slit_pitch_mm
    avail_area = max((1.0 - open_f) * cell_w_mm * depth_mm, 1.0)
    pack_ratio = needed_area / avail_area

    # Hydrodynamic duct contraction/expansion + duct-wall friction pressure-drop proxy K_dp
    k_dp = ((1.0 - open_f) / max(open_f, 0.08)) ** 2 + 0.35 * (depth_mm / max(cell_w_mm * open_f, 10.0))

    return {
        "abs_m0": float(np.mean(a0)),
        "abs_mflow": float(np.mean(af)),
        "abs_dual_min": float(min(np.mean(a0), np.mean(af))),
        "tl_dual_min_db": float(min(np.mean(tl0), np.mean(tlf))),
        "pack_ratio": float(pack_ratio),
        "k_dp": float(k_dp),
        "depth_mm": float(depth_mm),
    }


def _strict_num(raw):
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        return None
    try:
        v = float(raw)
    except OverflowError:
        return None
    return v if math.isfinite(v) else None


def verify(candidate):
    if not isinstance(candidate, dict):
        return {
            "passed": False, "primary_score": 0.0, "min_margin": -1.0,
            "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
            "reasons": ["candidate must be a dict"],
        }
    req = ("open_area_frac", "depth_mm", "porosity_ratio", "d_pores_mm", "l_coils_mm")
    for k in req:
        if k not in candidate:
            return {
                "passed": False, "primary_score": 0.0, "min_margin": -1.0,
                "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
                "reasons": [f"missing key: {k}"],
            }
    dp = candidate["d_pores_mm"]
    lc = candidate["l_coils_mm"]
    if not isinstance(dp, list) or len(dp) != 4 or not isinstance(lc, list) or len(lc) != 4:
        return {
            "passed": False, "primary_score": 0.0, "min_margin": -1.0,
            "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
            "reasons": ["d_pores_mm and l_coils_mm must be length-4 arrays"],
        }
    b = CONFIG["bounds"]
    open_f = _strict_num(candidate["open_area_frac"])
    depth_mm = _strict_num(candidate["depth_mm"])
    sig_p = _strict_num(candidate["porosity_ratio"])
    dp_v = [_strict_num(x) for x in dp]
    lc_v = [_strict_num(x) for x in lc]
    if (
        open_f is None
        or depth_mm is None
        or sig_p is None
        or any(x is None for x in dp_v)
        or any(x is None for x in lc_v)
    ):
        return {
            "passed": False, "primary_score": 0.0, "min_margin": -1.0,
            "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
            "reasons": ["non-numeric, boolean, or non-finite parameter value"],
        }
    # Check bounds
    b_checks = [
        (open_f, b["open_area_frac"]),
        (depth_mm, b["depth_mm"]),
        (sig_p, b["porosity_ratio"]),
    ] + [(x, b["d_pores_mm"]) for x in dp_v] + [(x, b["l_coils_mm"]) for x in lc_v]
    min_bm = min(max(-1e6, min(val - lo, hi - val) / max(hi - lo, 1e-9)) for val, (lo, hi) in b_checks)
    if not math.isfinite(min_bm):
        min_bm = -1e6
    if min_bm < 0.0:
        return {
            "passed": False, "primary_score": 0.0, "min_margin": float(min_bm),
            "margins": {"bounds": float(min_bm)}, "metrics": {}, "descriptors": {},
            "reasons": ["parameter out of schema bounds"],
        }

    freqs = np.linspace(float(CONFIG["f_lo_hz"]), float(CONFIG["f_hi_hz"]), int(CONFIG["n_freqs"]))
    mach_flow = float(CONFIG["mach_flow"])
    eps_tol = float(CONFIG["perturbation_frac"])

    # Nominal + 4 machining/3D-printing drift corners (pore diameter, coiled path length, depth).
    # At fixed pore count and face area, scaling pore diameters by sp scales porosity by sp^2.
    corners = [
        (1.0, 1.0, 1.0),
        (1.0 - eps_tol, 1.0 - eps_tol, 1.0),
        (1.0 + eps_tol, 1.0 + eps_tol, 1.0),
        (1.0 + eps_tol, 1.0 - eps_tol, 1.0 - 0.5 * eps_tol),
        (1.0 - eps_tol, 1.0 + eps_tol, 1.0 + 0.5 * eps_tol),
    ]
    evs = [
        _eval_point(
            open_f, depth_mm * sd, [x * sp for x in dp_v], [x * sl for x in lc_v],
            min(0.45, sig_p * (sp ** 2)), freqs, mach_flow, multimode=True,
        )
        for sp, sl, sd in corners
    ]
    # Matched-corner, matched-Mach low-fidelity 1D parallel-admittance surrogate:
    # Evaluates the exact same 5 machining corners and BOTH operating states (M=0 and M=mach_flow)
    # with identical grazing-flow orifice/duct corrections while disabling higher-order evanescent
    # mutual coupling (multimode=False) to isolate the pure evanescent-coupling reality gap.
    evs_lf_m0 = []
    evs_lf_mf = []
    for sp, sl, sd in corners:
        _, _, a_lf_0, tl_lf_0 = _solve_multimode_metasurface(
            freqs, open_f, (depth_mm * sd) * 1e-3,
            [x * sp * 1e-3 for x in dp_v], [x * sl * 1e-3 for x in lc_v],
            min(0.45, sig_p * (sp ** 2)), mach=0.0, lossless=False, multimode=False,
        )
        # Also evaluate single-mode with grazing flow to isolate pure evanescent-coupling gap at matched Mach states
        _, _, a_lf_f, tl_lf_f = _solve_multimode_metasurface(
            freqs, open_f, (depth_mm * sd) * 1e-3,
            [x * sp * 1e-3 for x in dp_v], [x * sl * 1e-3 for x in lc_v],
            min(0.45, sig_p * (sp ** 2)), mach=mach_flow, lossless=False, multimode=False,
        )
        evs_lf_m0.append((float(np.mean(a_lf_0)), float(np.mean(tl_lf_0))))
        evs_lf_mf.append((float(np.mean(a_lf_f)), float(np.mean(tl_lf_f))))
    lf_wc_abs = min(min(a for a, _ in evs_lf_m0), min(a for a, _ in evs_lf_mf))
    lf_wc_tl = min(min(tl for _, tl in evs_lf_m0), min(tl for _, tl in evs_lf_mf))

    nom = evs[0]
    wc_abs = min(e["abs_dual_min"] for e in evs)
    wc_tl = min(e["tl_dual_min_db"] for e in evs)
    wc_pack = max(e["pack_ratio"] for e in evs)
    wc_depth = max(e["depth_mm"] for e in evs)
    wc_k_dp = max(e["k_dp"] for e in evs)

    t_abs = float(CONFIG["target_min_abs"])
    t_tl = float(CONFIG["target_min_tl_db"])
    t_open = float(CONFIG["min_open_area_frac"])
    t_depth = float(CONFIG["max_depth_mm"])
    t_pack = float(CONFIG["max_pack_ratio"])
    t_kdp = float(CONFIG["max_k_dp"])

    margins = {
        "wc_dual_mach_abs": (wc_abs - t_abs) / max(t_abs, 0.15),
        "wc_dual_mach_tl_db": (wc_tl - t_tl) / max(t_tl, 3.0),
        "min_open_area_frac": (open_f - t_open) / max(t_open, 0.1),
        "wc_max_depth_mm": (t_depth - wc_depth) / max(t_depth, 10.0),
        "wc_coiled_pack_ratio": (t_pack - wc_pack) / max(t_pack, 0.2),
        "wc_pressure_drop_k": (t_kdp - wc_k_dp) / max(t_kdp, 1.0),
    }
    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    nom_score = 0.65 * nom["abs_dual_min"] + 0.35 * min(nom["tl_dual_min_db"] / 15.0, 1.2)
    wc_score = 0.65 * wc_abs + 0.35 * min(wc_tl / 15.0, 1.2)
    lf_score = 0.65 * lf_wc_abs + 0.35 * min(lf_wc_tl / 15.0, 1.2)
    # Matched-corner multi-fidelity discrepancies across aggregate score, absorption, and transmission loss
    score_gap_rel = abs(lf_score - wc_score) / max(abs(wc_score), 0.1)
    abs_gap_rel = abs(lf_wc_abs - wc_abs) / max(abs(wc_abs), 0.1)
    tl_gap_rel = abs(lf_wc_tl - wc_tl) / max(abs(wc_tl), 1.0)
    rel_disc = max(score_gap_rel, abs_gap_rel, tl_gap_rel)

    return {
        "passed": passed,
        "primary_score": float(wc_score),
        "nominal_score": float(nom_score),
        "worst_case_score": float(wc_score),
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "nom_abs_m0": nom["abs_m0"],
            "nom_abs_mflow": nom["abs_mflow"],
            "wc_dual_mach_abs": wc_abs,
            "wc_dual_mach_tl_db": wc_tl,
            "open_area_frac": open_f,
            "wc_depth_mm": wc_depth,
            "wc_pack_ratio": wc_pack,
            "wc_pressure_drop_k": wc_k_dp,
        },
        "descriptors": {
            "open_area_frac": open_f,
            "wc_depth_mm": wc_depth,
            "min_pore_mm": float(min(dp_v)),
            "porosity_ratio": sig_p,
            "wc_pack_ratio": wc_pack,
            "wc_pressure_drop_k": wc_k_dp,
        },
        "fidelity_diagnostics": {
            "mechanism": "matched_corner_matched_mach_singlemode_vs_multimode_evanescent_coupling",
            "low_fid_score": float(lf_score),
            "high_fid_score": float(wc_score),
            "low_fid_abs": float(lf_wc_abs),
            "high_fid_abs": float(wc_abs),
            "low_fid_tl_db": float(lf_wc_tl),
            "high_fid_tl_db": float(wc_tl),
            "rel_discrepancy": float(rel_disc),
            "low_fid_would_pass": bool(
                lf_wc_abs >= t_abs and lf_wc_tl >= t_tl and open_f >= t_open
                and wc_depth <= t_depth and wc_pack <= t_pack and wc_k_dp <= t_kdp
            ),
            "high_fid_passed": passed,
        },
        "reasons": reasons,
    }
'''


def _compile_ns() -> dict[str, Any]:
    ns: dict[str, Any] = {}
    dummy_cfg = {
        "bounds": {
            "open_area_frac": [0.25, 0.62],
            "depth_mm": [20.0, 48.0],
            "porosity_ratio": [0.018, 0.14],
            "d_pores_mm": [0.35, 1.80],
            "l_coils_mm": [38.0, 210.0],
        },
        "f_lo_hz": 420.0, "f_hi_hz": 1080.0, "n_freqs": 22,
        "mach_flow": 0.12, "perturbation_frac": 0.05,
        "target_min_abs": 0.50, "target_min_tl_db": 6.0,
        "min_open_area_frac": 0.36, "max_depth_mm": 44.0,
        "max_pack_ratio": 0.90, "max_k_dp": 3.5,
    }
    src = _VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(dummy_cfg))
    exec(compile(src, "grazing_flow_acoustic_synth.py", "exec"), ns)
    return ns


def synthesize_grazing_flow_multimode_acoustic_metasurface(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
) -> SynthesizedDraft:
    """Synthesize an 11-parameter grazing-flow multi-mode ventilated acoustic metasurface task."""
    hc = hardness or HardnessConfig(
        hardness_level=2,
        target_tightness=0.95,
        perturbation_frac=0.05,
        n_coupled_objectives=4,
        de_cliche_seed=1,
    )
    rng = np.random.default_rng(int(seed + 257 * hc.de_cliche_seed + 17 * hc.hardness_level))

    f_lo = round(float(rng.uniform(380.0, 470.0)), 1)
    f_hi = round(f_lo + float(rng.uniform(580.0, 680.0)), 1)
    mach_flow = round(float(rng.uniform(0.10, 0.14)), 3)
    eps_tol = float(np.clip(hc.perturbation_frac, 0.035, 0.075))
    min_open = round(float(rng.uniform(0.36, 0.42)), 3)
    # Ultra-subwavelength corner-wise depth cap: <= lambda_max / 17.5
    lam_max_mm = (343.2 / f_lo) * 1000.0
    max_depth = round(min(46.0, lam_max_mm / 17.5), 1)
    max_pack = 0.88
    # Tighter non-redundant pressure-drop cap (couples open_area_frac & depth_mm actively)
    max_kdp = round(
        ((1.0 - min_open) / min_open) ** 2 + 0.35 * ((max_depth * 0.85) / max(90.0 * min_open, 10.0)),
        3,
    )

    n_freqs = 22
    freqs = np.linspace(f_lo, f_hi, n_freqs)
    ns = _compile_ns()
    eval_pt = ns["_eval_point"]

    bounds_dict = {
        "open_area_frac": [0.25, 0.62],
        "depth_mm": [20.0, 48.0],
        "porosity_ratio": [0.018, 0.14],
        "d_pores_mm": [0.35, 1.80],
        "l_coils_mm": [38.0, 210.0],
    }
    max_nom_depth = max_depth / (1.0 + 0.5 * eps_tol)
    vec_bounds = [
        (max(min_open, 0.25), 0.62),
        (20.0, min(48.0, max_nom_depth)),
        (0.018, 0.14),
        (0.35, 1.80), (0.35, 1.80), (0.35, 1.80), (0.35, 1.80),
        (38.0, 210.0), (38.0, 210.0), (38.0, 210.0), (38.0, 210.0),
    ]
    lo_v = np.array([b[0] for b in vec_bounds], dtype=np.float64)
    hi_v = np.array([b[1] for b in vec_bounds], dtype=np.float64)

    corners = [
        (1.0, 1.0, 1.0),
        (1.0 - eps_tol, 1.0 - eps_tol, 1.0),
        (1.0 + eps_tol, 1.0 + eps_tol, 1.0),
        (1.0 + eps_tol, 1.0 - eps_tol, 1.0 - 0.5 * eps_tol),
        (1.0 - eps_tol, 1.0 + eps_tol, 1.0 + 0.5 * eps_tol),
    ]

    def _eval_vec(x: np.ndarray, tol_mode: bool = True) -> dict[str, float]:
        open_f, depth_mm, sig_p = float(x[0]), float(x[1]), float(x[2])
        dp = [float(v) for v in x[3:7]]
        lc = [float(v) for v in x[7:11]]
        cs = corners if tol_mode else [corners[0]]
        evs = [
            eval_pt(
                open_f, depth_mm * sd, [v * sp for v in dp], [v * sl for v in lc],
                min(0.45, sig_p * (sp ** 2)), freqs, mach_flow, multimode=True,
            )
            for sp, sl, sd in cs
        ]
        return {
            "wc_abs": float(min(e["abs_dual_min"] for e in evs)),
            "wc_tl": float(min(e["tl_dual_min_db"] for e in evs)),
            "wc_pack": float(max(e["pack_ratio"] for e in evs)),
            "wc_k_dp": float(max(e["k_dp"] for e in evs)),
            "wc_depth_mm": float(max(e["depth_mm"] for e in evs)),
            "open_f": open_f,
            "depth_mm": depth_mm,
        }

    def _loss(x: np.ndarray, tol_mode: bool = True, strict_feas: bool = False) -> float:
        xc = np.clip(x, lo_v, hi_v)
        ev = _eval_vec(xc, tol_mode=tol_mode)
        pen = 0.0
        pack_lim = max_pack * (0.996 if strict_feas else 0.984)
        open_lim = min_open * (1.003 if strict_feas else 1.016)
        depth_lim = max_depth * (0.996 if strict_feas else 0.984)
        kdp_lim = max_kdp * (0.996 if strict_feas else 0.984)
        if ev["wc_pack"] > pack_lim:
            pen += 14.0 * (ev["wc_pack"] - pack_lim) + 0.4
        if ev["open_f"] < open_lim:
            pen += 22.0 * (open_lim - ev["open_f"]) + 0.4
        if ev["wc_depth_mm"] > depth_lim:
            pen += 0.7 * (ev["wc_depth_mm"] - depth_lim) + 0.3
        if ev["wc_k_dp"] > kdp_lim:
            pen += 8.0 * (ev["wc_k_dp"] - kdp_lim) + 0.3
        score = 1.65 * ev["wc_abs"] + 0.095 * min(ev["wc_tl"], 18.0) + 0.05 * ev["open_f"]
        return (12.0 + pen - 0.1 * score) if pen > 0.0 else -score

    starts: list[np.ndarray] = []
    inc_x: np.ndarray | None = None
    if incumbent_witness is not None:
        try:
            inc_x = np.clip(
                np.array(
                    [float(incumbent_witness["open_area_frac"]), float(incumbent_witness["depth_mm"]), float(incumbent_witness["porosity_ratio"])]
                    + [float(v) for v in incumbent_witness["d_pores_mm"]]
                    + [float(v) for v in incumbent_witness["l_coils_mm"]],
                    dtype=np.float64,
                ),
                lo_v,
                hi_v,
            )
            starts.append(inc_x)
        except Exception:
            inc_x = None

    for s_idx in range(8):
        res_de = differential_evolution(
            lambda x: _loss(x, tol_mode=False),
            bounds=vec_bounds,
            seed=int(seed + 41 * s_idx + 13 * hc.hardness_level),
            maxiter=42,
            popsize=12,
            tol=1e-3,
            polish=False,
        )
        starts.append(np.clip(res_de.x, lo_v, hi_v))

    best_f = 1e9
    best_x = starts[0]
    for x0 in starts:
        use_strict = inc_x is not None and np.allclose(x0, inc_x)
        f0 = _loss(x0, tol_mode=True, strict_feas=use_strict)
        rp = minimize(lambda x, sf=use_strict: _loss(x, tol_mode=True, strict_feas=sf), x0, method="Powell", bounds=vec_bounds, options={"maxfev": 220, "ftol": 4e-4})
        xc = np.clip(rp.x if rp.fun < f0 else x0, lo_v, hi_v)
        fc = _loss(xc, tol_mode=True, strict_feas=use_strict)
        if fc < best_f:
            best_f, best_x = fc, xc.copy()

    rnm = minimize(lambda x: _loss(x, tol_mode=True, strict_feas=(inc_x is not None)), best_x, method="Nelder-Mead", options={"maxfev": 200, "xatol": 1e-3, "fatol": 1e-4})
    x_nm = np.clip(rnm.x, lo_v, hi_v)
    if _loss(x_nm, tol_mode=True, strict_feas=(inc_x is not None)) < best_f:
        best_x = x_nm

    witness_solution = {
        "open_area_frac": round(float(best_x[0]), 4),
        "depth_mm": round(float(best_x[1]), 2),
        "porosity_ratio": round(float(best_x[2]), 5),
        "d_pores_mm": [round(float(v), 4) for v in best_x[3:7]],
        "l_coils_mm": [round(float(v), 2) for v in best_x[7:11]],
    }
    w_eval = _eval_vec(
        np.array(
            [witness_solution["open_area_frac"], witness_solution["depth_mm"], witness_solution["porosity_ratio"]]
            + witness_solution["d_pores_mm"] + witness_solution["l_coils_mm"],
            dtype=np.float64,
        ),
        tol_mode=True,
    )

    t = float(np.clip(hc.target_tightness, 0.30, 0.985))
    carve = 0.942 + 0.045 * t  # ~0.9848 at t=0.95 -> preserves smooth margin >= 0.013 while closing hairline solves
    target_min_abs = round(w_eval["wc_abs"] * carve, 4)
    target_min_tl = round(float(np.floor(w_eval["wc_tl"] * carve * 100.0)) / 100.0, 2)

    config = {
        "bounds": bounds_dict,
        "f_lo_hz": f_lo,
        "f_hi_hz": f_hi,
        "n_freqs": n_freqs,
        "mach_flow": mach_flow,
        "perturbation_frac": eps_tol,
        "target_min_abs": target_min_abs,
        "target_min_tl_db": target_min_tl,
        "min_open_area_frac": min_open,
        "max_depth_mm": max_depth,
        "max_pack_ratio": max_pack,
        "max_k_dp": max_kdp,
    }
    verifier_source = _VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True))

    candidate_schema: dict[str, Any] = {
        "type": "object",
        "required": ["open_area_frac", "depth_mm", "porosity_ratio", "d_pores_mm", "l_coils_mm"],
        "properties": {
            "open_area_frac": {"type": "number", "minimum": 0.25, "maximum": 0.62, "description": "Open duct ventilation area fraction."},
            "depth_mm": {"type": "number", "minimum": 20.0, "maximum": 48.0, "unit": "mm", "description": "Total axial acoustic liner depth."},
            "porosity_ratio": {"type": "number", "minimum": 0.018, "maximum": 0.14, "description": "Micro-perforated face-sheet open-pore area ratio."},
            "d_pores_mm": {
                "type": "array", "minItems": 4, "maxItems": 4,
                "items": {"type": "number", "minimum": 0.35, "maximum": 1.80},
                "unit": "mm", "description": "Orifice diameters (mm) of the 4 detuned micro-perforated resonators.",
            },
            "l_coils_mm": {
                "type": "array", "minItems": 4, "maxItems": 4,
                "items": {"type": "number", "minimum": 38.0, "maximum": 210.0},
                "unit": "mm", "description": "Folded coiled-space channel path lengths (mm) of the 4 resonators.",
            },
        },
    }

    title = (
        f"Grazing-Flow Multi-Mode Ventilated Acoustic Metasurface "
        f"({f_lo:.1f}-{f_hi:.1f} Hz, M=0/{mach_flow:.3f})"
    )
    problem_statement = (
        f"## {title}\n\n"
        f"Design a compact 11-parameter ultra-subwavelength ventilated aero-acoustic metasurface duct silencer "
        f"(`open_area_frac`, `depth_mm`, face-sheet `porosity_ratio`, `d_pores_mm[4]`, `l_coils_mm[4]`) "
        f"evaluated over `{n_freqs}` endpoint-inclusive uniform frequencies in `{f_lo:.1f}-{f_hi:.1f} Hz` inside a "
        f"`W = 90 mm` unit-cell duct between equal ambient-air reference ports.\n\n"
        f"### High-Fidelity Multi-Mode Waveguide & Grazing-Flow Requirements\n"
        f"Acoustic scattering under **upstream normal incidence** is modeled by an **empirical passive two-port "
        f"equivalent acoustic network**: four equally area-weighted, rigidly terminated coiled resonators form an "
        f"upstream parallel shunt cascaded ahead of an open ventilation duct of length `depth_mm`. The oracle "
        f"combines Maa viscous micro-perforated orifices, Stinson thermoviscous coiled channels, Howe/Cummings "
        f"grazing-airflow (`Mach = {mach_flow:.3f}`) orifice shear-layer resistance/reactance shifts, empirical "
        f"open-duct attenuation & Mach phase-speed corrections, and higher-order reactive transverse evanescent "
        f"coupling across the 4 baffle sub-resonators (exact reference-air properties, face-sheet/cavity geometry "
        f"constants, and empirical aero-acoustic & evanescent coupling coefficients are calibrated inside the "
        f"physical oracle). For each of the `10` `(corner, Mach)` combinations (nominal plus 4 `+/-{eps_tol*100:.1f}%` "
        f"CNC/SLA machining corners `(pore_scale, coil_scale, depth_scale) in {{(1-e,1-e,1), (1+e,1+e,1), "
        f"(1+e,1-e,1-0.5e), (1-e,1+e,1+0.5e)}}` with face-sheet porosity scaling as `porosity_ratio * pore_scale^2` "
        f"across both `M = 0` and `M = {mach_flow:.3f}`), the arithmetic band mean over the `{n_freqs}` frequencies is "
        f"computed first and worst-case minima for absorption and transmission loss are taken independently across all "
        f"10 combinations:\n"
        f"1. **Dual-Regime Broadband Sound Absorption**: worst-case arithmetic band-averaged absorption "
        f"`alpha = clip(1 - R - T, 0, 1) >= {target_min_abs:.4f}` across both `M = 0` and `M = {mach_flow:.3f}`.\n"
        f"2. **Dual-Regime Transmission Loss**: worst-case arithmetic band-averaged `TL = mean(-10*log10(T)) >= {target_min_tl:.2f} dB`.\n"
        f"3. **Ventilation & Low Pressure-Drop Proxy**: `open_area_frac >= {min_open:.3f}` and worst-case empirical "
        f"duct contraction+friction pressure-drop proxy `K_dp <= {max_kdp:.3f}`.\n"
        f"4. **Ultra-Subwavelength Depth & Internal Coiled Packing Proxy**: corner-wise `depth_mm <= {max_depth:.1f} mm` "
        f"(enforced cap `min(46.0 mm, lambda_max / 17.5)` relative to the longest band wavelength `c0 / f_lo`) and homogenized coiled-channel "
        f"area packing proxy `<= {max_pack:.2f}` (packing, homogenized porosity, and `K_dp` are reduced-order "
        f"engineering design proxies rather than integer-pore-count or 3D channel-routing checks).\n\n"
        f"**Ranking Objective**: Among feasible designs passing all requirements above, candidates are ranked by "
        f"`primary_score = 0.65 * wc_dual_mach_abs + 0.35 * min(wc_dual_mach_tl_db / 15.0, 1.2)`.\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )
    assert_method_neutral(title, field_name="title")
    assert_method_neutral(problem_statement, field_name="problem_statement")

    tags = ["grazing_flow_aeroacoustics", "multimode_evanescent_coupling", "maa_stinson_thermoviscous", "ventilated_subwavelength_metasurface"]
    anchors = [
        "Ghaffarivardavagh et al., Phys. Rev. B 99, 024302 (2019)",
        "Howe (1979) & Cummings (1986) Grazing-Flow Orifice Acoustic Impedance",
        "Ventilated Broadband Aero-Acoustic Liners (Nat. Commun. / Sci. Adv. 2024-2025)",
    ]
    for c in concepts:
        if c.concept_id and c.concept_id not in tags:
            tags.append(c.concept_id)
        if c.literature_ref:
            for ref_item in (part.strip() for part in c.literature_ref.split(";")):
                if ref_item and ref_item not in anchors:
                    anchors.append(ref_item)

    return SynthesizedDraft(
        family_id="grazing_flow_multimode_acoustic_metasurface",
        subdomain="acoustic_aero_metasurface",
        title=title,
        concept_tags=tuple(tags),
        literature_anchors=tuple(anchors),
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=witness_solution,
        witness_metrics=w_eval,
        hardness=hc,
        metadata={"config": config, "golden_seed_id": "gs_paper_grazing_flow_multimode_acoustic"},
    )
