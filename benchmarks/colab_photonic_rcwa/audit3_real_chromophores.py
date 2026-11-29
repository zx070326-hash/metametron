"""Audit 3: Real Published Narrowband Absorber Benchmark (Tier C of the Physical Realism Ladder).

Benchmarks realistic room-temperature molecular & quantum-confined absorbers embedded in PDMS
on top of the exact v3-5L stack:
  pPDMS(f_air=0.60, 2.2 um) / Chromophore-PDMS(13.8 um) / Ag(60 nm) / Al2O3(2.5 nm) / Al(100 nm)

Every absorber uses a strictly causal complex permittivity (Im(eps) >= 0) across 0.28-25 um:
  - C1a: Single/Dual Cyanine J-Aggregate Excitons (FWHM ~ 20 nm, Voigt)
  - C1b: Multi-Peak J-Aggregate Blend (up to 3 discrete J-agg peaks per hue, FWHM ~ 20 nm)
  - C2a: Narrowband Organic Dyes — BODIPY / Squaraine / Phthalocyanine (FWHM ~ 35 nm + real 0-1 vibronic shoulder +0.16 eV)
  - C2b: Realistic Colloidal QDs / Perovskite NCs (FWHM ~ 35 nm exciton + realistic above-bandgap continuum absorption for E > E_g)
  - C3 : Standard Commercial Organic Dyes (FWHM ~ 60 nm Voigt/Lorentzian + vibronic shoulder)

Evaluates ALL 4 bands (Vis 0-45 deg TE+TM, AM1.5G Solar 0.28-2.5 um, TIR 2.5-25 um normal+hemi, RF 0.08-6 GHz)
using exact Redheffer S-matrix (`tmm_reference.py`) under strict R_solar >= 80.0% and dE00/dEab <= 3.0 constraints!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import wofz

ROOT = Path("/Users/alienation/Desktop/meta")
sys.path.insert(0, str(ROOT / "src"))

from metron.domains.multiband_photonic_emc.materials import (
    HC_EV_UM,
    _eps_to_nk,
    bruggeman_porous_nk,
    complex_refractive_index,
)
from metron.domains.multiband_photonic_emc.spectra import (
    SRGB_AREA_UV,
    SRGB_AREA_XY_EXACT,
    SRGB_AREA_XY_REF,
    am15g_irradiance,
    cie1931_cmf,
    d65_illuminant,
    d65_white_point_xyz,
    delta_e_2000,
    delta_e_ab,
    gamut_coverage_metrics,
    planck_spectral_exitance,
    xyz_to_lab,
    xyz_to_xy,
    xy_to_uv_prime,
)
from metron.domains.multiband_photonic_emc.tmm_reference import (
    _smatrix_stack,
    solve_rf_shielding_db,
)


def causal_voigt_oscillators_nk(
    wl_um: np.ndarray,
    nk_host: np.ndarray,
    peaks: list[tuple[float, float, float, float]],
    *,
    vibronic_ratio: float = 0.0,
    vibronic_shift_ev: float = 0.16,
    qd_continuum_strength: float = 0.0,
) -> np.ndarray:
    """Strictly causal complex refractive index of discrete molecular / QD oscillators in host.

    peaks: list of (f_osc, lam0_um, gamma_ev, sigma_ev)
      - Lorentzian HWHM ~ gamma_ev / 2; Gaussian std = sigma_ev (FWHM_G = 2.355 * sigma_ev)
      - Uses exact Brendel-Bormann / Faddeeva causal susceptibility (poles strictly in lower half-plane).
    vibronic_ratio: optional 0-1 vibronic shoulder strength relative to 0-0 peak at E0 + vibronic_shift_ev.
    qd_continuum_strength: optional above-bandgap semiconductor continuum absorption for E > E0 (real QDs!).
    """
    E = HC_EV_UM / wl_um
    eps = nk_host * nk_host
    all_peaks = list(peaks)
    if vibronic_ratio > 1e-6:
        for f_osc, lam0, gam, sig in peaks:
            e0 = HC_EV_UM / lam0
            e_vib = e0 + vibronic_shift_ev
            lam_vib = HC_EV_UM / e_vib
            all_peaks.append((f_osc * vibronic_ratio, lam_vib, gam * 1.25, sig * 1.25))

    for f_osc, lam0, gam, sig in all_peaks:
        if f_osc <= 1e-12:
            continue
        e0 = HC_EV_UM / float(lam0)
        a = np.sqrt(E * (E + 1j * float(gam)))
        a = np.where(np.imag(a) < 0.0, -a, a)
        inv_s2 = 1.0 / (math.sqrt(2.0) * float(sig))
        pref = (1j * math.sqrt(math.pi)) / (2.0 * math.sqrt(2.0) * a * float(sig))
        eps = eps + pref * float(f_osc) * (e0 * e0) * (
            wofz((a - e0) * inv_s2) + wofz((a + e0) * inv_s2)
        )

    if qd_continuum_strength > 1e-6 and peaks:
        # Realistic semiconductor QD above-bandgap continuum absorption (density of states ~ sqrt(E - Eg))
        # Using a causal discrete sum of broad oscillators spanning [E_g + 0.15 eV, 4.5 eV] so KK holds!
        for f_osc, lam0, gam, sig in peaks:
            if f_osc <= 1e-12:
                continue
            eg = HC_EV_UM / float(lam0) + 0.12
            if eg >= 4.2:
                continue
            e_cont = np.linspace(eg, 4.4, 14)
            de = (4.4 - eg) / 13.0
            a = np.sqrt(E * (E + 1j * 0.04))
            a = np.where(np.imag(a) < 0.0, -a, a)
            sig_c = 0.12
            inv_s2 = 1.0 / (math.sqrt(2.0) * sig_c)
            pref = (1j * math.sqrt(math.pi)) / (2.0 * math.sqrt(2.0) * a * sig_c)
            # Strength grows smoothly above bandgap (characteristic of CdSe/InP/CsPbX3 QDs)
            weights = np.sqrt(np.maximum(e_cont - eg + 0.05, 0.0)) * de
            wsum = np.sum(
                (weights[:, None] * (e_cont[:, None] ** 2))
                * (wofz((a[None, :] - e_cont[:, None]) * inv_s2) + wofz((a[None, :] + e_cont[:, None]) * inv_s2)),
                axis=0,
            )
            eps = eps + pref * (float(f_osc) * qd_continuum_strength) * wsum

    return _eps_to_nk(eps)


def fwhm_nm_to_voigt(fwhm_nm: float, lam_ref_nm: float = 550.0, lorentz_frac: float = 0.30) -> tuple[float, float]:
    """Convert target optical FWHM [nm] at lam_ref_nm into causal Voigt (gamma_ev, sigma_ev)."""
    fwhm_ev = (HC_EV_UM / ((lam_ref_nm - 0.5 * fwhm_nm) * 1e-3)) - (HC_EV_UM / ((lam_ref_nm + 0.5 * fwhm_nm) * 1e-3))
    # Approximate Voigt FWHM: f_V ~ 0.5346*f_L + sqrt(0.2166*f_L^2 + f_G^2)
    # Solve for scale s with f_L = lorentz_frac * s, f_G = (1 - lorentz_frac) * s
    f_l_unit = lorentz_frac
    f_g_unit = 1.0 - lorentz_frac
    f_v_unit = 0.5346 * f_l_unit + math.sqrt(0.2166 * f_l_unit * f_l_unit + f_g_unit * f_g_unit)
    s = fwhm_ev / f_v_unit
    gamma_ev = f_l_unit * s
    sigma_ev = (f_g_unit * s) / 2.354820045
    return gamma_ev, sigma_ev


def run_chromophore_class(
    class_id: str,
    title: str,
    fwhm_nm: float,
    lorentz_frac: float,
    max_peaks: int,
    vibronic_ratio: float = 0.0,
    qd_continuum_strength: float = 0.0,
    r_solar_target: float = 0.802,
) -> dict[str, Any]:
    """Optimize a 18-hue palette for a real published chromophore/QD class on the v3-5L AlOx stack."""
    gamma_ev, sigma_ev = fwhm_nm_to_voigt(fwhm_nm, 550.0, lorentz_frac)

    # Grids matching Zone C reference (101-pt vis, 201-pt solar) & TIR
    wl_vis_nm = np.linspace(380.0, 780.0, 101)
    wl_vis_um = wl_vis_nm * 1e-3
    wl_sol_um = np.concatenate([np.linspace(0.28, 0.375, 20), wl_vis_um, np.linspace(0.79, 2.50, 80)])
    wl_tir_um = np.linspace(2.5, 25.0, 200)
    hemi_angles = np.linspace(5.0, 80.0, 9)
    w_hemi = 2.0 * np.sin(np.radians(hemi_angles)) * np.cos(np.radians(hemi_angles))
    w_hemi /= np.sum(w_hemi)

    irr = am15g_irradiance(wl_sol_um)
    p_sol = float(np.trapezoid(irr, wl_sol_um))
    nir_m = wl_sol_um >= 0.78
    p_nir = float(np.trapezoid(irr[nir_m], wl_sol_um[nir_m]))
    spd = d65_illuminant(wl_vis_nm)
    xb, yb, zb = cie1931_cmf(wl_vis_nm)
    kn = 100.0 / float(np.trapezoid(spd * yb, wl_vis_nm))
    white_xyz = d65_white_point_xyz(wl_vis_nm)
    bb_tir = planck_spectral_exitance(wl_tir_um, 333.15)
    p_tir = float(np.trapezoid(bb_tir, wl_tir_um))

    # Shared v3-5L stack: pPDMS(0.60, 2.2um) / Chromophore-PDMS(13.8um) / Ag(60nm) / Al2O3(2.5nm) / Al(100nm)
    d_m = np.array([2.2, 13.8, 0.060, 0.0025, 0.100], dtype=np.float64) * 1e-6

    def _base_nk(wl):
        return (
            bruggeman_porous_nk("PDMS", wl, 0.60),
            complex_refractive_index("PDMS", wl),
            complex_refractive_index("Ag", wl),
            complex_refractive_index("Al2O3", wl),
            complex_refractive_index("Al", wl),
        )

    nk_s = _base_nk(wl_sol_um)
    nk_v = _base_nk(wl_vis_um)
    nk_t = _base_nk(wl_tir_um)

    def _eval_peaks(peaks_in, include_tir: bool = False):
        nk_c_s = causal_voigt_oscillators_nk(
            wl_sol_um, nk_s[1], peaks_in,
            vibronic_ratio=vibronic_ratio, qd_continuum_strength=qd_continuum_strength,
        )
        n_s = np.vstack([nk_s[0], nk_c_s, nk_s[2], nk_s[3], nk_s[4]])
        Rs, _, _ = _smatrix_stack(n_s, d_m, wl_sol_um * 1e-6, 0.0, "TE")
        r_sol = float(np.trapezoid(Rs * irr, wl_sol_um) / p_sol)
        r_nir = float(np.trapezoid(Rs[nir_m] * irr[nir_m], wl_sol_um[nir_m]) / p_nir)

        nk_c_v = causal_voigt_oscillators_nk(
            wl_vis_um, nk_v[1], peaks_in,
            vibronic_ratio=vibronic_ratio, qd_continuum_strength=qd_continuum_strength,
        )
        n_v = np.vstack([nk_v[0], nk_c_v, nk_v[2], nk_v[3], nk_v[4]])
        labs = []
        xy0 = (0.3127, 0.3292)
        Y0 = 0.0
        for ang in (0.0, 15.0, 30.0, 45.0):
            rad = math.radians(ang)
            Rte, _, _ = _smatrix_stack(n_v, d_m, wl_vis_um * 1e-6, rad, "TE")
            if ang == 0.0:
                Ru = Rte
            else:
                Rtm, _, _ = _smatrix_stack(n_v, d_m, wl_vis_um * 1e-6, rad, "TM")
                Ru = 0.5 * (Rte + Rtm)
            X = kn * float(np.trapezoid(Ru * spd * xb, wl_vis_nm))
            Y = kn * float(np.trapezoid(Ru * spd * yb, wl_vis_nm))
            Z = kn * float(np.trapezoid(Ru * spd * zb, wl_vis_nm))
            if ang == 0.0:
                xy0 = xyz_to_xy(X, Y, Z)
                Y0 = Y
            labs.append(xyz_to_lab(X, Y, Z, white_xyz))
        de00 = max(delta_e_2000(labs[0], l) for l in labs[1:])
        deab = max(delta_e_ab(labs[0], l) for l in labs[1:])

        eps0, epsh = 0.0, 0.0
        if include_tir:
            nk_c_t = causal_voigt_oscillators_nk(
                wl_tir_um, nk_t[1], peaks_in,
                vibronic_ratio=vibronic_ratio, qd_continuum_strength=qd_continuum_strength,
            )
            n_t = np.vstack([nk_t[0], nk_c_t, nk_t[2], nk_t[3], nk_t[4]])
            _, _, At0 = _smatrix_stack(n_t, d_m, wl_tir_um * 1e-6, 0.0, "TE")
            eps0 = float(np.trapezoid(At0 * bb_tir, wl_tir_um) / p_tir)
            for ah, wh in zip(hemi_angles, w_hemi):
                rad_h = math.radians(float(ah))
                _, _, ate = _smatrix_stack(n_t, d_m, wl_tir_um * 1e-6, rad_h, "TE")
                _, _, atm = _smatrix_stack(n_t, d_m, wl_tir_um * 1e-6, rad_h, "TM")
                epsh += float(wh) * float(np.trapezoid(0.5 * (ate + atm) * bb_tir, wl_tir_um) / p_tir)
        return xy0, Y0, r_sol, r_nir, de00, deab, eps0, epsh

    # Optimize 18 hue directions around the D65 white point (log10(f_osc) parameterization!)
    hue_specs = [
        ("Red-Orange",  10.0, [(-3.0, 0.45), (-3.0, 0.50)]),
        ("Orange",      28.0, [(-3.0, 0.44), (-3.0, 0.49)]),
        ("Amber",       46.0, [(-3.0, 0.43), (-3.1, 0.47)]),
        ("Yellow",      64.0, [(-2.9, 0.43), (-3.1, 0.46)]),
        ("Lime",        84.0, [(-3.0, 0.43), (-3.2, 0.61)]),
        ("Yellow-Grn", 102.0, [(-3.0, 0.44), (-3.0, 0.61)]),
        ("Green",      120.0, [(-3.0, 0.44), (-3.0, 0.61)]),
        ("Forest-Grn", 136.0, [(-3.1, 0.44), (-3.0, 0.60)]),
        ("Emerald",    152.0, [(-3.2, 0.44), (-2.9, 0.60)]),
        ("Teal",       168.0, [(-3.4, 0.43), (-2.9, 0.60)]),
        ("Cyan",       185.0, [(-2.9, 0.59), (-3.0, 0.63)]),
        ("Azure",      212.0, [(-2.9, 0.56), (-3.0, 0.61)]),
        ("Blue",       236.0, [(-2.9, 0.55), (-3.0, 0.60)]),
        ("Cobalt",     255.0, [(-2.9, 0.54), (-3.0, 0.59)]),
        ("Blue-Viol",  276.0, [(-2.9, 0.52), (-3.0, 0.57)]),
        ("Magenta",    306.0, [(-2.9, 0.51), (-3.0, 0.56)]),
        ("Crimson",    334.0, [(-3.0, 0.49), (-3.0, 0.54)]),
        ("Deep-Red",   352.0, [(-3.0, 0.47), (-3.0, 0.52)]),
    ]

    def _to_peaks(st):
        return [(0.0 if lf <= -5.4 else (10.0 ** lf), l, gamma_ev, sigma_ev) for lf, l in st]

    per_color = []
    xy_pts = []
    for cname, phi_deg, init_p in hue_specs:
        rad = math.radians(phi_deg)
        dx, dy = math.cos(rad), math.sin(rad)

        # Build initial peak list of length max_peaks in (log10_f, lam_um)
        if max_peaks == 1:
            base_peaks = [init_p[0]]
        elif max_peaks == 2:
            base_peaks = list(init_p[:2])
        elif max_peaks == 3:
            l0, l1 = init_p[0][1], init_p[1][1]
            mid = 0.5 * (l0 + l1) if abs(l1 - l0) < 0.08 else (l1 + 0.025)
            base_peaks = [(init_p[0][0] - 0.15, l0), (init_p[1][0] - 0.15, l1), (-3.2, min(0.66, mid))]
        elif max_peaks >= 4:
            l0, l1 = init_p[0][1], init_p[1][1]
            if abs(l1 - l0) < 0.08:
                ls = np.linspace(max(0.41, l0 - 0.025), min(0.65, l1 + 0.030), max_peaks)
            else:
                n1 = max_peaks // 2
                n2 = max_peaks - n1
                ls = list(np.linspace(max(0.405, l0 - 0.015), min(0.50, l0 + 0.025), n1)) + list(
                    np.linspace(max(0.56, l1 - 0.020), min(0.65, l1 + 0.025), n2)
                )
            base_peaks = [(-3.2, float(lx)) for lx in ls]

        state = [[float(lf), float(l)] for lf, l in base_peaks]

        def _score(st):
            pks = _to_peaks(st)
            xy0, Y0, rsol, rnir, de00, deab, _, _ = _eval_peaks(pks, include_tir=False)
            proj = dx * (xy0[0] - 0.3127) + dy * (xy0[1] - 0.3292)
            pen = 0.0
            if rsol < r_solar_target:
                pen += 2500.0 * (r_solar_target - rsol) ** 2 + 50.0 * (r_solar_target - rsol)
            if rnir < 0.905:
                pen += 1200.0 * (0.905 - rnir) ** 2 + 25.0 * (0.905 - rnir)
            if de00 > 2.80:
                pen += 50.0 * (de00 - 2.80) ** 2 + 4.0 * (de00 - 2.80)
            if deab > 2.85:
                pen += 50.0 * (deab - 2.85) ** 2 + 4.0 * (deab - 2.85)
            return proj - pen

        # Quick initial feasibility scale in log10(f)
        for _ in range(16):
            _, _, rs0, rn0, d00, dab, _, _ = _eval_peaks(_to_peaks(state), include_tir=False)
            if rs0 >= r_solar_target and rn0 >= 0.905:
                break
            state = [[max(-5.5, lf - 0.25), l] for lf, l in state]

        best_val = _score(state)
        for sf, sl in ((0.45, 0.030), (0.22, 0.015), (0.10, 0.006), (0.04, 0.0025)):
            for _ in range(3):
                improved = False
                for pi in range(len(state)):
                    for df, dl in ((sf, 0.0), (-sf, 0.0), (0.0, sl), (0.0, -sl), (sf, sl), (-sf, -sl), (sf, -sl), (-sf, sl)):
                        trial = [list(x) for x in state]
                        trial[pi][0] = max(-5.5, min(-1.4, trial[pi][0] + df))
                        trial[pi][1] = max(0.395, min(0.675, trial[pi][1] + dl))
                        v = _score(trial)
                        if v > best_val + 1e-6:
                            best_val = v
                            state = trial
                            improved = True
                # Joint amplitude scaling move (keeps balance while locking R_solar = 80.2%!)
                for df in (sf * 0.5, -sf * 0.5):
                    trial = [[max(-5.5, min(-1.4, lf + df)), l] for lf, l in state]
                    v = _score(trial)
                    if v > best_val + 1e-6:
                        best_val = v
                        state = trial
                        improved = True
                if not improved:
                    break

        # Exact bisection feasibility guard guaranteeing R_solar >= 0.8005, R_nir >= 0.901, dE00 <= 2.98, dEab <= 2.98!
        pks_chk = _to_peaks(state)
        _, _, rs_c, rn_c, d0_c, da_c, _, _ = _eval_peaks(pks_chk, include_tir=False)
        if rs_c < 0.8005 or rn_c < 0.901 or d0_c > 2.98 or da_c > 2.98:
            lo_s, hi_s = 0.0, 1.0
            for _ in range(22):
                mid_s = 0.5 * (lo_s + hi_s)
                pks_m = [(f * mid_s, l, g, s) for f, l, g, s in pks_chk]
                _, _, rsm, rnm, d0m, dam, _, _ = _eval_peaks(pks_m, include_tir=False)
                if rsm >= 0.8005 and rnm >= 0.901 and d0m <= 2.98 and dam <= 2.98:
                    lo_s = mid_s
                else:
                    hi_s = mid_s
            state = [[math.log10(max(1e-6, (0.0 if lf <= -5.4 else 10.0 ** lf) * lo_s)), l] for lf, l in state]

        pks_fin = _to_peaks(state)
        xy0, Y0, rsol, rnir, de00, deab, eps0, epsh = _eval_peaks(pks_fin, include_tir=True)
        uv0 = xy_to_uv_prime(xy0[0], xy0[1])
        xy_pts.append(xy0)
        per_color.append({
            "name": cname,
            "peaks_f_lam_um": [[round(p[0], 7), round(p[1], 5)] for p in pks_fin],
            "xy": [round(xy0[0], 5), round(xy0[1], 5)],
            "uv_prime": [round(uv0[0], 5), round(uv0[1], 5)],
            "Y": round(Y0, 2),
            "R_solar": round(rsol, 5),
            "R_nir": round(rnir, 5),
            "max_delta_e_00": round(de00, 3),
            "max_delta_e_ab": round(deab, 3),
            "eps_tir_normal": round(eps0, 5),
            "eps_tir_hemi": round(epsh, 5),
        })

    gm = gamut_coverage_metrics(xy_pts)
    rf = solve_rf_shielding_db(["PDMS", "PDMS", "Ag", "Al2O3", "Al"], [2.2, 13.8, 0.060, 0.0025, 0.100], np.geomspace(0.08, 6.0, 40))
    res = {
        "class_id": class_id,
        "title": title,
        "fwhm_nm": fwhm_nm,
        "gamma_ev": round(gamma_ev, 5),
        "sigma_ev": round(sigma_ev, 5),
        "max_peaks_per_hue": max_peaks,
        "vibronic_ratio": vibronic_ratio,
        "qd_continuum_strength": qd_continuum_strength,
        "metrics": {
            "gamut_ratio_srgb_xy": round(gm["gamut_ratio_srgb_xy"], 5),
            "gamut_ratio_srgb_uv": round(gm["gamut_ratio_srgb_uv"], 5),
            "min_r_solar": round(min(c["R_solar"] for c in per_color), 5),
            "min_r_nir": round(min(c["R_nir"] for c in per_color), 5),
            "max_delta_e_00": round(max(c["max_delta_e_00"] for c in per_color), 4),
            "max_delta_e_ab": round(max(c["max_delta_e_ab"] for c in per_color), 4),
            "min_eps_tir_normal": round(min(c["eps_tir_normal"] for c in per_color), 5),
            "min_eps_tir_hemi": round(min(c["eps_tir_hemi"] for c in per_color), 5),
            "min_se_db": round(float(np.min(rf["SE_dB"])), 3),
        },
        "per_color": per_color,
    }
    m = res["metrics"]
    print(
        f"[{class_id:12s}] {title:42s} | FWHM={fwhm_nm:4.0f}nm | "
        f"Gam_xy={m['gamut_ratio_srgb_xy']*100:6.2f}% | Gam_uv={m['gamut_ratio_srgb_uv']*100:6.2f}% | "
        f"Rsol={m['min_r_solar']*100:5.2f}% | Rnir={m['min_r_nir']*100:5.2f}% | "
        f"dE00={m['max_delta_e_00']:.2f} dEab={m['max_delta_e_ab']:.2f} | epsH={m['min_eps_tir_hemi']:.4f}",
        flush=True,
    )
    return res


def main():
    t0 = time.perf_counter()
    classes = [
        ("C0_Sharp6pk",  "Ideal Sharp J-Agg Blend (6 peaks, 15nm)", 15.0, 0.05, 6, 0.0, 0.0),
        ("C1a_Jagg_2pk", "J-Aggregate Exciton (2 peaks, 20nm)", 20.0, 0.20, 2, 0.0, 0.0),
        ("C1b_Jagg_4pk", "J-Aggregate Blend (4 peaks, 20nm)", 20.0, 0.20, 4, 0.0, 0.0),
        ("C2a_BODIPY",   "Narrow Organic Dye BODIPY/Sq (35nm+vib)", 35.0, 0.25, 2, 0.25, 0.0),
        ("C2b_QD_Iso",   "Narrowband QD / Perovskite Peak (35nm)", 35.0, 0.15, 2, 0.0, 0.0),
        ("C2c_QD_Real",  "Real Colloidal QD (35nm+continuum)", 35.0, 0.20, 2, 0.0, 0.35),
        ("C3_CommDye",   "Commercial Organic Dye (60nm+vib)", 60.0, 0.30, 2, 0.20, 0.0),
    ]
    results = []
    for cid, title, fwhm, lfrac, npk, vib, qdc in classes:
        results.append(run_chromophore_class(cid, title, fwhm, lfrac, npk, vib, qdc))

    out = {
        "audit": "Audit 3: Real Published Room-Temperature Narrowband Chromophore & QD Benchmark (Tier C)",
        "stack": "pPDMS(0.60, 2.2um) / Chromophore-PDMS(13.8um) / Ag(60nm) / Al2O3(2.5nm) / Al(100nm)",
        "classes": results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = ROOT / "runs" / "multiband_photonic_emc_v3" / "audit3_real_chromophores.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nAudit 3 DONE in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
