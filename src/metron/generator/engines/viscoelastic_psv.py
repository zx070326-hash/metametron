"""Frontier Engine 3: Viscoelastic Bondline-Damped Oblique Coupled P-SV Metamaterial (12 params).

Upgrades the oblique 4x4 P-SV elastodynamic problem into a genuinely hard multi-physics
discrete-continuous MINLP with a real T1 Multi-Fidelity Reality Gap:
  - 12 compact parameters: 5 discrete lab solids + 5 layer thicknesses (mm) +
    interfacial adhesive `bondline_um` (um) + `adhesive_grade` (4 viscoelastic polymers).
  - Exact frequency-dependent 4x4 coupled longitudinal (P) + vertical-shear (SV) Redheffer
    scattering-matrix cascade across ALL 11 layers (5 solid plies interleaved with 6 compliant
    finite-thickness viscoelastic adhesive bondlines!).
  - Kramers-Kronig causal Zener Standard Linear Solid (SLS) frequency-dependent complex wave
    speeds in both polymer solids and adhesive bondlines (`e^{-i*omega*t}` convention, strictly
    passive `R + T <= 1`, exact lossless unitarity `R + T == 1` in the zero-damping limit).
  - Sweeps 4 incidence angles including super-critical oblique P-wave incidence (`0, 22, 35, 44 deg`)
    where P->SV evanescent tunneling and bondline shear-lag mode conversion spike nonlinearly.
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

_SOLID_CATALOG: tuple[str, ...] = (
    "tungsten",
    "brass_c360",
    "steel_304",
    "titanium_ti64",
    "silicon_carbide",
    "aluminum_6061",
    "fused_silica",
    "glass_epoxy_g10",
    "graphite_iso",
    "magnesium_az31",
    "pmma",
    "epoxy_structural",
)

_ADHESIVE_GRADES: tuple[str, ...] = (
    "rigid_epoxy",
    "toughened_epoxy",
    "polyurethane_visco",
    "silicone_elastomer",
)

_VERIFY_TEMPLATE = '''"""Standalone verifier: 4x4 Viscoelastic Bondline-Damped Oblique P-SV Metamaterial."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

# Solid catalog: (rho_kg_m3, cp0_m_s, cs0_m_s, zener_delta_K, zener_delta_G, f_relax_khz)
# Parameterized directly by passive bulk (delta_K >= 0) and shear (delta_G >= 0) relaxation strengths,
# with M*(w) = K*(w) + (4/3)*G*(w) strictly guaranteeing thermodynamic passivity Im(K*)<=0, Im(G*)<=0, Im(M*)<=0!
CATALOG = {
    "tungsten":         (19300.0,  5220.0, 2890.0, 0.001, 0.003, 240.0),
    "brass_c360":       (8500.0,   4700.0, 2110.0, 0.002, 0.006, 210.0),
    "steel_304":        (7900.0,   5790.0, 3100.0, 0.001, 0.004, 250.0),
    "titanium_ti64":    (4430.0,   6100.0, 3120.0, 0.002, 0.005, 220.0),
    "silicon_carbide":  (3210.0,  12200.0, 7750.0, 0.001, 0.002, 300.0),
    "aluminum_6061":    (2700.0,   6320.0, 3130.0, 0.002, 0.005, 230.0),
    "fused_silica":     (2200.0,   5970.0, 3760.0, 0.001, 0.002, 280.0),
    "glass_epoxy_g10":  (1850.0,   3680.0, 1820.0, 0.020, 0.055, 190.0),
    "graphite_iso":     (1800.0,   3250.0, 1850.0, 0.012, 0.030, 200.0),
    "magnesium_az31":   (1770.0,   5770.0, 3050.0, 0.003, 0.008, 220.0),
    "pmma":             (1180.0,   2730.0, 1380.0, 0.035, 0.095, 170.0),
    "epoxy_structural": (1220.0,   2650.0, 1180.0, 0.042, 0.115, 165.0),
}

# Viscoelastic adhesive bondline catalog: (rho, cp0, cs0, delta_K, delta_G, f_relax_khz)
ADHESIVES = {
    "rigid_epoxy":        (1240.0, 2580.0, 1160.0, 0.038, 0.110, 185.0),
    "toughened_epoxy":    (1180.0, 2250.0,  940.0, 0.062, 0.175, 165.0),
    "polyurethane_visco": (1120.0, 1880.0,  680.0, 0.095, 0.260, 150.0),
    "silicone_elastomer": (1060.0, 1420.0,  430.0, 0.125, 0.340, 140.0),
}


def _sqrt_branch(z):
    q = np.sqrt(z.astype(np.complex128))
    flip = (np.imag(q) < 0.0) | ((np.imag(q) == 0.0) & (np.real(q) < 0.0))
    q = np.where(flip, -q, q)
    return np.where(np.abs(q) < 1e-12, 1e-12j, q)


def _zener_moduli(props, freqs_hz, viscoelastic=True):
    """Causal passive Zener bulk K*(w), shear G*(w), and longitudinal M*(w) = K* + (4/3)*G*."""
    rho, cp0, cs0, dk, dg, f_rel_khz = props
    g0 = float(rho) * float(cs0) * float(cs0)
    m0 = float(rho) * float(cp0) * float(cp0)
    k0 = m0 - (4.0 / 3.0) * g0
    nf = len(freqs_hz)
    if not viscoelastic or (dk == 0.0 and dg == 0.0):
        k_arr = np.full(nf, complex(k0, 0.0), dtype=np.complex128)
        g_arr = np.full(nf, complex(g0, 0.0), dtype=np.complex128)
        return k_arr, g_arr, (k_arr + (4.0 / 3.0) * g_arr)
    w_ratio = np.asarray(freqs_hz, dtype=np.float64) / max(f_rel_khz * 1e3, 1.0)
    k_arr = k0 * (1.0 - 1j * w_ratio * (1.0 + dk)) / (1.0 - 1j * w_ratio)
    g_arr = g0 * (1.0 - 1j * w_ratio * (1.0 + dg)) / (1.0 - 1j * w_ratio)
    m_arr = k_arr + (4.0 / 3.0) * g_arr
    return k_arr.astype(np.complex128), g_arr.astype(np.complex128), m_arr.astype(np.complex128)


def _zener_wave_speeds(props, freqs_hz, viscoelastic=True):
    """Causal Zener SLS complex wave speeds derived from passive K*(w) & G*(w)."""
    rho = float(props[0])
    _, g_arr, m_arr = _zener_moduli(props, freqs_hz, viscoelastic=viscoelastic)
    cp = np.sqrt(m_arr / rho)
    cs = np.sqrt(g_arr / rho)
    return rho, cp.astype(np.complex128), cs.astype(np.complex128)


def _layer_l_batch(rho, cp_arr, cs_arr, p):
    """Vectorized 4x2 up/down P-SV wave-basis matrices across frequencies `(nf, 4, 2)`."""
    nf = len(cp_arr)
    qp = _sqrt_branch(1.0 / (cp_arr * cp_arr) - p * p)
    qs = _sqrt_branch(1.0 / (cs_arr * cs_arr) - p * p)
    beta = rho * (1.0 - 2.0 * cs_arr * cs_arr * p * p)
    alpha = 2.0 * rho * cs_arr * cs_arr * p
    p_arr = np.full(nf, p, dtype=np.complex128)

    lp = np.empty((nf, 4, 2), dtype=np.complex128)
    lp[:, 0, 0] = p_arr;      lp[:, 0, 1] = -qs
    lp[:, 1, 0] = qp;         lp[:, 1, 1] = p_arr
    lp[:, 2, 0] = beta;       lp[:, 2, 1] = alpha * qs
    lp[:, 3, 0] = alpha * qp; lp[:, 3, 1] = -beta

    lm = np.empty((nf, 4, 2), dtype=np.complex128)
    lm[:, 0, 0] = p_arr;       lm[:, 0, 1] = qs
    lm[:, 1, 0] = -qp;         lm[:, 1, 1] = p_arr
    lm[:, 2, 0] = beta;        lm[:, 2, 1] = -alpha * qs
    lm[:, 3, 0] = -alpha * qp; lm[:, 3, 1] = -beta
    return lp, lm, qp, qs


def _iface_smatrix_batch(lp_a, lm_a, lp_b, lm_b):
    m_out = np.concatenate([-lm_a, lp_b], axis=2)
    m_in = np.concatenate([lp_a, -lm_b], axis=2)
    s_mat = np.linalg.solve(m_out, m_in)
    return s_mat[:, :2, :2], s_mat[:, :2, 2:], s_mat[:, 2:, :2], s_mat[:, 2:, 2:]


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


def _psv_solve_visco(layer_props_list, d_layers_m, freqs_hz, theta_deg, host_props, viscoelastic=True):
    rho0, cp0, cs0 = host_props[0], host_props[1], host_props[2]
    p = math.sin(math.radians(theta_deg)) / cp0
    w = 2.0 * math.pi * np.asarray(freqs_hz, dtype=np.float64)
    nf = len(w)

    # Elastic lossless aluminum half-spaces
    l0 = _layer_l_batch(
        rho0,
        np.full(nf, complex(cp0, 0.0), dtype=np.complex128),
        np.full(nf, complex(cs0, 0.0), dtype=np.complex128),
        p,
    )
    all_l = [l0]
    for props in layer_props_list:
        r_j, cp_j, cs_j = _zener_wave_speeds(props, freqs_hz, viscoelastic=viscoelastic)
        all_l.append(_layer_l_batch(r_j, cp_j, cs_j, p))
    all_l.append(l0)

    s_cur = _iface_smatrix_batch(all_l[0][0], all_l[0][1], all_l[1][0], all_l[1][1])
    for j, dj in enumerate(d_layers_m):
        qp_j = all_l[j + 1][2]
        qs_j = all_l[j + 1][3]
        p_vec = np.stack([np.exp(1j * w * qp_j * dj), np.exp(1j * w * qs_j * dj)], axis=-1)
        c11, c12, c21, c22 = s_cur
        s_prop = (
            c11,
            c12 * p_vec[:, None, :],
            p_vec[:, :, None] * c21,
            p_vec[:, :, None] * c22 * p_vec[:, None, :],
        )
        s_if = _iface_smatrix_batch(all_l[j + 1][0], all_l[j + 1][1], all_l[j + 2][0], all_l[j + 2][1])
        s_cur = _redheffer_2x2(s_prop, s_if)

    qp0_r = float(np.real(l0[2][0]))
    qs0_r = float(np.real(l0[3][0]))
    r_pp = np.abs(s_cur[0][:, 0, 0]) ** 2
    r_ps = (qs0_r / qp0_r) * (np.abs(s_cur[0][:, 1, 0]) ** 2)
    t_pp = np.abs(s_cur[2][:, 0, 0]) ** 2
    t_ps = (qs0_r / qp0_r) * (np.abs(s_cur[2][:, 1, 0]) ** 2)
    return r_pp, r_ps, t_pp, t_ps


def _expand_with_bondlines(mats, ds_mm, bond_um, adh_name, include_bondlines=True):
    props_list = []
    d_m_list = []
    adh_props = ADHESIVES[adh_name]
    b_m = float(bond_um) * 1e-6
    if include_bondlines and b_m > 0.0:
        props_list.append(adh_props)
        d_m_list.append(b_m)
    for m, d_mm in zip(mats, ds_mm):
        props_list.append(CATALOG[m])
        d_m_list.append(float(d_mm) * 1e-3)
        if include_bondlines and b_m > 0.0:
            props_list.append(adh_props)
            d_m_list.append(b_m)
    return props_list, d_m_list


def self_test():
    host = CATALOG["aluminum_6061"]
    freqs = np.linspace(90e3, 300e3, 24)
    mats = ["glass_epoxy_g10", "silicon_carbide", "brass_c360", "pmma", "steel_304"]
    ds_mm = [4.1, 3.0, 2.3, 3.6, 2.8]
    props_nb, d_nb = _expand_with_bondlines(mats, ds_mm, 0.0, "rigid_epoxy", include_bondlines=False)

    # 1. Exact lossless rigid-interface unitarity at 30 deg (subcritical) & 40 deg (supercritical evanescent P in SiC, theta_c ~ 31.2 deg)
    rpp30, rps30, tpp30, tps30 = _psv_solve_visco(props_nb, d_nb, freqs, 30.0, host, viscoelastic=False)
    err_u30 = float(np.max(np.abs(rpp30 + rps30 + tpp30 + tps30 - 1.0)))
    rpp40, rps40, tpp40, tps40 = _psv_solve_visco(props_nb, d_nb, freqs, 40.0, host, viscoelastic=False)
    err_u40 = float(np.max(np.abs(rpp40 + rps40 + tpp40 + tps40 - 1.0)))

    # 2. Exact normal-incidence P/SV decoupling and analytical 1D acoustic slab match
    rpp0, rps0, tpp0, tps0 = _psv_solve_visco(props_nb, d_nb, freqs, 0.0, host, viscoelastic=False)
    err_decouple = float(max(np.max(np.abs(rps0)), np.max(np.abs(tps0))))
    rho1, cp1 = CATALOG["brass_c360"][0], CATALOG["brass_c360"][1]
    d1 = 0.0052
    _, _, t_num, _ = _psv_solve_visco([CATALOG["brass_c360"]], [d1], freqs, 0.0, host, viscoelastic=False)
    z0, z1 = host[0] * host[1], rho1 * cp1
    kd = (2.0 * math.pi * freqs / cp1) * d1
    t_exact = 1.0 / (1.0 + 0.25 * (z1 / z0 - z0 / z1) ** 2 * (np.sin(kd) ** 2))
    err_analytic = float(np.max(np.abs(t_num - t_exact)))

    # 3. Catalog-wide thermodynamic bulk & shear passivity: Im(K*) <= 0, Im(G*) <= 0, Im(M*) <= 0
    catalog_passive = True
    for table in (CATALOG, ADHESIVES):
        for pr in table.values():
            ka, ga, ma = _zener_moduli(pr, freqs, viscoelastic=True)
            if float(np.max(np.imag(ka))) > 1e-12 or float(np.max(np.imag(ga))) > 1e-12 or float(np.max(np.imag(ma))) > 1e-12:
                catalog_passive = False

    # 4. Causal viscoelastic passivity: R + T strictly <= 1 and strictly dissipative (< 0.995) with bondlines
    props_vb, d_vb = _expand_with_bondlines(mats, ds_mm, 120.0, "polyurethane_visco", include_bondlines=True)
    rvp, rvs, tvp, tvs = _psv_solve_visco(props_vb, d_vb, freqs, 36.0, host, viscoelastic=True)
    tot_energy = rvp + rvs + tvp + tvs
    max_e = float(np.max(tot_energy))
    min_loss = float(1.0 - max_e)

    passed = (
        err_u30 < 1e-9
        and err_u40 < 1e-9
        and err_decouple < 1e-12
        and err_analytic < 1e-10
        and catalog_passive
        and max_e <= 1.0 + 1e-10
        and min_loss > 0.005
    )
    return {
        "passed": bool(passed),
        "unitarity_err_30deg": err_u30,
        "unitarity_err_40deg": err_u40,
        "normal_decouple_err": err_decouple,
        "normal_analytic_err": err_analytic,
        "catalog_bulk_shear_passive": catalog_passive,
        "viscoelastic_max_energy": max_e,
        "viscoelastic_min_dissipation": min_loss,
    }


def _eval_stack_metrics(mats, ds_mm, bond_um, adh_name, freqs_all, n_a, angles, host, viscoelastic=True, include_bondlines=True):
    props_l, d_m_l = _expand_with_bondlines(mats, ds_mm, bond_um, adh_name, include_bondlines=include_bondlines)
    stop_a_vals, pass_b_vals, conv_b_vals = [], [], []
    for ang in angles:
        _, _, tpp, tps = _psv_solve_visco(props_l, d_m_l, freqs_all, ang, host, viscoelastic=viscoelastic)
        stop_a_vals.append(float(np.mean(tpp[:n_a] + tps[:n_a])))
        pass_b_vals.append(float(np.mean(tpp[n_a:])))
        conv_b_vals.append(float(np.mean(tps[n_a:])))
    tot_d = sum(d_m_l)
    rho_eff = sum(p[0] * d for p, d in zip(props_l, d_m_l)) / max(tot_d, 1e-9)
    # Reuss harmonic static shear & longitudinal moduli (compliant adhesive reduces static G_eff!)
    inv_g = sum(d / (p[0] * p[2] * p[2]) for p, d in zip(props_l, d_m_l)) / max(tot_d, 1e-9)
    inv_m = sum(d / (p[0] * p[1] * p[1]) for p, d in zip(props_l, d_m_l)) / max(tot_d, 1e-9)
    return {
        "Tstop_A": float(max(stop_a_vals)),
        "Tpp_B": float(min(pass_b_vals)),
        "Tps_B": float(max(conv_b_vals)),
        "rho_eff": float(rho_eff),
        "G_eff_gpa": float((1.0 / inv_g) * 1e-9),
        "M_eff_gpa": float((1.0 / inv_m) * 1e-9),
    }


def verify(candidate):
    if not isinstance(candidate, dict):
        return {
            "passed": False, "primary_score": 0.0, "min_margin": -1.0,
            "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
            "reasons": ["candidate must be a dict"],
        }
    n_lay = int(CONFIG["n_layers"])
    mats = candidate.get("materials")
    thks = candidate.get("thicknesses_mm")
    bond_um = candidate.get("bondline_um")
    adh_name = candidate.get("adhesive_grade")

    def _safe_float(raw):
        if not isinstance(raw, (int, float)) or isinstance(raw, bool):
            return None
        try:
            v = float(raw)
        except OverflowError:
            return None
        return v if math.isfinite(v) else None

    bond_val = _safe_float(bond_um)
    if (
        not isinstance(mats, list) or len(mats) != n_lay
        or not isinstance(thks, list) or len(thks) != n_lay
        or not isinstance(adh_name, str) or adh_name not in ADHESIVES
        or bond_val is None
    ):
        return {
            "passed": False, "primary_score": 0.0, "min_margin": -1.0,
            "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
            "reasons": ["invalid schema fields for materials, thicknesses_mm, bondline_um, or adhesive_grade"],
        }

    d_lo, d_hi = float(CONFIG["d_min_mm"]), float(CONFIG["d_max_mm"])
    b_lo, b_hi = float(CONFIG["bond_min_um"]), float(CONFIG["bond_max_um"])
    if bond_val < b_lo or bond_val > b_hi:
        mb = max(-1e6, min(bond_val - b_lo, b_hi - bond_val) / max(b_hi - b_lo, 1.0))
        if not math.isfinite(mb):
            mb = -1e6
        return {
            "passed": False, "primary_score": 0.0, "min_margin": float(mb),
            "margins": {"bondline_bounds": float(mb)}, "metrics": {}, "descriptors": {},
            "reasons": ["bondline_um out of bounds"],
        }

    ds_nom = []
    for m, d in zip(mats, thks):
        if not isinstance(m, str) or m not in CATALOG:
            return {
                "passed": False, "primary_score": 0.0, "min_margin": -1.0,
                "margins": {"material_catalog": -1.0}, "metrics": {}, "descriptors": {},
                "reasons": ["unknown or invalid solid material entry"],
            }
        dv = _safe_float(d)
        if dv is None:
            return {
                "passed": False, "primary_score": 0.0, "min_margin": -1.0,
                "margins": {"schema": -1.0}, "metrics": {}, "descriptors": {},
                "reasons": ["non-finite or non-numeric layer thickness"],
            }
        if dv < d_lo or dv > d_hi:
            mb = max(-1e6, min(dv - d_lo, d_hi - dv) / max(d_hi - d_lo, 1.0))
            if not math.isfinite(mb):
                mb = -1e6
            return {
                "passed": False, "primary_score": 0.0, "min_margin": float(mb),
                "margins": {"thickness_bounds": float(mb)}, "metrics": {}, "descriptors": {},
                "reasons": ["thickness_mm out of bounds"],
            }
        ds_nom.append(dv)

    freqs_a = np.linspace(float(CONFIG["band_a_lo_khz"]) * 1e3, float(CONFIG["band_a_hi_khz"]) * 1e3, int(CONFIG["n_freq_a"]))
    freqs_b = np.linspace(float(CONFIG["band_b_lo_khz"]) * 1e3, float(CONFIG["band_b_hi_khz"]) * 1e3, int(CONFIG["n_freq_b"]))
    freqs_all = np.concatenate([freqs_a, freqs_b])
    n_a = len(freqs_a)
    angles = list(CONFIG["angles_deg"])
    host = CATALOG[str(CONFIG["host_material"])]
    eps_tol = float(CONFIG["perturbation_frac"])

    # Nominal + 4 thickness/bondline fabrication corners
    corners = [
        ([1.0] * n_lay, 1.0),
        ([1.0 - eps_tol] * n_lay, 1.0 + 1.5 * eps_tol),
        ([1.0 + eps_tol] * n_lay, 1.0 - 1.5 * eps_tol),
        ([1.0 + eps_tol if i % 2 == 0 else 1.0 - eps_tol for i in range(n_lay)], 1.0 + eps_tol),
        ([1.0 - eps_tol if i % 2 == 0 else 1.0 + eps_tol for i in range(n_lay)], 1.0 - eps_tol),
    ]
    evs = [
        _eval_stack_metrics(
            mats, [d * s for d, s in zip(ds_nom, sc)], bond_val * sb, adh_name,
            freqs_all, n_a, angles, host, viscoelastic=True, include_bondlines=True,
        )
        for sc, sb in corners
    ]
    # Matched-corner low-fidelity textbook surrogate: identical 5 ply-thickness corners,
    # omitting Zener viscoelastic damping and compliant adhesive bondlines
    evs_lf = [
        _eval_stack_metrics(
            mats, [d * s for d, s in zip(ds_nom, sc)], 0.0, adh_name,
            freqs_all, n_a, angles, host, viscoelastic=False, include_bondlines=False,
        )
        for sc, _ in corners
    ]

    nom = evs[0]
    wc_stop = max(e["Tstop_A"] for e in evs)
    wc_pass = min(e["Tpp_B"] for e in evs)
    wc_conv = max(e["Tps_B"] for e in evs)
    wc_rho = max(e["rho_eff"] for e in evs)
    wc_g = min(e["G_eff_gpa"] for e in evs)
    wc_m = min(e["M_eff_gpa"] for e in evs)
    n_dist = len(set(mats))

    lf_wc_stop = max(e["Tstop_A"] for e in evs_lf)
    lf_wc_pass = min(e["Tpp_B"] for e in evs_lf)
    lf_wc_conv = max(e["Tps_B"] for e in evs_lf)
    lf_wc_rho = max(e["rho_eff"] for e in evs_lf)
    lf_wc_g = min(e["G_eff_gpa"] for e in evs_lf)
    lf_wc_m = min(e["M_eff_gpa"] for e in evs_lf)

    t_stop = float(CONFIG["target_max_Tstop_A"])
    t_pass = float(CONFIG["target_min_Tpp_B"])
    t_conv = float(CONFIG["target_max_Tps_B"])
    t_rho = float(CONFIG["max_rho_eff"])
    t_g = float(CONFIG["min_G_eff_gpa"])
    t_m = float(CONFIG["min_M_eff_gpa"])
    min_dist = int(CONFIG["min_distinct_materials"])

    margins = {
        "wc_Tstop_A": (t_stop - wc_stop) / max(t_stop, 0.08),
        "wc_Tpp_B": (wc_pass - t_pass) / max(t_pass, 0.15),
        "wc_Tps_B": (t_conv - wc_conv) / max(t_conv, 0.06),
        "max_rho_eff": (t_rho - wc_rho) / max(t_rho, 500.0),
        "min_G_eff_gpa": (wc_g - t_g) / max(t_g, 1.0),
        "min_M_eff_gpa": (wc_m - t_m) / max(t_m, 5.0),
        "min_distinct_materials": (
            0.25 if n_dist >= min_dist else (n_dist - min_dist) / max(float(min_dist), 1.0)
        ),
    }
    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    nom_score = nom["Tpp_B"] - nom["Tstop_A"] - 0.5 * nom["Tps_B"]
    wc_score = wc_pass - wc_stop - 0.5 * wc_conv
    lf_score = lf_wc_pass - lf_wc_stop - 0.5 * lf_wc_conv
    score_gap_rel = abs(lf_score - wc_score) / max(abs(wc_score), 0.1)
    tpp_gap_rel = abs(lf_wc_pass - wc_pass) / max(abs(wc_pass), 0.1)
    rel_disc = max(score_gap_rel, tpp_gap_rel)

    return {
        "passed": passed,
        "primary_score": float(wc_score),
        "nominal_score": float(nom_score),
        "worst_case_score": float(wc_score),
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "nom_Tstop_A": nom["Tstop_A"],
            "wc_Tstop_A": wc_stop,
            "nom_Tpp_B": nom["Tpp_B"],
            "wc_Tpp_B": wc_pass,
            "wc_Tps_B": wc_conv,
            "wc_rho_eff_kg_m3": wc_rho,
            "wc_G_eff_gpa": wc_g,
            "wc_M_eff_gpa": wc_m,
            "distinct_materials": n_dist,
        },
        "descriptors": {
            "total_thickness_mm": float(sum(ds_nom) + 6.0 * bond_val * 1e-3),
            "bondline_um": float(bond_val),
            "adhesive_grade": adh_name,
            "distinct_materials": n_dist,
            "wc_rho_eff_kg_m3": wc_rho,
            "materials": list(mats),
        },
        "fidelity_diagnostics": {
            "mechanism": "matched_corner_causal_zener_viscoelastic_damping_and_compliant_bondlines",
            "low_fid_score": float(lf_score),
            "high_fid_score": float(wc_score),
            "low_fid_wc_Tpp_B": float(lf_wc_pass),
            "high_fid_wc_Tpp_B": float(wc_pass),
            "rel_discrepancy": float(rel_disc),
            "low_fid_would_pass": bool(
                lf_wc_stop <= t_stop
                and lf_wc_pass >= t_pass
                and lf_wc_conv <= t_conv
                and lf_wc_rho <= t_rho
                and lf_wc_g >= t_g
                and lf_wc_m >= t_m
                and n_dist >= min_dist
            ),
            "high_fid_passed": passed,
        },
        "reasons": reasons,
    }
'''


def _compile_ns() -> dict[str, Any]:
    ns: dict[str, Any] = {}
    dummy_cfg = {
        "n_layers": 5, "d_min_mm": 0.7, "d_max_mm": 14.0,
        "bond_min_um": 130.0, "bond_max_um": 420.0,
        "host_material": "aluminum_6061",
        "band_a_lo_khz": 115.0, "band_a_hi_khz": 168.0,
        "band_b_lo_khz": 215.0, "band_b_hi_khz": 258.0,
        "n_freq_a": 9, "n_freq_b": 8,
        "angles_deg": [0.0, 22.0, 35.0, 44.0],
        "perturbation_frac": 0.05,
        "target_max_Tstop_A": 0.15, "target_min_Tpp_B": 0.65,
        "target_max_Tps_B": 0.08, "max_rho_eff": 3800.0,
        "min_G_eff_gpa": 4.0, "min_M_eff_gpa": 16.0,
        "min_distinct_materials": 4,
    }
    src = _VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(dummy_cfg))
    exec(compile(src, "viscoelastic_psv_synth.py", "exec"), ns)
    return ns


def synthesize_viscoelastic_psv_metamaterial(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
) -> SynthesizedDraft:
    """Synthesize a 12-parameter viscoelastic bondline-damped oblique P-SV frontier task."""
    hc = hardness or HardnessConfig(
        hardness_level=2,
        target_tightness=0.96,
        perturbation_frac=0.05,
        n_coupled_objectives=4,
        de_cliche_seed=1,
    )
    rng = np.random.default_rng(int(seed + 173 * hc.de_cliche_seed + 29 * hc.hardness_level))

    f_shift = float(rng.uniform(-10.0, 14.0))
    band_a_lo = round(118.0 + f_shift, 1)
    band_a_hi = round(170.0 + f_shift, 1)
    band_b_lo = round(218.0 + f_shift, 1)
    band_b_hi = round(260.0 + f_shift, 1)
    ang_max = round(float(rng.uniform(42.0, 46.0)), 1)
    angles = [0.0, 22.0, 35.0, ang_max]
    eps_tol = float(np.clip(hc.perturbation_frac, 0.035, 0.075))

    n_layers = 5
    d_min_mm, d_max_mm = 0.7, 14.0
    # Realistic industrial structural-adhesive bondline thickness range (0.13 - 0.42 mm):
    # prevents escaping viscoelastic shear-lag via unphysically thin bondlines!
    bond_min_um, bond_max_um = 130.0, 420.0
    min_distinct = 4
    host_name = "aluminum_6061"

    n_freq_a, n_freq_b = 9, 8
    freqs_a = np.linspace(band_a_lo * 1e3, band_a_hi * 1e3, n_freq_a)
    freqs_b = np.linspace(band_b_lo * 1e3, band_b_hi * 1e3, n_freq_b)
    freqs_all = np.concatenate([freqs_a, freqs_b])

    ns = _compile_ns()
    eval_stack = ns["_eval_stack_metrics"]
    host = ns["CATALOG"][host_name]

    corners = [
        ([1.0] * n_layers, 1.0),
        ([1.0 - eps_tol] * n_layers, 1.0 + 1.5 * eps_tol),
        ([1.0 + eps_tol] * n_layers, 1.0 - 1.5 * eps_tol),
        ([1.0 + eps_tol if i % 2 == 0 else 1.0 - eps_tol for i in range(n_layers)], 1.0 + eps_tol),
        ([1.0 - eps_tol if i % 2 == 0 else 1.0 + eps_tol for i in range(n_layers)], 1.0 - eps_tol),
    ]

    rho_cap = 3550.0
    g_floor = 5.2
    m_floor = 21.0

    def _eval_wc(mats: list[str], ds: list[float], bond_u: float, adh: str, tol_mode: bool = True) -> dict[str, float]:
        cs = corners if tol_mode else [corners[0]]
        evs = [
            eval_stack(
                mats, [d * s for d, s in zip(ds, sc)], bond_u * sb, adh,
                freqs_all, n_freq_a, angles, host, viscoelastic=True, include_bondlines=True,
            )
            for sc, sb in cs
        ]
        return {
            "wc_stop": float(max(e["Tstop_A"] for e in evs)),
            "wc_pass": float(min(e["Tpp_B"] for e in evs)),
            "wc_conv": float(max(e["Tps_B"] for e in evs)),
            "wc_rho": float(max(e["rho_eff"] for e in evs)),
            "wc_g": float(min(e["G_eff_gpa"] for e in evs)),
            "wc_m": float(min(e["M_eff_gpa"] for e in evs)),
        }

    bounds = [(d_min_mm, d_max_mm)] * n_layers + [(bond_min_um, bond_max_um)]
    lo_v = np.array([b[0] for b in bounds], dtype=np.float64)
    hi_v = np.array([b[1] for b in bounds], dtype=np.float64)

    def _make_obj(mats: list[str], adh: str, tol_mode: bool = True):
        def _obj(x: np.ndarray) -> float:
            xc = np.clip(x, lo_v, hi_v)
            ev = _eval_wc(mats, list(xc[:n_layers]), float(xc[n_layers]), adh, tol_mode=tol_mode)
            pen = 0.0
            if ev["wc_rho"] > rho_cap:
                pen += 4.5 * (ev["wc_rho"] - rho_cap) / rho_cap + 0.5
            if ev["wc_g"] < g_floor:
                pen += 4.5 * (g_floor - ev["wc_g"]) / g_floor + 0.5
            if ev["wc_m"] < m_floor:
                pen += 3.5 * (m_floor - ev["wc_m"]) / m_floor + 0.4
            if ev["wc_pass"] < 0.58:
                pen += 6.0 * (0.58 - ev["wc_pass"]) + 0.6
            if ev["wc_stop"] > 0.14:
                pen += 5.0 * (ev["wc_stop"] - 0.14) + 0.4
            if ev["wc_conv"] > 0.08:
                pen += 5.0 * (ev["wc_conv"] - 0.08) + 0.3
            if len(set(mats)) < min_distinct:
                pen += 2.0
            # Optimize the true Pareto ranking objective (Tpp_B - Tstop_A - 0.5*Tps_B) with high-passband discipline
            score = 1.60 * ev["wc_pass"] - 1.55 * ev["wc_stop"] - 0.90 * ev["wc_conv"]
            return (10.0 + pen - 0.15 * score) if pen > 0.0 else -score
        return _obj

    motifs: list[tuple[list[str], str]] = [
        (["graphite_iso", "steel_304", "fused_silica", "graphite_iso", "aluminum_6061"], "rigid_epoxy"),
        (["titanium_ti64", "fused_silica", "graphite_iso", "steel_304", "aluminum_6061"], "rigid_epoxy"),
        (["graphite_iso", "brass_c360", "fused_silica", "graphite_iso", "aluminum_6061"], "rigid_epoxy"),
        (["fused_silica", "steel_304", "graphite_iso", "brass_c360", "aluminum_6061"], "rigid_epoxy"),
        (["glass_epoxy_g10", "brass_c360", "fused_silica", "brass_c360", "graphite_iso"], "rigid_epoxy"),
        (["glass_epoxy_g10", "steel_304", "fused_silica", "brass_c360", "graphite_iso"], "rigid_epoxy"),
        (["graphite_iso", "tungsten", "fused_silica", "brass_c360", "glass_epoxy_g10"], "rigid_epoxy"),
        (["glass_epoxy_g10", "tungsten", "magnesium_az31", "steel_304", "graphite_iso"], "rigid_epoxy"),
        (["glass_epoxy_g10", "brass_c360", "aluminum_6061", "steel_304", "graphite_iso"], "rigid_epoxy"),
        (["graphite_iso", "steel_304", "magnesium_az31", "brass_c360", "glass_epoxy_g10"], "rigid_epoxy"),
    ]
    if incumbent_witness is not None:
        im = incumbent_witness.get("materials")
        ia = str(incumbent_witness.get("adhesive_grade", ""))
        if isinstance(im, list) and len(im) == n_layers and all(m in _SOLID_CATALOG for m in im) and ia in _ADHESIVE_GRADES:
            motifs.insert(0, (list(im), ia))

    best_f = 1e9
    best_mats = motifs[0][0]
    best_adh = motifs[0][1]
    best_x = np.array([6.8, 1.6, 2.4, 1.9, 6.2, 145.0], dtype=np.float64)

    if incumbent_witness is not None:
        im = incumbent_witness.get("materials")
        it = incumbent_witness.get("thicknesses_mm")
        ib = incumbent_witness.get("bondline_um")
        ia = str(incumbent_witness.get("adhesive_grade", ""))
        if (
            isinstance(im, list) and isinstance(it, list) and len(im) == n_layers and len(it) == n_layers
            and all(m in _SOLID_CATALOG for m in im) and ia in _ADHESIVE_GRADES and isinstance(ib, (int, float))
        ):
            ix = np.clip(np.array([float(v) for v in it] + [float(ib)], dtype=np.float64), lo_v, hi_v)
            fi = _make_obj(list(im), ia)(ix)
            if fi < best_f:
                best_f, best_mats, best_adh, best_x = fi, list(im), ia, ix

    motif_basins: list[tuple[float, list[str], str, np.ndarray]] = []
    for m_idx, (mats, adh) in enumerate(motifs):
        res_de = differential_evolution(
            _make_obj(mats, adh, tol_mode=False),
            bounds=bounds,
            seed=int(seed + 29 * m_idx + 7 * hc.hardness_level),
            maxiter=30,
            popsize=11,
            tol=2e-3,
            polish=False,
        )
        xc = np.clip(res_de.x, lo_v, hi_v)
        fc = _make_obj(mats, adh, tol_mode=True)(xc)
        motif_basins.append((fc, list(mats), adh, xc))

    motif_basins.sort(key=lambda item: item[0])
    for f0, mats, adh, x0 in motif_basins[:4]:
        obj_fn = _make_obj(mats, adh, tol_mode=True)
        rp = minimize(obj_fn, x0, method="Powell", bounds=bounds, options={"maxfev": 190, "ftol": 4e-4})
        xc = np.clip(rp.x if rp.fun < f0 else x0, lo_v, hi_v)
        fc = obj_fn(xc)
        if fc < best_f:
            best_f, best_mats, best_adh, best_x = fc, list(mats), adh, xc.copy()

    # Global discrete single-layer material + adhesive coordinate polish (screen fast nominal, polish exact 5-corner)
    for pos in range(n_layers):
        cur_m = best_mats[pos]
        best_nom_cur = _make_obj(best_mats, best_adh, tol_mode=False)(best_x)
        for cand_m in _SOLID_CATALOG:
            if cand_m == cur_m:
                continue
            trial = list(best_mats)
            trial[pos] = cand_m
            if len(set(trial)) < min_distinct:
                continue
            if _make_obj(trial, best_adh, tol_mode=False)(best_x) < best_nom_cur + 0.14:
                obj_t = _make_obj(trial, best_adh, tol_mode=True)
                rp = minimize(obj_t, best_x, method="Powell", bounds=bounds, options={"maxfev": 85, "ftol": 5e-4})
                xt = np.clip(rp.x, lo_v, hi_v)
                ft = obj_t(xt)
                if ft < best_f - 1e-4:
                    best_f, best_mats, best_x = ft, trial, xt.copy()
                    best_nom_cur = _make_obj(best_mats, best_adh, tol_mode=False)(best_x)

    for cand_adh in _ADHESIVE_GRADES:
        if cand_adh == best_adh:
            continue
        obj_a = _make_obj(best_mats, cand_adh, tol_mode=True)
        if obj_a(best_x) < best_f + 0.10:
            rp = minimize(obj_a, best_x, method="Powell", bounds=bounds, options={"maxfev": 85, "ftol": 5e-4})
            xt = np.clip(rp.x, lo_v, hi_v)
            ft = obj_a(xt)
            if ft < best_f - 1e-4:
                best_f, best_adh, best_x = ft, cand_adh, xt.copy()

    # Final Nelder-Mead polish
    obj_fin = _make_obj(best_mats, best_adh, tol_mode=True)
    rnm = minimize(obj_fin, best_x, method="Nelder-Mead", options={"maxfev": 170, "xatol": 5e-4, "fatol": 1e-4})
    x_nm = np.clip(rnm.x, lo_v, hi_v)
    if obj_fin(x_nm) < best_f:
        best_x = x_nm

    witness_solution = {
        "materials": list(best_mats),
        "thicknesses_mm": [round(float(v), 4) for v in best_x[:n_layers]],
        "bondline_um": round(float(best_x[n_layers]), 2),
        "adhesive_grade": best_adh,
    }
    w_eval = _eval_wc(
        witness_solution["materials"],
        witness_solution["thicknesses_mm"],
        witness_solution["bondline_um"],
        witness_solution["adhesive_grade"],
    )

    # Tight Frontier Carving (98.0% - 98.8% of true witness frontier; razor-sharp Pareto ridge)
    t = float(np.clip(hc.target_tightness, 0.30, 0.985))
    carve = 0.94 + 0.048 * t  # 0.986 at t=0.96
    target_max_stop = round(w_eval["wc_stop"] + max(0.005, 0.006 + 0.020 * (1.0 - t)), 4)
    target_min_pass = round(w_eval["wc_pass"] * carve, 4)
    target_max_conv = round(w_eval["wc_conv"] + max(0.004, 0.005 + 0.016 * (1.0 - t)), 4)
    max_rho = round(w_eval["wc_rho"] * (1.018 + 0.035 * (1.0 - t)), 1)
    min_g = round(w_eval["wc_g"] * (0.972 - 0.035 * (1.0 - t)), 2)
    min_m = round(w_eval["wc_m"] * (0.972 - 0.035 * (1.0 - t)), 2)

    config = {
        "n_layers": n_layers,
        "d_min_mm": d_min_mm,
        "d_max_mm": d_max_mm,
        "bond_min_um": bond_min_um,
        "bond_max_um": bond_max_um,
        "host_material": host_name,
        "band_a_lo_khz": band_a_lo,
        "band_a_hi_khz": band_a_hi,
        "band_b_lo_khz": band_b_lo,
        "band_b_hi_khz": band_b_hi,
        "n_freq_a": n_freq_a,
        "n_freq_b": n_freq_b,
        "angles_deg": angles,
        "perturbation_frac": eps_tol,
        "target_max_Tstop_A": target_max_stop,
        "target_min_Tpp_B": target_min_pass,
        "target_max_Tps_B": target_max_conv,
        "max_rho_eff": max_rho,
        "min_G_eff_gpa": min_g,
        "min_M_eff_gpa": min_m,
        "min_distinct_materials": min_distinct,
    }
    verifier_source = _VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True))

    candidate_schema: dict[str, Any] = {
        "type": "object",
        "required": ["materials", "thicknesses_mm", "bondline_um", "adhesive_grade"],
        "properties": {
            "materials": {
                "type": "array",
                "minItems": n_layers,
                "maxItems": n_layers,
                "items": {"type": "string", "enum": list(_SOLID_CATALOG)},
                "description": "Ordered 5-layer isotropic solid sequence from the laboratory catalog.",
            },
            "thicknesses_mm": {
                "type": "array",
                "minItems": n_layers,
                "maxItems": n_layers,
                "items": {"type": "number", "minimum": d_min_mm, "maximum": d_max_mm},
                "unit": "mm",
                "description": "Nominal thickness (mm) of each solid layer.",
            },
            "bondline_um": {
                "type": "number",
                "minimum": bond_min_um,
                "maximum": bond_max_um,
                "unit": "um",
                "description": "Interfacial viscoelastic adhesive bondline thickness (um) at all 6 layer interfaces.",
            },
            "adhesive_grade": {
                "type": "string",
                "enum": list(_ADHESIVE_GRADES),
                "description": "Viscoelastic adhesive grade bonding the 5 solid plies and aluminum host.",
            },
        },
    }

    title = (
        f"Viscoelastic Bondline-Damped Oblique P-SV Metamaterial "
        f"({band_a_lo:.1f}-{band_a_hi:.1f} / {band_b_lo:.1f}-{band_b_hi:.1f} kHz)"
    )
    problem_statement = (
        f"## {title}\n\n"
        f"Design a compact 12-parameter (`5` discrete solids + `5` ply thicknesses in `[{d_min_mm}, {d_max_mm}] mm` + "
        f"interfacial adhesive thickness `bondline_um` in `[{bond_min_um:.0f}, {bond_max_um:.0f}] um` + "
        f"`adhesive_grade` in `{list(_ADHESIVE_GRADES)}`) elastic metamaterial slab bonded between semi-infinite "
        f"`aluminum_6061` half-spaces.\n\n"
        f"### High-Fidelity Viscoelastic & Oblique Coupled P-SV Requirements\n"
        f"Elastic wave propagation is evaluated via **4x4 coupled longitudinal (P) and vertical-shear (SV) "
        f"scattering** across laterally unbounded parallel planar layers bonded between semi-infinite lossless "
        f"`aluminum_6061` half-spaces, with an incident P wave launched from the first-listed ply side (`index 0`) "
        f"at incidence angles measured from the layer normal and **perfect-bond continuity of displacement and traction "
        f"components** enforced at every solid-adhesive and host-adhesive interface. The model accounts for "
        f"**frequency-dependent passive Zener Standard Linear Solid bulk/shear viscoelastic damping** AND "
        f"**coupled P-SV scattering through finite-thickness compliant viscoelastic adhesive bondlines** at all 6 "
        f"interfaces (exact laboratory elastic and Zener relaxation constants for each catalog solid and adhesive "
        f"are calibrated inside the physical oracle). Each band metric is computed as the arithmetic mean over "
        f"endpoint-inclusive uniform frequency grids (`{n_freq_a}` points in Band A, `{n_freq_b}` points in Band B) "
        f"at each P-wave incidence angle in `{angles}` deg and each geometry corner before taking the metric-specific "
        f"worst case across angles and corners. Nominal schema bounds apply to nominal inputs (perturbed corner "
        f"dimensions are evaluated without clipping) across nominal plus 4 corners `(plies, bondline) in "
        f"{{(-e, +1.5e), (+e, -1.5e), (alt+, +e), (alt-, -e)}}` where `e = {eps_tol*100:.1f}%`, "
        f"`alt+ = (+e, -e, +e, -e, +e)`, and `alt- = (-e, +e, -e, +e, -e)`:\n"
        f"1. **Wide-Angle P+SV Stopband A** (`{band_a_lo:.1f}-{band_a_hi:.1f} kHz`): worst-case total transmitted "
        f"energy flux `T_total = T_PP + T_PS <= {target_max_stop:.4f}`.\n"
        f"2. **Mode-Preserving Transparent Passband B** (`{band_b_lo:.1f}-{band_b_hi:.1f} kHz`): worst-case direct "
        f"P-wave transmittance `T_PP >= {target_min_pass:.4f}` AND mode-converted SV leakage `T_PS <= {target_max_conv:.4f}`.\n"
        f"3. **Lightweight Structural Load-Bearing Bounds** (aggregated across nominal and all 4 corners including all "
        f"6 bondlines: maximum thickness-weighted effective density and minimum thickness-weighted Reuss harmonic "
        f"static moduli): `wc_rho_eff <= {max_rho:.1f} kg/m^3`, static shear modulus `wc_G_eff >= {min_g:.2f} GPa`, "
        f"and static longitudinal modulus `wc_M_eff >= {min_m:.2f} GPa`.\n"
        f"4. **Material Diversity**: at least `{min_distinct}` distinct solids from `{list(_SOLID_CATALOG)}`.\n\n"
        f"**Ranking Objective**: Among feasible designs passing all requirements above, candidates are ranked by "
        f"`primary_score = wc_Tpp_B - wc_Tstop_A - 0.5 * wc_Tps_B`.\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )
    assert_method_neutral(title, field_name="title")
    assert_method_neutral(problem_statement, field_name="problem_statement")

    tags = ["coupled_psv_elastodynamics", "viscoelastic_bondline_shear_lag", "supercritical_oblique_incidence", "minlp"]
    anchors = [
        "Brekhovskikh & Godin, Acoustics of Layered Media I (1990)",
        "Rokhlin & Wang, J. Acoust. Soc. Am. 112, 822-834 (2002)",
        "Viscoelastic Load-Bearing Elastic Wave Metamaterials (Nat. Mater. / Adv. Mater. 2024-2025)",
    ]
    for c in concepts:
        if c.concept_id and c.concept_id not in tags:
            tags.append(c.concept_id)
        if c.literature_ref:
            for ref_item in (part.strip() for part in c.literature_ref.split(";")):
                if ref_item and ref_item not in anchors:
                    anchors.append(ref_item)

    return SynthesizedDraft(
        family_id="viscoelastic_psv_metamaterial",
        subdomain="elastodynamic_phononic",
        title=title,
        concept_tags=tuple(tags),
        literature_anchors=tuple(anchors),
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=witness_solution,
        witness_metrics=w_eval,
        hardness=hc,
        metadata={"config": config, "golden_seed_id": "gs_paper_viscoelastic_oblique_psv"},
    )
