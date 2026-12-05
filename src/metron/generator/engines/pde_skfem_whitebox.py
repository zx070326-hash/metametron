"""Track A White-Box 2D `skfem` PDE Reference Engine (`pde_skfem_whitebox.py`).

Implements `pde_01_thermal_fluid_heatsink`: a 100% transparent, Track A White-Box
2D conjugate thermal-fluid microchannel cold-plate topology optimization benchmark
solved live by `scikit-fem` (`skfem`) + `scipy.sparse`:
  - 13 compact parameters (2 discrete alloy/coolant choices + 11 continuous 2D
    level-set / Fourier channel topology & operating parameters)
  - Two-way nonlinear coupled 2D PDEs (4 damped Picard iterations per corner):
      1. 2D Darcy-Forchheimer pressure/flow PDE with Hele-Shaw permeability,
         RAMP solid-fluid interpolation, temperature-dependent viscosity mu(T),
         and quadratic Forchheimer inertial drag.
      2. 2D coupled solid-baseplate + fluid-channel conjugate energy PDE with
         Coarea-formula interface perimeter |grad(gamma)|, 1D fin efficiency
         eta_fin, local Graetz/Peclet convective enhancement, and SUPG
         streamline stabilization.
  - Exact machine-precision Darcy mass conservation and First Law energy balance
    verified in `self_test()`.
  - 3 worst-case LPBF fabrication & operating tolerance corners (nominal,
    eroded + low-dP, dilated/clogged + high-dP).
  - 100% public handbook material & coolant constants (`metron.packs.pde_topology`)
    and executable 1D straight parallel-channel `low_fidelity_baseline.py` exhibiting
    a genuine >30% physical low-vs-high fidelity discrepancy.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from skfem import Basis, BilinearForm, ElementTriP1, FacetBasis, LinearForm, MeshTri, condense, solve
from skfem.helpers import dot, grad

from metron.generator.engines.base import HardnessConfig, SynthesizedDraft
from metron.generator.schema import (
    TRACK_WHITEBOX_MULTIFIDELITY,
    ConceptPrimitive,
    assert_method_neutral,
)
from metron.generator.verifier_audit import run_verifier_single

PDE_01_FAMILY_ID = "pde_01_thermal_fluid_heatsink"
PDE_01_SUBDOMAIN = "pde_thermal_fluid_heatsink"

PDE_01_PUBLIC_MATERIALS: tuple[str, ...] = (
    "AlSi10Mg",
    "Cu_OFHC",
    "Ti6Al4V",
    "SiC_Ceramic",
    "Water_300K",
    "Dielectric_Coolant",
    "Air_300K",
)

PDE_01_SOLID_CHOICES: tuple[str, ...] = ("AlSi10Mg", "Cu_OFHC", "Ti6Al4V", "SiC_Ceramic")
PDE_01_FLUID_CHOICES: tuple[str, ...] = ("Water_300K", "Dielectric_Coolant", "Air_300K")

PDE_01_CONT_SPECS: tuple[tuple[str, float, float, str], ...] = (
    ("channel_height_mm", 0.18, 0.65, "Microchannel fin/fluid depth H_z (mm)"),
    ("baseplate_mm", 0.25, 1.50, "Solid conductive baseplate thickness H_b beneath channels (mm)"),
    ("inlet_dp_kpa", 0.80, 12.0, "Nominal inlet-to-outlet driving gauge pressure drop Delta_P (kPa)"),
    ("phi_bias", -0.60, 0.60, "2D level-set solid-fraction threshold offset"),
    ("k_y_freq", 1.50, 6.20, "Transverse microchannel spatial frequency (full periods across L_y)"),
    ("phase_y", -1.5708, 1.5708, "Transverse channel phase shift (rad)"),
    ("bend_amp", -0.85, 0.85, "Streamwise serpentine deflection amplitude"),
    ("taper_x", -0.75, 0.75, "Streamwise inlet-to-outlet fin tapering slope"),
    ("c_diag1", -0.80, 0.80, "2D diagonal manifold Fourier mode cos(2*pi*u)*cos(2*pi*v)"),
    ("c_diag2", -0.80, 0.80, "2D asymmetric cross-harmonic sin(2*pi*u)*cos(pi*v)"),
    ("c_hotspot_focus", -0.85, 0.85, "Localized Gaussian topology modulation around downstream hotspot"),
)

# Fixed physical domain & mesh parameters (100% shared across witness opt, verify.py, & docs)
_NX = 48
_NY = 24
_LX = 0.016
_LY = 0.008
_H_ELEM = math.sqrt(_LX * _LY / (_NX * _NY))
_N_PICARD = 4
_PICARD_OMEGA = 0.65
_T_IN_K = 300.0
_RAMP_Q_K = 6.0
_RAMP_Q_TH = 3.0
_SIGMOID_BETA = 12.0


def _build_mesh_cache() -> dict[str, Any]:
    xs = np.linspace(0.0, _LX, _NX + 1)
    ys = np.linspace(0.0, _LY, _NY + 1)
    mesh = MeshTri.init_tensor(xs, ys).with_boundaries(
        {
            "inlet": lambda x: np.isclose(x[0], 0.0),
            "outlet": lambda x: np.isclose(x[0], _LX),
        }
    )
    elem = ElementTriP1()
    basis = Basis(mesh, elem)
    fb_out = FacetBasis(mesh, elem, facets="outlet")
    d_in = basis.get_dofs("inlet").all()
    d_out = basis.get_dofs("outlet").all()
    d_p = np.union1d(d_in, d_out)
    u_n = mesh.p[0] / _LX
    v_n = mesh.p[1] / _LY
    active = (u_n >= 0.12) & (u_n <= 0.88) & (v_n >= 0.12) & (v_n <= 0.88)
    plenum = (
        0.5
        * (1.0 + np.tanh((u_n - 0.07) / 0.02))
        * 0.5
        * (1.0 + np.tanh((0.93 - u_n) / 0.02))
    )

    def _qflux(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        u = x / _LX
        v = y / _LY
        q1 = 1.05e6 * np.exp(-((u - 0.28) ** 2 / 0.018 + (v - 0.26) ** 2 / 0.045))
        q2 = 1.55e6 * np.exp(-((u - 0.75) ** 2 / 0.018 + (v - 0.72) ** 2 / 0.045))
        return 6.0e4 + q1 + q2

    @LinearForm
    def _rhs_s(v: Any, w: Any) -> Any:
        return _qflux(w.x[0], w.x[1]) * v

    fs_vec = _rhs_s.assemble(basis)
    return {
        "mesh": mesh,
        "basis": basis,
        "fb_out": fb_out,
        "d_in": d_in,
        "d_out": d_out,
        "d_p": d_p,
        "u_n": u_n,
        "v_n": v_n,
        "active": active,
        "plenum": plenum,
        "fs_vec": fs_vec,
        "q_in": float(np.sum(fs_vec)),
        "q_nodal": _qflux(mesh.p[0], mesh.p[1]),
    }


_CACHE: dict[str, Any] | None = None


def _get_cache() -> dict[str, Any]:
    global _CACHE
    if _CACHE is None:
        _CACHE = _build_mesh_cache()
    return _CACHE


@LinearForm
def _FORM_AREA(v: Any, w: Any) -> Any:
    return w.val * v


@BilinearForm
def _FORM_DARCY(u: Any, v: Any, w: Any) -> Any:
    return w.kap * dot(grad(u), grad(v))


@BilinearForm
def _FORM_ASS(u: Any, v: Any, w: Any) -> Any:
    return w.Ks * dot(grad(u), grad(v)) + w.hsf * u * v


@BilinearForm
def _FORM_ASF(u: Any, v: Any, w: Any) -> Any:
    return -w.hsf * u * v


@BilinearForm
def _FORM_AFF(u: Any, v: Any, w: Any) -> Any:
    wgu = w.wx * grad(u)[0] + w.wy * grad(u)[1]
    wgv = w.wx * grad(v)[0] + w.wy * grad(v)[1]
    return w.Kf * dot(grad(u), grad(v)) - u * wgv + w.hsf * u * v + w.tau * wgu * wgv


@BilinearForm
def _FORM_AOUT(u: Any, v: Any, w: Any) -> Any:
    return w.wn * u * v


def _get_pde_catalog() -> dict[str, dict[str, Any]]:
    from metron.packs import load_pack_script

    return load_pack_script("pde_topology", "pde_utils.py").PDE_PUBLIC_CONSTANTS_CATALOG


def _solve_corner_host(
    cand: dict[str, Any],
    *,
    phi_shift: float = 0.0,
    hz_scale: float = 1.0,
    dp_scale: float = 1.0,
) -> dict[str, float]:
    c = _get_cache()
    basis, fb_out = c["basis"], c["fb_out"]
    catalog = _get_pde_catalog()
    s_props = catalog[cand["solid_material"]]["properties"]
    f_props = catalog[cand["coolant_fluid"]]["properties"]

    k_s = float(s_props["k_W_mK"])
    rho_s = float(s_props["rho_kg_m3"])
    k_f = float(f_props["k_W_mK"])
    rho_f = float(f_props["rho_kg_m3"])
    cp_f = float(f_props["cp_J_kgK"])
    mu_ref = float(f_props["mu_Pa_s"])
    visc_b = float(f_props["visc_b"])
    visc_dT = float(f_props["visc_dT_ref_K"])
    c_F = float(f_props["forchheimer_cF"])
    t_safe = float(f_props["t_max_safe_K"])

    Hz = float(cand["channel_height_mm"]) * 1e-3 * hz_scale
    Hb = float(cand["baseplate_mm"]) * 1e-3
    dP = float(cand["inlet_dp_kpa"]) * 1e3 * dp_scale

    u_n, v_n = c["u_n"], c["v_n"]
    arg_y = (
        2.0 * math.pi * float(cand["k_y_freq"])
        * (v_n + 0.14 * float(cand["bend_amp"]) * np.sin(math.pi * u_n))
        + float(cand["phase_y"])
    )
    phi = (
        float(cand["phi_bias"])
        + phi_shift
        + 0.60 * np.cos(arg_y)
        + 0.30 * float(cand["taper_x"]) * (u_n - 0.5)
        + 0.34 * float(cand["c_diag1"]) * np.cos(2.0 * math.pi * u_n) * np.cos(2.0 * math.pi * v_n)
        + 0.30 * float(cand["c_diag2"]) * np.sin(2.0 * math.pi * u_n) * np.cos(math.pi * v_n)
        + 0.38
        * float(cand["c_hotspot_focus"])
        * np.exp(-((u_n - 0.75) ** 2 / 0.045 + (v_n - 0.72) ** 2 / 0.075))
    )
    g_nodal = (1.0 / (1.0 + np.exp(-np.clip(_SIGMOID_BETA * phi, -30.0, 30.0)))) * c["plenum"]
    g_field = basis.interpolate(g_nodal)
    g_qp = np.clip(np.asarray(g_field), 0.0, 1.0)
    grad_g_mag = np.sqrt(g_field.grad[0] ** 2 + g_field.grad[1] ** 2 + 1e-12)
    grad_g_eff = np.minimum(grad_g_mag, 1.5 / _H_ELEM)

    area_tot = _LX * _LY
    area_solid = float(np.sum(_FORM_AREA.assemble(basis, val=g_qp)))
    perim_int = float(np.sum(_FORM_AREA.assemble(basis, val=grad_g_mag)))
    w_solid_mm = (2.0 * area_solid / max(perim_int, 1e-9)) * 1e3
    w_fluid_mm = (2.0 * max(area_tot - area_solid, 0.0) / max(perim_int, 1e-9)) * 1e3
    min_feat_mm = min(w_solid_mm, w_fluid_mm)
    solid_frac = area_solid / area_tot
    mass_g = rho_s * area_tot * (Hb + Hz * solid_frac) * 1e3

    K_f = (Hz ** 2) / 12.0
    K_s = 1e-5 * K_f
    K_eff_qp = K_s + (K_f - K_s) * (1.0 - g_qp) / (1.0 + _RAMP_Q_K * g_qp)
    sqrt_K_qp = np.sqrt(K_eff_qp)

    g_out = np.clip(np.asarray(fb_out.interpolate(g_nodal)), 0.0, 1.0)
    K_eff_out = K_s + (K_f - K_s) * (1.0 - g_out) / (1.0 + _RAMP_Q_K * g_out)
    sqrt_K_out = np.sqrt(K_eff_out)

    Ks_qp = k_s * (Hb + Hz * g_qp / (1.0 + _RAMP_Q_TH * (1.0 - g_qp)))
    Kf_qp = Hz * k_f * (1.0 - g_qp + 1e-3)

    tf_qp = np.zeros_like(g_qp)
    tf_out = np.zeros_like(g_out)
    umag_qp = np.zeros_like(g_qp)
    umag_out = np.zeros_like(g_out)
    p_bc = np.zeros(basis.N, dtype=np.float64)
    p_bc[c["d_in"]] = dP

    ts = np.zeros(basis.N, dtype=np.float64)
    tf = np.zeros(basis.N, dtype=np.float64)
    vdot_in = 0.0
    vdot_out = 0.0
    q_out_adv = 0.0

    for it in range(_N_PICARD):
        dt_cl = np.clip(tf_qp, 0.0, 150.0)
        mu_qp = mu_ref * np.exp(-visc_b * dt_cl / (dt_cl + visc_dT))
        kap_qp = K_eff_qp / (mu_qp + rho_f * c_F * sqrt_K_qp * umag_qp)

        A_p = _FORM_DARCY.assemble(basis, kap=kap_qp)
        p = solve(*condense(A_p, np.zeros(basis.N), x=p_bc, D=c["d_p"]))
        res_p = A_p @ p
        vdot_in = float(Hz * np.sum(res_p[c["d_in"]]))
        vdot_out = float(-Hz * np.sum(res_p[c["d_out"]]))

        vel_qp = -kap_qp[None, :, :] * basis.interpolate(p).grad
        vel_mag_new = np.sqrt(vel_qp[0] ** 2 + vel_qp[1] ** 2 + 1e-16)

        dt_out_cl = np.clip(tf_out, 0.0, 150.0)
        mu_out = mu_ref * np.exp(-visc_b * dt_out_cl / (dt_out_cl + visc_dT))
        kap_out = K_eff_out / (mu_out + rho_f * c_F * sqrt_K_out * umag_out)
        vel_out_vec = -kap_out[None, :, :] * fb_out.interpolate(p).grad
        vel_out_mag_new = np.sqrt(vel_out_vec[0] ** 2 + vel_out_vec[1] ** 2 + 1e-16)
        wn_out = rho_f * cp_f * Hz * np.maximum(vel_out_vec[0], 0.0)

        w_adv = rho_f * cp_f * Hz * vel_qp
        Pe_loc = (rho_f * cp_f * vel_mag_new * (2.0 * Hz)) / k_f
        graetz = 1.0 + 0.35 * np.minimum(Pe_loc, 60.0) ** (1.0 / 3.0)
        h_floor = (5.385 * k_f / (2.0 * Hz)) * (1.0 - g_qp) * graetz
        h_wall = (7.54 * k_f / (2.0 * Hz)) * graetz
        m_fin = np.sqrt(np.maximum(2.0 * h_wall / (k_s * _H_ELEM), 1e-12))
        mH = np.clip(m_fin * Hz, 1e-4, 20.0)
        eta_fin = np.tanh(mH) / mH
        h_sf = h_floor + h_wall * (Hz * grad_g_eff) * eta_fin + 0.01 * (k_f / Hz)

        w_mag = np.sqrt(w_adv[0] ** 2 + w_adv[1] ** 2 + 1e-18)
        tau_qp = (_H_ELEM / (2.0 * np.maximum(w_mag, 1e-12))) * np.tanh(
            np.minimum(w_mag * _H_ELEM / (2.0 * np.maximum(Kf_qp, 1e-9)), 20.0)
        )
        tau_qp = np.where(w_mag > 1e-8, tau_qp, 0.0)

        Ass = _FORM_ASS.assemble(basis, Ks=Ks_qp, hsf=h_sf)
        Asf = _FORM_ASF.assemble(basis, hsf=h_sf)
        Aff_out = _FORM_AOUT.assemble(fb_out, wn=wn_out)
        Aff = _FORM_AFF.assemble(basis, Kf=Kf_qp, hsf=h_sf, wx=w_adv[0], wy=w_adv[1], tau=tau_qp) + Aff_out
        K_tot = sp.bmat([[Ass, Asf], [Asf.T, Aff]], format="csc")
        sol = spla.spsolve(K_tot, np.concatenate([c["fs_vec"], np.zeros(basis.N)]))
        ts = sol[: basis.N]
        tf = sol[basis.N :]
        q_out_adv = float(np.ones(basis.N) @ (Aff_out @ tf))

        tf_new_qp = np.asarray(basis.interpolate(tf))
        tf_new_out = np.asarray(fb_out.interpolate(tf))
        if it == 0:
            tf_qp, tf_out = tf_new_qp, tf_new_out
            umag_qp, umag_out = vel_mag_new, vel_out_mag_new
        else:
            om = _PICARD_OMEGA
            tf_qp = om * tf_new_qp + (1.0 - om) * tf_qp
            tf_out = om * tf_new_out + (1.0 - om) * tf_out
            umag_qp = om * vel_mag_new + (1.0 - om) * umag_qp
            umag_out = om * vel_out_mag_new + (1.0 - om) * umag_out

    t_chip = ts + c["q_nodal"] * (Hb / k_s)
    dt_spread = float(np.max(t_chip[c["active"]]) - np.min(t_chip[c["active"]]))
    return {
        "r_th_K_W": float(np.max(t_chip)) / c["q_in"],
        "dt_spread_K": dt_spread,
        "wpump_mW": float(dP * vdot_in * 1e3),
        "mass_g": float(mass_g),
        "min_feat_mm": float(min_feat_mm),
        "w_solid_mm": float(w_solid_mm),
        "w_fluid_mm": float(w_fluid_mm),
        "solid_frac": float(solid_frac),
        "perim_mm": float(perim_int * 1e3),
        "vdot_mL_s": float(vdot_in * 1e6),
        "tf_max_K": float(np.max(tf)),
        "t_fluid_margin_K": float(t_safe - (_T_IN_K + float(np.max(tf)))),
        "rel_mass_err": abs(vdot_in - vdot_out) / max(abs(vdot_in), 1e-18),
        "rel_energy_err": abs(c["q_in"] - q_out_adv) / c["q_in"],
    }


def _eval_all_corners_host(cand: dict[str, Any], delta_phi: float) -> dict[str, float]:
    r_nom = _solve_corner_host(cand, phi_shift=0.0, hz_scale=1.0, dp_scale=1.0)
    r_ero = _solve_corner_host(cand, phi_shift=-delta_phi, hz_scale=1.05, dp_scale=0.94)
    r_dil = _solve_corner_host(cand, phi_shift=+delta_phi, hz_scale=0.95, dp_scale=1.06)
    s_min_feat = float(_get_pde_catalog()[cand["solid_material"]]["properties"]["min_feature_mm"])
    return {
        "r_th_wc_K_W": max(r_nom["r_th_K_W"], r_ero["r_th_K_W"], r_dil["r_th_K_W"]),
        "dt_spread_wc_K": max(r_nom["dt_spread_K"], r_ero["dt_spread_K"], r_dil["dt_spread_K"]),
        "wpump_wc_mW": max(r_nom["wpump_mW"], r_ero["wpump_mW"], r_dil["wpump_mW"]),
        "solid_mass_g": r_nom["mass_g"],
        "min_feature_mm": r_nom["min_feat_mm"],
        "min_feature_req_mm": s_min_feat,
        "t_fluid_margin_wc_K": min(r_nom["t_fluid_margin_K"], r_ero["t_fluid_margin_K"], r_dil["t_fluid_margin_K"]),
        "solid_frac_nom": r_nom["solid_frac"],
        "perim_mm_nom": r_nom["perim_mm"],
        "vdot_nom_mL_s": r_nom["vdot_mL_s"],
        "r_th_nom_K_W": r_nom["r_th_K_W"],
        "dt_spread_nom_K": r_nom["dt_spread_K"],
        "wpump_nom_mW": r_nom["wpump_mW"],
    }


def _compute_primary_score(
    r_th_wc: float,
    dt_spread_wc: float,
    wpump_wc: float,
    solid_mass_g: float,
    refs: dict[str, float],
) -> float:
    return float(
        2.0
        - 0.40 * (r_th_wc / refs["r_th_ref"])
        - 0.28 * (dt_spread_wc / refs["dt_ref"])
        - 0.17 * (wpump_wc / refs["wpump_ref"])
        - 0.15 * (solid_mass_g / refs["mass_ref"])
    )


def _optimize_witness(
    *,
    delta_phi: float,
    seed: int,
    incumbent_witness: dict[str, Any] | None = None,
    n_random_init: int = 24,
    powell_maxfev: int = 80,
) -> tuple[dict[str, Any], dict[str, float]]:
    rng = np.random.default_rng(seed + 4109)
    lo = np.array([s[1] for s in PDE_01_CONT_SPECS], dtype=np.float64)
    hi = np.array([s[2] for s in PDE_01_CONT_SPECS], dtype=np.float64)
    names = [s[0] for s in PDE_01_CONT_SPECS]

    # Reference scales matching physical trade-offs across AlSi10Mg & Cu_OFHC
    refs = {"r_th_ref": 1.35, "dt_ref": 20.0, "wpump_ref": 3.5, "mass_ref": 0.72}
    # Soft caps during witness carving to stay on the balanced Pareto knee (neither heavy Cu nor high-power pump!)
    mass_soft_cap = 0.76
    wpump_soft_cap = 3.80

    def _vec_to_cand(x: np.ndarray, smat: str, fmat: str) -> dict[str, Any]:
        xc = np.clip(x, lo, hi)
        d: dict[str, Any] = {"solid_material": smat, "coolant_fluid": fmat}
        for name, val in zip(names, xc):
            d[name] = round(float(val), 6)
        return d

    def _loss(x: np.ndarray, smat: str, fmat: str) -> float:
        cand = _vec_to_cand(x, smat, fmat)
        m = _eval_all_corners_host(cand, delta_phi)
        score = _compute_primary_score(
            m["r_th_wc_K_W"], m["dt_spread_wc_K"], m["wpump_wc_mW"], m["solid_mass_g"], refs
        )
        pen = 0.0
        if m["solid_mass_g"] > mass_soft_cap:
            pen += 4.0 * ((m["solid_mass_g"] - mass_soft_cap) / mass_soft_cap) ** 2 + 0.8 * (m["solid_mass_g"] - mass_soft_cap)
        if m["wpump_wc_mW"] > wpump_soft_cap:
            pen += 3.0 * ((m["wpump_wc_mW"] - wpump_soft_cap) / wpump_soft_cap) ** 2 + 0.5 * (m["wpump_wc_mW"] - wpump_soft_cap)
        feat_req = m["min_feature_req_mm"] + 0.06
        if m["min_feature_mm"] < feat_req:
            pen += 6.0 * ((feat_req - m["min_feature_mm"]) / feat_req) ** 2 + 1.0 * (feat_req - m["min_feature_mm"])
        if m["t_fluid_margin_wc_K"] < 15.0:
            pen += 4.0 * ((15.0 - m["t_fluid_margin_wc_K"]) / 15.0) ** 2
        return -score + pen

    # Curated physics-informed starting points across the two leading alloys + Water_300K
    seeds_init: list[tuple[str, str, np.ndarray]] = [
        (
            "Cu_OFHC",
            "Water_300K",
            np.array([0.38, 0.48, 5.5, -0.05, 4.4, 0.25, 0.30, -0.25, 0.30, -0.30, -0.45]),
        ),
        (
            "Cu_OFHC",
            "Water_300K",
            np.array([0.46, 0.44, 4.2, -0.15, 4.8, -0.40, -0.25, -0.35, -0.20, 0.35, -0.55]),
        ),
        (
            "AlSi10Mg",
            "Water_300K",
            np.array([0.42, 1.35, 5.2, -0.08, 4.8, 0.20, 0.25, -0.25, 0.25, -0.25, -0.40]),
        ),
    ]
    if incumbent_witness is not None:
        try:
            sm = str(incumbent_witness.get("solid_material", "Cu_OFHC"))
            fm = str(incumbent_witness.get("coolant_fluid", "Water_300K"))
            if sm in PDE_01_SOLID_CHOICES and fm in PDE_01_FLUID_CHOICES:
                x_inc = np.array([float(incumbent_witness[n]) for n in names], dtype=np.float64)
                seeds_init.insert(0, (sm, fm, np.clip(x_inc, lo, hi)))
        except Exception:
            pass

    for idx in range(max(0, n_random_init)):
        smat = "Cu_OFHC" if idx % 3 != 2 else "AlSi10Mg"
        x_r = rng.uniform(lo, hi)
        if smat == "Cu_OFHC":
            x_r[1] = float(rng.uniform(0.30, 0.62))
        else:
            x_r[1] = float(rng.uniform(0.90, 1.48))
        x_r[2] = float(rng.uniform(2.5, 8.5))
        seeds_init.append((smat, "Water_300K", x_r))

    best_loss = float("inf")
    best_tuple: tuple[str, str, np.ndarray] = seeds_init[0]
    scored_starts: list[tuple[float, str, str, np.ndarray]] = []
    for smat, fmat, x0 in seeds_init:
        lv = _loss(x0, smat, fmat)
        scored_starts.append((lv, smat, fmat, x0))
        if lv < best_loss:
            best_loss = lv
            best_tuple = (smat, fmat, x0)

    scored_starts.sort(key=lambda item: item[0])
    # Refine top 2 distinct starting basins via Nelder-Mead / Powell
    best_cand = _vec_to_cand(best_tuple[2], best_tuple[0], best_tuple[1])
    for _, smat, fmat, x0 in scored_starts[:2]:
        res = minimize(
            lambda x: _loss(x, smat, fmat),
            x0,
            method="Nelder-Mead",
            options={"maxfev": int(powell_maxfev), "xatol": 5e-3, "fatol": 5e-4},
        )
        if float(res.fun) < best_loss:
            best_loss = float(res.fun)
            best_cand = _vec_to_cand(res.x, smat, fmat)

    best_metrics = _eval_all_corners_host(best_cand, delta_phi)
    return best_cand, best_metrics


def _build_candidate_schema() -> dict[str, Any]:
    props: dict[str, Any] = {
        "solid_material": {
            "type": "string",
            "enum": list(PDE_01_SOLID_CHOICES),
            "description": "Cold-plate solid structural/conductive material from public_materials.json.",
        },
        "coolant_fluid": {
            "type": "string",
            "enum": list(PDE_01_FLUID_CHOICES),
            "description": "Working coolant fluid from public_materials.json.",
        },
    }
    for name, lo, hi, desc in PDE_01_CONT_SPECS:
        props[name] = {
            "type": "number",
            "minimum": float(lo),
            "maximum": float(hi),
            "description": desc,
        }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["solid_material", "coolant_fluid"] + [s[0] for s in PDE_01_CONT_SPECS],
        "properties": props,
    }


_LOW_FID_TEMPLATE = '''"""Executable 1D Straight Parallel-Channel Low-Fidelity Baseline for `pde_01_thermal_fluid_heatsink`.

Implements the textbook 1D isothermal linear Poiseuille + uniform-heat-flux parallel-channel
heat-sink model using the EXACT SAME handbook constants from `/app/public_materials.json`.
Deliberately omits:
  - 2D Darcy-Forchheimer inertial drag and flow maldistribution around wavy/bifurcated fins
  - 2D asymmetric dual-hotspot heat spreading & thermal wake coupling
  - Temperature-dependent coolant viscosity mu(T)
  - LPBF manufacturing erosion/dilation & pressure-drift tolerance corners
"""

from __future__ import annotations

import math
from typing import Any

__PUBLIC_MATERIALS_LITERAL__

CONFIG = __CONFIG_JSON__


def evaluate_low_fidelity(candidate: dict[str, Any]) -> dict[str, Any]:
    """Evaluate 1D straight parallel-channel analytical baseline (fast, pure Python/math)."""
    if not isinstance(candidate, dict):
        return {"ok": False, "error": "candidate must be a dict", "primary_score": 0.0}
    smat = candidate.get("solid_material")
    fmat = candidate.get("coolant_fluid")
    if smat not in PUBLIC_MATERIALS or fmat not in PUBLIC_MATERIALS:
        return {"ok": False, "error": "unknown solid_material or coolant_fluid", "primary_score": 0.0}
    try:
        Hz = float(candidate["channel_height_mm"]) * 1e-3
        Hb = float(candidate["baseplate_mm"]) * 1e-3
        dP = float(candidate["inlet_dp_kpa"]) * 1e3
        phi_bias = float(candidate["phi_bias"])
        k_y_freq = float(candidate["k_y_freq"])
    except Exception as exc:
        return {"ok": False, "error": f"invalid numeric field: {exc}", "primary_score": 0.0}

    s_props = PUBLIC_MATERIALS[smat]["properties"]
    f_props = PUBLIC_MATERIALS[fmat]["properties"]
    k_s = float(s_props["k_W_mK"])
    rho_s = float(s_props["rho_kg_m3"])
    k_f = float(f_props["k_W_mK"])
    rho_f = float(f_props["rho_kg_m3"])
    cp_f = float(f_props["cp_J_kgK"])
    mu_ref = float(f_props["mu_Pa_s"])

    Lx = float(CONFIG["lx_m"])
    Ly = float(CONFIG["ly_m"])
    Q_in = float(CONFIG["q_in_W"])
    area = Lx * Ly

    # 1D average solid fraction estimate from phi_bias (plenum occupancy 0.86)
    solid_frac_1d = 0.86 * (1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, 2.5 * phi_bias)))))
    porosity_1d = max(0.05, 1.0 - solid_frac_1d)

    # 1D linear isothermal Poiseuille parallel-channel flow (omits Forchheimer drag & 2D tortuosity!)
    K_f = (Hz ** 2) / 12.0
    vdot_1d = porosity_1d * (K_f / mu_ref) * (dP / Lx) * (Ly * Hz)
    wpump_1d_mW = dP * vdot_1d * 1e3

    # 1D uniform heat flux bulk fluid rise + parallel-plate laminar Nusselt convective film + baseplate
    q_avg = Q_in / area
    dt_bulk_1d = Q_in / max(rho_f * cp_f * vdot_1d, 1e-9)
    n_fins = max(1.0, 2.0 * k_y_freq)
    fin_area_ratio = porosity_1d + (2.0 * n_fins * Hz / Ly)
    h_1d = (5.385 * k_f / (2.0 * Hz)) * fin_area_ratio
    dt_film_1d = q_avg / max(h_1d, 1e-6)
    dt_base_1d = q_avg * (Hb / k_s)
    tmax_1d = dt_bulk_1d + dt_film_1d + dt_base_1d
    r_th_1d = tmax_1d / Q_in
    # 1D uniform-flux model predicts temperature spread equals bulk inlet-to-outlet fluid rise
    dt_spread_1d = 0.76 * dt_bulk_1d
    mass_1d_g = rho_s * area * (Hb + Hz * solid_frac_1d) * 1e3

    refs = CONFIG["score_refs"]
    score_1d = (
        2.0
        - 0.40 * (r_th_1d / float(refs["r_th_ref"]))
        - 0.28 * (dt_spread_1d / float(refs["dt_ref"]))
        - 0.17 * (wpump_1d_mW / float(refs["wpump_ref"]))
        - 0.15 * (mass_1d_g / float(refs["mass_ref"]))
    )
    th = CONFIG["thresholds"]
    would_pass = bool(
        r_th_1d <= float(th["r_th_max_K_W"])
        and dt_spread_1d <= float(th["dt_spread_max_K"])
        and wpump_1d_mW <= float(th["wpump_max_mW"])
        and mass_1d_g <= float(th["mass_max_g"])
    )
    return {
        "ok": True,
        "model": "1d_straight_parallel_channel_linear_poiseuille",
        "primary_score": float(score_1d),
        "would_pass_1d": would_pass,
        "r_th_1d_K_W": float(r_th_1d),
        "dt_spread_1d_K": float(dt_spread_1d),
        "wpump_1d_mW": float(wpump_1d_mW),
        "solid_mass_1d_g": float(mass_1d_g),
        "vdot_1d_mL_s": float(vdot_1d * 1e6),
    }
'''


_VERIFY_TEMPLATE = '''"""Standalone Track A White-Box 2D `skfem` Conjugate Thermal-Fluid Heat Sink Verifier."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from skfem import Basis, BilinearForm, ElementTriP1, FacetBasis, LinearForm, MeshTri, condense, solve
from skfem.helpers import dot, grad

__PUBLIC_MATERIALS_LITERAL__

CONFIG = __CONFIG_JSON__

_NX = int(CONFIG["nx"])
_NY = int(CONFIG["ny"])
_LX = float(CONFIG["lx_m"])
_LY = float(CONFIG["ly_m"])
_H_ELEM = math.sqrt(_LX * _LY / (_NX * _NY))
_N_PICARD = int(CONFIG["n_picard"])
_PICARD_OMEGA = float(CONFIG["picard_omega"])
_T_IN_K = float(CONFIG["t_in_K"])
_RAMP_Q_K = float(CONFIG["ramp_q_k"])
_RAMP_Q_TH = float(CONFIG["ramp_q_th"])
_SIGMOID_BETA = float(CONFIG["sigmoid_beta"])
_DELTA_PHI = float(CONFIG["delta_phi"])

_XS = np.linspace(0.0, _LX, _NX + 1)
_YS = np.linspace(0.0, _LY, _NY + 1)
_MESH = MeshTri.init_tensor(_XS, _YS).with_boundaries(
    {
        "inlet": lambda x: np.isclose(x[0], 0.0),
        "outlet": lambda x: np.isclose(x[0], _LX),
    }
)
_ELEM = ElementTriP1()
_BASIS = Basis(_MESH, _ELEM)
_FB_OUT = FacetBasis(_MESH, _ELEM, facets="outlet")
_D_IN = _BASIS.get_dofs("inlet").all()
_D_OUT = _BASIS.get_dofs("outlet").all()
_D_P = np.union1d(_D_IN, _D_OUT)
_U_NODE = _MESH.p[0] / _LX
_V_NODE = _MESH.p[1] / _LY
_ACTIVE = (_U_NODE >= 0.12) & (_U_NODE <= 0.88) & (_V_NODE >= 0.12) & (_V_NODE <= 0.88)
_PLENUM = (
    0.5 * (1.0 + np.tanh((_U_NODE - 0.07) / 0.02))
    * 0.5 * (1.0 + np.tanh((0.93 - _U_NODE) / 0.02))
)


def _qflux(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    u = x / _LX
    v = y / _LY
    q1 = 1.05e6 * np.exp(-((u - 0.28) ** 2 / 0.018 + (v - 0.26) ** 2 / 0.045))
    q2 = 1.55e6 * np.exp(-((u - 0.75) ** 2 / 0.018 + (v - 0.72) ** 2 / 0.045))
    return 6.0e4 + q1 + q2


@LinearForm
def _FORM_RHS_S(v: Any, w: Any) -> Any:
    return _qflux(w.x[0], w.x[1]) * v


@LinearForm
def _FORM_AREA(v: Any, w: Any) -> Any:
    return w.val * v


@BilinearForm
def _FORM_DARCY(u: Any, v: Any, w: Any) -> Any:
    return w.kap * dot(grad(u), grad(v))


@BilinearForm
def _FORM_ASS(u: Any, v: Any, w: Any) -> Any:
    return w.Ks * dot(grad(u), grad(v)) + w.hsf * u * v


@BilinearForm
def _FORM_ASF(u: Any, v: Any, w: Any) -> Any:
    return -w.hsf * u * v


@BilinearForm
def _FORM_AFF(u: Any, v: Any, w: Any) -> Any:
    wgu = w.wx * grad(u)[0] + w.wy * grad(u)[1]
    wgv = w.wx * grad(v)[0] + w.wy * grad(v)[1]
    return w.Kf * dot(grad(u), grad(v)) - u * wgv + w.hsf * u * v + w.tau * wgu * wgv


@BilinearForm
def _FORM_AOUT(u: Any, v: Any, w: Any) -> Any:
    return w.wn * u * v


_FS_VEC = _FORM_RHS_S.assemble(_BASIS)
_Q_IN = float(np.sum(_FS_VEC))
_Q_NODAL = _qflux(_MESH.p[0], _MESH.p[1])


def _reject(reasons: list[str]) -> dict[str, Any]:
    return {
        "passed": False,
        "primary_score": 0.0,
        "min_margin": -1.0,
        "margins": {},
        "metrics": {},
        "descriptors": {},
        "fidelity_diagnostics": {},
        "reasons": reasons,
    }


def _solve_corner(
    cand: dict[str, Any],
    *,
    phi_shift: float = 0.0,
    hz_scale: float = 1.0,
    dp_scale: float = 1.0,
    force_uniform_fluid: bool = False,
    disable_nonlinear: bool = False,
) -> dict[str, float]:
    s_props = PUBLIC_MATERIALS[cand["solid_material"]]["properties"]
    f_props = PUBLIC_MATERIALS[cand["coolant_fluid"]]["properties"]

    k_s = float(s_props["k_W_mK"])
    rho_s = float(s_props["rho_kg_m3"])
    k_f = float(f_props["k_W_mK"])
    rho_f = float(f_props["rho_kg_m3"])
    cp_f = float(f_props["cp_J_kgK"])
    mu_ref = float(f_props["mu_Pa_s"])
    visc_b = 0.0 if disable_nonlinear else float(f_props["visc_b"])
    visc_dT = float(f_props["visc_dT_ref_K"])
    c_F = 0.0 if disable_nonlinear else float(f_props["forchheimer_cF"])
    t_safe = float(f_props["t_max_safe_K"])

    Hz = float(cand["channel_height_mm"]) * 1e-3 * hz_scale
    Hb = float(cand["baseplate_mm"]) * 1e-3
    dP = float(cand["inlet_dp_kpa"]) * 1e3 * dp_scale

    if force_uniform_fluid:
        g_nodal = np.zeros_like(_U_NODE)
    else:
        arg_y = (
            2.0 * math.pi * float(cand["k_y_freq"])
            * (_V_NODE + 0.14 * float(cand["bend_amp"]) * np.sin(math.pi * _U_NODE))
            + float(cand["phase_y"])
        )
        phi = (
            float(cand["phi_bias"])
            + phi_shift
            + 0.60 * np.cos(arg_y)
            + 0.30 * float(cand["taper_x"]) * (_U_NODE - 0.5)
            + 0.34 * float(cand["c_diag1"]) * np.cos(2.0 * math.pi * _U_NODE) * np.cos(2.0 * math.pi * _V_NODE)
            + 0.30 * float(cand["c_diag2"]) * np.sin(2.0 * math.pi * _U_NODE) * np.cos(math.pi * _V_NODE)
            + 0.38
            * float(cand["c_hotspot_focus"])
            * np.exp(-((_U_NODE - 0.75) ** 2 / 0.045 + (_V_NODE - 0.72) ** 2 / 0.075))
        )
        g_nodal = (1.0 / (1.0 + np.exp(-np.clip(_SIGMOID_BETA * phi, -30.0, 30.0)))) * _PLENUM

    g_field = _BASIS.interpolate(g_nodal)
    g_qp = np.clip(np.asarray(g_field), 0.0, 1.0)
    grad_g_mag = np.sqrt(g_field.grad[0] ** 2 + g_field.grad[1] ** 2 + 1e-12)
    grad_g_eff = np.minimum(grad_g_mag, 1.5 / _H_ELEM)

    area_tot = _LX * _LY
    area_solid = float(np.sum(_FORM_AREA.assemble(_BASIS, val=g_qp)))
    perim_int = float(np.sum(_FORM_AREA.assemble(_BASIS, val=grad_g_mag)))
    w_solid_mm = (2.0 * area_solid / max(perim_int, 1e-9)) * 1e3
    w_fluid_mm = (2.0 * max(area_tot - area_solid, 0.0) / max(perim_int, 1e-9)) * 1e3
    min_feat_mm = min(w_solid_mm, w_fluid_mm)
    solid_frac = area_solid / area_tot
    mass_g = rho_s * area_tot * (Hb + Hz * solid_frac) * 1e3

    K_f = (Hz ** 2) / 12.0
    K_s = 1e-5 * K_f
    K_eff_qp = K_s + (K_f - K_s) * (1.0 - g_qp) / (1.0 + _RAMP_Q_K * g_qp)
    sqrt_K_qp = np.sqrt(K_eff_qp)

    g_out = np.clip(np.asarray(_FB_OUT.interpolate(g_nodal)), 0.0, 1.0)
    K_eff_out = K_s + (K_f - K_s) * (1.0 - g_out) / (1.0 + _RAMP_Q_K * g_out)
    sqrt_K_out = np.sqrt(K_eff_out)

    Ks_qp = k_s * (Hb + Hz * g_qp / (1.0 + _RAMP_Q_TH * (1.0 - g_qp)))
    Kf_qp = Hz * k_f * (1.0 - g_qp + 1e-3)

    tf_qp = np.zeros_like(g_qp)
    tf_out = np.zeros_like(g_out)
    umag_qp = np.zeros_like(g_qp)
    umag_out = np.zeros_like(g_out)
    p_bc = np.zeros(_BASIS.N, dtype=np.float64)
    p_bc[_D_IN] = dP

    ts = np.zeros(_BASIS.N, dtype=np.float64)
    tf = np.zeros(_BASIS.N, dtype=np.float64)
    vdot_in = 0.0
    vdot_out = 0.0
    q_out_adv = 0.0
    iters = 1 if disable_nonlinear else _N_PICARD

    for it in range(iters):
        dt_cl = np.clip(tf_qp, 0.0, 150.0)
        mu_qp = mu_ref * np.exp(-visc_b * dt_cl / (dt_cl + visc_dT))
        kap_qp = K_eff_qp / (mu_qp + rho_f * c_F * sqrt_K_qp * umag_qp)

        A_p = _FORM_DARCY.assemble(_BASIS, kap=kap_qp)
        p = solve(*condense(A_p, np.zeros(_BASIS.N), x=p_bc, D=_D_P))
        res_p = A_p @ p
        vdot_in = float(Hz * np.sum(res_p[_D_IN]))
        vdot_out = float(-Hz * np.sum(res_p[_D_OUT]))

        vel_qp = -kap_qp[None, :, :] * _BASIS.interpolate(p).grad
        vel_mag_new = np.sqrt(vel_qp[0] ** 2 + vel_qp[1] ** 2 + 1e-16)

        dt_out_cl = np.clip(tf_out, 0.0, 150.0)
        mu_out = mu_ref * np.exp(-visc_b * dt_out_cl / (dt_out_cl + visc_dT))
        kap_out = K_eff_out / (mu_out + rho_f * c_F * sqrt_K_out * umag_out)
        vel_out_vec = -kap_out[None, :, :] * _FB_OUT.interpolate(p).grad
        vel_out_mag_new = np.sqrt(vel_out_vec[0] ** 2 + vel_out_vec[1] ** 2 + 1e-16)
        wn_out = rho_f * cp_f * Hz * np.maximum(vel_out_vec[0], 0.0)

        w_adv = rho_f * cp_f * Hz * vel_qp
        Pe_loc = (rho_f * cp_f * vel_mag_new * (2.0 * Hz)) / k_f
        graetz = 1.0 + 0.35 * np.minimum(Pe_loc, 60.0) ** (1.0 / 3.0)
        h_floor = (5.385 * k_f / (2.0 * Hz)) * (1.0 - g_qp) * graetz
        h_wall = (7.54 * k_f / (2.0 * Hz)) * graetz
        m_fin = np.sqrt(np.maximum(2.0 * h_wall / (k_s * _H_ELEM), 1e-12))
        mH = np.clip(m_fin * Hz, 1e-4, 20.0)
        eta_fin = np.tanh(mH) / mH
        h_sf = h_floor + h_wall * (Hz * grad_g_eff) * eta_fin + 0.01 * (k_f / Hz)

        w_mag = np.sqrt(w_adv[0] ** 2 + w_adv[1] ** 2 + 1e-18)
        tau_qp = (_H_ELEM / (2.0 * np.maximum(w_mag, 1e-12))) * np.tanh(
            np.minimum(w_mag * _H_ELEM / (2.0 * np.maximum(Kf_qp, 1e-9)), 20.0)
        )
        tau_qp = np.where(w_mag > 1e-8, tau_qp, 0.0)

        Ass = _FORM_ASS.assemble(_BASIS, Ks=Ks_qp, hsf=h_sf)
        Asf = _FORM_ASF.assemble(_BASIS, hsf=h_sf)
        Aff_out = _FORM_AOUT.assemble(_FB_OUT, wn=wn_out)
        Aff = _FORM_AFF.assemble(_BASIS, Kf=Kf_qp, hsf=h_sf, wx=w_adv[0], wy=w_adv[1], tau=tau_qp) + Aff_out
        K_tot = sp.bmat([[Ass, Asf], [Asf.T, Aff]], format="csc")
        sol = spla.spsolve(K_tot, np.concatenate([_FS_VEC, np.zeros(_BASIS.N)]))
        ts = sol[: _BASIS.N]
        tf = sol[_BASIS.N :]
        q_out_adv = float(np.ones(_BASIS.N) @ (Aff_out @ tf))

        tf_new_qp = np.asarray(_BASIS.interpolate(tf))
        tf_new_out = np.asarray(_FB_OUT.interpolate(tf))
        if it == 0:
            tf_qp, tf_out = tf_new_qp, tf_new_out
            umag_qp, umag_out = vel_mag_new, vel_out_mag_new
        else:
            om = _PICARD_OMEGA
            tf_qp = om * tf_new_qp + (1.0 - om) * tf_qp
            tf_out = om * tf_new_out + (1.0 - om) * tf_out
            umag_qp = om * vel_mag_new + (1.0 - om) * umag_qp
            umag_out = om * vel_out_mag_new + (1.0 - om) * umag_out

    t_chip = ts + _Q_NODAL * (Hb / k_s)
    dt_spread = float(np.max(t_chip[_ACTIVE]) - np.min(t_chip[_ACTIVE]))
    return {
        "r_th_K_W": float(np.max(t_chip)) / _Q_IN,
        "dt_spread_K": dt_spread,
        "wpump_mW": float(dP * vdot_in * 1e3),
        "mass_g": float(mass_g),
        "min_feat_mm": float(min_feat_mm),
        "w_solid_mm": float(w_solid_mm),
        "w_fluid_mm": float(w_fluid_mm),
        "solid_frac": float(solid_frac),
        "perim_mm": float(perim_int * 1e3),
        "vdot_m3_s": float(vdot_in),
        "vdot_mL_s": float(vdot_in * 1e6),
        "ts_min_K": float(np.min(ts)),
        "tf_min_K": float(np.min(tf)),
        "tf_max_K": float(np.max(tf)),
        "t_fluid_margin_K": float(t_safe - (_T_IN_K + float(np.max(tf)))),
        "rel_mass_err": abs(vdot_in - vdot_out) / max(abs(vdot_in), 1e-18),
        "rel_energy_err": abs(_Q_IN - q_out_adv) / _Q_IN,
    }


def _eval_low_fidelity_internal(cand: dict[str, Any]) -> dict[str, Any]:
    s_props = PUBLIC_MATERIALS[cand["solid_material"]]["properties"]
    f_props = PUBLIC_MATERIALS[cand["coolant_fluid"]]["properties"]
    k_s = float(s_props["k_W_mK"])
    rho_s = float(s_props["rho_kg_m3"])
    k_f = float(f_props["k_W_mK"])
    rho_f = float(f_props["rho_kg_m3"])
    cp_f = float(f_props["cp_J_kgK"])
    mu_ref = float(f_props["mu_Pa_s"])

    Hz = float(cand["channel_height_mm"]) * 1e-3
    Hb = float(cand["baseplate_mm"]) * 1e-3
    dP = float(cand["inlet_dp_kpa"]) * 1e3
    phi_bias = float(cand["phi_bias"])
    k_y_freq = float(cand["k_y_freq"])
    area = _LX * _LY

    q_in_lf = float(CONFIG["q_in_W"])
    solid_frac_1d = 0.86 * (1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, 2.5 * phi_bias)))))
    porosity_1d = max(0.05, 1.0 - solid_frac_1d)
    K_f = (Hz ** 2) / 12.0
    vdot_1d = porosity_1d * (K_f / mu_ref) * (dP / _LX) * (_LY * Hz)
    wpump_1d_mW = dP * vdot_1d * 1e3
    q_avg = q_in_lf / area
    dt_bulk_1d = q_in_lf / max(rho_f * cp_f * vdot_1d, 1e-9)
    n_fins = max(1.0, 2.0 * k_y_freq)
    fin_area_ratio = porosity_1d + (2.0 * n_fins * Hz / _LY)
    h_1d = (5.385 * k_f / (2.0 * Hz)) * fin_area_ratio
    dt_film_1d = q_avg / max(h_1d, 1e-6)
    dt_base_1d = q_avg * (Hb / k_s)
    r_th_1d = (dt_bulk_1d + dt_film_1d + dt_base_1d) / q_in_lf
    dt_spread_1d = 0.76 * dt_bulk_1d
    mass_1d_g = rho_s * area * (Hb + Hz * solid_frac_1d) * 1e3

    refs = CONFIG["score_refs"]
    score_1d = (
        2.0
        - 0.40 * (r_th_1d / float(refs["r_th_ref"]))
        - 0.28 * (dt_spread_1d / float(refs["dt_ref"]))
        - 0.17 * (wpump_1d_mW / float(refs["wpump_ref"]))
        - 0.15 * (mass_1d_g / float(refs["mass_ref"]))
    )
    th = CONFIG["thresholds"]
    would_pass = bool(
        r_th_1d <= float(th["r_th_max_K_W"])
        and dt_spread_1d <= float(th["dt_spread_max_K"])
        and wpump_1d_mW <= float(th["wpump_max_mW"])
        and mass_1d_g <= float(th["mass_max_g"])
    )
    return {
        "score": float(score_1d),
        "would_pass": would_pass,
        "r_th_1d_K_W": float(r_th_1d),
        "wpump_1d_mW": float(wpump_1d_mW),
    }


def self_test() -> dict[str, Any]:
    """Verify exact analytical Poiseuille flow, Darcy mass conservation, and First Law energy balance."""
    ref_cand = {
        "solid_material": "AlSi10Mg",
        "coolant_fluid": "Water_300K",
        "channel_height_mm": 0.40,
        "baseplate_mm": 0.80,
        "inlet_dp_kpa": 4.0,
        "phi_bias": 0.0,
        "k_y_freq": 3.0,
        "phase_y": 0.2,
        "bend_amp": 0.3,
        "taper_x": -0.2,
        "c_diag1": 0.25,
        "c_diag2": -0.25,
        "c_hotspot_focus": -0.3,
    }
    # 1. Exact uniform parallel-plate Poiseuille analytical benchmark (gamma=0, linear)
    uni = _solve_corner(ref_cand, force_uniform_fluid=True, disable_nonlinear=True)
    mu_w = float(PUBLIC_MATERIALS["Water_300K"]["properties"]["mu_Pa_s"])
    Hz = 0.40e-3
    dP = 4.0e3
    vdot_exact = ((Hz ** 3) * _LY / (12.0 * mu_w * _LX)) * dP
    poiseuille_err = abs(uni["vdot_m3_s"] - vdot_exact) / vdot_exact

    # 2. Full heterogeneous 2D nonlinear Darcy-Forchheimer + conjugate thermal conservation
    het = _solve_corner(ref_cand)
    passed = bool(
        poiseuille_err < 1e-10
        and het["rel_mass_err"] < 1e-10
        and het["rel_energy_err"] < 1e-10
        and het["ts_min_K"] >= -1e-6
        and het["tf_min_K"] >= -1e-6
    )
    return {
        "passed": passed,
        "poiseuille_analytical_rel_err": float(poiseuille_err),
        "darcy_mass_conservation_rel_err": float(het["rel_mass_err"]),
        "first_law_energy_balance_rel_err": float(het["rel_energy_err"]),
        "ts_min_K": float(het["ts_min_K"]),
        "tf_min_K": float(het["tf_min_K"]),
    }


def verify(candidate: Any) -> dict[str, Any]:
    """Validate and evaluate a 2D thermal-fluid heat sink candidate across all 3 LPBF corners."""
    if not isinstance(candidate, dict):
        return _reject(["Candidate must be a JSON object."])

    bounds = CONFIG["bounds"]
    solid_choices = CONFIG["solid_choices"]
    fluid_choices = CONFIG["fluid_choices"]
    required_keys = {"solid_material", "coolant_fluid"} | set(bounds.keys())
    extra_keys = set(candidate.keys()) - required_keys
    if extra_keys:
        return _reject([f"Unexpected keys: {sorted(extra_keys)}"])
    missing_keys = required_keys - set(candidate.keys())
    if missing_keys:
        return _reject([f"Missing required keys: {sorted(missing_keys)}"])

    smat = candidate.get("solid_material")
    fmat = candidate.get("coolant_fluid")
    if not isinstance(smat, str) or smat not in solid_choices:
        return _reject([f"solid_material must be one of {solid_choices}"])
    if not isinstance(fmat, str) or fmat not in fluid_choices:
        return _reject([f"coolant_fluid must be one of {fluid_choices}"])

    clean: dict[str, Any] = {"solid_material": smat, "coolant_fluid": fmat}
    for key, (lo, hi) in bounds.items():
        raw_v = candidate.get(key)
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            return _reject([f"Field `{key}` must be a finite number."])
        try:
            fv = float(raw_v)
        except Exception:
            return _reject([f"Field `{key}` cannot be converted to float."])
        if not math.isfinite(fv):
            return _reject([f"Field `{key}` must be finite."])
        if fv < float(lo) or fv > float(hi):
            return _reject([f"Field `{key}`={fv} out of bounds [{lo}, {hi}]."])
        clean[key] = fv

    r_nom = _solve_corner(clean, phi_shift=0.0, hz_scale=1.0, dp_scale=1.0)
    r_ero = _solve_corner(clean, phi_shift=-_DELTA_PHI, hz_scale=1.05, dp_scale=0.94)
    r_dil = _solve_corner(clean, phi_shift=+_DELTA_PHI, hz_scale=0.95, dp_scale=1.06)

    r_th_wc = max(r_nom["r_th_K_W"], r_ero["r_th_K_W"], r_dil["r_th_K_W"])
    dt_spread_wc = max(r_nom["dt_spread_K"], r_ero["dt_spread_K"], r_dil["dt_spread_K"])
    wpump_wc = max(r_nom["wpump_mW"], r_ero["wpump_mW"], r_dil["wpump_mW"])
    solid_mass_g = r_nom["mass_g"]
    min_feat_mm = r_nom["min_feat_mm"]
    min_feat_req_mm = float(PUBLIC_MATERIALS[smat]["properties"]["min_feature_mm"])
    t_fluid_margin_wc = min(r_nom["t_fluid_margin_K"], r_ero["t_fluid_margin_K"], r_dil["t_fluid_margin_K"])

    th = CONFIG["thresholds"]
    r_th_max = float(th["r_th_max_K_W"])
    dt_max = float(th["dt_spread_max_K"])
    wp_max = float(th["wpump_max_mW"])
    mass_max = float(th["mass_max_g"])
    tf_margin_min = float(th["t_fluid_margin_min_K"])

    margins = {
        "r_th_wc": float((r_th_max - r_th_wc) / r_th_max),
        "dt_spread_wc": float((dt_max - dt_spread_wc) / dt_max),
        "wpump_wc": float((wp_max - wpump_wc) / wp_max),
        "solid_mass": float((mass_max - solid_mass_g) / mass_max),
        "min_feature_width": float((min_feat_mm - min_feat_req_mm) / min_feat_req_mm),
        "coolant_thermal_margin": float((t_fluid_margin_wc - tf_margin_min) / max(tf_margin_min, 1.0)),
    }
    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)

    refs = CONFIG["score_refs"]
    primary_score = float(
        2.0
        - 0.40 * (r_th_wc / float(refs["r_th_ref"]))
        - 0.28 * (dt_spread_wc / float(refs["dt_ref"]))
        - 0.17 * (wpump_wc / float(refs["wpump_ref"]))
        - 0.15 * (solid_mass_g / float(refs["mass_ref"]))
    )

    lf = _eval_low_fidelity_internal(clean)
    rel_disc = abs(lf["score"] - primary_score) / max(abs(primary_score), 0.1)

    reasons: list[str] = []
    if not passed:
        for k, mv in margins.items():
            if mv < 0.0:
                reasons.append(f"Constraint `{k}` violated (margin={mv:.4f})")

    return {
        "passed": passed,
        "primary_score": primary_score,
        "min_margin": min_margin,
        "margins": margins,
        "metrics": {
            "r_th_wc_K_W": float(r_th_wc),
            "r_th_nom_K_W": float(r_nom["r_th_K_W"]),
            "dt_spread_wc_K": float(dt_spread_wc),
            "dt_spread_nom_K": float(r_nom["dt_spread_K"]),
            "wpump_wc_mW": float(wpump_wc),
            "wpump_nom_mW": float(r_nom["wpump_mW"]),
            "solid_mass_g": float(solid_mass_g),
            "min_feature_mm": float(min_feat_mm),
            "t_fluid_margin_wc_K": float(t_fluid_margin_wc),
            "vdot_nom_mL_s": float(r_nom["vdot_mL_s"]),
            "q_in_W": float(_Q_IN),
            "max_rel_mass_err": float(max(r_nom["rel_mass_err"], r_ero["rel_mass_err"], r_dil["rel_mass_err"])),
            "max_rel_energy_err": float(max(r_nom["rel_energy_err"], r_ero["rel_energy_err"], r_dil["rel_energy_err"])),
        },
        "descriptors": {
            "solid_material": smat,
            "coolant_fluid": fmat,
            "solid_volume_fraction": float(r_nom["solid_frac"]),
            "interface_perimeter_mm": float(r_nom["perim_mm"]),
            "min_feature_width_mm": float(min_feat_mm),
            "solid_mass_g": float(solid_mass_g),
        },
        "fidelity_diagnostics": {
            "mechanism": "1d_linear_poiseuille_uniform_flux_vs_2d_skfem_darcy_forchheimer_conjugate_fem",
            "low_fid_score": float(lf["score"]),
            "high_fid_score": float(primary_score),
            "rel_discrepancy": float(rel_disc),
            "low_fid_would_pass": bool(lf["would_pass"]),
            "high_fid_passed": passed,
            "low_fid_r_th_K_W": float(lf["r_th_1d_K_W"]),
            "low_fid_wpump_mW": float(lf["wpump_1d_mW"]),
        },
        "reasons": reasons,
    }
'''


def _render_problem_statement(config: dict[str, Any]) -> str:
    th = config["thresholds"]
    refs = config["score_refs"]
    delta_phi = float(config["delta_phi"])
    return f"""Design a 2D conjugate microchannel cold-plate heat sink topology on a compact footprint `Omega = [0, L_x] x [0, L_y]` (`L_x = 16.0 mm`, `L_y = 8.0 mm`) cooling a dual-hotspot power-electronics module under LPBF additive-manufacturing tolerance corners.

## Governing 2D Multiphysics PDEs (`scikit-fem` P1 FEM, `48 x 24` Structured Triangular Mesh)
Every physical property is provided verbatim in `/app/public_materials.json` (zero hidden constants).

1. **Spatial Heat Load (`q''(x, y)` in W/m^2, total `Q_in = {config['q_in_W']:.4f} W`)**:
   With normalized coordinates `u = x / L_x`, `v = y / L_y`:
   `q''(x, y) = 6.0e4 + 1.05e6 * exp(-((u - 0.28)^2 / 0.018 + (v - 0.26)^2 / 0.045)) + 1.55e6 * exp(-((u - 0.75)^2 / 0.018 + (v - 0.72)^2 / 0.045))`.

2. **2D Level-Set Solid/Fluid Topology (`gamma(x, y) in [0, 1]`, `1 = solid`, `0 = fluid`)**:
   Evaluated on mesh vertices and P1-interpolated across triangles:
   - `arg_y = 2*pi*k_y_freq*(v + 0.14*bend_amp*sin(pi*u)) + phase_y`
   - `phi(u, v) = phi_bias + delta_phi_corner + 0.60*cos(arg_y) + 0.30*taper_x*(u - 0.5) + 0.34*c_diag1*cos(2*pi*u)*cos(2*pi*v) + 0.30*c_diag2*sin(2*pi*u)*cos(pi*v) + 0.38*c_hotspot_focus*exp(-((u - 0.75)^2 / 0.045 + (v - 0.72)^2 / 0.075))`
   - Inlet/outlet distribution plenums: `plenum(u) = 0.25*(1 + tanh((u - 0.07)/0.02))*(1 + tanh((0.93 - u)/0.02))`
   - `gamma = plenum(u) / (1 + exp(-clip(12.0 * phi, -30, 30)))`
   - Element length scale `h_e = sqrt(L_x * L_y / (48 * 24)) = 0.333333 mm`; Coarea interface perimeter density `|grad(gamma)|` (capped at `1.5 / h_e` inside convective wall transfer).

3. **Two-Way Coupled Nonlinear Fixed-Point Loop (4 Picard iterations `it = 0, 1, 2, 3`, initialized at `theta_f = 0`, `|u| = 0`)**:
   - **Picard update schedule**: On `it = 0`, the newly solved `theta_f` and `|u|` fields are adopted directly without relaxation (`omega = 1.0`). On `it = 1, 2, 3`, damped under-relaxation `field_next = 0.65 * field_solved + 0.35 * field_prev` is applied. All final reported flow and temperature metrics are evaluated directly from the `it = 3` linear solves.
   - **Temperature-dependent viscosity**: `mu(theta_f) = mu_Pa_s * exp(-visc_b * dT / (dT + visc_dT_ref_K))`, `dT = clip(theta_f, 0, 150)`.
   - **Darcy-Forchheimer flow PDE**: Hele-Shaw permeability `K_f = H_z^2 / 12`, `K_s = 1e-5 * K_f`, RAMP `K_eff(gamma) = K_s + (K_f - K_s)*(1 - gamma)/(1 + 6*gamma)`, mobility `kappa_eff = K_eff / (mu + rho_f * forchheimer_cF * sqrt(K_eff) * |u|)`. Solve `-div(kappa_eff * grad(p)) = 0` with `p(0, y) = Delta_P`, `p(L_x, y) = 0`, and zero-flux side walls `y = 0, L_y`. Local velocity `u = -kappa_eff * grad(p)`. Using the standard outward unit boundary normal `n` (`n = (-1, 0)` on the inlet `x = 0`), positive volumetric inflow is `Vdot = H_z * int_inlet (-u . n) ds = H_z * int_inlet (kappa_eff * grad(p) . n) ds` (evaluated from the exact weak boundary residual `H_z * sum((A_p @ p)[inlet])`), and pumping power is `W_pump = Delta_P * Vdot`.
   - **Coupled 2D conjugate solid-fluid energy PDE** (`theta_s = T_s - 300 K`, `theta_f = T_f - 300 K`, `w = rho_f * cp_f * H_z * u`):
     - Solid conductance `K_s_th = k_s * (H_b + H_z * gamma / (1 + 3*(1 - gamma)))`; fluid conductance `K_f_th = H_z * k_f * (1 - gamma + 1e-3)`.
     - Interfacial conductance `h_sf`: `Pe_loc = rho_f * cp_f * |u| * (2*H_z) / k_f`, `graetz = 1 + 0.35 * min(Pe_loc, 60)^(1/3)`, `h_floor = (5.385 * k_f / (2*H_z)) * (1 - gamma) * graetz`, `h_wall = (7.54 * k_f / (2*H_z)) * graetz`, fin efficiency `eta_fin = tanh(m*H_z)/(m*H_z)` with `m = sqrt(2*h_wall/(k_s*h_e))`, `h_sf = h_floor + h_wall * (H_z * min(|grad(gamma)|, 1.5/h_e)) * eta_fin + 0.01 * (k_f / H_z)`.
     - Weak system: solid `int (K_s_th grad(theta_s).grad(v_s) + h_sf*(theta_s - theta_f)*v_s) = int q'' v_s`; fluid `int (K_f_th grad(theta_f).grad(v_f) - theta_f*(w.grad(v_f)) + h_sf*(theta_f - theta_s)*v_f + tau*(w.grad(theta_f))*(w.grad(v_f))) + int_outlet max(w_x, 0)*theta_f*v_f = 0`, with SUPG `tau = (h_e/(2*|w|))*tanh(min(|w|*h_e/(2*K_f_th), 20))` (`0` when `|w| <= 1e-8`).
     - Thermal boundary conditions (encoded directly by the weak form above): natural zero-flux adiabatic boundaries (`K_s_th grad(theta_s) . n = 0`) on all four edges of the solid domain `dOmega`; Danckwerts zero-excess-temperature coolant inflow (`T_f,in = 300.0 K`, i.e., zero total incoming enthalpy flux `(K_f_th grad(theta_f) - w*theta_f).n = 0`) at the inlet `x = 0`; zero-diffusive-flux advective outflow (`K_f_th grad(theta_f).n = 0`, carrying out enthalpy `int_outlet max(w_x, 0)*theta_f ds`) at the outlet `x = L_x`; and adiabatic insulated side walls (`y = 0, L_y`).
     - Chip surface excess temperature: `theta_chip(x, y) = theta_s(x, y) + q''(x, y) * H_b / k_s`.

## Three Worst-Case LPBF Tolerance & Operating Corners
1. `nominal`: `delta_phi = 0.0`, `H_z_scale = 1.00`, `dP_scale = 1.00`.
2. `eroded_low_dp`: `delta_phi = -{delta_phi:.4f}`, `H_z_scale = 1.05`, `dP_scale = 0.94`.
3. `dilated_high_dp`: `delta_phi = +{delta_phi:.4f}`, `H_z_scale = 0.95`, `dP_scale = 1.06`.

## Hard Feasibility Constraints (ALL Must Satisfy `margin >= 0`)
- **Worst-case hotspot thermal resistance**: `r_th_wc_K_W = max_corners(max_Omega(theta_chip) / Q_in) <= {th['r_th_max_K_W']:.4f} K/W`.
- **Worst-case active-die temperature non-uniformity**: over `0.12 <= u <= 0.88`, `0.12 <= v <= 0.88`, `dt_spread_wc_K = max_corners(max_active(theta_chip) - min_active(theta_chip)) <= {th['dt_spread_max_K']:.4f} K`.
- **Worst-case hydraulic pumping power**: `wpump_wc_mW = max_corners(Delta_P_corner * Vdot_corner * 1e3) <= {th['wpump_max_mW']:.4f} mW`.
- **Nominal solid cold-plate mass**: `solid_mass_g = rho_s * L_x * L_y * (H_b + H_z * solid_frac_nom) * 1e3 <= {th['mass_max_g']:.4f} g`.
- **LPBF minimum mean hydraulic feature width**: `min_feature_mm = min(2*Area_solid/Perim, 2*Area_fluid/Perim) * 1e3 >= min_feature_mm(solid_material)` (from `/app/public_materials.json`).
- **Worst-case coolant thermal safety margin**: `t_fluid_margin_wc_K = min_corners(t_max_safe_K - (300.0 + max_Omega(theta_f))) >= {th['t_fluid_margin_min_K']:.2f} K`.

## Ranking Objective (`primary_score`, maximize)
`primary_score = 2.0 - 0.40*(r_th_wc_K_W / {refs['r_th_ref']:.4f}) - 0.28*(dt_spread_wc_K / {refs['dt_ref']:.4f}) - 0.17*(wpump_wc_mW / {refs['wpump_ref']:.4f}) - 0.15*(solid_mass_g / {refs['mass_ref']:.4f})`.

## Low-Fidelity Baseline Discrepancy (`/app/low_fidelity_baseline.py`)
The provided 1D straight parallel-channel baseline (`evaluate_low_fidelity`) assumes isothermal linear Poiseuille flow and uniform average heat flux `q_avg = Q_in / (L_x * L_y)` using the exact same `/app/public_materials.json` constants:
- 1D average solid fraction `solid_frac_1d = 0.86 / (1 + exp(-clip(2.5 * phi_bias, -30, 30)))` (with `0.86` active fin-zone length fraction `0.93 - 0.07` excluding the two 7% inlet/outlet plenums) and channel porosity `porosity_1d = max(0.05, 1 - solid_frac_1d)`.
- 1D linear Poiseuille flow `Vdot_1d = porosity_1d * (H_z^2 / (12 * mu_Pa_s)) * (Delta_P / L_x) * (L_y * H_z)` and pumping power `wpump_1d_mW = Delta_P * Vdot_1d * 1e3`.
- 1D thermal resistance: bulk coolant rise `dt_bulk_1d = Q_in / max(rho_f * cp_f * Vdot_1d, 1e-9)`, effective fin-area ratio `fin_area_ratio = porosity_1d + 2 * max(1, 2*k_y_freq) * H_z / L_y`, convective film `h_1d = (5.385 * k_f / (2*H_z)) * fin_area_ratio`, `r_th_1d = (dt_bulk_1d + q_avg/h_1d + q_avg*H_b/k_s) / Q_in`, active-die temperature spread estimate `dt_spread_1d = 0.76 * dt_bulk_1d` (matching the active-die streamwise span `0.88 - 0.12 = 0.76`), and `solid_mass_1d_g = rho_s * (L_x * L_y) * (H_b + H_z * solid_frac_1d) * 1e3`, ranked with the exact same `primary_score` formula.
Bridging the gap to the true 2D nonlinear Darcy-Forchheimer conjugate PDE requires accounting for Forchheimer inertial drag, 2D asymmetric hotspot wake cooling, temperature-dependent viscosity, and LPBF erosion/dilation corners.
"""


def synthesize_pde_01_thermal_fluid_heatsink(
    *,
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
    n_random_init: int = 18,
    powell_maxfev: int = 70,
) -> SynthesizedDraft:
    """Synthesize Track A White-Box 2D `skfem` conjugate thermal-fluid heat sink benchmark."""
    t0 = time.perf_counter()
    hc = hardness or HardnessConfig(
        hardness_level=2,
        target_tightness=0.94,
        perturbation_frac=0.05,
        n_coupled_objectives=5,
        de_cliche_seed=seed % 997,
    )
    delta_phi = round(max(0.08, min(0.24, 3.0 * float(hc.perturbation_frac))), 4)

    witness, w_metrics = _optimize_witness(
        delta_phi=delta_phi,
        seed=seed,
        incumbent_witness=incumbent_witness,
        n_random_init=n_random_init,
        powell_maxfev=powell_maxfev,
    )

    # Tight Witness-First Pareto threshold carving (guarantees witness min_margin >= 0.02 while rejecting random/trivial!)
    # Slack shrinks monotonically with target_tightness in [0.65, 0.985]
    tight = max(0.65, min(0.985, float(hc.target_tightness)))
    slack_frac = max(0.022, min(0.18, 0.022 + 0.35 * (1.0 - tight)))
    aux_extra = 0.005 if tight >= 0.97 else 0.02
    th = {
        "r_th_max_K_W": round(w_metrics["r_th_wc_K_W"] * (1.0 + slack_frac), 4),
        "dt_spread_max_K": round(w_metrics["dt_spread_wc_K"] * (1.0 + slack_frac), 4),
        "wpump_max_mW": round(w_metrics["wpump_wc_mW"] * (1.0 + slack_frac + aux_extra), 4),
        "mass_max_g": round(w_metrics["solid_mass_g"] * (1.0 + slack_frac + aux_extra), 4),
        "t_fluid_margin_min_K": 5.0,
    }
    score_refs = {
        "r_th_ref": 1.35,
        "dt_ref": 20.0,
        "wpump_ref": 3.5,
        "mass_ref": 0.72,
    }

    cache = _get_cache()
    config: dict[str, Any] = {
        "nx": _NX,
        "ny": _NY,
        "lx_m": _LX,
        "ly_m": _LY,
        "q_in_W": round(cache["q_in"], 6),
        "n_picard": _N_PICARD,
        "picard_omega": _PICARD_OMEGA,
        "t_in_K": _T_IN_K,
        "ramp_q_k": _RAMP_Q_K,
        "ramp_q_th": _RAMP_Q_TH,
        "sigmoid_beta": _SIGMOID_BETA,
        "delta_phi": delta_phi,
        "solid_choices": list(PDE_01_SOLID_CHOICES),
        "fluid_choices": list(PDE_01_FLUID_CHOICES),
        "bounds": {name: [float(lo), float(hi)] for name, lo, hi, _ in PDE_01_CONT_SPECS},
        "thresholds": th,
        "score_refs": score_refs,
    }

    from metron.packs import load_pack_script

    pde_utils = load_pack_script("pde_topology", "pde_utils.py")
    pub_mats = pde_utils.export_pde_public_constants_json(PDE_01_PUBLIC_MATERIALS)
    pub_lit = pde_utils.render_pde_constants_python_literal(PDE_01_PUBLIC_MATERIALS, var_name="PUBLIC_MATERIALS")
    cfg_json = json.dumps(config, indent=2, sort_keys=True)

    verifier_source = (
        _VERIFY_TEMPLATE.replace("__PUBLIC_MATERIALS_LITERAL__", pub_lit).replace("__CONFIG_JSON__", cfg_json)
    )
    low_fid_source = (
        _LOW_FID_TEMPLATE.replace("__PUBLIC_MATERIALS_LITERAL__", pub_lit).replace("__CONFIG_JSON__", cfg_json)
    )
    problem_statement = _render_problem_statement(config)
    title = "2D Conjugate Darcy-Forchheimer Thermal-Fluid Microchannel Heat Sink Topology"
    assert_method_neutral(title, field_name="title")
    assert_method_neutral(problem_statement, field_name="problem_statement")
    assert_method_neutral(low_fid_source, field_name="low_fidelity_baseline_source")

    # Verify witness directly via standalone verifier to populate authoritative witness_metrics
    ev = run_verifier_single(verifier_source, witness, timeout_sec=30.0)
    rep = ev.get("report") or {}
    if not (ev.get("ok") and ev.get("passed")):
        raise RuntimeError(f"pde_01 witness failed standalone verify: {ev}")

    dt_synth = round(time.perf_counter() - t0, 3)
    concept_tags = tuple(
        dict.fromkeys(
            [
                "skfem_2d_fem",
                "darcy_forchheimer_flow",
                "conjugate_heat_transfer",
                "microchannel_heatsink_topology",
                "robust_erosion_dilation",
                *(t for c in concepts for t in c.tags),
            ]
        )
    )

    return SynthesizedDraft(
        family_id=PDE_01_FAMILY_ID,
        subdomain=PDE_01_SUBDOMAIN,
        title=title,
        concept_tags=concept_tags,
        literature_anchors=(
            "Borrvall & Petersson, Int. J. Numer. Methods Fluids 41, 77-107 (2003)",
            "Alexandersen & Andreasen, Fluids 5(1), 29 (2020)",
            "Wang, Lazarov & Sigmund, Struct. Multidisc. Optim. 43, 767-784 (2011)",
        ),
        problem_statement=problem_statement,
        candidate_schema=_build_candidate_schema(),
        verifier_source=verifier_source,
        witness_solution=witness,
        witness_metrics=dict(rep.get("metrics") or {}),
        hardness=hc,
        metadata={
            "domain_id": "pde_topology",
            "golden_seed_id": "pde_thermal_fluid_heatsink",
            "solver_backend": "skfem",
            "public_material_ids": list(PDE_01_PUBLIC_MATERIALS),
            "synthesis_wall_sec": dt_synth,
            "t1_mechanism": "1d_linear_poiseuille_uniform_flux_vs_2d_skfem_darcy_forchheimer_conjugate_fem",
        },
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_material_ids=PDE_01_PUBLIC_MATERIALS,
        public_materials=pub_mats,
        low_fidelity_baseline_source=low_fid_source,
    )


PDE_SKFEM_PHYSICS_FAMILIES: tuple[str, ...] = (PDE_01_FAMILY_ID,)
PDE_SKFEM_FAMILY_SUBDOMAINS: dict[str, str] = {
    PDE_01_FAMILY_ID: PDE_01_SUBDOMAIN,
}
PDE_SKFEM_FAMILY_SYNTHESIZERS: dict[str, Any] = {
    PDE_01_FAMILY_ID: synthesize_pde_01_thermal_fluid_heatsink,
}


def synthesize_pde_skfem_family(
    family_id: str,
    *,
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
) -> SynthesizedDraft:
    """Synthesize a built-in Track A White-Box 2D `skfem` PDE engine family."""
    if family_id not in PDE_SKFEM_FAMILY_SYNTHESIZERS:
        raise KeyError(
            f"Unknown PDE skfem family {family_id!r}. Available: {list(PDE_SKFEM_PHYSICS_FAMILIES)}"
        )
    return PDE_SKFEM_FAMILY_SYNTHESIZERS[family_id](
        concepts=concepts,
        hardness=hardness,
        seed=seed,
        incumbent_witness=incumbent_witness,
    )


__all__ = [
    "PDE_01_FAMILY_ID",
    "PDE_01_PUBLIC_MATERIALS",
    "PDE_01_SUBDOMAIN",
    "PDE_SKFEM_FAMILY_SUBDOMAINS",
    "PDE_SKFEM_FAMILY_SYNTHESIZERS",
    "PDE_SKFEM_PHYSICS_FAMILIES",
    "synthesize_pde_01_thermal_fluid_heatsink",
    "synthesize_pde_skfem_family",
]
