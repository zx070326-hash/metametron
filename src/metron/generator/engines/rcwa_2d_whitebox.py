"""Track A White-Box 2D Full-Wave `torcwa` RCWA Frontier Metamaterial Engines (`rcwa_2d_whitebox.py`).

Implements two genuinely hard, 100% transparent Track A White-Box 2D periodic metasurface
inverse-design engines grounded directly in the human-scientist grand challenges:

1. `wb2d_01_human_mil_03_angular_thermal` (Civilian scientific framing of `human_mil_03`):
   "2D Thermochromic Angular-Selective Thermal Management Metasurface"
   - 15 parameters (3 discrete architecture/material choices + 12 continuous 2D geometry/stack params)
   - Coupled dual-layer 2D periodic Fourier level-set metasurface (`torcwa`, `order=[2, 2]`,
     25 2D Floquet harmonics, 50x50 complex128 eigensystem, 48x48 unit cell) over a broadband
     phonon-dielectric + Fuchs-Sondheimer ultrathin Salisbury absorber on opaque Ag.
   - Room Temp (20 C, insulating VO2): broadband 2.5-20 um high emissivity across zenith & oblique.
   - High Temp (95 C, metallic VO2): zenith [-20, +20 deg] 2.5-20 um high emissivity while oblique
     [-90, -20] U [20, 90 deg] in 3-5 um & 8-14 um low emissivity (< 0.50), TE & TM polarized,
     across 3 worst-case fabrication tolerance corners (+/-4% thickness, +/-0.015 level-set CD).

2. `wb2d_02_human_rad_01_adaptive_cooler` (Direct 2D full-wave upgrade of `human_rad_01` over 1D `hv3_01`):
   "2D Thermochromic Photonic-Metasurface Adaptive Colored Solar-Heating & Radiative-Cooling Coating"
   - 15 parameters (4 discrete material/topology choices + 11 continuous 2D geometry/stack params)
   - Top 2D patterned dielectric structural-color / solar-selective photonic crystal + spacer +
     middle 2D patterned W_VO2 (T_c = 25 C) thermochromic TARC resonator + Fabry-Perot IR spacer + Ag.
   - Cold (15 C, insulating W_VO2): vivid visible structural color (0.38-0.76 um CIELAB Chroma &
     target/angular DeltaE) + high NIR (0.76-2.5 um) absorption + low MIR/FIR (2.5-20 um) emissivity.
   - Hot (35 C, metallic W_VO2): high full-solar (0.30-2.5 um) reflectance + high MIR/FIR (2.5-20 um)
     hemispherical emissivity (2-point Gauss-Legendre in u = sin^2(theta)), across 3 fabrication corners.

Both tasks break compute inversion via offline **PyTorch Differentiable Adjoint Optimization**
(`torch.autograd` through `torcwa` with smooth LogSumExp min-max corner objectives), maintain
100% public material transparency (`public_materials.py`), provide an executable 1D effective-medium
`low_fidelity_baseline.py`, and explicitly record `human_ideal_target_gap` for scientific honesty.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
import torch
import torcwa

from metron.generator.engines.base import (
    HardnessConfig,
    SynthesizedDraft,
)
from metron.generator.schema import (
    TRACK_WHITEBOX_MULTIFIDELITY,
    ConceptPrimitive,
    assert_method_neutral,
)
from metron.generator.verifier_audit import run_verifier_single
from metron.packs import load_pack_script

_MAT_LIB = load_pack_script("metamaterials", "materials_lib.py")
eval_optical_permittivity = _MAT_LIB.eval_optical_permittivity
export_public_materials_json = _MAT_LIB.export_public_materials_json
render_public_materials_python_literal = _MAT_LIB.render_public_materials_python_literal

# ---------------------------------------------------------------------------
# Shared Public Constants & Differentiable PyTorch Physics Helpers
# ---------------------------------------------------------------------------

_PLANCK_C2_UM_K = 14387.768775039337
_GRID_N = 48
_SIGMOID_BETA = 18.0
_RCWA_ORDER = 2  # [2, 2] -> 25 2D harmonics, 50x50 complex128 eigensystem per patterned layer

WB2D_01_PUBLIC_MATERIALS: tuple[str, ...] = (
    "VO2",
    "Ge",
    "Si",
    "ZnS",
    "BaF2",
    "SiO2",
    "Si3N4",
    "Al2O3",
    "SiC",
    "TiN",
    "Cr",
    "W",
    "Ag",
)

WB2D_02_PUBLIC_MATERIALS: tuple[str, ...] = (
    "W_VO2",
    "TiO2",
    "ZnS",
    "Si3N4",
    "HfO2",
    "MgF2",
    "BaF2",
    "SiO2",
    "Al2O3",
    "Ag",
)

# Task 1 (`wb2d_01`) design-space specification (3 discrete + 12 continuous = 15 params)
WB2D_01_MAT_TOP_CHOICES: tuple[str, ...] = ("Ge", "Si", "ZnS", "VO2")
WB2D_01_ABSORBER_PAIRS: tuple[str, ...] = (
    "Si3N4+TiN",
    "SiO2+Cr",
    "Al2O3+W",
    "SiC+TiN",
    "Si3N4+Cr",
    "SiO2+TiN",
)
WB2D_01_TOPO_MODES: tuple[str, ...] = ("patch_mesh", "mesh_mesh", "patch_patch", "mesh_patch")

WB2D_01_CONT_SPECS: tuple[tuple[str, float, float, str], ...] = (
    ("period_um", 2.40, 7.50, "2D square unit-cell period (um)"),
    ("h_top_um", 0.06, 1.40, "Top 2D patterned resonator thickness (um)"),
    ("r_top", 0.16, 0.45, "Top 2D level-set base radius (fraction of period)"),
    ("a1_top", -0.85, 0.85, "Top 2D C4 Fourier harmonic cos(2pi*x)+cos(2pi*y) amplitude"),
    ("a2_top", -0.85, 0.85, "Top 2D diagonal Fourier harmonic cos(2pi*x)*cos(2pi*y) amplitude"),
    ("h_sp_um", 0.15, 2.60, "Upper BaF2 angular Fabry-Perot spacer thickness (um)"),
    ("h_vo2_um", 0.04, 1.15, "Middle 2D patterned VO2 layer thickness (um)"),
    ("r_vo2", 0.16, 0.45, "Middle VO2 2D level-set base radius (fraction of period)"),
    ("a1_vo2", -0.85, 0.85, "Middle VO2 C4 Fourier harmonic amplitude"),
    ("h_buf_um", 0.08, 1.30, "Broadband phonon dielectric buffer thickness (um)"),
    ("h_abs_nm", 4.0, 30.0, "Ultrathin Salisbury impedance metal film thickness (nm)"),
    ("h_cav_um", 0.35, 2.50, "Lower BaF2 Salisbury cavity thickness above Ag (um)"),
)

# Task 2 (`wb2d_02`) design-space specification (4 discrete + 11 continuous = 15 params)
WB2D_02_MAT_TOP_CHOICES: tuple[str, ...] = ("TiO2", "ZnS", "Si3N4", "HfO2")
WB2D_02_MAT_SP1_CHOICES: tuple[str, ...] = ("MgF2", "BaF2", "SiO2", "Al2O3")
WB2D_02_MAT_SP2_CHOICES: tuple[str, ...] = ("BaF2", "ZnS", "MgF2", "SiO2")
WB2D_02_TOPO_MODES: tuple[str, ...] = ("patch_patch", "patch_mesh", "mesh_patch", "mesh_mesh")

WB2D_02_CONT_SPECS: tuple[tuple[str, float, float, str], ...] = (
    ("period_um", 0.42, 1.15, "2D square unit-cell period (um)"),
    ("h_top_um", 0.05, 0.48, "Top 2D patterned dielectric photonic crystal thickness (um)"),
    ("r_top", 0.15, 0.45, "Top 2D level-set base radius (fraction of period)"),
    ("a1_top", -0.85, 0.85, "Top 2D C4 Fourier harmonic cos(2pi*x)+cos(2pi*y) amplitude"),
    ("a2_top", -0.85, 0.85, "Top 2D diagonal Fourier harmonic cos(2pi*x)*cos(2pi*y) amplitude"),
    ("h_sp1_um", 0.03, 0.55, "Upper dielectric spacer thickness (um)"),
    ("h_vo2_um", 0.025, 0.28, "Middle 2D patterned W_VO2 TARC thickness (um)"),
    ("r_vo2", 0.15, 0.46, "Middle W_VO2 2D level-set base radius (fraction of period)"),
    ("a1_vo2", -0.85, 0.85, "Middle W_VO2 C4 Fourier harmonic amplitude"),
    ("a2_vo2", -0.85, 0.85, "Middle W_VO2 diagonal Fourier harmonic amplitude"),
    ("h_sp2_um", 0.40, 2.30, "Lower Fabry-Perot IR cavity spacer thickness above Ag (um)"),
)


def _planck_weights_np(lams: np.ndarray, temp_k: float) -> np.ndarray:
    l = np.asarray(lams, dtype=np.float64)
    p = (l ** -5.0) / np.expm1(_PLANCK_C2_UM_K / (l * float(temp_k)))
    return p / np.sum(p)


def _grid_basis_torch(n: int = _GRID_N) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u = torch.linspace(0.0, 1.0, n + 1, dtype=torch.float64)[:-1] + 0.5 / n
    ux, uy = torch.meshgrid(u, u, indexing="ij")
    dx = ux - 0.5
    dy = uy - 0.5
    r_grid = torch.sqrt(dx * dx + dy * dy + 1e-8)
    c1 = torch.cos(2.0 * math.pi * dx) + torch.cos(2.0 * math.pi * dy)
    c2 = torch.cos(2.0 * math.pi * dx) * torch.cos(2.0 * math.pi * dy)
    return r_grid, c1, c2


def _build_mask_torch(
    r0: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor | float,
    r_grid: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    *,
    cd_shift: float = 0.0,
    invert: bool = False,
    beta: float = _SIGMOID_BETA,
) -> torch.Tensor:
    phi = (r0 + cd_shift - r_grid) + 0.09 * a1 * c1 + 0.09 * a2 * c2
    if invert:
        phi = -phi
    return torch.sigmoid(beta * phi)


def _rayleigh_safe_freq(
    period_t: torch.Tensor,
    lam_um: float,
    theta_rad: float,
    azi_rad: float,
    order_n: int,
) -> tuple[torch.Tensor, list[list[int]]]:
    """Scale-invariant frequency `period / lam` guarded against exact Rayleigh zeros + propagating list."""
    p_val = float(period_t.detach().item())
    kx0 = math.sin(theta_rad) * math.cos(azi_rad)
    ky0 = math.sin(theta_rad) * math.sin(azi_rad)
    g = lam_um / p_val
    min_gap = 1e9
    for ox in range(-order_n, order_n + 1):
        for oy in range(-order_n, order_n + 1):
            gap = abs(1.0 - (kx0 + ox * g) ** 2 - (ky0 + oy * g) ** 2)
            if gap < min_gap:
                min_gap = gap
    freq = period_t / lam_um
    if min_gap < 1e-6:
        freq = freq * (1.0 + 1e-6)
        g = lam_um / (p_val * (1.0 + 1e-6))
    prop = [
        [ox, oy]
        for ox in range(-order_n, order_n + 1)
        for oy in range(-order_n, order_n + 1)
        if (kx0 + ox * g) ** 2 + (ky0 + oy * g) ** 2 < 1.0 - 1e-4
    ]
    if not prop:
        prop = [[0, 0]]
    return freq, prop


def _torcwa_reflectance_torch(
    lam_um: float,
    period_t: torch.Tensor,
    theta_deg: float,
    azi_deg: float,
    layers: list[tuple[torch.Tensor, Any]],
    eps_sub: complex,
    order_n: int = _RCWA_ORDER,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable 2D `torcwa` total reflectance `(R_unpol, R_TE, R_TM)` over propagating orders."""
    th_r = math.radians(theta_deg)
    az_r = math.radians(azi_deg)
    freq, prop = _rayleigh_safe_freq(period_t, lam_um, th_r, az_r, order_n)
    sim = torcwa.rcwa(freq=freq, order=[order_n, order_n], L=[1.0, 1.0], dtype=torch.complex128)
    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=eps_sub)
    sim.set_incident_angle(inc_ang=th_r, azi_ang=az_r)
    for thick_t, eps_l in layers:
        sim.add_layer(thickness=thick_t / period_t, eps=eps_l)
    sim.solve_global_smatrix()
    if abs(theta_deg) < 1e-6:
        # Exact Maxwell normal-incidence Poynting power flux over all propagating diffraction orders.
        # Raw tangential field amplitudes (`power_norm=False`) avoid torcwa's non-orthogonal `xy`
        # power_norm omission of the 2*Re(kx*ky*Ex*conj(Ey))/kz cross-term on conical orders
        # (while avoiding the `sqrt(0)` NaN autograd wrt `period_t` in torcwa's `ps` basis at theta=0).
        ex_x = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="xx", power_norm=False)
        ey_x = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="yx", power_norm=False)
        ex_y = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="xy", power_norm=False)
        ey_y = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="yy", power_norm=False)
        ox_t = torch.tensor([o[0] for o in prop], dtype=torch.float64)
        oy_t = torch.tensor([o[1] for o in prop], dtype=torch.float64)
        g_t = 1.0 / freq
        kx_t = ox_t * g_t
        ky_t = oy_t * g_t
        kz_t = torch.sqrt(torch.clamp(1.0 - kx_t * kx_t - ky_t * ky_t, min=1e-12))
        ez_x = -(kx_t * ex_x + ky_t * ey_x) / kz_t
        ez_y = -(kx_t * ex_y + ky_t * ey_y) / kz_t
        r_tm = (kz_t * (ex_x.abs() ** 2 + ey_x.abs() ** 2 + ez_x.abs() ** 2)).sum()
        r_te = (kz_t * (ex_y.abs() ** 2 + ey_y.abs() ** 2 + ez_y.abs() ** 2)).sum()
    else:
        r_ss = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="ss")
        r_ps = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="ps")
        r_pp = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="pp")
        r_sp = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="sp")
        r_te = (r_ss.abs() ** 2 + r_ps.abs() ** 2).sum()
        r_tm = (r_pp.abs() ** 2 + r_sp.abs() ** 2).sum()
    return 0.5 * (r_te + r_tm), r_te, r_tm


def _eps_metal_fs_torch(mat_props: dict[str, Any], lam_um: float, d_nm_t: torch.Tensor) -> torch.Tensor:
    """Differentiable Fuchs-Sondheimer Drude-Lorentz complex permittivity for ultrathin metal film."""
    mfp = float(mat_props.get("mfp_nm", 0.0))
    p_spec = float(mat_props.get("p_spec", 0.2))
    d_eff = torch.clamp(d_nm_t, min=1.5)
    fs = 1.0 + 0.375 * (1.0 - p_spec) * (mfp / d_eff) + 0.18 * (mfp / d_eff) ** 1.25
    e_ev = 1.239841984 / max(lam_um, 1e-6)
    e_inf = float(mat_props["eps_inf"])
    wp = float(mat_props["wp_ev"])
    gam = float(mat_props["gamma_ev"]) * fs
    eps = torch.complex(
        torch.tensor(e_inf, dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
    )
    denom_d = torch.complex(torch.tensor(e_ev * e_ev, dtype=torch.float64), gam * e_ev)
    eps = eps - (wp * wp) / denom_d
    for osc in mat_props.get("lorentz_oscillators", ()):
        f_j, w0, g_j = float(osc["f"]), float(osc["w0_ev"]), float(osc["g_ev"])
        eps = eps + (f_j * w0 * w0) / complex(w0 * w0 - e_ev * e_ev, -g_j * e_ev)
    return eps


def _cie_lab_torch(lams_vis: np.ndarray, r_list: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Wyman-Sloan-Shirley CIE 1931 2-deg -> CIELAB (L*, a*, b*) under equal-energy E."""
    lam_nm = np.asarray(lams_vis, dtype=np.float64) * 1000.0

    def _lobe(a: float, b: float, c: float, d: float) -> np.ndarray:
        m = np.where(lam_nm < b, c, d)
        return a * np.exp(-0.5 * ((lam_nm - b) * m) ** 2)

    xb = _lobe(0.362, 442.0, 0.0624, 0.0374) + _lobe(1.056, 599.8, 0.0264, 0.0323) + _lobe(-0.065, 501.1, 0.049, 0.0382)
    yb = _lobe(0.821, 568.8, 0.0213, 0.0247) + _lobe(0.286, 530.9, 0.0613, 0.0322)
    zb = _lobe(1.217, 437.0, 0.0845, 0.0278) + _lobe(0.681, 459.0, 0.0385, 0.0725)
    # Composite trapezoid weights on uniform grid
    n = len(lam_nm)
    h = np.ones(n, dtype=np.float64)
    h[0] = 0.5
    h[-1] = 0.5
    wx = torch.tensor((h * xb) / np.sum(h * xb), dtype=torch.float64)
    wy = torch.tensor((h * yb) / np.sum(h * yb), dtype=torch.float64)
    wz = torch.tensor((h * zb) / np.sum(h * zb), dtype=torch.float64)
    r_vec = torch.stack(r_list)
    xr = torch.clamp((r_vec * wx).sum(), min=1e-6, max=1.0)
    yr = torch.clamp((r_vec * wy).sum(), min=1e-6, max=1.0)
    zr = torch.clamp((r_vec * wz).sum(), min=1e-6, max=1.0)
    delta = 6.0 / 29.0
    d3 = delta ** 3

    def _f(t: torch.Tensor) -> torch.Tensor:
        return torch.where(t > d3, torch.pow(torch.clamp(t, min=1e-9), 1.0 / 3.0), t / (3.0 * delta * delta) + 4.0 / 29.0)

    fx, fy, fz = _f(xr), _f(yr), _f(zr)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return L, a, b


# ---------------------------------------------------------------------------
# TASK 1: `wb2d_01_human_mil_03_angular_thermal`
# ---------------------------------------------------------------------------

_WB2D_01_LAMS_ALL: tuple[float, ...] = (3.4, 4.5, 6.5, 9.0, 11.4, 15.8)
_WB2D_01_IDX_3_5: tuple[int, ...] = (0, 1)
_WB2D_01_IDX_8_14: tuple[int, ...] = (3, 4)
_WB2D_01_CORNERS: tuple[tuple[str, float, float], ...] = (
    ("nominal", 0.0, 0.0),
    ("thin_underetch", -0.04, -0.015),
    ("thick_overgrow", 0.04, 0.015),
)


def _wb2d_01_schema() -> dict[str, Any]:
    props: dict[str, Any] = {
        "mat_top": {
            "type": "string",
            "enum": list(WB2D_01_MAT_TOP_CHOICES),
            "description": "Material for Layer 1 (top 2D patterned angular resonator in air)",
        },
        "absorber_pair": {
            "type": "string",
            "enum": list(WB2D_01_ABSORBER_PAIRS),
            "description": "Broadband absorber material pair `phonon_buffer+salisbury_metal` for Layers 4 & 5",
        },
        "topo_mode": {
            "type": "string",
            "enum": list(WB2D_01_TOPO_MODES),
            "description": "Unit-cell topology parity (`layer1_layer3`: patch=material island, mesh=background hole inside material)",
        },
    }
    req = ["mat_top", "absorber_pair", "topo_mode"]
    for key, lo, hi, desc in WB2D_01_CONT_SPECS:
        props[key] = {
            "type": "number",
            "minimum": float(lo),
            "maximum": float(hi),
            "description": desc,
        }
        req.append(key)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": req,
        "properties": props,
    }


def _wb2d_01_eval_torch_core(
    mat_top: str,
    absorber_pair: str,
    topo_mode: str,
    cont_tensors: list[torch.Tensor],
    *,
    eps_cache: dict[str, np.ndarray],
    abs_props: dict[str, Any],
    r_grid: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    corners: tuple[tuple[str, float, float], ...] = _WB2D_01_CORNERS,
    order_n: int = _RCWA_ORDER,
) -> dict[str, Any]:
    P, h_top, r_top, a1_top, a2_top, h_sp, h_vo2, r_vo2, a1_vo2, h_buf, h_abs_nm, h_cav = cont_tensors
    inv_top = topo_mode.startswith("mesh_")
    inv_vo2 = topo_mode.endswith("_mesh")
    lams = np.array(_WB2D_01_LAMS_ALL, dtype=np.float64)
    w_rt = _planck_weights_np(lams, 293.15)
    w_ht = _planck_weights_np(lams, 368.15)
    w_3_5 = _planck_weights_np(lams[list(_WB2D_01_IDX_3_5)], 368.15)
    w_8_14 = _planck_weights_np(lams[list(_WB2D_01_IDX_8_14)], 368.15)
    mat_buf = absorber_pair.split("+", 1)[0]

    rt_list, ht_zen_list, ht_o35_list, ht_o814_list, contrast_list = [], [], [], [], []
    fill_top_nom = None
    fill_vo2_nom = None

    for c_name, dh, dcd in corners:
        s_h = 1.0 + dh
        m_top = _build_mask_torch(r_top, a1_top, a2_top, r_grid, c1, c2, cd_shift=dcd, invert=inv_top)
        m_vo2 = _build_mask_torch(r_vo2, a1_vo2, 0.0, r_grid, c1, c2, cd_shift=dcd, invert=inv_vo2)
        if c_name == "nominal":
            fill_top_nom = m_top.mean()
            fill_vo2_nom = m_vo2.mean()
        m_top_c = m_top.to(torch.complex128)
        m_vo2_c = m_vo2.to(torch.complex128)

        ht_l = h_top * s_h
        hsp_l = h_sp * s_h
        hv_l = h_vo2 * s_h
        hbuf_l = h_buf * s_h
        habs_nm_l = h_abs_nm * s_h
        habs_um_l = habs_nm_l * 1e-3
        hcav_l = h_cav * s_h

        e_rt_z, e_rt_o, e_ht_z = [], [], []
        e_ht_o35_a, e_ht_o35_b, e_ht_o814_a, e_ht_o814_b = [], [], [], []

        for i, lam in enumerate(_WB2D_01_LAMS_ALL):
            esp = complex(eps_cache["BaF2"][i])
            ebuf = complex(eps_cache[mat_buf][i])
            eag = complex(eps_cache["Ag"][i])
            eabs = _eps_metal_fs_torch(abs_props, lam, habs_nm_l)
            vr = complex(eps_cache["VO2_rt"][i])
            vh = complex(eps_cache["VO2_ht"][i])
            if mat_top == "VO2":
                et_rt = 1.0 + (vr - 1.0) * m_top_c
                et_ht = 1.0 + (vh - 1.0) * m_top_c
            else:
                et_c = complex(eps_cache[mat_top][i])
                et_rt = 1.0 + (et_c - 1.0) * m_top_c
                et_ht = et_rt

            ev_rt = esp + (vr - esp) * m_vo2_c
            ev_ht = esp + (vh - esp) * m_vo2_c
            l_rt = [(ht_l, et_rt), (hsp_l, esp), (hv_l, ev_rt), (hbuf_l, ebuf), (habs_um_l, eabs), (hcav_l, esp)]
            l_ht = [(ht_l, et_ht), (hsp_l, esp), (hv_l, ev_ht), (hbuf_l, ebuf), (habs_um_l, eabs), (hcav_l, esp)]

            r_rt_z, _, _ = _torcwa_reflectance_torch(lam, P, 10.0, 0.0, l_rt, eag, order_n=order_n)
            r_rt_o, _, _ = _torcwa_reflectance_torch(lam, P, 54.0, 22.5, l_rt, eag, order_n=order_n)
            e_rt_z.append(1.0 - r_rt_z)
            e_rt_o.append(1.0 - r_rt_o)

            r_hz, _, _ = _torcwa_reflectance_torch(lam, P, 12.0, 15.0, l_ht, eag, order_n=order_n)
            e_ht_z.append(1.0 - r_hz)

            if i in _WB2D_01_IDX_3_5:
                r_o1, _, _ = _torcwa_reflectance_torch(lam, P, 42.0, 0.0, l_ht, eag, order_n=order_n)
                r_o2, _, _ = _torcwa_reflectance_torch(lam, P, 66.0, 22.5, l_ht, eag, order_n=order_n)
                e_ht_o35_a.append(1.0 - r_o1)
                e_ht_o35_b.append(1.0 - r_o2)
            if i in _WB2D_01_IDX_8_14:
                r_o1, _, _ = _torcwa_reflectance_torch(lam, P, 42.0, 0.0, l_ht, eag, order_n=order_n)
                r_o2, _, _ = _torcwa_reflectance_torch(lam, P, 66.0, 22.5, l_ht, eag, order_n=order_n)
                e_ht_o814_a.append(1.0 - r_o1)
                e_ht_o814_b.append(1.0 - r_o2)

        rt_c = 0.5 * (
            sum(w_rt[i] * e_rt_z[i] for i in range(len(lams)))
            + sum(w_rt[i] * e_rt_o[i] for i in range(len(lams)))
        )
        hz_c = sum(w_ht[i] * e_ht_z[i] for i in range(len(lams)))
        o35_c = 0.5 * (
            sum(w_3_5[j] * e_ht_o35_a[j] for j in range(len(_WB2D_01_IDX_3_5)))
            + sum(w_3_5[j] * e_ht_o35_b[j] for j in range(len(_WB2D_01_IDX_3_5)))
        )
        o814_c = 0.5 * (
            sum(w_8_14[j] * e_ht_o814_a[j] for j in range(len(_WB2D_01_IDX_8_14)))
            + sum(w_8_14[j] * e_ht_o814_b[j] for j in range(len(_WB2D_01_IDX_8_14)))
        )
        rt_list.append(rt_c)
        ht_zen_list.append(hz_c)
        ht_o35_list.append(o35_c)
        ht_o814_list.append(o814_c)
        contrast_list.append(hz_c - 0.5 * (o35_c + o814_c))

    total_h_nom = h_top + h_sp + h_vo2 + h_buf + h_abs_nm * 1e-3 + h_cav
    return {
        "rt_all": torch.stack(rt_list),
        "ht_zen": torch.stack(ht_zen_list),
        "ht_o35": torch.stack(ht_o35_list),
        "ht_o814": torch.stack(ht_o814_list),
        "contrast": torch.stack(contrast_list),
        "fill_top": fill_top_nom,
        "fill_vo2": fill_vo2_nom,
        "total_h_nom": total_h_nom,
    }


def _adjoint_optimize_wb2d_01(
    *,
    seed: int = 42,
    adjoint_steps: int = 36,
    n_restarts: int = 2,
    candidate_combos: tuple[tuple[str, str, str], ...] | None = None,
    incumbent_witness: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Run PyTorch Differentiable Adjoint Optimization through `torcwa` for `wb2d_01`."""
    rng = np.random.default_rng(seed + 101)
    r_grid, c1, c2 = _grid_basis_torch(_GRID_N)
    lams = np.array(_WB2D_01_LAMS_ALL, dtype=np.float64)
    eps_cache: dict[str, np.ndarray] = {
        m: eval_optical_permittivity(m, lams)
        for m in ("Ge", "Si", "ZnS", "BaF2", "SiO2", "Si3N4", "Al2O3", "SiC", "Ag")
    }
    eps_cache["VO2_rt"] = eval_optical_permittivity("VO2", lams, temp_c=20.0)
    eps_cache["VO2_ht"] = eval_optical_permittivity("VO2", lams, temp_c=95.0)
    pub_all = export_public_materials_json(WB2D_01_PUBLIC_MATERIALS)["materials"]

    combos = candidate_combos or (
        ("Ge", "Si3N4+TiN", "patch_mesh"),
        ("Ge", "Si3N4+TiN", "mesh_mesh"),
        ("VO2", "Si3N4+TiN", "patch_mesh"),
        ("Si", "SiO2+Cr", "patch_mesh"),
        ("ZnS", "Si3N4+TiN", "patch_mesh"),
        ("Ge", "SiC+TiN", "patch_patch"),
    )

    def _raw_to_dict(mat_top: str, abs_pair: str, topo: str, raw: torch.Tensor) -> dict[str, Any]:
        cand: dict[str, Any] = {
            "mat_top": mat_top,
            "absorber_pair": abs_pair,
            "topo_mode": topo,
        }
        for i, (k, lo, hi, _) in enumerate(WB2D_01_CONT_SPECS):
            val = lo + (hi - lo) * float(torch.sigmoid(raw[i]).item())
            cand[k] = round(min(hi, max(lo, val)), 6)
        return cand

    def _dict_to_raw(cand: dict[str, Any]) -> torch.Tensor:
        arr = []
        for k, lo, hi, _ in WB2D_01_CONT_SPECS:
            v = float(cand[k])
            frac = min(0.995, max(0.005, (v - lo) / (hi - lo)))
            arr.append(math.log(frac / (1.0 - frac)))
        return torch.tensor(arr, dtype=torch.float64)

    def _score_metrics(ev: dict[str, Any]) -> float:
        rt = float(ev["rt_all"].min().item())
        hz = float(ev["ht_zen"].min().item())
        o35 = float(ev["ht_o35"].max().item())
        o814 = float(ev["ht_o814"].max().item())
        con = float(ev["contrast"].min().item())
        ft = float(ev["fill_top"].item())
        fv = float(ev["fill_vo2"].item())
        th = float(ev["total_h_nom"].item()) * 1.04
        # Balanced Pareto utility favoring RT>0.80, HT_zen high, HT_o35<0.48, HT_o814<0.45, contrast>0.12
        pen = 0.0
        pen += 3.0 * max(0.0, 0.80 - rt)
        pen += 2.5 * max(0.0, o35 - 0.48)
        pen += 2.5 * max(0.0, o814 - 0.45)
        pen += 2.0 * max(0.0, 0.14 - ft) + 2.0 * max(0.0, ft - 0.86)
        pen += 2.0 * max(0.0, 0.14 - fv) + 2.0 * max(0.0, fv - 0.86)
        pen += 1.0 * max(0.0, th - 6.8)
        return float(0.30 * rt + 0.35 * hz + 0.25 * (1.0 - o35) + 0.25 * (1.0 - o814) + 0.35 * con - pen)

    best_cand: dict[str, Any] | None = None
    best_util = -1e9
    best_stats: dict[str, float] = {}

    # Seed from incumbent_witness if provided (monotonic Witness-Updating!)
    run_queue: list[tuple[str, str, str, torch.Tensor]] = []
    if incumbent_witness is not None:
        inc_raw = _dict_to_raw(incumbent_witness)
        run_queue.append(
            (
                str(incumbent_witness["mat_top"]),
                str(incumbent_witness["absorber_pair"]),
                str(incumbent_witness["topo_mode"]),
                inc_raw,
            )
        )
        with torch.no_grad():
            inc_cont = [torch.tensor(float(incumbent_witness[k]), dtype=torch.float64) for k, _, _, _ in WB2D_01_CONT_SPECS]
            inc_abs_props = pub_all[str(incumbent_witness["absorber_pair"]).split("+", 1)[1]]["properties"]
            inc_ev = _wb2d_01_eval_torch_core(
                str(incumbent_witness["mat_top"]),
                str(incumbent_witness["absorber_pair"]),
                str(incumbent_witness["topo_mode"]),
                inc_cont,
                eps_cache=eps_cache,
                abs_props=inc_abs_props,
                r_grid=r_grid,
                c1=c1,
                c2=c2,
                corners=_WB2D_01_CORNERS,
                order_n=_RCWA_ORDER,
            )
            best_util = _score_metrics(inc_ev)
            best_cand = dict(incumbent_witness)
            best_stats = {
                "rt_all": float(inc_ev["rt_all"].min().item()),
                "ht_zen": float(inc_ev["ht_zen"].min().item()),
                "ht_o35": float(inc_ev["ht_o35"].max().item()),
                "ht_o814": float(inc_ev["ht_o814"].max().item()),
                "contrast": float(inc_ev["contrast"].min().item()),
                "fill_top": float(inc_ev["fill_top"].item()),
                "fill_vo2": float(inc_ev["fill_vo2"].item()),
                "total_h_max": float(inc_ev["total_h_nom"].item()) * 1.04,
            }
    for mat_top, abs_pair, topo in combos:
        for r_idx in range(max(1, int(n_restarts))):
            if r_idx == 0:
                init = torch.zeros(len(WB2D_01_CONT_SPECS), dtype=torch.float64)
            else:
                init = torch.tensor(rng.normal(0.0, 0.75, size=len(WB2D_01_CONT_SPECS)), dtype=torch.float64)
            run_queue.append((mat_top, abs_pair, topo, init))

    # Stage A: Fast nominal-only differentiable adjoint screening across architectures & restarts
    screen_steps = max(4, (adjoint_steps * 2) // 3)
    polish_steps = max(2, adjoint_steps - screen_steps)
    shortlist: list[tuple[float, str, str, str, torch.Tensor]] = []

    for mat_top, abs_pair, topo, init_raw in run_queue:
        mat_abs = abs_pair.split("+", 1)[1]
        abs_props = pub_all[mat_abs]["properties"]
        p_raw = init_raw.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([p_raw], lr=0.22)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, screen_steps), eta_min=0.04)
        best_local_raw = p_raw.detach().clone()
        best_local_u = -1e9
        for _step in range(screen_steps):
            opt.zero_grad()
            cont_t = [
                lo + (hi - lo) * torch.sigmoid(p_raw[i])
                for i, (_, lo, hi, _) in enumerate(WB2D_01_CONT_SPECS)
            ]
            ev = _wb2d_01_eval_torch_core(
                mat_top,
                abs_pair,
                topo,
                cont_t,
                eps_cache=eps_cache,
                abs_props=abs_props,
                r_grid=r_grid,
                c1=c1,
                c2=c2,
                corners=(_WB2D_01_CORNERS[0],),
                order_n=_RCWA_ORDER,
            )
            rt = ev["rt_all"][0]
            hz = ev["ht_zen"][0]
            o35 = ev["ht_o35"][0]
            o814 = ev["ht_o814"][0]
            con = ev["contrast"][0]
            ft = ev["fill_top"]
            fv = ev["fill_vo2"]
            th = ev["total_h_nom"] * 1.04
            m_vec = torch.stack(
                [
                    rt - 0.84,
                    hz - 0.68,
                    0.46 - o35,
                    0.43 - o814,
                    con - 0.20,
                    ft - 0.16,
                    0.84 - ft,
                    fv - 0.16,
                    0.84 - fv,
                    (6.5 - th) / 6.5,
                ]
            )
            loss = torch.logsumexp(-14.0 * m_vec, dim=0) / 14.0 - 0.30 * (rt + 1.3 * hz - 1.15 * o35 - 1.15 * o814)
            u_val = _score_metrics(ev)
            if u_val > best_local_u:
                best_local_u = u_val
                best_local_raw = p_raw.detach().clone()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_raw], 4.0)
            opt.step()
            sched.step()
        shortlist.append((best_local_u, mat_top, abs_pair, topo, best_local_raw))

    shortlist.sort(key=lambda x: x[0], reverse=True)
    top_k = shortlist[: min(3, len(shortlist))]

    # Stage B: Full 3-corner worst-case differentiable adjoint polishing on the top architectures!
    for _, mat_top, abs_pair, topo, start_raw in top_k:
        mat_abs = abs_pair.split("+", 1)[1]
        abs_props = pub_all[mat_abs]["properties"]
        p_raw = start_raw.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([p_raw], lr=0.09)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, polish_steps), eta_min=0.02)
        for _step in range(polish_steps):
            opt.zero_grad()
            cont_t = [
                lo + (hi - lo) * torch.sigmoid(p_raw[i])
                for i, (_, lo, hi, _) in enumerate(WB2D_01_CONT_SPECS)
            ]
            ev = _wb2d_01_eval_torch_core(
                mat_top,
                abs_pair,
                topo,
                cont_t,
                eps_cache=eps_cache,
                abs_props=abs_props,
                r_grid=r_grid,
                c1=c1,
                c2=c2,
                corners=_WB2D_01_CORNERS,
                order_n=_RCWA_ORDER,
            )
            # Smooth min/max across all 3 fabrication corners
            rt_wc = -torch.logsumexp(-24.0 * ev["rt_all"], dim=0) / 24.0
            hz_wc = -torch.logsumexp(-24.0 * ev["ht_zen"], dim=0) / 24.0
            o35_wc = torch.logsumexp(24.0 * ev["ht_o35"], dim=0) / 24.0
            o814_wc = torch.logsumexp(24.0 * ev["ht_o814"], dim=0) / 24.0
            con_wc = -torch.logsumexp(-24.0 * ev["contrast"], dim=0) / 24.0
            ft = ev["fill_top"]
            fv = ev["fill_vo2"]
            th = ev["total_h_nom"] * 1.04
            m_vec = torch.stack(
                [
                    rt_wc - 0.84,
                    hz_wc - 0.68,
                    0.46 - o35_wc,
                    0.43 - o814_wc,
                    con_wc - 0.20,
                    ft - 0.16,
                    0.84 - ft,
                    fv - 0.16,
                    0.84 - fv,
                    (6.5 - th) / 6.5,
                ]
            )
            loss = torch.logsumexp(-14.0 * m_vec, dim=0) / 14.0 - 0.30 * (
                rt_wc + 1.3 * hz_wc - 1.15 * o35_wc - 1.15 * o814_wc
            )
            u_val = _score_metrics(ev)
            if u_val > best_util:
                best_util = u_val
                best_cand = _raw_to_dict(mat_top, abs_pair, topo, p_raw.detach())
                best_stats = {
                    "rt_all": float(ev["rt_all"].min().item()),
                    "ht_zen": float(ev["ht_zen"].min().item()),
                    "ht_o35": float(ev["ht_o35"].max().item()),
                    "ht_o814": float(ev["ht_o814"].max().item()),
                    "contrast": float(ev["contrast"].min().item()),
                    "fill_top": float(ev["fill_top"].item()),
                    "fill_vo2": float(ev["fill_vo2"].item()),
                    "total_h_max": float(ev["total_h_nom"].item()) * 1.04,
                }
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_raw], 3.0)
            opt.step()
            sched.step()

    assert best_cand is not None
    return best_cand, best_stats


_WB2D_01_VERIFY_TEMPLATE = '''"""Standalone 2D Full-Wave `torcwa` Verifier: Thermochromic Angular-Selective Thermal Management Metasurface."""
from __future__ import annotations

import math
import numpy as np
import torch
import torcwa

CONFIG = __CONFIG_JSON__

__PUBLIC_MATERIALS_LITERAL__

MAT_TOP_CHOICES = ("Ge", "Si", "ZnS", "VO2")
ABSORBER_PAIRS = ("Si3N4+TiN", "SiO2+Cr", "Al2O3+W", "SiC+TiN", "Si3N4+Cr", "SiO2+TiN")
TOPO_MODES = ("patch_mesh", "mesh_mesh", "patch_patch", "mesh_patch")
CONT_BOUNDS = {
    "period_um": (2.40, 7.50),
    "h_top_um": (0.06, 1.40),
    "r_top": (0.16, 0.45),
    "a1_top": (-0.85, 0.85),
    "a2_top": (-0.85, 0.85),
    "h_sp_um": (0.15, 2.60),
    "h_vo2_um": (0.04, 1.15),
    "r_vo2": (0.16, 0.45),
    "a1_vo2": (-0.85, 0.85),
    "h_buf_um": (0.08, 1.30),
    "h_abs_nm": (4.0, 30.0),
    "h_cav_um": (0.35, 2.50),
}
ALL_KEYS = ("mat_top", "absorber_pair", "topo_mode") + tuple(CONT_BOUNDS.keys())

LAMS_ALL = np.array([3.4, 4.5, 6.5, 9.0, 11.4, 15.8], dtype=np.float64)
IDX_3_5 = (0, 1)
IDX_8_14 = (3, 4)
CORNERS = (
    ("nominal", 0.0, 0.0),
    ("thin_underetch", -0.04, -0.015),
    ("thick_overgrow", 0.04, 0.015),
)
GRID_N = 48
SIGMOID_BETA = 18.0
RCWA_ORDER = 2
PLANCK_C2 = 14387.768775039337


def _planck_weights(lams, temp_k):
    arr = np.asarray(lams, dtype=np.float64)
    p = (arr ** -5.0) / np.expm1(PLANCK_C2 / (arr * float(temp_k)))
    return p / np.sum(p)


W_RT = _planck_weights(LAMS_ALL, 293.15)
W_HT = _planck_weights(LAMS_ALL, 368.15)
W_3_5 = _planck_weights(LAMS_ALL[list(IDX_3_5)], 368.15)
W_8_14 = _planck_weights(LAMS_ALL[list(IDX_8_14)], 368.15)

_U_AXIS = np.linspace(0.0, 1.0, GRID_N + 1, dtype=np.float64)[:-1] + 0.5 / GRID_N
_UX, _UY = np.meshgrid(_U_AXIS, _U_AXIS, indexing="ij")
_DX = _UX - 0.5
_DY = _UY - 0.5
_R_GRID = np.sqrt(_DX * _DX + _DY * _DY + 1e-8)
_C1_GRID = np.cos(2.0 * math.pi * _DX) + np.cos(2.0 * math.pi * _DY)
_C2_GRID = np.cos(2.0 * math.pi * _DX) * np.cos(2.0 * math.pi * _DY)


def _eval_drude_lorentz(block, lam_arr, fs_factor=1.0):
    e_ev = 1.239841984 / np.maximum(lam_arr, 1e-6)
    e_inf = float(block.get("eps_inf", 1.0))
    wp = float(block.get("wp_ev", 0.0))
    gam = float(block.get("gamma_ev", 0.1)) * float(fs_factor)
    eps = np.full_like(lam_arr, complex(e_inf, 0.0), dtype=np.complex128)
    if wp > 0.0:
        eps = eps - (wp * wp) / (e_ev * e_ev + 1j * gam * e_ev)
    for osc in block.get("lorentz_oscillators", ()):
        f_j, w0, g_j = float(osc["f"]), float(osc["w0_ev"]), float(osc["g_ev"])
        eps = eps + (f_j * w0 * w0) / (w0 * w0 - e_ev * e_ev - 1j * g_j * e_ev)
    for ir in block.get("ir_oscillators", ()):
        s_ir, l0, g0 = float(ir["s"]), float(ir["lam_um"]), float(ir["gamma_um"])
        w = 1.0 / np.maximum(lam_arr, 1e-6)
        w0 = 1.0 / l0
        gam_ir = g0 / (l0 * l0)
        eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam_ir * w)
    return eps


def _eval_eps(mat_id, lam_arr, temp_c=25.0, thickness_nm=None, use_fs=True):
    props = PUBLIC_MATERIALS[mat_id]["properties"]
    model = props["model"]
    if model == "drude_lorentz_metal":
        fs = 1.0
        if use_fs and thickness_nm is not None and float(props.get("mfp_nm", 0.0)) > 0.0:
            mfp = float(props["mfp_nm"])
            p_spec = float(props.get("p_spec", 0.2))
            d_eff = max(float(thickness_nm), 1.5)
            fs = 1.0 + 0.375 * (1.0 - p_spec) * (mfp / d_eff) + 0.18 * (mfp / d_eff) ** 1.25
        return _eval_drude_lorentz(props, lam_arr, fs_factor=fs)
    if model == "sellmeier_phonon_dielectric":
        e_inf = float(props["eps_inf"])
        uv_s = float(props["uv_s"])
        uv_l = float(props["uv_lam_um"])
        lam2 = lam_arr * lam_arr
        n_real_sq = e_inf + uv_s / np.maximum(lam2 - uv_l * uv_l, 0.025)
        eps = (n_real_sq + 1j * float(props.get("k_bg", 1.0e-4))).astype(np.complex128)
        if "interband_edge_um" in props:
            edge = float(props["interband_edge_um"])
            k_vis = float(props.get("interband_k_vis", 0.5))
            x = np.clip((edge - lam_arr) / (0.25 * edge), -20.0, 20.0)
            k_ib = k_vis / (1.0 + np.exp(-x))
            eps = eps + 1j * (2.0 * np.sqrt(np.maximum(n_real_sq, 1.0)) * k_ib)
        for ir in props.get("ir_oscillators", ()):
            s_ir, l0, g0 = float(ir["s"]), float(ir["lam_um"]), float(ir["gamma_um"])
            w = 1.0 / np.maximum(lam_arr, 1e-6)
            w0 = 1.0 / l0
            gam_ir = g0 / (l0 * l0)
            eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam_ir * w)
        return eps
    if model == "thermochromic_mott":
        tc = float(props["transition_temp_c"])
        wc = max(float(props["transition_width_c"]), 0.25)
        arg = max(-40.0, min(40.0, -(float(temp_c) - tc) / wc))
        f_m = 1.0 / (1.0 + math.exp(arg))
        ec = _eval_drude_lorentz(props["cold_state"], lam_arr)
        eh = _eval_drude_lorentz(props["hot_state"], lam_arr)
        if f_m <= 1e-6:
            return ec
        if f_m >= 1.0 - 1e-6:
            return eh
        b = (2.0 - 3.0 * f_m) * ec + (3.0 * f_m - 1.0) * eh
        disc = np.sqrt(b * b + 8.0 * ec * eh)
        c1, c2 = 0.25 * (b + disc), 0.25 * (b - disc)
        both_real = (np.abs(np.imag(c1)) < 1e-12) & (np.abs(np.imag(c2)) < 1e-12)
        lin = (1.0 - f_m) * ec + f_m * eh
        rpick = np.where(np.abs(c1 - lin) <= np.abs(c2 - lin), c1, c2)
        lpick = np.where(np.imag(c1) >= np.imag(c2), c1, c2)
        return np.where(both_real, rpick, lpick)
    raise ValueError(f"Unsupported model: {model}")


def _build_mask_np(r0, a1, a2, cd_shift=0.0, invert=False):
    phi = (float(r0) + float(cd_shift) - _R_GRID) + 0.09 * float(a1) * _C1_GRID + 0.09 * float(a2) * _C2_GRID
    if invert:
        phi = -phi
    z = np.clip(SIGMOID_BETA * phi, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _torcwa_r_te_tm(lam_um, period_um, theta_deg, azi_deg, layers, eps_sub, order_n=RCWA_ORDER):
    th_r = math.radians(theta_deg)
    az_r = math.radians(azi_deg)
    kx0 = math.sin(th_r) * math.cos(az_r)
    ky0 = math.sin(th_r) * math.sin(az_r)
    g = lam_um / period_um
    min_gap = 1e9
    for ox in range(-order_n, order_n + 1):
        for oy in range(-order_n, order_n + 1):
            gap = abs(1.0 - (kx0 + ox * g) ** 2 - (ky0 + oy * g) ** 2)
            if gap < min_gap:
                min_gap = gap
    freq = period_um / lam_um
    if min_gap < 1e-6:
        freq = freq * (1.0 + 1e-6)
        g = lam_um / (period_um * (1.0 + 1e-6))
    prop = [
        [ox, oy]
        for ox in range(-order_n, order_n + 1)
        for oy in range(-order_n, order_n + 1)
        if (kx0 + ox * g) ** 2 + (ky0 + oy * g) ** 2 < 1.0 - 1e-4
    ] or [[0, 0]]
    sim = torcwa.rcwa(freq=freq, order=[order_n, order_n], L=[1.0, 1.0], dtype=torch.complex128)
    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=eps_sub)
    sim.set_incident_angle(inc_ang=th_r, azi_ang=az_r)
    for thick_um, eps_l in layers:
        sim.add_layer(thickness=float(thick_um) / period_um, eps=eps_l)
    sim.solve_global_smatrix()
    r_ss = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="ss")
    r_ps = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="ps")
    r_pp = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="pp")
    r_sp = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="sp")
    r_te = float((r_ss.abs() ** 2 + r_ps.abs() ** 2).sum().item())
    r_tm = float((r_pp.abs() ** 2 + r_sp.abs() ** 2).sum().item())
    return 0.5 * (r_te + r_tm), r_te, r_tm


def _tmm_1d_r(lam_arr, eps_layers, d_um_list, eps_sub, theta_deg, pol="TE"):
    """Unconditionally stable 1D Redheffer S-matrix planar reflectance for 0th-order EMT baseline."""
    n_w = len(lam_arr)
    sin_t = math.sin(math.radians(theta_deg))
    n_list = [np.ones(n_w, dtype=np.complex128)]
    for ep in eps_layers:
        nl = np.sqrt(ep.astype(np.complex128))
        nl = np.where(np.imag(nl) < 0.0, -nl, nl)
        n_list.append(nl)
    ns = np.sqrt(eps_sub.astype(np.complex128))
    ns = np.where(np.imag(ns) < 0.0, -ns, ns)
    n_list.append(ns)
    kz_list, q_list = [], []
    for nl in n_list:
        kz = np.sqrt((nl * nl - sin_t * sin_t).astype(np.complex128))
        kz = np.where(np.imag(kz) < 0.0, -kz, kz)
        kz_list.append(kz)
        q_list.append(kz if pol == "TE" else kz / np.where(np.abs(nl * nl) < 1e-12, 1e-12 + 0j, nl * nl))
    s11 = np.zeros(n_w, dtype=np.complex128)
    s12 = np.ones(n_w, dtype=np.complex128)
    s21 = np.ones(n_w, dtype=np.complex128)
    s22 = np.zeros(n_w, dtype=np.complex128)
    for i in range(len(n_list) - 1):
        qa, qb = q_list[i], q_list[i + 1]
        r_ab = (qa - qb) / (qa + qb)
        t_ab = 2.0 * qa / (qa + qb)
        t_ba = 2.0 * qb / (qa + qb)
        denom = 1.0 - s22 * r_ab
        s11, s12, s21, s22 = (
            s11 + (s12 * r_ab * s21) / denom,
            (s12 * t_ba) / denom,
            (t_ab * s21) / denom,
            -r_ab + (t_ab * s22 * t_ba) / denom,
        )
        if i < len(d_um_list):
            phi = np.exp(1j * (2.0 * math.pi * float(d_um_list[i]) / lam_arr) * kz_list[i + 1])
            s12 = s12 * phi
            s21 = s21 * phi
            s22 = s22 * phi * phi
    return np.clip(np.real(np.abs(s11) ** 2), 0.0, 1.0)


def _eval_low_fidelity_1d_emt(cand):
    """Fast 1D 0th-order EMT baseline: nominal geometry, normal zenith, TE-only oblique, bulk metal."""
    mat_top = cand["mat_top"]
    mat_buf, mat_abs = cand["absorber_pair"].split("+", 1)
    inv_top = cand["topo_mode"].startswith("mesh_")
    inv_vo2 = cand["topo_mode"].endswith("_mesh")
    f_top = float(np.mean(_build_mask_np(cand["r_top"], cand["a1_top"], cand["a2_top"], 0.0, inv_top)))
    f_vo2 = float(np.mean(_build_mask_np(cand["r_vo2"], cand["a1_vo2"], 0.0, 0.0, inv_vo2)))
    esp = _eval_eps("BaF2", LAMS_ALL)
    ebuf = _eval_eps(mat_buf, LAMS_ALL)
    eabs_bulk = _eval_eps(mat_abs, LAMS_ALL, thickness_nm=cand["h_abs_nm"], use_fs=False)
    eag = _eval_eps("Ag", LAMS_ALL)
    vr = _eval_eps("VO2", LAMS_ALL, temp_c=20.0)
    vh = _eval_eps("VO2", LAMS_ALL, temp_c=95.0)
    if mat_top == "VO2":
        et_rt = 1.0 + f_top * (vr - 1.0)
        et_ht = 1.0 + f_top * (vh - 1.0)
    else:
        et_c = _eval_eps(mat_top, LAMS_ALL)
        et_rt = 1.0 + f_top * (et_c - 1.0)
        et_ht = et_rt
    ev_rt = esp + f_vo2 * (vr - esp)
    ev_ht = esp + f_vo2 * (vh - esp)
    d_list = [cand["h_top_um"], cand["h_sp_um"], cand["h_vo2_um"], cand["h_buf_um"], cand["h_abs_nm"] * 1e-3, cand["h_cav_um"]]
    eps_rt = [et_rt, esp, ev_rt, ebuf, eabs_bulk, esp]
    eps_ht = [et_ht, esp, ev_ht, ebuf, eabs_bulk, esp]
    e_rt = 0.5 * ((1.0 - _tmm_1d_r(LAMS_ALL, eps_rt, d_list, eag, 0.0, "TE")) + (1.0 - _tmm_1d_r(LAMS_ALL, eps_rt, d_list, eag, 54.0, "TE")))
    e_ht_z = 1.0 - _tmm_1d_r(LAMS_ALL, eps_ht, d_list, eag, 0.0, "TE")
    e_ht_o = 1.0 - _tmm_1d_r(LAMS_ALL, eps_ht, d_list, eag, 53.0, "TE")
    rt_val = float(np.sum(W_RT * e_rt))
    hz_val = float(np.sum(W_HT * e_ht_z))
    o35_val = float(np.sum(W_3_5 * e_ht_o[list(IDX_3_5)]))
    o814_val = float(np.sum(W_8_14 * e_ht_o[list(IDX_8_14)]))
    con_val = hz_val - 0.5 * (o35_val + o814_val)
    total_h = sum(d_list)
    margins = _compute_margins(rt_val, hz_val, o35_val, o814_val, con_val, f_top, f_vo2, total_h)
    score = _compute_primary_score(rt_val, hz_val, o35_val, o814_val, con_val, total_h)
    return {
        "passed": bool(min(margins.values()) >= 0.0),
        "primary_score": float(score),
        "min_margin": float(min(margins.values())),
        "rt_broadband_emissivity": rt_val,
        "ht_zenith_emissivity": hz_val,
        "ht_oblique_3_5_emissivity": o35_val,
        "ht_oblique_8_14_emissivity": o814_val,
        "ht_angular_contrast": con_val,
    }


def _compute_margins(rt_wc, hz_wc, o35_wc, o814_wc, con_wc, f_top, f_vo2, total_h_max):
    t = CONFIG["thresholds"]
    return {
        "rt_broadband_emissivity": float(rt_wc - t["rt_emissivity_min"]),
        "ht_zenith_emissivity": float(hz_wc - t["ht_zenith_emissivity_min"]),
        "ht_oblique_3_5_emissivity": float(t["ht_oblique_3_5_max"] - o35_wc),
        "ht_oblique_8_14_emissivity": float(t["ht_oblique_8_14_max"] - o814_wc),
        "ht_angular_contrast": float(con_wc - t["ht_angular_contrast_min"]),
        "fill_manufacturability": float(min(f_top - 0.12, 0.88 - f_top, f_vo2 - 0.12, 0.88 - f_vo2)),
        "total_thickness_cap": float((t["max_total_thickness_um"] - total_h_max) / t["max_total_thickness_um"]),
    }


def _compute_primary_score(rt_wc, hz_wc, o35_wc, o814_wc, con_wc, total_h_max):
    cap = float(CONFIG["thresholds"]["max_total_thickness_um"])
    return float(
        0.25 * rt_wc
        + 0.30 * hz_wc
        + 0.20 * (1.0 - o35_wc)
        + 0.20 * (1.0 - o814_wc)
        + 0.25 * con_wc
        - 0.04 * (total_h_max / cap)
    )


def _invalid_response(reason):
    return {
        "passed": False,
        "primary_score": 0.0,
        "min_margin": -1.0,
        "margins": {},
        "metrics": {},
        "descriptors": {},
        "fidelity_diagnostics": {
            "mechanism": "1d_zeroth_order_emt_bulk_vs_2d_fullwave_torcwa_rcwa",
            "low_fid_score": 0.0,
            "high_fid_score": 0.0,
            "rel_discrepancy": 0.0,
            "low_fid_would_pass": False,
            "high_fid_passed": False,
        },
        "reasons": [str(reason)],
    }


def self_test():
    """Analytical & physical conservation verification of 2D `torcwa` RCWA and public material laws."""
    with torch.no_grad():
        # 1. Causal passivity Im(eps) >= 0 for every catalog material across 2.5-20 um
        probe_lams = np.linspace(2.5, 20.0, 25)
        for mid in PUBLIC_MATERIALS:
            if mid == "VO2":
                e_c = _eval_eps(mid, probe_lams, temp_c=20.0)
                e_h = _eval_eps(mid, probe_lams, temp_c=95.0)
                assert np.all(np.imag(e_c) >= -1e-12) and np.all(np.imag(e_h) >= -1e-12)
                assert np.real(e_c[-1]) > 0.0 and np.real(e_h[-1]) < 0.0
            else:
                e_m = _eval_eps(mid, probe_lams, thickness_nm=15.0)
                assert np.all(np.imag(e_m) >= -1e-12)

        # 2. Lossless 2D periodic dielectric slab: multi-order R + T == 1 and Lorentz reciprocity
        m = _build_mask_np(0.28, 0.2, -0.15)
        eps_ll = torch.tensor(1.5 + (6.25 - 1.5) * m, dtype=torch.complex128)
        lam_t, p_t = 1.6, 3.2
        sim = torcwa.rcwa(freq=p_t / lam_t, order=[RCWA_ORDER, RCWA_ORDER], L=[1.0, 1.0], dtype=torch.complex128)
        sim.add_input_layer(eps=1.0)
        sim.add_output_layer(eps=1.0)
        th_r, az_r = math.radians(24.0), math.radians(17.0)
        sim.set_incident_angle(inc_ang=th_r, azi_ang=az_r)
        sim.add_layer(thickness=0.65 / p_t, eps=eps_ll)
        sim.solve_global_smatrix()
        kx0, ky0 = math.sin(th_r) * math.cos(az_r), math.sin(th_r) * math.sin(az_r)
        g = lam_t / p_t
        prop = [
            [ox, oy]
            for ox in range(-RCWA_ORDER, RCWA_ORDER + 1)
            for oy in range(-RCWA_ORDER, RCWA_ORDER + 1)
            if (kx0 + ox * g) ** 2 + (ky0 + oy * g) ** 2 < 1.0 - 1e-4
        ]
        r_s = float((sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="ss").abs() ** 2 + sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="ps").abs() ** 2).sum().item())
        t_s = float((sim.S_parameters(orders=prop, direction="forward", port="transmission", polarization="ss").abs() ** 2 + sim.S_parameters(orders=prop, direction="forward", port="transmission", polarization="ps").abs() ** 2).sum().item())
        energy_err = abs(r_s + t_s - 1.0)
        t_fwd = sim.S_parameters(orders=[[0, 0]], direction="forward", port="transmission", polarization="ss")
        t_bwd = sim.S_parameters(orders=[[0, 0]], direction="backward", port="transmission", polarization="ss")
        recip_err = float(torch.abs(t_fwd - t_bwd).item())

        # 3. Planar homogeneous limit: torcwa matches exact 1D Redheffer TMM
        e_si = _eval_eps("Si", np.array([4.4]))[0]
        e_ag = _eval_eps("Ag", np.array([4.4]))[0]
        r_2d, r_te_2d, r_tm_2d = _torcwa_r_te_tm(4.4, 4.0, 35.0, 0.0, [(0.8, complex(e_si))], complex(e_ag), order_n=0)
        r_te_1d = float(_tmm_1d_r(np.array([4.4]), [np.array([e_si])], [0.8], np.array([e_ag]), 35.0, "TE")[0])
        r_tm_1d = float(_tmm_1d_r(np.array([4.4]), [np.array([e_si])], [0.8], np.array([e_ag]), 35.0, "TM")[0])
        planar_err = max(abs(r_te_2d - r_te_1d), abs(r_tm_2d - r_tm_1d))

    ok = bool(energy_err < 1e-8 and recip_err < 1e-8 and planar_err < 1e-6)
    return {
        "passed": ok,
        "lossless_2d_energy_err": energy_err,
        "lorentz_reciprocity_err": recip_err,
        "planar_limit_err": planar_err,
    }


def verify(candidate):
    """Exact 2D full-wave `torcwa` RCWA evaluation across RT/HT, zenith/oblique TE&TM, and 3 corners."""
    if not isinstance(candidate, dict):
        return _invalid_response("invalid_candidate: expected JSON object")
    missing = [k for k in ALL_KEYS if k not in candidate]
    extra = [k for k in candidate.keys() if k not in ALL_KEYS]
    if missing or extra:
        return _invalid_response(f"invalid_candidate: missing={missing}, extra={extra}")

    mat_top = candidate["mat_top"]
    abs_pair = candidate["absorber_pair"]
    topo_mode = candidate["topo_mode"]
    if not isinstance(mat_top, str) or mat_top not in MAT_TOP_CHOICES:
        return _invalid_response("invalid_candidate: mat_top out of enum")
    if not isinstance(abs_pair, str) or abs_pair not in ABSORBER_PAIRS:
        return _invalid_response("invalid_candidate: absorber_pair out of enum")
    if not isinstance(topo_mode, str) or topo_mode not in TOPO_MODES:
        return _invalid_response("invalid_candidate: topo_mode out of enum")

    cand = {"mat_top": mat_top, "absorber_pair": abs_pair, "topo_mode": topo_mode}
    for key, (lo, hi) in CONT_BOUNDS.items():
        val = candidate[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return _invalid_response(f"invalid_candidate: {key} must be finite number")
        try:
            fv = float(val)
        except (OverflowError, TypeError, ValueError):
            return _invalid_response(f"invalid_candidate: {key} overflows finite float")
        if not math.isfinite(fv) or fv < lo or fv > hi:
            return _invalid_response(f"invalid_candidate: {key}={fv} outside [{lo}, {hi}]")
        cand[key] = fv

    mat_buf, mat_abs = abs_pair.split("+", 1)
    inv_top = topo_mode.startswith("mesh_")
    inv_vo2 = topo_mode.endswith("_mesh")

    eps_sp = _eval_eps("BaF2", LAMS_ALL)
    eps_buf = _eval_eps(mat_buf, LAMS_ALL)
    eps_ag = _eval_eps("Ag", LAMS_ALL)
    eps_vr = _eval_eps("VO2", LAMS_ALL, temp_c=20.0)
    eps_vh = _eval_eps("VO2", LAMS_ALL, temp_c=95.0)
    eps_top_mat = None if mat_top == "VO2" else _eval_eps(mat_top, LAMS_ALL)

    rt_c_list, hz_c_list, o35_c_list, o814_c_list, con_c_list = [], [], [], [], []
    o35_te_list, o35_tm_list, o814_te_list, o814_tm_list = [], [], [], []
    fill_top_nom = 0.5
    fill_vo2_nom = 0.5

    with torch.no_grad():
        for c_name, dh, dcd in CORNERS:
            s_h = 1.0 + dh
            m_top = _build_mask_np(cand["r_top"], cand["a1_top"], cand["a2_top"], cd_shift=dcd, invert=inv_top)
            m_vo2 = _build_mask_np(cand["r_vo2"], cand["a1_vo2"], 0.0, cd_shift=dcd, invert=inv_vo2)
            if c_name == "nominal":
                fill_top_nom = float(np.mean(m_top))
                fill_vo2_nom = float(np.mean(m_vo2))
            m_top_t = torch.tensor(m_top, dtype=torch.complex128)
            m_vo2_t = torch.tensor(m_vo2, dtype=torch.complex128)

            h_top = cand["h_top_um"] * s_h
            h_sp = cand["h_sp_um"] * s_h
            h_vo2 = cand["h_vo2_um"] * s_h
            h_buf = cand["h_buf_um"] * s_h
            h_abs_nm = cand["h_abs_nm"] * s_h
            h_abs_um = h_abs_nm * 1e-3
            h_cav = cand["h_cav_um"] * s_h
            eps_abs_arr = _eval_eps(mat_abs, LAMS_ALL, thickness_nm=h_abs_nm, use_fs=True)

            e_rt_z, e_rt_o, e_hz = [], [], []
            e_o35_u, e_o35_te, e_o35_tm = [], [], []
            e_o814_u, e_o814_te, e_o814_tm = [], [], []

            for i, lam in enumerate(LAMS_ALL):
                esp_c = complex(eps_sp[i])
                ebuf_c = complex(eps_buf[i])
                eabs_c = complex(eps_abs_arr[i])
                eag_c = complex(eps_ag[i])
                vr_c, vh_c = complex(eps_vr[i]), complex(eps_vh[i])
                if mat_top == "VO2":
                    et_rt = 1.0 + (vr_c - 1.0) * m_top_t
                    et_ht = 1.0 + (vh_c - 1.0) * m_top_t
                else:
                    ec = complex(eps_top_mat[i])
                    et_rt = 1.0 + (ec - 1.0) * m_top_t
                    et_ht = et_rt
                ev_rt = esp_c + (vr_c - esp_c) * m_vo2_t
                ev_ht = esp_c + (vh_c - esp_c) * m_vo2_t
                l_rt = [(h_top, et_rt), (h_sp, esp_c), (h_vo2, ev_rt), (h_buf, ebuf_c), (h_abs_um, eabs_c), (h_cav, esp_c)]
                l_ht = [(h_top, et_ht), (h_sp, esp_c), (h_vo2, ev_ht), (h_buf, ebuf_c), (h_abs_um, eabs_c), (h_cav, esp_c)]

                r_rz, _, _ = _torcwa_r_te_tm(float(lam), cand["period_um"], 10.0, 0.0, l_rt, eag_c)
                r_ro, _, _ = _torcwa_r_te_tm(float(lam), cand["period_um"], 54.0, 22.5, l_rt, eag_c)
                e_rt_z.append(1.0 - r_rz)
                e_rt_o.append(1.0 - r_ro)

                r_hz, _, _ = _torcwa_r_te_tm(float(lam), cand["period_um"], 12.0, 15.0, l_ht, eag_c)
                e_hz.append(1.0 - r_hz)

                if i in IDX_3_5:
                    r1, te1, tm1 = _torcwa_r_te_tm(float(lam), cand["period_um"], 42.0, 0.0, l_ht, eag_c)
                    r2, te2, tm2 = _torcwa_r_te_tm(float(lam), cand["period_um"], 66.0, 22.5, l_ht, eag_c)
                    e_o35_u.append(1.0 - 0.5 * (r1 + r2))
                    e_o35_te.append(1.0 - 0.5 * (te1 + te2))
                    e_o35_tm.append(1.0 - 0.5 * (tm1 + tm2))
                if i in IDX_8_14:
                    r1, te1, tm1 = _torcwa_r_te_tm(float(lam), cand["period_um"], 42.0, 0.0, l_ht, eag_c)
                    r2, te2, tm2 = _torcwa_r_te_tm(float(lam), cand["period_um"], 66.0, 22.5, l_ht, eag_c)
                    e_o814_u.append(1.0 - 0.5 * (r1 + r2))
                    e_o814_te.append(1.0 - 0.5 * (te1 + te2))
                    e_o814_tm.append(1.0 - 0.5 * (tm1 + tm2))

            rt_v = float(0.5 * (np.sum(W_RT * np.array(e_rt_z)) + np.sum(W_RT * np.array(e_rt_o))))
            hz_v = float(np.sum(W_HT * np.array(e_hz)))
            o35_v = float(np.sum(W_3_5 * np.array(e_o35_u)))
            o814_v = float(np.sum(W_8_14 * np.array(e_o814_u)))
            rt_c_list.append(rt_v)
            hz_c_list.append(hz_v)
            o35_c_list.append(o35_v)
            o814_c_list.append(o814_v)
            con_c_list.append(hz_v - 0.5 * (o35_v + o814_v))
            o35_te_list.append(float(np.sum(W_3_5 * np.array(e_o35_te))))
            o35_tm_list.append(float(np.sum(W_3_5 * np.array(e_o35_tm))))
            o814_te_list.append(float(np.sum(W_8_14 * np.array(e_o814_te))))
            o814_tm_list.append(float(np.sum(W_8_14 * np.array(e_o814_tm))))

    rt_wc = min(rt_c_list)
    hz_wc = min(hz_c_list)
    o35_wc = max(o35_c_list)
    o814_wc = max(o814_c_list)
    con_wc = min(con_c_list)
    total_h_nom = cand["h_top_um"] + cand["h_sp_um"] + cand["h_vo2_um"] + cand["h_buf_um"] + cand["h_abs_nm"] * 1e-3 + cand["h_cav_um"]
    total_h_max = total_h_nom * 1.04

    margins = _compute_margins(rt_wc, hz_wc, o35_wc, o814_wc, con_wc, fill_top_nom, fill_vo2_nom, total_h_max)
    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    score = _compute_primary_score(rt_wc, hz_wc, o35_wc, o814_wc, con_wc, total_h_max)

    lf = _eval_low_fidelity_1d_emt(cand)
    rel_disc = abs(score - lf["primary_score"]) / max(abs(score), 1e-6)
    reasons = [k for k, v in margins.items() if v < 0.0]

    human_gap = {
        "rt_2_5_20um_ideal_min": 0.80,
        "rt_2_5_20um_achieved_wc": round(rt_wc, 6),
        "rt_2_5_20um_shortfall": round(max(0.0, 0.80 - rt_wc), 6),
        "ht_zenith_2_5_20um_ideal_min": 0.80,
        "ht_zenith_2_5_20um_achieved_wc": round(hz_wc, 6),
        "ht_zenith_2_5_20um_shortfall": round(max(0.0, 0.80 - hz_wc), 6),
        "ht_oblique_3_5um_ideal_max": 0.50,
        "ht_oblique_3_5um_achieved_wc": round(o35_wc, 6),
        "ht_oblique_3_5um_shortfall": round(max(0.0, o35_wc - 0.50), 6),
        "ht_oblique_8_14um_ideal_max": 0.50,
        "ht_oblique_8_14um_achieved_wc": round(o814_wc, 6),
        "ht_oblique_8_14um_shortfall": round(max(0.0, o814_wc - 0.50), 6),
    }

    return {
        "passed": passed,
        "primary_score": float(score),
        "min_margin": min_margin,
        "margins": margins,
        "metrics": {
            "emissivity_rt_broadband_wc": round(rt_wc, 6),
            "emissivity_ht_zenith_wc": round(hz_wc, 6),
            "emissivity_ht_oblique_3_5_wc": round(o35_wc, 6),
            "emissivity_ht_oblique_8_14_wc": round(o814_wc, 6),
            "emissivity_ht_oblique_3_5_te_wc": round(max(o35_te_list), 6),
            "emissivity_ht_oblique_3_5_tm_wc": round(max(o35_tm_list), 6),
            "emissivity_ht_oblique_8_14_te_wc": round(max(o814_te_list), 6),
            "emissivity_ht_oblique_8_14_tm_wc": round(max(o814_tm_list), 6),
            "angular_contrast_ht_wc": round(con_wc, 6),
            "human_ideal_target_gap": human_gap,
        },
        "descriptors": {
            "layer_count": 6,
            "period_um": round(cand["period_um"], 4),
            "total_thickness_nom_um": round(total_h_nom, 4),
            "total_thickness_max_um": round(total_h_max, 4),
            "fill_fraction_top": round(fill_top_nom, 4),
            "fill_fraction_vo2": round(fill_vo2_nom, 4),
            "min_feature_proxy_um": round(cand["period_um"] * min(cand["r_top"], 0.5 - cand["r_top"], cand["r_vo2"], 0.5 - cand["r_vo2"]), 4),
            "mat_top": mat_top,
            "absorber_pair": abs_pair,
            "topo_mode": topo_mode,
        },
        "fidelity_diagnostics": {
            "mechanism": "1d_zeroth_order_emt_bulk_vs_2d_fullwave_torcwa_rcwa",
            "low_fid_score": float(lf["primary_score"]),
            "high_fid_score": float(score),
            "rel_discrepancy": float(rel_disc),
            "low_fid_would_pass": bool(lf["passed"]),
            "high_fid_passed": passed,
        },
        "reasons": reasons,
    }
'''


_WB2D_01_LOW_FID_TEMPLATE = '''"""Executable Low-Fidelity 1D Effective-Medium Baseline for 2D Angular-Selective Thermal Management."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

__PUBLIC_MATERIALS_LITERAL__

MAT_TOP_CHOICES = ("Ge", "Si", "ZnS", "VO2")
ABSORBER_PAIRS = ("Si3N4+TiN", "SiO2+Cr", "Al2O3+W", "SiC+TiN", "Si3N4+Cr", "SiO2+TiN")
TOPO_MODES = ("patch_mesh", "mesh_mesh", "patch_patch", "mesh_patch")
LAMS_ALL = np.array([3.4, 4.5, 6.5, 9.0, 11.4, 15.8], dtype=np.float64)
IDX_3_5 = (0, 1)
IDX_8_14 = (3, 4)
GRID_N = 48
SIGMOID_BETA = 18.0
PLANCK_C2 = 14387.768775039337


def _planck_weights(lams, temp_k):
    arr = np.asarray(lams, dtype=np.float64)
    p = (arr ** -5.0) / np.expm1(PLANCK_C2 / (arr * float(temp_k)))
    return p / np.sum(p)


W_RT = _planck_weights(LAMS_ALL, 293.15)
W_HT = _planck_weights(LAMS_ALL, 368.15)
W_3_5 = _planck_weights(LAMS_ALL[list(IDX_3_5)], 368.15)
W_8_14 = _planck_weights(LAMS_ALL[list(IDX_8_14)], 368.15)

_U_AXIS = np.linspace(0.0, 1.0, GRID_N + 1, dtype=np.float64)[:-1] + 0.5 / GRID_N
_UX, _UY = np.meshgrid(_U_AXIS, _U_AXIS, indexing="ij")
_DX, _DY = _UX - 0.5, _UY - 0.5
_R_GRID = np.sqrt(_DX * _DX + _DY * _DY + 1e-8)
_C1_GRID = np.cos(2.0 * math.pi * _DX) + np.cos(2.0 * math.pi * _DY)
_C2_GRID = np.cos(2.0 * math.pi * _DX) * np.cos(2.0 * math.pi * _DY)


def _eval_drude_lorentz(block, lam_arr):
    e_ev = 1.239841984 / np.maximum(lam_arr, 1e-6)
    eps = np.full_like(lam_arr, complex(float(block.get("eps_inf", 1.0)), 0.0), dtype=np.complex128)
    wp = float(block.get("wp_ev", 0.0))
    gam = float(block.get("gamma_ev", 0.1))
    if wp > 0.0:
        eps = eps - (wp * wp) / (e_ev * e_ev + 1j * gam * e_ev)
    for osc in block.get("lorentz_oscillators", ()):
        f_j, w0, g_j = float(osc["f"]), float(osc["w0_ev"]), float(osc["g_ev"])
        eps = eps + (f_j * w0 * w0) / (w0 * w0 - e_ev * e_ev - 1j * g_j * e_ev)
    for ir in block.get("ir_oscillators", ()):
        s_ir, l0, g0 = float(ir["s"]), float(ir["lam_um"]), float(ir["gamma_um"])
        w, w0, gam_ir = 1.0 / np.maximum(lam_arr, 1e-6), 1.0 / l0, g0 / (l0 * l0)
        eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam_ir * w)
    return eps


def _eval_eps_bulk(mat_id, lam_arr, temp_c=25.0):
    props = PUBLIC_MATERIALS[mat_id]["properties"]
    model = props["model"]
    if model == "drude_lorentz_metal":
        return _eval_drude_lorentz(props, lam_arr)
    if model == "sellmeier_phonon_dielectric":
        n_sq = float(props["eps_inf"]) + float(props["uv_s"]) / np.maximum(lam_arr * lam_arr - float(props["uv_lam_um"]) ** 2, 0.025)
        eps = (n_sq + 1j * float(props.get("k_bg", 1.0e-4))).astype(np.complex128)
        if "interband_edge_um" in props:
            edge = float(props["interband_edge_um"])
            k_ib = float(props.get("interband_k_vis", 0.5)) / (1.0 + np.exp(-np.clip((edge - lam_arr) / (0.25 * edge), -20.0, 20.0)))
            eps = eps + 1j * (2.0 * np.sqrt(np.maximum(n_sq, 1.0)) * k_ib)
        for ir in props.get("ir_oscillators", ()):
            s_ir, l0, g0 = float(ir["s"]), float(ir["lam_um"]), float(ir["gamma_um"])
            w, w0, gam_ir = 1.0 / np.maximum(lam_arr, 1e-6), 1.0 / l0, g0 / (l0 * l0)
            eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam_ir * w)
        return eps
    tc, wc = float(props["transition_temp_c"]), max(float(props["transition_width_c"]), 0.25)
    f_m = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, -(float(temp_c) - tc) / wc))))
    ec = _eval_drude_lorentz(props["cold_state"], lam_arr)
    eh = _eval_drude_lorentz(props["hot_state"], lam_arr)
    if f_m <= 1e-6:
        return ec
    if f_m >= 1.0 - 1e-6:
        return eh
    b = (2.0 - 3.0 * f_m) * ec + (3.0 * f_m - 1.0) * eh
    disc = np.sqrt(b * b + 8.0 * ec * eh)
    c1, c2 = 0.25 * (b + disc), 0.25 * (b - disc)
    both_real = (np.abs(np.imag(c1)) < 1e-12) & (np.abs(np.imag(c2)) < 1e-12)
    lin = (1.0 - f_m) * ec + f_m * eh
    return np.where(both_real, np.where(np.abs(c1 - lin) <= np.abs(c2 - lin), c1, c2), np.where(np.imag(c1) >= np.imag(c2), c1, c2))


def _fill_fraction(r0, a1, a2, invert=False):
    phi = (float(r0) - _R_GRID) + 0.09 * float(a1) * _C1_GRID + 0.09 * float(a2) * _C2_GRID
    if invert:
        phi = -phi
    return float(np.mean(1.0 / (1.0 + np.exp(-np.clip(SIGMOID_BETA * phi, -40.0, 40.0)))))


def _tmm_1d_r_te(lam_arr, eps_layers, d_um_list, eps_sub, theta_deg):
    n_w = len(lam_arr)
    sin_t = math.sin(math.radians(theta_deg))
    n_list = [np.ones(n_w, dtype=np.complex128)] + [np.where(np.imag(np.sqrt(ep)) < 0, -np.sqrt(ep), np.sqrt(ep)) for ep in eps_layers]
    ns = np.sqrt(eps_sub)
    n_list.append(np.where(np.imag(ns) < 0, -ns, ns))
    kz_list = [np.where(np.imag(np.sqrt(nl * nl - sin_t * sin_t)) < 0, -np.sqrt(nl * nl - sin_t * sin_t), np.sqrt(nl * nl - sin_t * sin_t)) for nl in n_list]
    s11, s12, s21, s22 = np.zeros(n_w, dtype=np.complex128), np.ones(n_w, dtype=np.complex128), np.ones(n_w, dtype=np.complex128), np.zeros(n_w, dtype=np.complex128)
    for i in range(len(n_list) - 1):
        qa, qb = kz_list[i], kz_list[i + 1]
        r_ab, t_ab, t_ba = (qa - qb) / (qa + qb), 2.0 * qa / (qa + qb), 2.0 * qb / (qa + qb)
        denom = 1.0 - s22 * r_ab
        s11, s12, s21, s22 = s11 + (s12 * r_ab * s21) / denom, (s12 * t_ba) / denom, (t_ab * s21) / denom, -r_ab + (t_ab * s22 * t_ba) / denom
        if i < len(d_um_list):
            phi = np.exp(1j * (2.0 * math.pi * float(d_um_list[i]) / lam_arr) * kz_list[i + 1])
            s12, s21, s22 = s12 * phi, s21 * phi, s22 * phi * phi
    return np.clip(np.real(np.abs(s11) ** 2), 0.0, 1.0)


def evaluate_low_fidelity(candidate):
    """Fast 1D 0th-order volume-averaged EMT proxy (nominal geometry, bulk metal, TE-only oblique)."""
    mat_top = str(candidate["mat_top"])
    mat_buf, mat_abs = str(candidate["absorber_pair"]).split("+", 1)
    topo_mode = str(candidate["topo_mode"])
    inv_top = topo_mode.startswith("mesh_")
    inv_vo2 = topo_mode.endswith("_mesh")
    f_top = _fill_fraction(candidate["r_top"], candidate["a1_top"], candidate["a2_top"], inv_top)
    f_vo2 = _fill_fraction(candidate["r_vo2"], candidate["a1_vo2"], 0.0, inv_vo2)
    esp = _eval_eps_bulk("BaF2", LAMS_ALL)
    ebuf = _eval_eps_bulk(mat_buf, LAMS_ALL)
    eabs = _eval_eps_bulk(mat_abs, LAMS_ALL)
    eag = _eval_eps_bulk("Ag", LAMS_ALL)
    vr = _eval_eps_bulk("VO2", LAMS_ALL, temp_c=20.0)
    vh = _eval_eps_bulk("VO2", LAMS_ALL, temp_c=95.0)
    et_rt = (1.0 + f_top * (vr - 1.0)) if mat_top == "VO2" else (1.0 + f_top * (_eval_eps_bulk(mat_top, LAMS_ALL) - 1.0))
    et_ht = (1.0 + f_top * (vh - 1.0)) if mat_top == "VO2" else et_rt
    ev_rt = esp + f_vo2 * (vr - esp)
    ev_ht = esp + f_vo2 * (vh - esp)
    d_list = [float(candidate["h_top_um"]), float(candidate["h_sp_um"]), float(candidate["h_vo2_um"]), float(candidate["h_buf_um"]), float(candidate["h_abs_nm"]) * 1e-3, float(candidate["h_cav_um"])]
    eps_rt = [et_rt, esp, ev_rt, ebuf, eabs, esp]
    eps_ht = [et_ht, esp, ev_ht, ebuf, eabs, esp]
    e_rt = 0.5 * ((1.0 - _tmm_1d_r_te(LAMS_ALL, eps_rt, d_list, eag, 0.0)) + (1.0 - _tmm_1d_r_te(LAMS_ALL, eps_rt, d_list, eag, 54.0)))
    e_ht_z = 1.0 - _tmm_1d_r_te(LAMS_ALL, eps_ht, d_list, eag, 0.0)
    e_ht_o = 1.0 - _tmm_1d_r_te(LAMS_ALL, eps_ht, d_list, eag, 53.0)
    rt_val = float(np.sum(W_RT * e_rt))
    hz_val = float(np.sum(W_HT * e_ht_z))
    o35_val = float(np.sum(W_3_5 * e_ht_o[list(IDX_3_5)]))
    o814_val = float(np.sum(W_8_14 * e_ht_o[list(IDX_8_14)]))
    con_val = hz_val - 0.5 * (o35_val + o814_val)
    total_h = sum(d_list)
    t = CONFIG["thresholds"]
    margins = {
        "rt_broadband_emissivity": float(rt_val - t["rt_emissivity_min"]),
        "ht_zenith_emissivity": float(hz_val - t["ht_zenith_emissivity_min"]),
        "ht_oblique_3_5_emissivity": float(t["ht_oblique_3_5_max"] - o35_val),
        "ht_oblique_8_14_emissivity": float(t["ht_oblique_8_14_max"] - o814_val),
        "ht_angular_contrast": float(con_val - t["ht_angular_contrast_min"]),
        "fill_manufacturability": float(min(f_top - 0.12, 0.88 - f_top, f_vo2 - 0.12, 0.88 - f_vo2)),
        "total_thickness_cap": float((t["max_total_thickness_um"] - total_h) / t["max_total_thickness_um"]),
    }
    score = float(0.25 * rt_val + 0.30 * hz_val + 0.20 * (1.0 - o35_val) + 0.20 * (1.0 - o814_val) + 0.25 * con_val - 0.04 * (total_h / t["max_total_thickness_um"]))
    return {
        "model": "1d_zeroth_order_emt_bulk_nominal_te",
        "passed": bool(min(margins.values()) >= 0.0),
        "primary_score": score,
        "min_margin": float(min(margins.values())),
        "margins": margins,
        "metrics": {
            "emissivity_rt_broadband": rt_val,
            "emissivity_ht_zenith": hz_val,
            "emissivity_ht_oblique_3_5": o35_val,
            "emissivity_ht_oblique_8_14": o814_val,
            "angular_contrast_ht": con_val,
            "fill_fraction_top": f_top,
            "fill_fraction_vo2": f_vo2,
            "total_thickness_um": total_h,
        },
    }
'''


def _render_wb2d_01_problem_statement(cfg: dict[str, Any], witness_gap: dict[str, Any]) -> str:
    t = cfg["thresholds"]
    return f"""## Design Brief: 2D Thermochromic Angular-Selective Thermal Management Metasurface

Design a passive, reciprocal **2D periodic thermochromic metasurface** for directional radiative thermal management across the 2.5–20 µm mid-to-far infrared spectrum. The structure switches thermally via the undoped vanadium dioxide (`VO2`, `T_c = 68 °C`) insulator-to-metal Mott transition:
- **Room-Temperature State (`T_RT = 20.0 °C`, insulating `VO2`)**: high broadband hemispherical-like emissivity across 2.5–20 µm at both zenith and oblique observation angles (human ideal wish-list: `> 0.80`).
- **High-Temperature State (`T_HT = 95.0 °C`, metallic `VO2`)**: high upward thermal emission inside the zenith cone `[-20°, +20°]` across 2.5–20 µm (ideal `> 0.80`) combined with suppressed unpolarized (`0.5*(eps_TE + eps_TM)`) oblique directional emission over `[-90°, -20°] U [20°, 90°]` in both the 3–5 µm and 8–14 µm atmospheric windows (ideal `< 0.50`, with individual TE and TM components reported as diagnostics), evaluated across 3 fabrication tolerance corners.

## 6-Layer 2D Periodic Architecture & Parameterization (15 Parameters)

The unit cell is a square 2D periodic lattice of pitch `L_x = L_y = period_um` (µm) bounded above by air (`eps = 1`) and below by an opaque semi-infinite `Ag` substrate. From top (incident air) to bottom (`Ag` half-space):
1. **Layer 1 (2D Patterned Top Resonator, thickness `h_top_um`)**: material `mat_top` in `["Ge", "Si", "ZnS", "VO2"]` patterned in air (`eps = 1`), with smooth level-set mask `m_top(x, y)`.
2. **Layer 2 (Upper Angular Fabry-Perot Spacer, thickness `h_sp_um`)**: uniform `BaF2`.
3. **Layer 3 (2D Patterned Thermochromic Switch, thickness `h_vo2_um`)**: `VO2` patterned inside `BaF2` background, with smooth level-set mask `m_vo2(x, y)`.
4. **Layer 4 (Broadband Phonon Dielectric Buffer, thickness `h_buf_um`)**: uniform dielectric selected from `absorber_pair` (`"Si3N4+TiN"`, `"SiO2+Cr"`, `"Al2O3+W"`, `"SiC+TiN"`, `"Si3N4+Cr"`, `"SiO2+TiN"` -> first token).
5. **Layer 5 (Ultrathin Salisbury Impedance Film, thickness `h_abs_nm` in nm, i.e. `1e-3 * h_abs_nm` µm)**: uniform metal selected from `absorber_pair` (second token), with Fuchs-Sondheimer thickness-dependent surface scattering enabled.
6. **Layer 6 (Lower Salisbury Cavity Spacer, thickness `h_cav_um`)**: uniform `BaF2` directly above semi-infinite bulk `Ag`.

### Smooth 2D Fourier Level-Set Geometry (`48 × 48` Grid)

On the unit cell `[0, 1)^2` sampled at cell centers `u_j = (j + 0.5) / 48` (`j = 0, ..., 47`), let `dx = u_x - 0.5`, `dy = u_y - 0.5`, `r_grid = sqrt(dx^2 + dy^2 + 1e-8)`, `C1 = cos(2*pi*dx) + cos(2*pi*dy)`, and `C2 = cos(2*pi*dx) * cos(2*pi*dy)`.
For each patterned layer, the level-set field is:
- Layer 1: `phi_top(x, y) = (r_top + d_cd - r_grid) + 0.09 * a1_top * C1 + 0.09 * a2_top * C2`
- Layer 3: `phi_vo2(x, y) = (r_vo2 + d_cd - r_grid) + 0.09 * a1_vo2 * C1`

Topology parity `topo_mode` (`"patch_mesh"`, `"mesh_mesh"`, `"patch_patch"`, `"mesh_patch"`, format `layer1_layer3`) sets `phi <- -phi` whenever a layer is `"mesh"` (inverting material island vs background hole). The smooth fill mask is `m(x, y) = 1 / (1 + exp(-clip(18.0 * phi(x, y), -40, 40)))`, and the spatially varying permittivity is the passive convex combination `eps(x, y) = eps_bg + (eps_fg - eps_bg) * m(x, y)`.

## Passive Dispersive Public Material Models (`/app/public_materials.json`, Catalog v3.0.0)

Every optical constant is taken verbatim from `/app/public_materials.json` (`exp(-i*omega*t)` convention, passive `Im(eps) >= 0`, `E_eV = 1.239841984 / lambda_um`, `w = 1 / lambda_um`):
- **Metals (`TiN`, `Cr`, `W`, `Ag`)**: Drude-Lorentz model `eps(E) = eps_inf - wp^2 / (E^2 + i*gamma_eff*E) + sum_j f_j*w0_j^2 / (w0_j^2 - E^2 - i*g_j*E)`. Layer 5 (`TiN`/`Cr`/`W`) uses Fuchs-Sondheimer damping `gamma_eff = gamma * (1 + 0.375*(1 - p_spec)*(mfp/d_eff) + 0.18*(mfp/d_eff)^1.25)` with `d_eff = max(h_abs_nm_corner, 1.5)`; semi-infinite `Ag` uses bulk damping (`fs = 1`).
- **Dielectrics (`Ge`, `Si`, `ZnS`, `BaF2`, `SiO2`, `Si3N4`, `Al2O3`, `SiC`)**: Passive Sellmeier + IR phonon dispersion `n_real^2 = eps_inf + uv_s / max(lambda^2 - uv_lam_um^2, 0.025)` + phenomenological passive background loss `i*k_bg` + smooth passive semiconductor interband absorption edge (`Ge`, `Si`: `+ i * 2*sqrt(max(n_real^2, 1)) * interband_k_vis / (1 + exp(-clip((edge - lambda)/(0.25*edge), -20, 20)))`) + IR Reststrahlen Lorentz phonon oscillators `sum_k s_k*w0_k^2 / (w0_k^2 - w^2 - i*gam_k*w)` with `w0_k = 1/lam0_k` and `gam_k = gamma_um_k / lam0_k^2`.
- **Thermochromic `VO2`**: Metallic volume fraction `f_m(T) = 1 / (1 + exp(-clip((T - 68.0) / 4.5, -40, 40)))` evaluated at `T_RT = 20.0 °C` and `T_HT = 95.0 °C`, mixed via the exact symmetric 3D Bruggeman effective-medium root `(1 - f_m)(eps_c - eps)/(eps_c + 2*eps) + f_m*(eps_h - eps)/(eps_h + 2*eps) = 0` selecting the passive branch `Im(eps) >= 0` (or the root closest to linear average `(1 - f_m)*eps_c + f_m*eps_h` if both roots are strictly real).

## Exact 2D Full-Wave Maxwell Solver (`torcwa` RCWA), Spectral Grid & Angles

All reference evaluations solve 2D Rigorous Coupled-Wave Analysis via `torcwa.rcwa` in scale-invariant coordinates (`L = [1.0, 1.0]`, `freq = period_um / lambda_um`, `thickness = h_um / period_um`, `order = [2, 2]` giving 25 2D Floquet harmonics, `dtype = torch.complex128`). If any Floquet order satisfies `|1 - kx^2 - ky^2| < 1e-6` (isolated Rayleigh anomaly), `freq` is shifted by `*(1 + 1e-6)` to avoid exact `0/0` division. Total directional power reflectance sums over all strictly propagating air diffraction orders (`kx^2 + ky^2 < 1 - 1e-4`) including both co- and cross-polarizations:
- `R_TE = sum_prop (|S_ss|^2 + |S_ps|^2)`, `R_TM = sum_prop (|S_pp|^2 + |S_sp|^2)`, `R_unpol = 0.5 * (R_TE + R_TM)`.
- Because the opaque `Ag` substrate transmits zero far-field power, Kirchhoff directional emissivity is `eps(lambda, theta, phi) = 1 - R_unpol`.

Spectral quadrature approximates the 2.5–20 µm broadband and angular specifications using 6 band-representative wavelengths `LAMS_ALL = [3.4, 4.5, 6.5, 9.0, 11.4, 15.8]` µm and the representative zenith/oblique angles below, weighted by normalized Planck radiance `P(lambda, T_K) = lambda^(-5) / expm1(14387.768775039337 / (lambda * T_K))`:
- **RT broadband (`T_RT = 293.15 K`)**: average of `(theta=10°, phi=0°)` and `(theta=54°, phi=22.5°)` over all 6 wavelengths weighted by `P(lambda, 293.15 K)`.
- **HT zenith (`T_HT = 368.15 K`, `[-20°, +20°]`)**: representative zenith angle `(theta=12°, phi=15°)` over all 6 wavelengths weighted by `P(lambda, 368.15 K)`.
- **HT oblique 3–5 µm (`T_HT = 368.15 K`)**: average of `(theta=42°, phi=0°)` and `(theta=66°, phi=22.5°)` over `[3.4, 4.5]` µm weighted by `P(lambda, 368.15 K)`.
- **HT oblique 8–14 µm (`T_HT = 368.15 K`)**: average of `(theta=42°, phi=0°)` and `(theta=66°, phi=22.5°)` over `[9.0, 11.4]` µm weighted by `P(lambda, 368.15 K)`.
- **HT angular contrast**: `eps_ht_zen - 0.5 * (eps_ht_o35 + eps_ht_o814)`.

## Fabrication Tolerance Corners, Pass Thresholds & Scoring

Every candidate is evaluated on **3 fabrication corners** `(dh, d_cd)`:
1. `nominal`: `(0.0, 0.0)`
2. `thin_underetch`: `(-0.04, -0.015)` (all layer thicknesses multiplied by `0.96`; level-sets shifted by `-0.015`)
3. `thick_overgrow`: `(+0.04, +0.015)` (all layer thicknesses multiplied by `1.04`; level-sets shifted by `+0.015`)

Robust worst-case metrics take `min` over corners for `rt_wc`, `hz_wc`, `con_wc` and `max` over corners for `o35_wc`, `o814_wc`. Let `f_top` and `f_vo2` be the nominal mean area fill fractions of Layers 1 and 3, `total_h_max = 1.04 * (h_top_um + h_sp_um + h_vo2_um + h_buf_um + 1e-3*h_abs_nm + h_cav_um)`, and diagnostic radius-based feature proxy `min_feature_proxy_um = period_um * min(r_top, 0.5 - r_top, r_vo2, 0.5 - r_vo2)`.

| Margin Key | Formula | Pass Condition |
|---|---|---|
| `rt_broadband_emissivity` | `rt_wc - {t['rt_emissivity_min']:.4f}` | `rt_wc >= {t['rt_emissivity_min']:.4f}` |
| `ht_zenith_emissivity` | `hz_wc - {t['ht_zenith_emissivity_min']:.4f}` | `hz_wc >= {t['ht_zenith_emissivity_min']:.4f}` |
| `ht_oblique_3_5_emissivity` | `{t['ht_oblique_3_5_max']:.4f} - o35_wc` | `o35_wc <= {t['ht_oblique_3_5_max']:.4f}` |
| `ht_oblique_8_14_emissivity` | `{t['ht_oblique_8_14_max']:.4f} - o814_wc` | `o814_wc <= {t['ht_oblique_8_14_max']:.4f}` |
| `ht_angular_contrast` | `con_wc - {t['ht_angular_contrast_min']:.4f}` | `con_wc >= {t['ht_angular_contrast_min']:.4f}` |
| `fill_manufacturability` | `min(f_top - 0.12, 0.88 - f_top, f_vo2 - 0.12, 0.88 - f_vo2)` | `0.12 <= f_top, f_vo2 <= 0.88` |
| `total_thickness_cap` | `({t['max_total_thickness_um']:.3f} - total_h_max) / {t['max_total_thickness_um']:.3f}` | `total_h_max <= {t['max_total_thickness_um']:.3f}` µm |

**Primary Score (maximize)**:
`primary_score = 0.25*rt_wc + 0.30*hz_wc + 0.20*(1 - o35_wc) + 0.20*(1 - o814_wc) + 0.25*con_wc - 0.04*(total_h_max / {t['max_total_thickness_um']:.3f})`

A candidate passes iff all 7 margins are `>= 0.0`. Malformed or out-of-bounds inputs return `passed=False`, `primary_score=0.0`, `min_margin=-1.0`.

## Low-Fidelity Baseline (`/app/low_fidelity_baseline.py`)

The provided executable `low_fidelity_baseline.py` (`evaluate_low_fidelity(candidate)`) uses the exact same `PUBLIC_MATERIALS` constants, wavelengths, Planck weights, thresholds, and score formula structure, but simplifies the physics to a **1D 0th-order volume-averaged effective-medium TMM** (`eps_eff = eps_bg + fill * (eps_fg - eps_bg)`), evaluating nominal geometry only (hence substituting nominal total thickness `total_h = sum(d_i)` for `total_h_max = 1.04 * total_h` and nominal spectral metrics for worst-case corner metrics), bulk metal damping (no Fuchs-Sondheimer), normal incidence (`0°`) for zenith, and TE-only (`53°/54°`) for oblique. Because 1D homogenization omits 2D Floquet diffraction coupling, near-field interlayer evanescent modes, and oblique TM plasmonic/Brewster dispersion, optimizing the 1D proxy alone yields a large physical discrepancy against exact 2D `torcwa` RCWA.

## Scientific Honesty: Exact Gap to Raw Human-Scientist Ideal Targets (`human_ideal_target_gap`)

The raw human grand-challenge ideal wish-list specifies RT 2.5–20 µm `> 0.80`, HT zenith `[-20°, +20°]` 2.5–20 µm `> 0.80`, and HT oblique 3–5 & 8–14 µm `< 0.50`. With passive dispersive `VO2` and `public_materials.json` constants in this 6-layer 2D metasurface, the calibrated reference design achieves worst-case `RT = {witness_gap['rt_2_5_20um_achieved_wc']:.4f}` (shortfall `{witness_gap['rt_2_5_20um_shortfall']:.4f}`), `HT_zenith = {witness_gap['ht_zenith_2_5_20um_achieved_wc']:.4f}` (shortfall `{witness_gap['ht_zenith_2_5_20um_shortfall']:.4f}`), `HT_oblique_3_5 = {witness_gap['ht_oblique_3_5um_achieved_wc']:.4f}` (shortfall `{witness_gap['ht_oblique_3_5um_shortfall']:.4f}`), and `HT_oblique_8_14 = {witness_gap['ht_oblique_8_14um_achieved_wc']:.4f}` (shortfall `{witness_gap['ht_oblique_8_14um_shortfall']:.4f}`). Every valid evaluation records `metrics.human_ideal_target_gap` explicitly.
"""


def synthesize_wb2d_01_angular_thermal(
    *,
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
    adjoint_steps: int = 36,
    n_restarts: int = 2,
    candidate_combos: tuple[tuple[str, str, str], ...] | None = None,
) -> SynthesizedDraft:
    """Synthesize `wb2d_01_human_mil_03_angular_thermal` via PyTorch differentiable `torcwa` adjoint optimization."""
    t0 = time.perf_counter()
    hc = hardness or HardnessConfig(
        hardness_level=2,
        target_tightness=0.95,
        perturbation_frac=0.04,
        n_coupled_objectives=5,
        de_cliche_seed=seed % 997,
    )
    witness_cand, stats = _adjoint_optimize_wb2d_01(
        seed=seed,
        adjoint_steps=adjoint_steps,
        n_restarts=n_restarts,
        candidate_combos=candidate_combos,
        incumbent_witness=incumbent_witness,
    )

    # Probe exact standalone witness metrics first so carved thresholds always align 100% with verify()!
    tight = min(0.985, max(0.85, float(hc.target_tightness)))
    slack_scale = max(0.015, 0.55 * (1.0 - tight))
    pub_lit = render_public_materials_python_literal(WB2D_01_PUBLIC_MATERIALS, var_name="PUBLIC_MATERIALS")
    probe_cfg = {
        "task_family": "wb2d_01_human_mil_03_angular_thermal",
        "seed": int(seed),
        "tightness": tight,
        "thresholds": {
            "rt_emissivity_min": 0.0,
            "ht_zenith_emissivity_min": 0.0,
            "ht_oblique_3_5_max": 1.0,
            "ht_oblique_8_14_max": 1.0,
            "ht_angular_contrast_min": -1.0,
            "max_total_thickness_um": 20.0,
        },
    }
    probe_src = (
        _WB2D_01_VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(probe_cfg, indent=2, sort_keys=True))
        .replace("__PUBLIC_MATERIALS_LITERAL__", pub_lit)
    )
    p_ev = run_verifier_single(probe_src, witness_cand, timeout_sec=35.0, skip_ast_check=True)
    if not p_ev.get("ok"):
        raise RuntimeError(f"wb2d_01 probe verification failed: {p_ev}")
    pm = p_ev["report"]["metrics"]
    pd = p_ev["report"]["descriptors"]

    rt_w = float(pm["emissivity_rt_broadband_wc"])
    hz_w = float(pm["emissivity_ht_zenith_wc"])
    o35_w = float(pm["emissivity_ht_oblique_3_5_wc"])
    o814_w = float(pm["emissivity_ht_oblique_8_14_wc"])
    con_w = float(pm["angular_contrast_ht_wc"])
    th_w = float(pd["total_thickness_max_um"])

    rt_min = round(max(0.30, rt_w - max(0.018, slack_scale)), 4)
    hz_min = round(max(0.25, hz_w - max(0.018, slack_scale)), 4)
    o35_max = round(min(0.95, o35_w + max(0.018, slack_scale)), 4)
    o814_max = round(min(0.95, o814_w + max(0.018, slack_scale)), 4)
    con_min = round(con_w - max(0.015, 0.8 * slack_scale), 4)
    thick_cap = round(max(th_w + 0.30, 5.50), 3)

    cfg = {
        "task_family": "wb2d_01_human_mil_03_angular_thermal",
        "seed": int(seed),
        "tightness": tight,
        "thresholds": {
            "rt_emissivity_min": rt_min,
            "ht_zenith_emissivity_min": hz_min,
            "ht_oblique_3_5_max": o35_max,
            "ht_oblique_8_14_max": o814_max,
            "ht_angular_contrast_min": con_min,
            "max_total_thickness_um": thick_cap,
        },
    }
    cfg_json = json.dumps(cfg, indent=2, sort_keys=True)
    verifier_source = (
        _WB2D_01_VERIFY_TEMPLATE.replace("__CONFIG_JSON__", cfg_json).replace("__PUBLIC_MATERIALS_LITERAL__", pub_lit)
    )
    low_fid_source = (
        _WB2D_01_LOW_FID_TEMPLATE.replace("__CONFIG_JSON__", cfg_json).replace("__PUBLIC_MATERIALS_LITERAL__", pub_lit)
    )

    # Exact verification of witness on the rendered standalone verifier
    w_eval = run_verifier_single(verifier_source, witness_cand, timeout_sec=35.0, skip_ast_check=True)
    if not (w_eval.get("ok") and w_eval.get("passed")):
        raise RuntimeError(f"wb2d_01 witness failed standalone verification: {w_eval}")
    w_rep = w_eval["report"]
    w_gap = w_rep["metrics"]["human_ideal_target_gap"]

    title = "2D Thermochromic Angular-Selective Thermal Management Metasurface"
    stmt = _render_wb2d_01_problem_statement(cfg, w_gap)
    assert_method_neutral(title, field_name="title")
    assert_method_neutral(stmt, field_name="problem_statement")
    assert_method_neutral(low_fid_source, field_name="low_fidelity_baseline_source")

    pub_mats = export_public_materials_json(WB2D_01_PUBLIC_MATERIALS)
    return SynthesizedDraft(
        family_id="wb2d_01_human_mil_03_angular_thermal",
        subdomain="angular_thermal_management",
        title=title,
        concept_tags=(
            "2d_rcwa_torcwa",
            "thermochromic_vo2",
            "angular_selective_thermal_management",
            "fourier_level_set_metasurface",
            "fuchs_sondheimer_salisbury",
            "whitebox_2d_frontier",
        ),
        literature_anchors=(
            "Human Scientist Grand Challenge #3 (Directional Thermochromic Thermal Management, civilian framing)",
            "Verleur et al., Phys. Rev. 172, 788 (1968) (VO2 Optical Constants)",
            "Kim et al., Comput. Phys. Commun. 282, 108552 (2023) (torcwa Differentiable RCWA)",
        ),
        problem_statement=stmt,
        candidate_schema=_wb2d_01_schema(),
        verifier_source=verifier_source,
        witness_solution=witness_cand,
        witness_metrics=dict(w_rep.get("metrics", {})),
        hardness=hc,
        metadata={
            "solver_backend": "torcwa",
            "rcwa_order": [_RCWA_ORDER, _RCWA_ORDER],
            "grid_n": _GRID_N,
            "golden_seed_id": "human_mil_03",
            "golden_seed_origin": "human_scientist_direct_2d_whitebox",
            "civilian_reframing": True,
            "public_material_ids": list(WB2D_01_PUBLIC_MATERIALS),
            "human_ideal_target_gap": w_gap,
            "thresholds": cfg["thresholds"],
            "adjoint_synth_sec": round(time.perf_counter() - t0, 2),
            "t1_mechanism": w_rep["fidelity_diagnostics"]["mechanism"],
            "t2_axes": sorted(w_rep["descriptors"].keys()),
            "t3_axes": sorted(w_rep["margins"].keys()),
        },
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_material_ids=WB2D_01_PUBLIC_MATERIALS,
        public_materials=pub_mats,
        low_fidelity_baseline_source=low_fid_source,
    )


# ---------------------------------------------------------------------------
# TASK 2: `wb2d_02_human_rad_01_adaptive_cooler`
# ---------------------------------------------------------------------------

_WB2D_02_LAMS_VIS: tuple[float, ...] = (0.44, 0.51, 0.58, 0.65, 0.72)
_WB2D_02_LAMS_NIR: tuple[float, ...] = (0.92, 1.38, 2.05)
_WB2D_02_LAMS_SOL: tuple[float, ...] = (0.36,) + _WB2D_02_LAMS_VIS + _WB2D_02_LAMS_NIR
_WB2D_02_LAMS_IR: tuple[float, ...] = (4.2, 8.6, 12.2, 16.8)
# 2-point Gauss-Legendre hemispherical nodes on u = sin^2(theta) in [0, 1]:
# u1 = 0.5 - 1/(2*sqrt(3)) -> theta1 = 27.367805 deg; u2 = 0.5 + 1/(2*sqrt(3)) -> theta2 = 62.632195 deg
_WB2D_02_GL_THETAS: tuple[float, float] = (
    math.degrees(math.asin(math.sqrt(0.5 - 0.5 / math.sqrt(3.0)))),
    math.degrees(math.asin(math.sqrt(0.5 + 0.5 / math.sqrt(3.0)))),
)
_WB2D_02_CORNERS: tuple[tuple[str, float, float], ...] = (
    ("nominal", 0.0, 0.0),
    ("thin_underetch", -0.04, -0.015),
    ("thick_overgrow", 0.04, 0.015),
)


def _wb2d_02_schema() -> dict[str, Any]:
    props: dict[str, Any] = {
        "mat_top": {
            "type": "string",
            "enum": list(WB2D_02_MAT_TOP_CHOICES),
            "description": "High-index dielectric for Layer 1 (top 2D structural-color photonic crystal in air)",
        },
        "mat_sp1": {
            "type": "string",
            "enum": list(WB2D_02_MAT_SP1_CHOICES),
            "description": "Upper spacer dielectric for Layer 2",
        },
        "mat_sp2": {
            "type": "string",
            "enum": list(WB2D_02_MAT_SP2_CHOICES),
            "description": "Lower IR cavity dielectric & W_VO2 host matrix for Layers 3 & 4",
        },
        "topo_mode": {
            "type": "string",
            "enum": list(WB2D_02_TOPO_MODES),
            "description": "Unit-cell topology parity (`layer1_layer3`: patch=material island, mesh=background hole inside material)",
        },
    }
    req = ["mat_top", "mat_sp1", "mat_sp2", "topo_mode"]
    for key, lo, hi, desc in WB2D_02_CONT_SPECS:
        props[key] = {
            "type": "number",
            "minimum": float(lo),
            "maximum": float(hi),
            "description": desc,
        }
        req.append(key)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": req,
        "properties": props,
    }


def _wb2d_02_eval_torch_core(
    mat_top: str,
    mat_sp1: str,
    mat_sp2: str,
    topo_mode: str,
    cont_tensors: list[torch.Tensor],
    *,
    eps_sol_cache: dict[str, np.ndarray],
    eps_ir_cache: dict[str, np.ndarray],
    r_grid: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    target_lab: tuple[float, float, float] | None = None,
    corners: tuple[tuple[str, float, float], ...] = _WB2D_02_CORNERS,
    order_n: int = _RCWA_ORDER,
) -> dict[str, Any]:
    P, h_top, r_top, a1_top, a2_top, h_sp1, h_vo2, r_vo2, a1_vo2, a2_vo2, h_sp2 = cont_tensors
    inv_top = topo_mode.startswith("mesh_")
    inv_vo2 = topo_mode.endswith("_mesh")

    lams_vis = np.array(_WB2D_02_LAMS_VIS, dtype=np.float64)
    lams_nir = np.array(_WB2D_02_LAMS_NIR, dtype=np.float64)
    lams_sol = np.array(_WB2D_02_LAMS_SOL, dtype=np.float64)
    lams_ir = np.array(_WB2D_02_LAMS_IR, dtype=np.float64)
    w_nir = _planck_weights_np(lams_nir, 5772.0)
    w_sol = _planck_weights_np(lams_sol, 5772.0)
    w_ir_c = _planck_weights_np(lams_ir, 288.15)
    w_ir_h = _planck_weights_np(lams_ir, 308.15)

    a_nir_list, r_sol_list, e_ir_c_list, e_ir_h_list = [], [], [], []
    chroma_list, ang_de_list, tgt_de_list = [], [], []
    lab_mid_nom = None
    lab_mid_nom_t: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    fill_top_nom = None
    fill_vo2_nom = None

    for c_name, dh, dcd in corners:
        s_h = 1.0 + dh
        m_top = _build_mask_torch(r_top, a1_top, a2_top, r_grid, c1, c2, cd_shift=dcd, invert=inv_top)
        m_vo2 = _build_mask_torch(r_vo2, a1_vo2, a2_vo2, r_grid, c1, c2, cd_shift=dcd, invert=inv_vo2)
        if c_name == "nominal":
            fill_top_nom = m_top.mean()
            fill_vo2_nom = m_vo2.mean()
        m_top_c = m_top.to(torch.complex128)
        m_vo2_c = m_vo2.to(torch.complex128)

        ht_l, hs1_l, hv_l, hs2_l = h_top * s_h, h_sp1 * s_h, h_vo2 * s_h, h_sp2 * s_h

        r_sol_h_vals = []
        r_vis_c0, r_vis_c35 = [], []
        a_nir_c_vals = []

        for i, lam in enumerate(_WB2D_02_LAMS_SOL):
            et = 1.0 + (complex(eps_sol_cache[mat_top][i]) - 1.0) * m_top_c
            es1 = complex(eps_sol_cache[mat_sp1][i])
            es2 = complex(eps_sol_cache[mat_sp2][i])
            eag = complex(eps_sol_cache["Ag"][i])
            ev_h = es2 + (complex(eps_sol_cache["W_hot"][i]) - es2) * m_vo2_c
            rh, _, _ = _torcwa_reflectance_torch(lam, P, 0.0, 0.0, [(ht_l, et), (hs1_l, es1), (hv_l, ev_h), (hs2_l, es2)], eag, order_n=order_n)
            r_sol_h_vals.append(rh)

            if i >= 1:
                ev_c = es2 + (complex(eps_sol_cache["W_cold"][i]) - es2) * m_vo2_c
                l_c = [(ht_l, et), (hs1_l, es1), (hv_l, ev_c), (hs2_l, es2)]
                rc0, _, _ = _torcwa_reflectance_torch(lam, P, 0.0, 0.0, l_c, eag, order_n=order_n)
                if i <= len(_WB2D_02_LAMS_VIS):
                    rc35, _, _ = _torcwa_reflectance_torch(lam, P, 35.0, 22.5, l_c, eag, order_n=order_n)
                    r_vis_c0.append(rc0)
                    r_vis_c35.append(rc35)
                else:
                    a_nir_c_vals.append(1.0 - rc0)

        e_c_ir_vals, e_h_ir_vals = [], []
        for j, lam in enumerate(_WB2D_02_LAMS_IR):
            et = 1.0 + (complex(eps_ir_cache[mat_top][j]) - 1.0) * m_top_c
            es1 = complex(eps_ir_cache[mat_sp1][j])
            es2 = complex(eps_ir_cache[mat_sp2][j])
            eag = complex(eps_ir_cache["Ag"][j])
            ev_c = es2 + (complex(eps_ir_cache["W_cold"][j]) - es2) * m_vo2_c
            ev_h = es2 + (complex(eps_ir_cache["W_hot"][j]) - es2) * m_vo2_c
            l_c = [(ht_l, et), (hs1_l, es1), (hv_l, ev_c), (hs2_l, es2)]
            l_h = [(ht_l, et), (hs1_l, es1), (hv_l, ev_h), (hs2_l, es2)]
            rc1, _, _ = _torcwa_reflectance_torch(lam, P, _WB2D_02_GL_THETAS[0], 22.5, l_c, eag, order_n=order_n)
            rc2, _, _ = _torcwa_reflectance_torch(lam, P, _WB2D_02_GL_THETAS[1], 22.5, l_c, eag, order_n=order_n)
            rh1, _, _ = _torcwa_reflectance_torch(lam, P, _WB2D_02_GL_THETAS[0], 22.5, l_h, eag, order_n=order_n)
            rh2, _, _ = _torcwa_reflectance_torch(lam, P, _WB2D_02_GL_THETAS[1], 22.5, l_h, eag, order_n=order_n)
            e_c_ir_vals.append(1.0 - 0.5 * (rc1 + rc2))
            e_h_ir_vals.append(1.0 - 0.5 * (rh1 + rh2))

        a_nir_list.append(sum(w_nir[k] * a_nir_c_vals[k] for k in range(len(lams_nir))))
        r_sol_list.append(sum(w_sol[k] * r_sol_h_vals[k] for k in range(len(lams_sol))))
        e_ir_c_list.append(sum(w_ir_c[k] * e_c_ir_vals[k] for k in range(len(lams_ir))))
        e_ir_h_list.append(sum(w_ir_h[k] * e_h_ir_vals[k] for k in range(len(lams_ir))))

        L0, a0, b0 = _cie_lab_torch(lams_vis, r_vis_c0)
        L35, a35, b35 = _cie_lab_torch(lams_vis, r_vis_c35)
        if c_name == "nominal":
            lab_mid_nom_t = (0.5 * (L0 + L35), 0.5 * (a0 + a35), 0.5 * (b0 + b35))
            lab_mid_nom = (
                float(lab_mid_nom_t[0].detach().item()),
                float(lab_mid_nom_t[1].detach().item()),
                float(lab_mid_nom_t[2].detach().item()),
            )
        c0 = torch.sqrt(a0 * a0 + b0 * b0 + 1e-6)
        c35 = torch.sqrt(a35 * a35 + b35 * b35 + 1e-6)
        chroma_list.append(torch.minimum(c0, c35))
        ang_de_list.append(torch.sqrt((L0 - L35) ** 2 + (a0 - a35) ** 2 + (b0 - b35) ** 2 + 1e-6))
        if target_lab is not None:
            Lt, at, bt = target_lab
            d0 = torch.sqrt((L0 - Lt) ** 2 + (a0 - at) ** 2 + (b0 - bt) ** 2 + 1e-6)
            d35 = torch.sqrt((L35 - Lt) ** 2 + (a35 - at) ** 2 + (b35 - bt) ** 2 + 1e-6)
            tgt_de_list.append(torch.maximum(d0, d35))
        elif lab_mid_nom_t is not None:
            Lm, am, bm = lab_mid_nom_t
            d0 = torch.sqrt((L0 - Lm) ** 2 + (a0 - am) ** 2 + (b0 - bm) ** 2 + 1e-6)
            d35 = torch.sqrt((L35 - Lm) ** 2 + (a35 - am) ** 2 + (b35 - bm) ** 2 + 1e-6)
            tgt_de_list.append(torch.maximum(d0, d35))

    total_h_nom = h_top + h_sp1 + h_vo2 + h_sp2
    out: dict[str, Any] = {
        "a_nir": torch.stack(a_nir_list),
        "r_sol": torch.stack(r_sol_list),
        "e_ir_c": torch.stack(e_ir_c_list),
        "e_ir_h": torch.stack(e_ir_h_list),
        "chroma": torch.stack(chroma_list),
        "ang_de": torch.stack(ang_de_list),
        "lab_mid_nom": lab_mid_nom,
        "fill_top": fill_top_nom,
        "fill_vo2": fill_vo2_nom,
        "total_h_nom": total_h_nom,
    }
    if tgt_de_list:
        out["tgt_de"] = torch.stack(tgt_de_list)
    return out


def _adjoint_optimize_wb2d_02(
    *,
    seed: int = 42,
    adjoint_steps: int = 36,
    n_restarts: int = 2,
    candidate_combos: tuple[tuple[str, str, str, str], ...] | None = None,
    incumbent_witness: dict[str, Any] | None = None,
    target_lab: tuple[float, float, float] | None = None,
) -> tuple[dict[str, Any], dict[str, float], tuple[float, float, float]]:
    """Run PyTorch Differentiable Adjoint Optimization through `torcwa` for `wb2d_02`."""
    rng = np.random.default_rng(seed + 202)
    r_grid, c1, c2 = _grid_basis_torch(_GRID_N)
    lams_sol = np.array(_WB2D_02_LAMS_SOL, dtype=np.float64)
    lams_ir = np.array(_WB2D_02_LAMS_IR, dtype=np.float64)
    mats_all = ("TiO2", "ZnS", "Si3N4", "HfO2", "MgF2", "BaF2", "SiO2", "Al2O3", "Ag")
    eps_sol_cache = {m: eval_optical_permittivity(m, lams_sol) for m in mats_all}
    eps_sol_cache["W_cold"] = eval_optical_permittivity("W_VO2", lams_sol, temp_c=15.0)
    eps_sol_cache["W_hot"] = eval_optical_permittivity("W_VO2", lams_sol, temp_c=35.0)
    eps_ir_cache = {m: eval_optical_permittivity(m, lams_ir) for m in mats_all}
    eps_ir_cache["W_cold"] = eval_optical_permittivity("W_VO2", lams_ir, temp_c=15.0)
    eps_ir_cache["W_hot"] = eval_optical_permittivity("W_VO2", lams_ir, temp_c=35.0)

    combos = candidate_combos or (
        ("TiO2", "BaF2", "BaF2", "patch_patch"),
        ("Si3N4", "MgF2", "BaF2", "patch_patch"),
        ("ZnS", "BaF2", "BaF2", "patch_mesh"),
        ("TiO2", "MgF2", "ZnS", "mesh_patch"),
        ("TiO2", "SiO2", "BaF2", "patch_mesh"),
        ("HfO2", "MgF2", "BaF2", "mesh_mesh"),
    )

    def _raw_to_dict(m_top: str, m_sp1: str, m_sp2: str, topo: str, raw: torch.Tensor) -> dict[str, Any]:
        cand: dict[str, Any] = {"mat_top": m_top, "mat_sp1": m_sp1, "mat_sp2": m_sp2, "topo_mode": topo}
        for i, (k, lo, hi, _) in enumerate(WB2D_02_CONT_SPECS):
            val = lo + (hi - lo) * float(torch.sigmoid(raw[i]).item())
            cand[k] = round(min(hi, max(lo, val)), 6)
        return cand

    def _dict_to_raw(cand: dict[str, Any]) -> torch.Tensor:
        arr = []
        for k, lo, hi, _ in WB2D_02_CONT_SPECS:
            v = float(cand[k])
            frac = min(0.995, max(0.005, (v - lo) / (hi - lo)))
            arr.append(math.log(frac / (1.0 - frac)))
        return torch.tensor(arr, dtype=torch.float64)

    def _score_metrics(ev: dict[str, Any]) -> float:
        an = float(ev["a_nir"].min().item())
        rs = float(ev["r_sol"].min().item())
        ec = float(ev["e_ir_c"].max().item())
        eh = float(ev["e_ir_h"].min().item())
        ch = float(ev["chroma"].min().item())
        ade = float(ev["ang_de"].max().item())
        ft = float(ev["fill_top"].item())
        fv = float(ev["fill_vo2"].item())
        th = float(ev["total_h_nom"].item()) * 1.04
        pen = 0.0
        pen += 2.5 * max(0.0, ec - 0.16)
        pen += 3.0 * max(0.0, 15.0 - ch) / 40.0
        pen += 2.2 * max(0.0, ade - 15.0) / 50.0
        if "tgt_de" in ev:
            pen += 2.2 * max(0.0, float(ev["tgt_de"].max().item()) - 14.0) / 50.0
        pen += 2.0 * max(0.0, 0.14 - ft) + 2.0 * max(0.0, ft - 0.86)
        pen += 2.0 * max(0.0, 0.14 - fv) + 2.0 * max(0.0, fv - 0.86)
        pen += 1.0 * max(0.0, th - 3.3)
        return float(0.24 * an + 0.30 * rs + 0.28 * eh + 0.25 * (1.0 - ec) + 0.20 * min(ch, 35.0) / 35.0 - 0.12 * ade / 40.0 - pen)

    best_cand: dict[str, Any] | None = None
    best_util = -1e9
    best_stats: dict[str, float] = {}
    best_lab = target_lab or (60.0, 12.0, 15.0)

    run_queue: list[tuple[str, str, str, str, torch.Tensor]] = []
    if incumbent_witness is not None:
        inc_raw = _dict_to_raw(incumbent_witness)
        run_queue.append(
            (
                str(incumbent_witness["mat_top"]),
                str(incumbent_witness["mat_sp1"]),
                str(incumbent_witness["mat_sp2"]),
                str(incumbent_witness["topo_mode"]),
                inc_raw,
            )
        )
        with torch.no_grad():
            inc_cont = [torch.tensor(float(incumbent_witness[k]), dtype=torch.float64) for k, _, _, _ in WB2D_02_CONT_SPECS]
            inc_ev = _wb2d_02_eval_torch_core(
                str(incumbent_witness["mat_top"]),
                str(incumbent_witness["mat_sp1"]),
                str(incumbent_witness["mat_sp2"]),
                str(incumbent_witness["topo_mode"]),
                inc_cont,
                eps_sol_cache=eps_sol_cache,
                eps_ir_cache=eps_ir_cache,
                r_grid=r_grid,
                c1=c1,
                c2=c2,
                target_lab=target_lab,
                corners=_WB2D_02_CORNERS,
                order_n=_RCWA_ORDER,
            )
            best_util = _score_metrics(inc_ev)
            best_cand = dict(incumbent_witness)
            if target_lab is None and inc_ev["lab_mid_nom"] is not None:
                best_lab = tuple(round(float(x), 2) for x in inc_ev["lab_mid_nom"])
            best_stats = {
                "a_nir": float(inc_ev["a_nir"].min().item()),
                "r_sol": float(inc_ev["r_sol"].min().item()),
                "e_ir_c": float(inc_ev["e_ir_c"].max().item()),
                "e_ir_h": float(inc_ev["e_ir_h"].min().item()),
                "chroma": float(inc_ev["chroma"].min().item()),
                "ang_de": float(inc_ev["ang_de"].max().item()),
                "fill_top": float(inc_ev["fill_top"].item()),
                "fill_vo2": float(inc_ev["fill_vo2"].item()),
                "total_h_max": float(inc_ev["total_h_nom"].item()) * 1.04,
            }
    for m_top, m_sp1, m_sp2, topo in combos:
        for r_idx in range(max(1, int(n_restarts))):
            init = (
                torch.zeros(len(WB2D_02_CONT_SPECS), dtype=torch.float64)
                if r_idx == 0
                else torch.tensor(rng.normal(0.0, 0.75, size=len(WB2D_02_CONT_SPECS)), dtype=torch.float64)
            )
            run_queue.append((m_top, m_sp1, m_sp2, topo, init))

    screen_steps = max(4, (adjoint_steps * 2) // 3)
    polish_steps = max(2, adjoint_steps - screen_steps)
    shortlist: list[tuple[float, str, str, str, str, torch.Tensor]] = []

    for m_top, m_sp1, m_sp2, topo, init_raw in run_queue:
        p_raw = init_raw.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([p_raw], lr=0.22)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, screen_steps), eta_min=0.04)
        best_local_u = -1e9
        best_local_raw = p_raw.detach().clone()
        for _step in range(screen_steps):
            opt.zero_grad()
            cont_t = [
                lo + (hi - lo) * torch.sigmoid(p_raw[i])
                for i, (_, lo, hi, _) in enumerate(WB2D_02_CONT_SPECS)
            ]
            ev = _wb2d_02_eval_torch_core(
                m_top,
                m_sp1,
                m_sp2,
                topo,
                cont_t,
                eps_sol_cache=eps_sol_cache,
                eps_ir_cache=eps_ir_cache,
                r_grid=r_grid,
                c1=c1,
                c2=c2,
                target_lab=target_lab,
                corners=(_WB2D_02_CORNERS[0],),
                order_n=_RCWA_ORDER,
            )
            an, rs, ec, eh = ev["a_nir"][0], ev["r_sol"][0], ev["e_ir_c"][0], ev["e_ir_h"][0]
            ch, ade = ev["chroma"][0], ev["ang_de"][0]
            ft, fv, th = ev["fill_top"], ev["fill_vo2"], ev["total_h_nom"] * 1.04
            m_items = [
                an - 0.48,
                rs - 0.48,
                0.15 - ec,
                eh - 0.82,
                (ch - 18.0) / 35.0,
                (14.0 - ade) / 70.0,
                ft - 0.16,
                0.84 - ft,
                fv - 0.16,
                0.84 - fv,
                (3.1 - th) / 3.1,
            ]
            if "tgt_de" in ev:
                m_items.append((13.0 - ev["tgt_de"][0]) / 70.0)
            m_vec = torch.stack(m_items)
            loss = torch.logsumexp(-14.0 * m_vec, dim=0) / 14.0 - 0.30 * (
                an + 1.3 * rs + 1.2 * eh - 1.2 * ec + 0.65 * torch.tanh(ch / 22.0) - 0.35 * (ade / 35.0)
            )
            u_val = _score_metrics(ev)
            if u_val > best_local_u:
                best_local_u = u_val
                best_local_raw = p_raw.detach().clone()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_raw], 4.0)
            opt.step()
            sched.step()
        shortlist.append((best_local_u, m_top, m_sp1, m_sp2, topo, best_local_raw))

    shortlist.sort(key=lambda x: x[0], reverse=True)
    top_k = shortlist[: min(3, len(shortlist))]

    for _, m_top, m_sp1, m_sp2, topo, start_raw in top_k:
        p_raw = start_raw.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([p_raw], lr=0.09)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, polish_steps), eta_min=0.02)
        for _step in range(polish_steps):
            opt.zero_grad()
            cont_t = [
                lo + (hi - lo) * torch.sigmoid(p_raw[i])
                for i, (_, lo, hi, _) in enumerate(WB2D_02_CONT_SPECS)
            ]
            ev = _wb2d_02_eval_torch_core(
                m_top,
                m_sp1,
                m_sp2,
                topo,
                cont_t,
                eps_sol_cache=eps_sol_cache,
                eps_ir_cache=eps_ir_cache,
                r_grid=r_grid,
                c1=c1,
                c2=c2,
                target_lab=target_lab,
                corners=_WB2D_02_CORNERS,
                order_n=_RCWA_ORDER,
            )
            an_wc = -torch.logsumexp(-24.0 * ev["a_nir"], dim=0) / 24.0
            rs_wc = -torch.logsumexp(-24.0 * ev["r_sol"], dim=0) / 24.0
            ec_wc = torch.logsumexp(24.0 * ev["e_ir_c"], dim=0) / 24.0
            eh_wc = -torch.logsumexp(-24.0 * ev["e_ir_h"], dim=0) / 24.0
            ch_wc = -torch.logsumexp(-1.5 * ev["chroma"], dim=0) / 1.5
            ade_wc = torch.logsumexp(1.5 * ev["ang_de"], dim=0) / 1.5
            ft, fv, th = ev["fill_top"], ev["fill_vo2"], ev["total_h_nom"] * 1.04
            m_items = [
                an_wc - 0.48,
                rs_wc - 0.48,
                0.15 - ec_wc,
                eh_wc - 0.82,
                (ch_wc - 18.0) / 35.0,
                (14.0 - ade_wc) / 70.0,
                ft - 0.16,
                0.84 - ft,
                fv - 0.16,
                0.84 - fv,
                (3.1 - th) / 3.1,
            ]
            if "tgt_de" in ev:
                tde_wc = torch.logsumexp(1.5 * ev["tgt_de"], dim=0) / 1.5
                m_items.append((13.0 - tde_wc) / 70.0)
            m_vec = torch.stack(m_items)
            loss = torch.logsumexp(-14.0 * m_vec, dim=0) / 14.0 - 0.30 * (
                an_wc + 1.3 * rs_wc + 1.2 * eh_wc - 1.2 * ec_wc + 0.65 * torch.tanh(ch_wc / 22.0) - 0.35 * (ade_wc / 35.0)
            )
            u_val = _score_metrics(ev)
            if u_val > best_util:
                best_util = u_val
                best_cand = _raw_to_dict(m_top, m_sp1, m_sp2, topo, p_raw.detach())
                if target_lab is None and ev["lab_mid_nom"] is not None:
                    best_lab = tuple(round(float(x), 2) for x in ev["lab_mid_nom"])
                best_stats = {
                    "a_nir": float(ev["a_nir"].min().item()),
                    "r_sol": float(ev["r_sol"].min().item()),
                    "e_ir_c": float(ev["e_ir_c"].max().item()),
                    "e_ir_h": float(ev["e_ir_h"].min().item()),
                    "chroma": float(ev["chroma"].min().item()),
                    "ang_de": float(ev["ang_de"].max().item()),
                    "fill_top": float(ev["fill_top"].item()),
                    "fill_vo2": float(ev["fill_vo2"].item()),
                    "total_h_max": float(ev["total_h_nom"].item()) * 1.04,
                }
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_raw], 3.0)
            opt.step()
            sched.step()

    assert best_cand is not None
    return best_cand, best_stats, best_lab


_WB2D_02_VERIFY_TEMPLATE = '''"""Standalone 2D Full-Wave `torcwa` Verifier: 25 C Adaptive Colored Solar-Heating & Radiative-Cooling Metasurface."""
from __future__ import annotations

import math
import numpy as np
import torch
import torcwa

CONFIG = __CONFIG_JSON__

__PUBLIC_MATERIALS_LITERAL__

MAT_TOP_CHOICES = ("TiO2", "ZnS", "Si3N4", "HfO2")
MAT_SP1_CHOICES = ("MgF2", "BaF2", "SiO2", "Al2O3")
MAT_SP2_CHOICES = ("BaF2", "ZnS", "MgF2", "SiO2")
TOPO_MODES = ("patch_patch", "patch_mesh", "mesh_patch", "mesh_mesh")
CONT_BOUNDS = {
    "period_um": (0.42, 1.15),
    "h_top_um": (0.05, 0.48),
    "r_top": (0.15, 0.45),
    "a1_top": (-0.85, 0.85),
    "a2_top": (-0.85, 0.85),
    "h_sp1_um": (0.03, 0.55),
    "h_vo2_um": (0.025, 0.28),
    "r_vo2": (0.15, 0.46),
    "a1_vo2": (-0.85, 0.85),
    "a2_vo2": (-0.85, 0.85),
    "h_sp2_um": (0.40, 2.30),
}
ALL_KEYS = ("mat_top", "mat_sp1", "mat_sp2", "topo_mode") + tuple(CONT_BOUNDS.keys())

LAMS_VIS = np.array([0.44, 0.51, 0.58, 0.65, 0.72], dtype=np.float64)
LAMS_NIR = np.array([0.92, 1.38, 2.05], dtype=np.float64)
LAMS_SOL = np.array([0.36, 0.44, 0.51, 0.58, 0.65, 0.72, 0.92, 1.38, 2.05], dtype=np.float64)
LAMS_IR = np.array([4.2, 8.6, 12.2, 16.8], dtype=np.float64)
GL_THETAS = (
    math.degrees(math.asin(math.sqrt(0.5 - 0.5 / math.sqrt(3.0)))),
    math.degrees(math.asin(math.sqrt(0.5 + 0.5 / math.sqrt(3.0)))),
)
CORNERS = (
    ("nominal", 0.0, 0.0),
    ("thin_underetch", -0.04, -0.015),
    ("thick_overgrow", 0.04, 0.015),
)
GRID_N = 48
SIGMOID_BETA = 18.0
RCWA_ORDER = 2
PLANCK_C2 = 14387.768775039337


def _spectral_weights(lams, temp_k):
    arr = np.asarray(lams, dtype=np.float64)
    p = (arr ** -5.0) / np.expm1(PLANCK_C2 / (arr * float(temp_k)))
    return p / np.sum(p)


W_NIR = _spectral_weights(LAMS_NIR, 5772.0)
W_SOL = _spectral_weights(LAMS_SOL, 5772.0)
W_IR_COLD = _spectral_weights(LAMS_IR, 288.15)
W_IR_HOT = _spectral_weights(LAMS_IR, 308.15)


def _init_cie_weights(lams_vis):
    lam_nm = lams_vis * 1000.0

    def _lobe(a, b, c, d):
        m = np.where(lam_nm < b, c, d)
        return a * np.exp(-0.5 * ((lam_nm - b) * m) ** 2)

    xb = _lobe(0.362, 442.0, 0.0624, 0.0374) + _lobe(1.056, 599.8, 0.0264, 0.0323) + _lobe(-0.065, 501.1, 0.049, 0.0382)
    yb = _lobe(0.821, 568.8, 0.0213, 0.0247) + _lobe(0.286, 530.9, 0.0613, 0.0322)
    zb = _lobe(1.217, 437.0, 0.0845, 0.0278) + _lobe(0.681, 459.0, 0.0385, 0.0725)
    h = np.ones(len(lam_nm), dtype=np.float64)
    h[0] = 0.5
    h[-1] = 0.5
    return (h * xb) / np.sum(h * xb), (h * yb) / np.sum(h * yb), (h * zb) / np.sum(h * zb)


CIE_WX, CIE_WY, CIE_WZ = _init_cie_weights(LAMS_VIS)

_U_AXIS = np.linspace(0.0, 1.0, GRID_N + 1, dtype=np.float64)[:-1] + 0.5 / GRID_N
_UX, _UY = np.meshgrid(_U_AXIS, _U_AXIS, indexing="ij")
_DX, _DY = _UX - 0.5, _UY - 0.5
_R_GRID = np.sqrt(_DX * _DX + _DY * _DY + 1e-8)
_C1_GRID = np.cos(2.0 * math.pi * _DX) + np.cos(2.0 * math.pi * _DY)
_C2_GRID = np.cos(2.0 * math.pi * _DX) * np.cos(2.0 * math.pi * _DY)


def _cielab_from_r(r_spec):
    r_arr = np.asarray(r_spec, dtype=np.float64)
    xr = max(1e-6, min(1.0, float(np.sum(r_arr * CIE_WX))))
    yr = max(1e-6, min(1.0, float(np.sum(r_arr * CIE_WY))))
    zr = max(1e-6, min(1.0, float(np.sum(r_arr * CIE_WZ))))
    delta = 6.0 / 29.0
    d3 = delta ** 3

    def _f(t):
        return (t ** (1.0 / 3.0)) if t > d3 else (t / (3.0 * delta * delta) + 4.0 / 29.0)

    fx, fy, fz = _f(xr), _f(yr), _f(zr)
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def _drude_lorentz_eps(block, lam_arr):
    e_ev = 1.239841984 / np.maximum(lam_arr, 1e-6)
    eps = np.full_like(lam_arr, complex(float(block.get("eps_inf", 1.0)), 0.0), dtype=np.complex128)
    wp, gam = float(block.get("wp_ev", 0.0)), float(block.get("gamma_ev", 0.1))
    if wp > 0.0:
        eps = eps - (wp * wp) / (e_ev * e_ev + 1j * gam * e_ev)
    for osc in block.get("lorentz_oscillators", ()):
        f_j, w0, g_j = float(osc["f"]), float(osc["w0_ev"]), float(osc["g_ev"])
        eps = eps + (f_j * w0 * w0) / (w0 * w0 - e_ev * e_ev - 1j * g_j * e_ev)
    for ir in block.get("ir_oscillators", ()):
        s_ir, l0, g0 = float(ir["s"]), float(ir["lam_um"]), float(ir["gamma_um"])
        w, w0, gam_ir = 1.0 / np.maximum(lam_arr, 1e-6), 1.0 / l0, g0 / (l0 * l0)
        eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam_ir * w)
    return eps


def _material_eps(mat_id, lam_arr, temp_c=25.0):
    props = PUBLIC_MATERIALS[mat_id]["properties"]
    model = props["model"]
    if model == "drude_lorentz_metal":
        return _drude_lorentz_eps(props, lam_arr)
    if model == "sellmeier_phonon_dielectric":
        lam2 = lam_arr * lam_arr
        n_sq = float(props["eps_inf"]) + float(props["uv_s"]) / np.maximum(lam2 - float(props["uv_lam_um"]) ** 2, 0.025)
        eps = (n_sq + 1j * float(props.get("k_bg", 1.0e-4))).astype(np.complex128)
        for ir in props.get("ir_oscillators", ()):
            s_ir, l0, g0 = float(ir["s"]), float(ir["lam_um"]), float(ir["gamma_um"])
            w, w0, gam_ir = 1.0 / np.maximum(lam_arr, 1e-6), 1.0 / l0, g0 / (l0 * l0)
            eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam_ir * w)
        return eps
    tc, wc = float(props["transition_temp_c"]), max(float(props["transition_width_c"]), 0.25)
    f_m = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, -(float(temp_c) - tc) / wc))))
    ec = _drude_lorentz_eps(props["cold_state"], lam_arr)
    eh = _drude_lorentz_eps(props["hot_state"], lam_arr)
    if f_m <= 1e-6:
        return ec
    if f_m >= 1.0 - 1e-6:
        return eh
    b = (2.0 - 3.0 * f_m) * ec + (3.0 * f_m - 1.0) * eh
    disc = np.sqrt(b * b + 8.0 * ec * eh)
    c1, c2 = 0.25 * (b + disc), 0.25 * (b - disc)
    both_real = (np.abs(np.imag(c1)) < 1e-12) & (np.abs(np.imag(c2)) < 1e-12)
    lin = (1.0 - f_m) * ec + f_m * eh
    return np.where(both_real, np.where(np.abs(c1 - lin) <= np.abs(c2 - lin), c1, c2), np.where(np.imag(c1) >= np.imag(c2), c1, c2))


def _levelset_mask(r0, a1, a2, cd_shift=0.0, invert=False):
    phi = (float(r0) + float(cd_shift) - _R_GRID) + 0.09 * float(a1) * _C1_GRID + 0.09 * float(a2) * _C2_GRID
    if invert:
        phi = -phi
    return 1.0 / (1.0 + np.exp(-np.clip(SIGMOID_BETA * phi, -40.0, 40.0)))


def _rcwa_unpol_r(lam_um, period_um, theta_deg, azi_deg, layers, eps_sub, order_n=RCWA_ORDER):
    th_r, az_r = math.radians(theta_deg), math.radians(azi_deg)
    kx0, ky0 = math.sin(th_r) * math.cos(az_r), math.sin(th_r) * math.sin(az_r)
    g = lam_um / period_um
    min_gap = 1e9
    for ox in range(-order_n, order_n + 1):
        for oy in range(-order_n, order_n + 1):
            gap = abs(1.0 - (kx0 + ox * g) ** 2 - (ky0 + oy * g) ** 2)
            if gap < min_gap:
                min_gap = gap
    freq = period_um / lam_um
    if min_gap < 1e-6:
        freq = freq * (1.0 + 1e-6)
        g = lam_um / (period_um * (1.0 + 1e-6))
    prop = [
        [ox, oy]
        for ox in range(-order_n, order_n + 1)
        for oy in range(-order_n, order_n + 1)
        if (kx0 + ox * g) ** 2 + (ky0 + oy * g) ** 2 < 1.0 - 1e-4
    ] or [[0, 0]]
    sim = torcwa.rcwa(freq=freq, order=[order_n, order_n], L=[1.0, 1.0], dtype=torch.complex128)
    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=eps_sub)
    sim.set_incident_angle(inc_ang=th_r, azi_ang=az_r)
    for thick_um, eps_l in layers:
        sim.add_layer(thickness=float(thick_um) / period_um, eps=eps_l)
    sim.solve_global_smatrix()
    if abs(theta_deg) < 1e-6:
        # Exact Maxwell normal-incidence Poynting power flux over all propagating diffraction orders
        # (`power_norm=False` + exact Ez = -(kx*Ex + ky*Ey)/kz, preserving conical order orthogonality).
        ex_x = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="xx", power_norm=False)
        ey_x = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="yx", power_norm=False)
        ex_y = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="xy", power_norm=False)
        ey_y = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="yy", power_norm=False)
        kx_t = torch.tensor([o[0] * g for o in prop], dtype=torch.float64)
        ky_t = torch.tensor([o[1] * g for o in prop], dtype=torch.float64)
        kz_t = torch.sqrt(torch.clamp(1.0 - kx_t * kx_t - ky_t * ky_t, min=1e-12))
        ez_x = -(kx_t * ex_x + ky_t * ey_x) / kz_t
        ez_y = -(kx_t * ex_y + ky_t * ey_y) / kz_t
        r_x = (kz_t * (ex_x.abs() ** 2 + ey_x.abs() ** 2 + ez_x.abs() ** 2)).sum()
        r_y = (kz_t * (ex_y.abs() ** 2 + ey_y.abs() ** 2 + ez_y.abs() ** 2)).sum()
        return float(0.5 * (r_x + r_y).item())
    r_ss = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="ss")
    r_ps = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="ps")
    r_pp = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="pp")
    r_sp = sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="sp")
    return float(0.5 * ((r_ss.abs() ** 2 + r_ps.abs() ** 2).sum() + (r_pp.abs() ** 2 + r_sp.abs() ** 2).sum()).item())


def _planar_normal_r(lam_arr, eps_layers, d_um_list, eps_sub):
    n_w = len(lam_arr)
    n_list = [np.ones(n_w, dtype=np.complex128)] + [np.where(np.imag(np.sqrt(ep)) < 0, -np.sqrt(ep), np.sqrt(ep)) for ep in eps_layers]
    ns = np.sqrt(eps_sub)
    n_list.append(np.where(np.imag(ns) < 0, -ns, ns))
    s11, s12, s21, s22 = np.zeros(n_w, dtype=np.complex128), np.ones(n_w, dtype=np.complex128), np.ones(n_w, dtype=np.complex128), np.zeros(n_w, dtype=np.complex128)
    for i in range(len(n_list) - 1):
        na, nb = n_list[i], n_list[i + 1]
        r_ab, t_ab, t_ba = (na - nb) / (na + nb), 2.0 * na / (na + nb), 2.0 * nb / (na + nb)
        denom = 1.0 - s22 * r_ab
        s11, s12, s21, s22 = s11 + (s12 * r_ab * s21) / denom, (s12 * t_ba) / denom, (t_ab * s21) / denom, -r_ab + (t_ab * s22 * t_ba) / denom
        if i < len(d_um_list):
            phi = np.exp(1j * (2.0 * math.pi * float(d_um_list[i]) / lam_arr) * n_list[i + 1])
            s12, s21, s22 = s12 * phi, s21 * phi, s22 * phi * phi
    return np.clip(np.real(np.abs(s11) ** 2), 0.0, 1.0)


def _score_and_margins(a_nir_wc, r_sol_wc, e_ir_c_wc, e_ir_h_wc, chroma_wc, de_tgt_wc, de_ang_wc, f_top, f_vo2, total_h_max):
    t = CONFIG["thresholds"]
    margins = {
        "cold_nir_absorptance": float(a_nir_wc - t["cold_nir_absorptance_min"]),
        "hot_solar_reflectance": float(r_sol_wc - t["hot_solar_reflectance_min"]),
        "cold_ir_emissivity": float(t["cold_ir_emissivity_max"] - e_ir_c_wc),
        "hot_ir_emissivity": float(e_ir_h_wc - t["hot_ir_emissivity_min"]),
        "cold_color_chroma": float((chroma_wc - t["cold_color_chroma_min"]) / 40.0),
        "cold_color_target_delta_e": float((t["cold_color_delta_e_max"] - de_tgt_wc) / 100.0),
        "cold_color_angle_shift": float((t["cold_color_angle_shift_max"] - de_ang_wc) / 100.0),
        "fill_manufacturability": float(min(f_top - 0.12, 0.88 - f_top, f_vo2 - 0.12, 0.88 - f_vo2)),
        "total_thickness_cap": float((t["max_total_thickness_um"] - total_h_max) / t["max_total_thickness_um"]),
    }
    score = float(
        0.22 * a_nir_wc
        + 0.26 * r_sol_wc
        + 0.26 * e_ir_h_wc
        + 0.24 * (1.0 - e_ir_c_wc)
        + 0.06 * min(chroma_wc, 40.0) / 40.0
        - 0.05 * (de_tgt_wc + de_ang_wc) / 100.0
        - 0.03 * (total_h_max / t["max_total_thickness_um"])
    )
    return score, margins


def _low_fid_1d_emt(cand):
    inv_top = cand["topo_mode"].startswith("mesh_")
    inv_vo2 = cand["topo_mode"].endswith("_mesh")
    f_top = float(np.mean(_levelset_mask(cand["r_top"], cand["a1_top"], cand["a2_top"], 0.0, inv_top)))
    f_vo2 = float(np.mean(_levelset_mask(cand["r_vo2"], cand["a1_vo2"], cand["a2_vo2"], 0.0, inv_vo2)))
    d_list = [cand["h_top_um"], cand["h_sp1_um"], cand["h_vo2_um"], cand["h_sp2_um"]]

    def _run_band(lams, temp_c):
        et = 1.0 + f_top * (_material_eps(cand["mat_top"], lams) - 1.0)
        es1 = _material_eps(cand["mat_sp1"], lams)
        es2 = _material_eps(cand["mat_sp2"], lams)
        ev = es2 + f_vo2 * (_material_eps("W_VO2", lams, temp_c=temp_c) - es2)
        eag = _material_eps("Ag", lams)
        return _planar_normal_r(lams, [et, es1, ev, es2], d_list, eag)

    r_sol_h = _run_band(LAMS_SOL, 35.0)
    r_vis_c = _run_band(LAMS_VIS, 15.0)
    r_nir_c = _run_band(LAMS_NIR, 15.0)
    e_ir_c = 1.0 - _run_band(LAMS_IR, 15.0)
    e_ir_h = 1.0 - _run_band(LAMS_IR, 35.0)

    a_nir = float(np.sum(W_NIR * (1.0 - r_nir_c)))
    r_sol = float(np.sum(W_SOL * r_sol_h))
    ec_ir = float(np.sum(W_IR_COLD * e_ir_c))
    eh_ir = float(np.sum(W_IR_HOT * e_ir_h))
    L0, a0, b0 = _cielab_from_r(r_vis_c)
    Lt, at, bt = CONFIG["target_lab"]
    ch = math.hypot(a0, b0)
    de_tgt = math.sqrt((L0 - Lt) ** 2 + (a0 - at) ** 2 + (b0 - bt) ** 2)
    de_ang = 0.0
    score, margins = _score_and_margins(a_nir, r_sol, ec_ir, eh_ir, ch, de_tgt, de_ang, f_top, f_vo2, sum(d_list))
    return {"passed": bool(min(margins.values()) >= 0.0), "primary_score": score}


def _invalid_response(reason):
    return {
        "passed": False,
        "primary_score": 0.0,
        "min_margin": -1.0,
        "margins": {},
        "metrics": {},
        "descriptors": {},
        "fidelity_diagnostics": {
            "mechanism": "1d_normal_emt_nominal_vs_2d_fullwave_torcwa_tarc_rcwa",
            "low_fid_score": 0.0,
            "high_fid_score": 0.0,
            "rel_discrepancy": 0.0,
            "low_fid_would_pass": False,
            "high_fid_passed": False,
        },
        "reasons": [str(reason)],
    }


def self_test():
    """Verify optical passivity, W_VO2 25 C Bruggeman switch, 2D lossless R+T=1, reciprocity, and 1D limit."""
    with torch.no_grad():
        probe_lams = np.linspace(0.36, 18.0, 24)
        for mid in PUBLIC_MATERIALS:
            if mid == "W_VO2":
                ec = _material_eps(mid, probe_lams, temp_c=15.0)
                eh = _material_eps(mid, probe_lams, temp_c=35.0)
                assert np.all(np.imag(ec) >= -1e-12) and np.all(np.imag(eh) >= -1e-12)
                assert np.real(ec[-1]) > 0.0 and np.real(eh[-1]) < 0.0
            else:
                em = _material_eps(mid, probe_lams)
                assert np.all(np.imag(em) >= -1e-12)

        # Unit white reflector gives L* = 100, a* = 0, b* = 0
        Lw, aw, bw = _cielab_from_r(np.ones(len(LAMS_VIS)))
        white_err = max(abs(Lw - 100.0), abs(aw), abs(bw))

        # Lossless 2D periodic dielectric slab: BOTH oblique ps AND normal-incidence conical Maxwell Poynting R + T == 1
        m = _levelset_mask(0.28, 0.15, -0.20)
        eps_ll = torch.tensor(1.4 + (5.2 - 1.4) * m, dtype=torch.complex128)
        lam_t, p_t = 0.51, 1.05
        sim = torcwa.rcwa(freq=p_t / lam_t, order=[RCWA_ORDER, RCWA_ORDER], L=[1.0, 1.0], dtype=torch.complex128)
        sim.add_input_layer(eps=1.0)
        sim.add_output_layer(eps=1.0)
        th_r, az_r = math.radians(26.0), math.radians(19.0)
        sim.set_incident_angle(inc_ang=th_r, azi_ang=az_r)
        sim.add_layer(thickness=0.35 / p_t, eps=eps_ll)
        sim.solve_global_smatrix()
        kx0, ky0 = math.sin(th_r) * math.cos(az_r), math.sin(th_r) * math.sin(az_r)
        g = lam_t / p_t
        prop = [[ox, oy] for ox in range(-RCWA_ORDER, RCWA_ORDER + 1) for oy in range(-RCWA_ORDER, RCWA_ORDER + 1) if (kx0 + ox * g) ** 2 + (ky0 + oy * g) ** 2 < 1.0 - 1e-4]
        r_p = float((sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="pp").abs() ** 2 + sim.S_parameters(orders=prop, direction="forward", port="reflection", polarization="sp").abs() ** 2).sum().item())
        t_p = float((sim.S_parameters(orders=prop, direction="forward", port="transmission", polarization="pp").abs() ** 2 + sim.S_parameters(orders=prop, direction="forward", port="transmission", polarization="sp").abs() ** 2).sum().item())
        energy_err = abs(r_p + t_p - 1.0)
        recip_err = float(torch.abs(sim.S_parameters(orders=[[0, 0]], direction="forward", port="transmission", polarization="pp") - sim.S_parameters(orders=[[0, 0]], direction="backward", port="transmission", polarization="pp")).item())

        # Normal-incidence multi-order conical diffraction energy conservation (catches non-orthogonal xy power_norm errors)
        sim0 = torcwa.rcwa(freq=p_t / lam_t, order=[RCWA_ORDER, RCWA_ORDER], L=[1.0, 1.0], dtype=torch.complex128)
        sim0.add_input_layer(eps=1.0)
        sim0.add_output_layer(eps=1.0)
        sim0.set_incident_angle(inc_ang=0.0, azi_ang=0.0)
        sim0.add_layer(thickness=0.35 / p_t, eps=eps_ll)
        sim0.solve_global_smatrix()
        prop0 = [[ox, oy] for ox in range(-RCWA_ORDER, RCWA_ORDER + 1) for oy in range(-RCWA_ORDER, RCWA_ORDER + 1) if (ox * g) ** 2 + (oy * g) ** 2 < 1.0 - 1e-4]
        kx0_t = torch.tensor([o[0] * g for o in prop0], dtype=torch.float64)
        ky0_t = torch.tensor([o[1] * g for o in prop0], dtype=torch.float64)
        kz0_t = torch.sqrt(torch.clamp(1.0 - kx0_t * kx0_t - ky0_t * ky0_t, min=1e-12))
        rx_ex = sim0.S_parameters(orders=prop0, direction="forward", port="reflection", polarization="xx", power_norm=False)
        rx_ey = sim0.S_parameters(orders=prop0, direction="forward", port="reflection", polarization="yx", power_norm=False)
        rx_ez = -(kx0_t * rx_ex + ky0_t * rx_ey) / kz0_t
        tx_ex = sim0.S_parameters(orders=prop0, direction="forward", port="transmission", polarization="xx", power_norm=False)
        tx_ey = sim0.S_parameters(orders=prop0, direction="forward", port="transmission", polarization="yx", power_norm=False)
        tx_ez = -(kx0_t * tx_ex + ky0_t * tx_ey) / kz0_t
        r_n0 = float((kz0_t * (rx_ex.abs() ** 2 + rx_ey.abs() ** 2 + rx_ez.abs() ** 2)).sum().item())
        t_n0 = float((kz0_t * (tx_ex.abs() ** 2 + tx_ey.abs() ** 2 + tx_ez.abs() ** 2)).sum().item())
        normal_energy_err = abs(r_n0 + t_n0 - 1.0)

        # Planar homogeneous normal-incidence match against 1D Redheffer TMM
        e_tio2 = _material_eps("TiO2", np.array([0.55]))[0]
        e_ag = _material_eps("Ag", np.array([0.55]))[0]
        r_2d = _rcwa_unpol_r(0.55, 1.0, 0.0, 0.0, [(0.18, complex(e_tio2))], complex(e_ag), order_n=0)
        r_1d = float(_planar_normal_r(np.array([0.55]), [np.array([e_tio2])], [0.18], np.array([e_ag]))[0])
        planar_err = abs(r_2d - r_1d)

    ok = bool(white_err < 1e-9 and energy_err < 1e-8 and normal_energy_err < 1e-8 and recip_err < 1e-8 and planar_err < 1e-6)
    return {
        "passed": ok,
        "cie_white_err": white_err,
        "lossless_2d_energy_err": energy_err,
        "lossless_2d_normal_energy_err": normal_energy_err,
        "lorentz_reciprocity_err": recip_err,
        "planar_limit_err": planar_err,
    }


def verify(candidate):
    """Exact 2D full-wave `torcwa` RCWA evaluation of 25 C adaptive colored solar-heating & radiative-cooling coating."""
    if not isinstance(candidate, dict):
        return _invalid_response("invalid_candidate: expected JSON object")
    missing = [k for k in ALL_KEYS if k not in candidate]
    extra = [k for k in candidate.keys() if k not in ALL_KEYS]
    if missing or extra:
        return _invalid_response(f"invalid_candidate: missing={missing}, extra={extra}")

    m_top, m_sp1, m_sp2, topo = candidate["mat_top"], candidate["mat_sp1"], candidate["mat_sp2"], candidate["topo_mode"]
    if not isinstance(m_top, str) or m_top not in MAT_TOP_CHOICES:
        return _invalid_response("invalid_candidate: mat_top out of enum")
    if not isinstance(m_sp1, str) or m_sp1 not in MAT_SP1_CHOICES:
        return _invalid_response("invalid_candidate: mat_sp1 out of enum")
    if not isinstance(m_sp2, str) or m_sp2 not in MAT_SP2_CHOICES:
        return _invalid_response("invalid_candidate: mat_sp2 out of enum")
    if not isinstance(topo, str) or topo not in TOPO_MODES:
        return _invalid_response("invalid_candidate: topo_mode out of enum")

    cand = {"mat_top": m_top, "mat_sp1": m_sp1, "mat_sp2": m_sp2, "topo_mode": topo}
    for key, (lo, hi) in CONT_BOUNDS.items():
        val = candidate[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return _invalid_response(f"invalid_candidate: {key} must be finite number")
        try:
            fv = float(val)
        except (OverflowError, TypeError, ValueError):
            return _invalid_response(f"invalid_candidate: {key} overflows finite float")
        if not math.isfinite(fv) or fv < lo or fv > hi:
            return _invalid_response(f"invalid_candidate: {key}={fv} outside [{lo}, {hi}]")
        cand[key] = fv

    inv_top = topo.startswith("mesh_")
    inv_vo2 = topo.endswith("_mesh")

    e_sol_top = _material_eps(m_top, LAMS_SOL)
    e_sol_sp1 = _material_eps(m_sp1, LAMS_SOL)
    e_sol_sp2 = _material_eps(m_sp2, LAMS_SOL)
    e_sol_ag = _material_eps("Ag", LAMS_SOL)
    e_sol_wc = _material_eps("W_VO2", LAMS_SOL, temp_c=15.0)
    e_sol_wh = _material_eps("W_VO2", LAMS_SOL, temp_c=35.0)

    e_ir_top = _material_eps(m_top, LAMS_IR)
    e_ir_sp1 = _material_eps(m_sp1, LAMS_IR)
    e_ir_sp2 = _material_eps(m_sp2, LAMS_IR)
    e_ir_ag = _material_eps("Ag", LAMS_IR)
    e_ir_wc = _material_eps("W_VO2", LAMS_IR, temp_c=15.0)
    e_ir_wh = _material_eps("W_VO2", LAMS_IR, temp_c=35.0)

    Lt, at, bt = CONFIG["target_lab"]
    an_list, rs_list, ec_list, eh_list = [], [], [], []
    ch_list, det_list, dea_list = [], [], []
    lab0_nom = [0.0, 0.0, 0.0]
    fill_top_nom = 0.5
    fill_vo2_nom = 0.5

    with torch.no_grad():
        for c_name, dh, dcd in CORNERS:
            s_h = 1.0 + dh
            m_t = _levelset_mask(cand["r_top"], cand["a1_top"], cand["a2_top"], cd_shift=dcd, invert=inv_top)
            m_v = _levelset_mask(cand["r_vo2"], cand["a1_vo2"], cand["a2_vo2"], cd_shift=dcd, invert=inv_vo2)
            if c_name == "nominal":
                fill_top_nom = float(np.mean(m_t))
                fill_vo2_nom = float(np.mean(m_v))
            mt_t = torch.tensor(m_t, dtype=torch.complex128)
            mv_t = torch.tensor(m_v, dtype=torch.complex128)
            ht, hs1, hv, hs2 = cand["h_top_um"] * s_h, cand["h_sp1_um"] * s_h, cand["h_vo2_um"] * s_h, cand["h_sp2_um"] * s_h

            r_sol_h, r_vis_0, r_vis_35, a_nir_c = [], [], [], []
            for i, lam in enumerate(LAMS_SOL):
                et = 1.0 + (complex(e_sol_top[i]) - 1.0) * mt_t
                es1, es2, eag = complex(e_sol_sp1[i]), complex(e_sol_sp2[i]), complex(e_sol_ag[i])
                ev_h = es2 + (complex(e_sol_wh[i]) - es2) * mv_t
                r_sol_h.append(_rcwa_unpol_r(float(lam), cand["period_um"], 0.0, 0.0, [(ht, et), (hs1, es1), (hv, ev_h), (hs2, es2)], eag))
                if i >= 1:
                    ev_c = es2 + (complex(e_sol_wc[i]) - es2) * mv_t
                    lc = [(ht, et), (hs1, es1), (hv, ev_c), (hs2, es2)]
                    rc0 = _rcwa_unpol_r(float(lam), cand["period_um"], 0.0, 0.0, lc, eag)
                    if i <= len(LAMS_VIS):
                        r_vis_0.append(rc0)
                        r_vis_35.append(_rcwa_unpol_r(float(lam), cand["period_um"], 35.0, 22.5, lc, eag))
                    else:
                        a_nir_c.append(1.0 - rc0)

            ec_ir_arr, eh_ir_arr = [], []
            for j, lam in enumerate(LAMS_IR):
                et = 1.0 + (complex(e_ir_top[j]) - 1.0) * mt_t
                es1, es2, eag = complex(e_ir_sp1[j]), complex(e_ir_sp2[j]), complex(e_ir_ag[j])
                ev_c = es2 + (complex(e_ir_wc[j]) - es2) * mv_t
                ev_h = es2 + (complex(e_ir_wh[j]) - es2) * mv_t
                lc = [(ht, et), (hs1, es1), (hv, ev_c), (hs2, es2)]
                lh = [(ht, et), (hs1, es1), (hv, ev_h), (hs2, es2)]
                rc1 = _rcwa_unpol_r(float(lam), cand["period_um"], GL_THETAS[0], 22.5, lc, eag)
                rc2 = _rcwa_unpol_r(float(lam), cand["period_um"], GL_THETAS[1], 22.5, lc, eag)
                rh1 = _rcwa_unpol_r(float(lam), cand["period_um"], GL_THETAS[0], 22.5, lh, eag)
                rh2 = _rcwa_unpol_r(float(lam), cand["period_um"], GL_THETAS[1], 22.5, lh, eag)
                ec_ir_arr.append(1.0 - 0.5 * (rc1 + rc2))
                eh_ir_arr.append(1.0 - 0.5 * (rh1 + rh2))

            an_list.append(float(np.sum(W_NIR * np.array(a_nir_c))))
            rs_list.append(float(np.sum(W_SOL * np.array(r_sol_h))))
            ec_list.append(float(np.sum(W_IR_COLD * np.array(ec_ir_arr))))
            eh_list.append(float(np.sum(W_IR_HOT * np.array(eh_ir_arr))))

            L0, a0, b0 = _cielab_from_r(r_vis_0)
            L35, a35, b35 = _cielab_from_r(r_vis_35)
            if c_name == "nominal":
                lab0_nom = [round(L0, 4), round(a0, 4), round(b0, 4)]
            ch_list.append(min(math.hypot(a0, b0), math.hypot(a35, b35)))
            dea_list.append(math.sqrt((L0 - L35) ** 2 + (a0 - a35) ** 2 + (b0 - b35) ** 2))
            d0 = math.sqrt((L0 - Lt) ** 2 + (a0 - at) ** 2 + (b0 - bt) ** 2)
            d35 = math.sqrt((L35 - Lt) ** 2 + (a35 - at) ** 2 + (b35 - bt) ** 2)
            det_list.append(max(d0, d35))

    an_wc, rs_wc = min(an_list), min(rs_list)
    ec_wc, eh_wc = max(ec_list), min(eh_list)
    ch_wc, det_wc, dea_wc = min(ch_list), max(det_list), max(dea_list)
    total_h_nom = cand["h_top_um"] + cand["h_sp1_um"] + cand["h_vo2_um"] + cand["h_sp2_um"]
    total_h_max = total_h_nom * 1.04

    score, margins = _score_and_margins(an_wc, rs_wc, ec_wc, eh_wc, ch_wc, det_wc, dea_wc, fill_top_nom, fill_vo2_nom, total_h_max)
    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    lf = _low_fid_1d_emt(cand)
    rel_disc = abs(score - lf["primary_score"]) / max(abs(score), 1e-6)
    reasons = [k for k, v in margins.items() if v < 0.0]

    human_gap = {
        "cold_nir_absorptance_ideal_min": 0.80,
        "cold_nir_absorptance_achieved_wc": round(an_wc, 6),
        "cold_nir_absorptance_shortfall": round(max(0.0, 0.80 - an_wc), 6),
        "cold_mir_fir_emissivity_ideal_max": 0.20,
        "cold_mir_fir_emissivity_achieved_wc": round(ec_wc, 6),
        "cold_mir_fir_emissivity_shortfall": round(max(0.0, ec_wc - 0.20), 6),
        "hot_full_solar_reflectance_ideal_min": 0.90,
        "hot_full_solar_reflectance_achieved_wc": round(rs_wc, 6),
        "hot_full_solar_reflectance_shortfall": round(max(0.0, 0.90 - rs_wc), 6),
        "hot_mir_fir_emissivity_ideal_min": 0.90,
        "hot_mir_fir_emissivity_achieved_wc": round(eh_wc, 6),
        "hot_mir_fir_emissivity_shortfall": round(max(0.0, 0.90 - eh_wc), 6),
    }

    return {
        "passed": passed,
        "primary_score": float(score),
        "min_margin": min_margin,
        "margins": margins,
        "metrics": {
            "absorptance_cold_nir_wc": round(an_wc, 6),
            "reflectance_hot_solar_wc": round(rs_wc, 6),
            "emissivity_cold_ir_wc": round(ec_wc, 6),
            "emissivity_hot_ir_wc": round(eh_wc, 6),
            "delta_emissivity_ir_wc": round(eh_wc - ec_wc, 6),
            "chroma_cold_wc": round(ch_wc, 4),
            "delta_e_target_wc": round(det_wc, 4),
            "delta_e_angle_wc": round(dea_wc, 4),
            "cold_lab_normal": lab0_nom,
            "human_ideal_target_gap": human_gap,
        },
        "descriptors": {
            "layer_count": 4,
            "period_um": round(cand["period_um"], 4),
            "total_thickness_nom_um": round(total_h_nom, 4),
            "total_thickness_max_um": round(total_h_max, 4),
            "fill_fraction_top": round(fill_top_nom, 4),
            "fill_fraction_vo2": round(fill_vo2_nom, 4),
            "min_feature_proxy_um": round(cand["period_um"] * min(cand["r_top"], 0.5 - cand["r_top"], cand["r_vo2"], 0.5 - cand["r_vo2"]), 4),
            "mat_top": m_top,
            "mat_sp1": m_sp1,
            "mat_sp2": m_sp2,
            "topo_mode": topo,
        },
        "fidelity_diagnostics": {
            "mechanism": "1d_normal_emt_nominal_vs_2d_fullwave_torcwa_tarc_rcwa",
            "low_fid_score": float(lf["primary_score"]),
            "high_fid_score": float(score),
            "rel_discrepancy": float(rel_disc),
            "low_fid_would_pass": bool(lf["passed"]),
            "high_fid_passed": passed,
        },
        "reasons": reasons,
    }
'''


_WB2D_02_LOW_FID_TEMPLATE = '''"""Executable Low-Fidelity 1D Normal-Incidence EMT Baseline for 25 C Adaptive Colored Radiative Cooler."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

__PUBLIC_MATERIALS_LITERAL__

LAMS_VIS = np.array([0.44, 0.51, 0.58, 0.65, 0.72], dtype=np.float64)
LAMS_NIR = np.array([0.92, 1.38, 2.05], dtype=np.float64)
LAMS_SOL = np.array([0.36, 0.44, 0.51, 0.58, 0.65, 0.72, 0.92, 1.38, 2.05], dtype=np.float64)
LAMS_IR = np.array([4.2, 8.6, 12.2, 16.8], dtype=np.float64)
GRID_N = 48
SIGMOID_BETA = 18.0
PLANCK_C2 = 14387.768775039337


def _spectral_weights(lams, temp_k):
    arr = np.asarray(lams, dtype=np.float64)
    p = (arr ** -5.0) / np.expm1(PLANCK_C2 / (arr * float(temp_k)))
    return p / np.sum(p)


W_NIR = _spectral_weights(LAMS_NIR, 5772.0)
W_SOL = _spectral_weights(LAMS_SOL, 5772.0)
W_IR_COLD = _spectral_weights(LAMS_IR, 288.15)
W_IR_HOT = _spectral_weights(LAMS_IR, 308.15)

_U = np.linspace(0.0, 1.0, GRID_N + 1, dtype=np.float64)[:-1] + 0.5 / GRID_N
_UX, _UY = np.meshgrid(_U, _U, indexing="ij")
_DX, _DY = _UX - 0.5, _UY - 0.5
_R_GRID = np.sqrt(_DX * _DX + _DY * _DY + 1e-8)
_C1 = np.cos(2.0 * math.pi * _DX) + np.cos(2.0 * math.pi * _DY)
_C2 = np.cos(2.0 * math.pi * _DX) * np.cos(2.0 * math.pi * _DY)


def _cie_lab(r_spec):
    lam_nm = LAMS_VIS * 1000.0

    def _lobe(a, b, c, d):
        return a * np.exp(-0.5 * ((lam_nm - b) * np.where(lam_nm < b, c, d)) ** 2)

    xb = _lobe(0.362, 442.0, 0.0624, 0.0374) + _lobe(1.056, 599.8, 0.0264, 0.0323) + _lobe(-0.065, 501.1, 0.049, 0.0382)
    yb = _lobe(0.821, 568.8, 0.0213, 0.0247) + _lobe(0.286, 530.9, 0.0613, 0.0322)
    zb = _lobe(1.217, 437.0, 0.0845, 0.0278) + _lobe(0.681, 459.0, 0.0385, 0.0725)
    h = np.ones(len(lam_nm))
    h[0] = 0.5
    h[-1] = 0.5
    r_arr = np.asarray(r_spec, dtype=np.float64)
    xr = max(1e-6, min(1.0, float(np.sum(r_arr * h * xb) / np.sum(h * xb))))
    yr = max(1e-6, min(1.0, float(np.sum(r_arr * h * yb) / np.sum(h * yb))))
    zr = max(1e-6, min(1.0, float(np.sum(r_arr * h * zb) / np.sum(h * zb))))
    delta = 6.0 / 29.0
    d3 = delta ** 3
    _f = lambda t: (t ** (1.0 / 3.0)) if t > d3 else (t / (3.0 * delta * delta) + 4.0 / 29.0)
    fx, fy, fz = _f(xr), _f(yr), _f(zr)
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def _dl_eps(block, lam_arr):
    e_ev = 1.239841984 / np.maximum(lam_arr, 1e-6)
    eps = np.full_like(lam_arr, complex(float(block.get("eps_inf", 1.0)), 0.0), dtype=np.complex128)
    wp, gam = float(block.get("wp_ev", 0.0)), float(block.get("gamma_ev", 0.1))
    if wp > 0.0:
        eps = eps - (wp * wp) / (e_ev * e_ev + 1j * gam * e_ev)
    for osc in block.get("lorentz_oscillators", ()):
        f_j, w0, g_j = float(osc["f"]), float(osc["w0_ev"]), float(osc["g_ev"])
        eps = eps + (f_j * w0 * w0) / (w0 * w0 - e_ev * e_ev - 1j * g_j * e_ev)
    for ir in block.get("ir_oscillators", ()):
        s_ir, l0, g0 = float(ir["s"]), float(ir["lam_um"]), float(ir["gamma_um"])
        w, w0, gam_ir = 1.0 / np.maximum(lam_arr, 1e-6), 1.0 / l0, g0 / (l0 * l0)
        eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam_ir * w)
    return eps


def _mat_eps(mat_id, lam_arr, temp_c=25.0):
    props = PUBLIC_MATERIALS[mat_id]["properties"]
    model = props["model"]
    if model == "drude_lorentz_metal":
        return _dl_eps(props, lam_arr)
    if model == "sellmeier_phonon_dielectric":
        n_sq = float(props["eps_inf"]) + float(props["uv_s"]) / np.maximum(lam_arr * lam_arr - float(props["uv_lam_um"]) ** 2, 0.025)
        eps = (n_sq + 1j * float(props.get("k_bg", 1.0e-4))).astype(np.complex128)
        for ir in props.get("ir_oscillators", ()):
            s_ir, l0, g0 = float(ir["s"]), float(ir["lam_um"]), float(ir["gamma_um"])
            w, w0, gam_ir = 1.0 / np.maximum(lam_arr, 1e-6), 1.0 / l0, g0 / (l0 * l0)
            eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam_ir * w)
        return eps
    tc, wc = float(props["transition_temp_c"]), max(float(props["transition_width_c"]), 0.25)
    f_m = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, -(float(temp_c) - tc) / wc))))
    ec, eh = _dl_eps(props["cold_state"], lam_arr), _dl_eps(props["hot_state"], lam_arr)
    if f_m <= 1e-6:
        return ec
    if f_m >= 1.0 - 1e-6:
        return eh
    b = (2.0 - 3.0 * f_m) * ec + (3.0 * f_m - 1.0) * eh
    disc = np.sqrt(b * b + 8.0 * ec * eh)
    c1, c2 = 0.25 * (b + disc), 0.25 * (b - disc)
    both_real = (np.abs(np.imag(c1)) < 1e-12) & (np.abs(np.imag(c2)) < 1e-12)
    lin = (1.0 - f_m) * ec + f_m * eh
    return np.where(both_real, np.where(np.abs(c1 - lin) <= np.abs(c2 - lin), c1, c2), np.where(np.imag(c1) >= np.imag(c2), c1, c2))


def _fill_frac(r0, a1, a2, invert=False):
    phi = (float(r0) - _R_GRID) + 0.09 * float(a1) * _C1 + 0.09 * float(a2) * _C2
    if invert:
        phi = -phi
    return float(np.mean(1.0 / (1.0 + np.exp(-np.clip(SIGMOID_BETA * phi, -40.0, 40.0)))))


def _planar_normal_r(lam_arr, eps_layers, d_um_list, eps_sub):
    n_w = len(lam_arr)
    n_list = [np.ones(n_w, dtype=np.complex128)] + [np.where(np.imag(np.sqrt(ep)) < 0, -np.sqrt(ep), np.sqrt(ep)) for ep in eps_layers]
    ns = np.sqrt(eps_sub)
    n_list.append(np.where(np.imag(ns) < 0, -ns, ns))
    s11, s12, s21, s22 = np.zeros(n_w, dtype=np.complex128), np.ones(n_w, dtype=np.complex128), np.ones(n_w, dtype=np.complex128), np.zeros(n_w, dtype=np.complex128)
    for i in range(len(n_list) - 1):
        na, nb = n_list[i], n_list[i + 1]
        r_ab, t_ab, t_ba = (na - nb) / (na + nb), 2.0 * na / (na + nb), 2.0 * nb / (na + nb)
        denom = 1.0 - s22 * r_ab
        s11, s12, s21, s22 = s11 + (s12 * r_ab * s21) / denom, (s12 * t_ba) / denom, (t_ab * s21) / denom, -r_ab + (t_ab * s22 * t_ba) / denom
        if i < len(d_um_list):
            phi = np.exp(1j * (2.0 * math.pi * float(d_um_list[i]) / lam_arr) * n_list[i + 1])
            s12, s21, s22 = s12 * phi, s21 * phi, s22 * phi * phi
    return np.clip(np.real(np.abs(s11) ** 2), 0.0, 1.0)


def evaluate_low_fidelity(candidate):
    """Fast 1D normal-incidence 0th-order EMT baseline (nominal geometry, no oblique/2D modes)."""
    topo = str(candidate["topo_mode"])
    f_top = _fill_frac(candidate["r_top"], candidate["a1_top"], candidate["a2_top"], topo.startswith("mesh_"))
    f_vo2 = _fill_frac(candidate["r_vo2"], candidate["a1_vo2"], candidate["a2_vo2"], topo.endswith("_mesh"))
    d_list = [float(candidate["h_top_um"]), float(candidate["h_sp1_um"]), float(candidate["h_vo2_um"]), float(candidate["h_sp2_um"])]

    def _band(lams, temp_c):
        et = 1.0 + f_top * (_mat_eps(str(candidate["mat_top"]), lams) - 1.0)
        es1 = _mat_eps(str(candidate["mat_sp1"]), lams)
        es2 = _mat_eps(str(candidate["mat_sp2"]), lams)
        ev = es2 + f_vo2 * (_mat_eps("W_VO2", lams, temp_c=temp_c) - es2)
        eag = _mat_eps("Ag", lams)
        return _planar_normal_r(lams, [et, es1, ev, es2], d_list, eag)

    r_sol_h = _band(LAMS_SOL, 35.0)
    r_vis_c = _band(LAMS_VIS, 15.0)
    r_nir_c = _band(LAMS_NIR, 15.0)
    e_ir_c = 1.0 - _band(LAMS_IR, 15.0)
    e_ir_h = 1.0 - _band(LAMS_IR, 35.0)

    a_nir = float(np.sum(W_NIR * (1.0 - r_nir_c)))
    r_sol = float(np.sum(W_SOL * r_sol_h))
    ec_ir = float(np.sum(W_IR_COLD * e_ir_c))
    eh_ir = float(np.sum(W_IR_HOT * e_ir_h))
    L0, a0, b0 = _cie_lab(r_vis_c)
    Lt, at, bt = CONFIG["target_lab"]
    ch = math.hypot(a0, b0)
    de_tgt = math.sqrt((L0 - Lt) ** 2 + (a0 - at) ** 2 + (b0 - bt) ** 2)
    de_ang = 0.0
    total_h = sum(d_list)
    t = CONFIG["thresholds"]
    margins = {
        "cold_nir_absorptance": float(a_nir - t["cold_nir_absorptance_min"]),
        "hot_solar_reflectance": float(r_sol - t["hot_solar_reflectance_min"]),
        "cold_ir_emissivity": float(t["cold_ir_emissivity_max"] - ec_ir),
        "hot_ir_emissivity": float(eh_ir - t["hot_ir_emissivity_min"]),
        "cold_color_chroma": float((ch - t["cold_color_chroma_min"]) / 40.0),
        "cold_color_target_delta_e": float((t["cold_color_delta_e_max"] - de_tgt) / 100.0),
        "cold_color_angle_shift": float((t["cold_color_angle_shift_max"] - de_ang) / 100.0),
        "fill_manufacturability": float(min(f_top - 0.12, 0.88 - f_top, f_vo2 - 0.12, 0.88 - f_vo2)),
        "total_thickness_cap": float((t["max_total_thickness_um"] - total_h) / t["max_total_thickness_um"]),
    }
    score = float(
        0.22 * a_nir
        + 0.26 * r_sol
        + 0.26 * eh_ir
        + 0.24 * (1.0 - ec_ir)
        + 0.06 * min(ch, 40.0) / 40.0
        - 0.05 * (de_tgt + de_ang) / 100.0
        - 0.03 * (total_h / t["max_total_thickness_um"])
    )
    return {
        "model": "1d_normal_emt_nominal",
        "passed": bool(min(margins.values()) >= 0.0),
        "primary_score": score,
        "min_margin": float(min(margins.values())),
        "margins": margins,
        "metrics": {
            "absorptance_cold_nir": a_nir,
            "reflectance_hot_solar": r_sol,
            "emissivity_cold_ir": ec_ir,
            "emissivity_hot_ir": eh_ir,
            "chroma_cold": ch,
            "delta_e_target": de_tgt,
            "cold_lab_normal": [L0, a0, b0],
            "total_thickness_um": total_h,
        },
    }
'''


def _render_wb2d_02_problem_statement(cfg: dict[str, Any], witness_gap: dict[str, Any]) -> str:
    t = cfg["thresholds"]
    Lt, at, bt = cfg["target_lab"]
    return f"""## Design Brief: 25 °C Adaptive Colored Solar-Heating & Radiative-Cooling 2D Photonic Metasurface

Design a passive, reciprocal **2D periodic thermochromic metasurface** with a room-temperature tungsten-doped vanadium dioxide (`W_VO2`, `T_c = 25.0 °C`) switching layer for all-season thermal regulation and vivid visible structural color:
- **Cold State (`T_cold = 15.0 °C < 25 °C`, insulating `W_VO2`)**:
  - Vivid visible structural color (`0.38–0.76 µm`, CIELAB target `({Lt:.2f}, {at:.2f}, {bt:.2f})`, high chroma and low angular color shift between `0°` and `35°`),
  - High near-infrared solar absorption (`0.76–2.50 µm`, human ideal wish-list: `> 0.80`),
  - Low mid/far-infrared thermal emissivity (`2.50–20.0 µm`, human ideal wish-list: `< 0.20`).
- **Hot State (`T_hot = 35.0 °C > 25 °C`, metallic `W_VO2`)**:
  - High full-solar reflectance (`0.30–2.50 µm`, human ideal wish-list: `> 0.90`),
  - High mid/far-infrared polar-averaged thermal emissivity (`2.50–20.0 µm`, human ideal wish-list: `> 0.90`).

## 4-Layer + Reflector 2D Periodic Architecture & Parameterization (15 Parameters)

The unit cell is a square 2D periodic lattice of pitch `L_x = L_y = period_um` (µm) bounded above by air (`eps = 1`) and below by an opaque semi-infinite bulk `Ag` reflector. From top (incident air) to bottom (`Ag` half-space):
1. **Layer 1 (2D Patterned Top Structural-Color Photonic Crystal, thickness `h_top_um`)**: high-index dielectric `mat_top` in `["TiO2", "ZnS", "Si3N4", "HfO2"]` patterned in air (`eps = 1`).
2. **Layer 2 (Upper Dielectric Spacer, thickness `h_sp1_um`)**: uniform dielectric `mat_sp1` in `["MgF2", "BaF2", "SiO2", "Al2O3"]`.
3. **Layer 3 (2D Patterned Thermochromic TARC Metasurface, thickness `h_vo2_um`)**: `W_VO2` patterned inside host matrix `mat_sp2` in `["BaF2", "ZnS", "MgF2", "SiO2"]`.
4. **Layer 4 (Lower Fabry-Perot IR Cavity Spacer, thickness `h_sp2_um`)**: uniform `mat_sp2` directly above semi-infinite bulk `Ag`.

### Smooth 2D Fourier Level-Set Geometry (`48 × 48` Grid)

On the unit cell `[0, 1)^2` sampled at cell centers `u_j = (j + 0.5) / 48` (`j = 0, ..., 47`), let `dx = u_x - 0.5`, `dy = u_y - 0.5`, `r_grid = sqrt(dx^2 + dy^2 + 1e-8)`, `C1 = cos(2*pi*dx) + cos(2*pi*dy)`, and `C2 = cos(2*pi*dx) * cos(2*pi*dy)`:
- Layer 1: `phi_top(x, y) = (r_top + d_cd - r_grid) + 0.09 * a1_top * C1 + 0.09 * a2_top * C2`
- Layer 3: `phi_vo2(x, y) = (r_vo2 + d_cd - r_grid) + 0.09 * a1_vo2 * C1 + 0.09 * a2_vo2 * C2`

Topology parity `topo_mode` (`"patch_patch"`, `"patch_mesh"`, `"mesh_patch"`, `"mesh_mesh"`, format `layer1_layer3`) negates `phi <- -phi` for any `"mesh"` layer. The smooth fill mask is `m(x, y) = 1 / (1 + exp(-clip(18.0 * phi(x, y), -40, 40)))`, and the spatially varying permittivity is `eps(x, y) = eps_bg + (eps_fg - eps_bg) * m(x, y)`.

## Passive Dispersive Public Material Models (`/app/public_materials.json`, Catalog v3.0.0)

Every optical constant is taken verbatim from `/app/public_materials.json` (Catalog v3.0.0 band-limited passive dispersion fits over `[0.36, 20.0] µm`, `exp(-i*omega*t)` convention, `Im(eps) >= 0`, `E_eV = 1.239841984 / lambda_um`, `w = 1 / lambda_um`):
- **Dielectrics (`TiO2`, `ZnS`, `Si3N4`, `HfO2`, `MgF2`, `BaF2`, `SiO2`, `Al2O3`)**: Band-limited Sellmeier dispersion `n_real^2 = eps_inf + uv_s / max(lambda^2 - uv_lam_um^2, 0.025)` (strictly above the UV pole for all evaluated `lambda >= 0.36 µm`) with phenomenological background permittivity loss added directly to `Im(eps)` (`eps = n_real^2 + i*k_bg + ...`, where `k_bg ~ 1e-4` is an `Im(eps)` term rather than refractive-index extinction `k`) + damped IR Reststrahlen Lorentz phonon oscillators `sum_k s_k*w0_k^2 / (w0_k^2 - w^2 - i*gam_k*w)` with `w0_k = 1/lam0_k` and `gam_k = gamma_um_k / lam0_k^2`.
- **Opaque `Ag` substrate**: bulk Drude-Lorentz metal (`fs = 1`).
- **Thermochromic `W_VO2` (`T_c = 25.0 °C`, `width = 3.5 °C`)**: metallic volume fraction `f_m(T) = 1 / (1 + exp(-clip((T - 25.0) / 3.5, -40, 40)))` evaluated at `T_cold = 15.0 °C` and `T_hot = 35.0 °C`, mixed via the exact symmetric 3D Bruggeman effective-medium equation `(1 - f_m)(eps_c - eps)/(eps_c + 2*eps) + f_m*(eps_h - eps)/(eps_h + 2*eps) = 0` selecting the passive branch `Im(eps) >= 0` (or the root closest to linear average `(1 - f_m)*eps_c + f_m*eps_h` if both roots are strictly real).

## Exact 2D Full-Wave Maxwell Solver (`torcwa` RCWA), Quadrature & CIELAB Color

All reference evaluations solve 2D Rigorous Coupled-Wave Analysis via `torcwa.rcwa` in scale-invariant coordinates (`L = [1.0, 1.0]`, `freq = period_um / lambda_um`, `thickness = h_um / period_um`, `order = [2, 2]` giving 25 2D harmonics, `dtype = torch.complex128`). If any Floquet order satisfies `|1 - kx^2 - ky^2| < 1e-6`, `freq` is shifted by `*(1 + 1e-6)` to avoid isolated Rayleigh `0/0` singularities. Total unpolarized power reflectance sums over all strictly propagating air diffraction orders (`kx^2 + ky^2 < 1 - 1e-4`):
- At **normal incidence (`theta = 0°`)**, raw tangential electric field amplitudes are queried via `S_parameters(..., power_norm=False)` (`xx, yx` for x-pol incidence and `xy, yy` for y-pol incidence), longitudinal fields are reconstructed from `div(E) = 0` via `Ez = -(kx*Ex + ky*Ey) / kz` with `kx = ox*g, ky = oy*g, kz = sqrt(max(1 - kx^2 - ky^2, 1e-12))`, and exact Maxwell Poynting reflectance is `R_unpol = 0.5 * (sum_prop kz*(|Ex_x|^2 + |Ey_x|^2 + |Ez_x|^2) + sum_prop kz*(|Ex_y|^2 + |Ey_y|^2 + |Ez_y|^2))` (preserving exact conical diffraction orthogonality and energy conservation `R + T = 1`).
- At **oblique incidence (`theta > 0°`)**, power-normalized `ps` S-parameters give `R_unpol = 0.5 * sum_prop (|S_ss|^2 + |S_ps|^2 + |S_pp|^2 + |S_sp|^2)`.
Since `Ag` is opaque, absorptance / Kirchhoff directional emissivity is `1 - R_unpol`.

Spectral & angular quadrature using normalized Planck spectral weights `W_band[k] = P(lambda_k, T_K) / sum_j P(lambda_j, T_K)` where `P(lambda, T_K) = lambda^(-5) / expm1(14387.768775039337 / (lambda * T_K))` (defining `W_NIR` on `LAMS_NIR` at `5772.0 K`, `W_SOL` on `LAMS_SOL` at `5772.0 K`, `W_IR_COLD` on `LAMS_IR` at `288.15 K`, and `W_IR_HOT` on `LAMS_IR` at `308.15 K`):
- **Visible (`0.38–0.76 µm`, Cold `15 °C`)**: `LAMS_VIS = [0.44, 0.51, 0.58, 0.65, 0.72]` µm at `(theta=0°, phi=0°)` and `(theta=35°, phi=22.5°)`. Equal-energy Wyman–Sloan–Shirley CIE 1931 2° analytical color-matching lobes (`x_bar`: `(0.362,442,0.0624,0.0374), (1.056,599.8,0.0264,0.0323), (-0.065,501.1,0.049,0.0382)`; `y_bar`: `(0.821,568.8,0.0213,0.0247), (0.286,530.9,0.0613,0.0322)`; `z_bar`: `(1.217,437,0.0845,0.0278), (0.681,459,0.0385,0.0725)`) integrated with composite trapezoid weights `(0.5, 1, 1, 1, 0.5)` give relative tristimulus `(Xr, Yr, Zr)` clamped to `[1e-6, 1]` and CIELAB `(L*, a*, b*)`. Per corner: `C_cold = min(C*(0°), C*(35°))`, `DE_ang = ||Lab(0°) - Lab(35°)||_2`, `DE_tgt = max(||Lab(0°) - Lab_tgt||_2, ||Lab(35°) - Lab_tgt||_2)` against `Lab_tgt = ({Lt:.2f}, {at:.2f}, {bt:.2f})`.
- **Cold NIR (`0.76–2.50 µm`, `15 °C`)**: `LAMS_NIR = [0.92, 1.38, 2.05]` µm at `theta = 0°` -> `A_cold_nir = sum_k W_NIR[k] * (1 - R(lambda_k))`.
- **Hot Full Solar (`0.30–2.50 µm`, `35 °C`)**: `LAMS_SOL = [0.36, 0.44, 0.51, 0.58, 0.65, 0.72, 0.92, 1.38, 2.05]` µm at `theta = 0°` -> `R_hot_solar = sum_k W_SOL[k] * R(lambda_k)`.
- **Cold & Hot MIR/FIR Polar-Averaged Thermal Emissivity (`2.50–20.0 µm`)**: `LAMS_IR = [4.2, 8.6, 12.2, 16.8]` µm approximated over polar angles via 2-point Gauss–Legendre quadrature in `u = sin^2(theta)` on `[0, 1]` at the representative C4v bisector azimuth `phi = 22.5°` (`theta_1 = 27.367805°`, `theta_2 = 62.632195°`, equal weights `0.5, 0.5`), giving `E_cold_ir = sum_k W_IR_COLD[k] * (1 - 0.5*(R(theta_1) + R(theta_2)))` and `E_hot_ir = sum_k W_IR_HOT[k] * (1 - 0.5*(R(theta_1) + R(theta_2)))`. Note that this 2-node single-azimuth quadrature is a compact polar-averaged proxy for the full hemispherical integral rather than an exact 2D `(theta, phi)` integration.

## Fabrication Tolerance Corners, Pass Thresholds & Scoring

Every candidate is evaluated across **3 fabrication corners** `(dh, d_cd)`:
1. `nominal`: `(0.0, 0.0)`
2. `thin_underetch`: `(-0.04, -0.015)` (every layer thickness `h_top_um, h_sp1_um, h_vo2_um, h_sp2_um` multiplied by `1 + dh = 0.96`; both level-sets shifted by `d_cd = -0.015`)
3. `thick_overgrow`: `(+0.04, +0.015)` (every layer thickness multiplied by `1 + dh = 1.04`; both level-sets shifted by `d_cd = +0.015`)

Worst-case metrics take `min` over corners for `a_nir_wc`, `r_sol_wc`, `e_ir_h_wc`, `chroma_wc` and `max` over corners for `e_ir_c_wc`, `de_tgt_wc`, `de_ang_wc`. Let `f_top`, `f_vo2` be nominal mean area fill fractions, `total_h_max = 1.04 * (h_top_um + h_sp1_um + h_vo2_um + h_sp2_um)`, and diagnostic radius-based feature proxy `min_feature_proxy_um = period_um * min(r_top, 0.5 - r_top, r_vo2, 0.5 - r_vo2)` (a base-radius proxy; local feature widths also vary with Fourier harmonics `a1, a2`).

| Margin Key | Formula | Pass Condition |
|---|---|---|
| `cold_nir_absorptance` | `a_nir_wc - {t['cold_nir_absorptance_min']:.4f}` | `a_nir_wc >= {t['cold_nir_absorptance_min']:.4f}` |
| `hot_solar_reflectance` | `r_sol_wc - {t['hot_solar_reflectance_min']:.4f}` | `r_sol_wc >= {t['hot_solar_reflectance_min']:.4f}` |
| `cold_ir_emissivity` | `{t['cold_ir_emissivity_max']:.4f} - e_ir_c_wc` | `e_ir_c_wc <= {t['cold_ir_emissivity_max']:.4f}` |
| `hot_ir_emissivity` | `e_ir_h_wc - {t['hot_ir_emissivity_min']:.4f}` | `e_ir_h_wc >= {t['hot_ir_emissivity_min']:.4f}` |
| `cold_color_chroma` | `(chroma_wc - {t['cold_color_chroma_min']:.2f}) / 40.0` | `chroma_wc >= {t['cold_color_chroma_min']:.2f}` |
| `cold_color_target_delta_e` | `({t['cold_color_delta_e_max']:.2f} - de_tgt_wc) / 100.0` | `de_tgt_wc <= {t['cold_color_delta_e_max']:.2f}` |
| `cold_color_angle_shift` | `({t['cold_color_angle_shift_max']:.2f} - de_ang_wc) / 100.0` | `de_ang_wc <= {t['cold_color_angle_shift_max']:.2f}` |
| `fill_manufacturability` | `min(f_top - 0.12, 0.88 - f_top, f_vo2 - 0.12, 0.88 - f_vo2)` | `0.12 <= f_top, f_vo2 <= 0.88` |
| `total_thickness_cap` | `({t['max_total_thickness_um']:.3f} - total_h_max) / {t['max_total_thickness_um']:.3f}` | `total_h_max <= {t['max_total_thickness_um']:.3f}` µm |

**Primary Score (maximize)**:
`primary_score = 0.22*a_nir_wc + 0.26*r_sol_wc + 0.26*e_ir_h_wc + 0.24*(1 - e_ir_c_wc) + 0.06*min(chroma_wc, 40)/40 - 0.05*(de_tgt_wc + de_ang_wc)/100 - 0.03*(total_h_max / {t['max_total_thickness_um']:.3f})`

A candidate passes iff all 9 margins are `>= 0.0`. Malformed or out-of-bounds inputs return `passed=False`, `primary_score=0.0`, `min_margin=-1.0`.

## Low-Fidelity Baseline (`/app/low_fidelity_baseline.py`)

The provided executable `low_fidelity_baseline.py` (`evaluate_low_fidelity(candidate)`) shares the exact same `PUBLIC_MATERIALS` constants, spectral grids, weights, thresholds, and score formula structure, but simplifies the physics to a **1D normal-incidence 0th-order volume-averaged EMT planar TMM** using arithmetic permittivity mixing `eps_top = 1 + f_top * (eps_mat_top - 1)` for Layer 1 and `eps_vo2 = eps_sp2 + f_vo2 * (eps_W_VO2 - eps_sp2)` for Layer 3 at nominal geometry only (hence substituting nominal total thickness `total_h = sum(d_i)` for `total_h_max = 1.04 * total_h`, nominal spectral metrics for worst-case corner metrics, `DE_ang = 0`, and normal IR emissivity for 2-point Gauss-Legendre polar-averaged IR emissivity). Because 1D homogenization misses the 2D plasmonic `W_VO2` TARC impedance match, 2D guided-mode structural color, and oblique IR dispersion, optimizing the 1D baseline alone produces a large T1 surrogate discrepancy against exact 2D `torcwa` RCWA.

## Scientific Honesty: Exact Gap to Raw Human-Scientist Ideal Targets (`human_ideal_target_gap`)

The raw human grand-challenge wish-list (`human_rad_01`) specifies cold visible color + cold NIR absorption `> 0.80` + cold MIR/FIR emissivity `< 0.20` + hot full-solar reflectance `> 0.90` + hot MIR/FIR emissivity `> 0.90`. With passive dispersive `W_VO2` (`public_materials.json`) in this 2D photonic-TARC metasurface, the calibrated reference witness achieves worst-case `A_cold_nir = {witness_gap['cold_nir_absorptance_achieved_wc']:.4f}` (shortfall `{witness_gap['cold_nir_absorptance_shortfall']:.4f}`), `E_cold_ir = {witness_gap['cold_mir_fir_emissivity_achieved_wc']:.4f}` (shortfall `{witness_gap['cold_mir_fir_emissivity_shortfall']:.4f}`), `R_hot_solar = {witness_gap['hot_full_solar_reflectance_achieved_wc']:.4f}` (shortfall `{witness_gap['hot_full_solar_reflectance_shortfall']:.4f}`), and `E_hot_ir = {witness_gap['hot_mir_fir_emissivity_achieved_wc']:.4f}` (shortfall `{witness_gap['hot_mir_fir_emissivity_shortfall']:.4f}`). Every valid evaluation records `metrics.human_ideal_target_gap` explicitly.
"""


def synthesize_wb2d_02_adaptive_cooler(
    *,
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
    adjoint_steps: int = 36,
    n_restarts: int = 2,
    candidate_combos: tuple[tuple[str, str, str, str], ...] | None = None,
    target_lab: tuple[float, float, float] | None = None,
) -> SynthesizedDraft:
    """Synthesize `wb2d_02_human_rad_01_adaptive_cooler` via PyTorch differentiable `torcwa` adjoint optimization."""
    t0 = time.perf_counter()
    hc = hardness or HardnessConfig(
        hardness_level=2,
        target_tightness=0.95,
        perturbation_frac=0.04,
        n_coupled_objectives=5,
        de_cliche_seed=seed % 997,
    )
    witness_cand, stats, carved_lab = _adjoint_optimize_wb2d_02(
        seed=seed,
        adjoint_steps=adjoint_steps,
        n_restarts=n_restarts,
        candidate_combos=candidate_combos,
        incumbent_witness=incumbent_witness,
        target_lab=target_lab,
    )

    tight = min(0.985, max(0.85, float(hc.target_tightness)))
    slack_scale = max(0.015, 0.55 * (1.0 - tight))

    # First evaluate exact witness color distance to `carved_lab` across all 3 corners cleanly
    init_cfg = {
        "task_family": "wb2d_02_human_rad_01_adaptive_cooler",
        "seed": int(seed),
        "tightness": tight,
        "target_lab": list(carved_lab),
        "thresholds": {
            "cold_nir_absorptance_min": 0.0,
            "hot_solar_reflectance_min": 0.0,
            "cold_ir_emissivity_max": 1.0,
            "hot_ir_emissivity_min": 0.0,
            "cold_color_chroma_min": 0.0,
            "cold_color_delta_e_max": 100.0,
            "cold_color_angle_shift_max": 100.0,
            "max_total_thickness_um": 10.0,
        },
    }
    pub_lit = render_public_materials_python_literal(WB2D_02_PUBLIC_MATERIALS, var_name="PUBLIC_MATERIALS")
    probe_src = (
        _WB2D_02_VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(init_cfg, indent=2, sort_keys=True))
        .replace("__PUBLIC_MATERIALS_LITERAL__", pub_lit)
    )
    p_ev = run_verifier_single(probe_src, witness_cand, timeout_sec=35.0, skip_ast_check=True)
    if not p_ev.get("ok"):
        raise RuntimeError(f"wb2d_02 probe verification failed: {p_ev}")
    pm = p_ev["report"]["metrics"]
    pd = p_ev["report"]["descriptors"]

    an_w = float(pm["absorptance_cold_nir_wc"])
    rs_w = float(pm["reflectance_hot_solar_wc"])
    ec_w = float(pm["emissivity_cold_ir_wc"])
    eh_w = float(pm["emissivity_hot_ir_wc"])
    ch_w = float(pm["chroma_cold_wc"])
    det_w = float(pm["delta_e_target_wc"])
    dea_w = float(pm["delta_e_angle_wc"])
    th_w = float(pd["total_thickness_max_um"])

    cfg = {
        "task_family": "wb2d_02_human_rad_01_adaptive_cooler",
        "seed": int(seed),
        "tightness": tight,
        "target_lab": list(carved_lab),
        "thresholds": {
            "cold_nir_absorptance_min": round(max(0.15, an_w - max(0.018, slack_scale)), 4),
            "hot_solar_reflectance_min": round(max(0.15, rs_w - max(0.018, slack_scale)), 4),
            "cold_ir_emissivity_max": round(min(max(0.20, ec_w + 0.012), ec_w + max(0.018, slack_scale)), 4),
            "hot_ir_emissivity_min": round(max(0.40, eh_w - max(0.018, slack_scale)), 4),
            "cold_color_chroma_min": round(max(2.0, ch_w - max(1.5, 45.0 * slack_scale)), 2),
            "cold_color_delta_e_max": round(max(10.0, det_w + max(2.2, 65.0 * slack_scale)), 2),
            "cold_color_angle_shift_max": round(max(12.0, dea_w + max(2.2, 65.0 * slack_scale)), 2),
            "max_total_thickness_um": round(max(th_w + 0.25, 2.80), 3),
        },
    }
    cfg_json = json.dumps(cfg, indent=2, sort_keys=True)
    verifier_source = (
        _WB2D_02_VERIFY_TEMPLATE.replace("__CONFIG_JSON__", cfg_json).replace("__PUBLIC_MATERIALS_LITERAL__", pub_lit)
    )
    low_fid_source = (
        _WB2D_02_LOW_FID_TEMPLATE.replace("__CONFIG_JSON__", cfg_json).replace("__PUBLIC_MATERIALS_LITERAL__", pub_lit)
    )

    w_eval = run_verifier_single(verifier_source, witness_cand, timeout_sec=35.0, skip_ast_check=True)
    if not (w_eval.get("ok") and w_eval.get("passed")):
        raise RuntimeError(f"wb2d_02 witness failed standalone verification: {w_eval}")
    w_rep = w_eval["report"]
    w_gap = w_rep["metrics"]["human_ideal_target_gap"]

    title = "2D Thermochromic Photonic-Metasurface Adaptive Colored Solar-Heating & Radiative-Cooling Coating"
    stmt = _render_wb2d_02_problem_statement(cfg, w_gap)
    assert_method_neutral(title, field_name="title")
    assert_method_neutral(stmt, field_name="problem_statement")
    assert_method_neutral(low_fid_source, field_name="low_fidelity_baseline_source")

    pub_mats = export_public_materials_json(WB2D_02_PUBLIC_MATERIALS)
    return SynthesizedDraft(
        family_id="wb2d_02_human_rad_01_adaptive_cooler",
        subdomain="adaptive_radiative_cooling",
        title=title,
        concept_tags=(
            "2d_rcwa_torcwa",
            "w_doped_vo2_25c",
            "adaptive_radiative_cooling",
            "2d_tarc_metasurface",
            "structural_color_cielab",
            "whitebox_2d_frontier",
        ),
        literature_anchors=(
            "Human Scientist Grand Challenge #6 (25 C Adaptive Colored Solar-Heating / Radiative-Cooling Metamaterial)",
            "Tang et al., Science 374, 1504-1509 (2021) (Temperature-Adaptive Radiative Coating)",
            "Kim et al., Comput. Phys. Commun. 282, 108552 (2023) (torcwa Differentiable RCWA)",
        ),
        problem_statement=stmt,
        candidate_schema=_wb2d_02_schema(),
        verifier_source=verifier_source,
        witness_solution=witness_cand,
        witness_metrics=dict(w_rep.get("metrics", {})),
        hardness=hc,
        metadata={
            "solver_backend": "torcwa",
            "rcwa_order": [_RCWA_ORDER, _RCWA_ORDER],
            "grid_n": _GRID_N,
            "golden_seed_id": "human_rad_01",
            "golden_seed_origin": "human_scientist_direct_2d_whitebox",
            "public_material_ids": list(WB2D_02_PUBLIC_MATERIALS),
            "target_lab": list(carved_lab),
            "human_ideal_target_gap": w_gap,
            "thresholds": cfg["thresholds"],
            "adjoint_synth_sec": round(time.perf_counter() - t0, 2),
            "t1_mechanism": w_rep["fidelity_diagnostics"]["mechanism"],
            "t2_axes": sorted(w_rep["descriptors"].keys()),
            "t3_axes": sorted(w_rep["margins"].keys()),
        },
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_material_ids=WB2D_02_PUBLIC_MATERIALS,
        public_materials=pub_mats,
        low_fidelity_baseline_source=low_fid_source,
    )


WHITEBOX_2D_PHYSICS_FAMILIES: tuple[str, ...] = (
    "wb2d_01_human_mil_03_angular_thermal",
    "wb2d_02_human_rad_01_adaptive_cooler",
)

WHITEBOX_2D_FAMILY_SUBDOMAINS: dict[str, str] = {
    "wb2d_01_human_mil_03_angular_thermal": "angular_thermal_management",
    "wb2d_02_human_rad_01_adaptive_cooler": "adaptive_radiative_cooling",
}

WHITEBOX_2D_FAMILY_SYNTHESIZERS: dict[str, Any] = {
    "wb2d_01_human_mil_03_angular_thermal": synthesize_wb2d_01_angular_thermal,
    "wb2d_02_human_rad_01_adaptive_cooler": synthesize_wb2d_02_adaptive_cooler,
}


def synthesize_whitebox_2d_family(
    family_id: str,
    *,
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
    **kwargs: Any,
) -> SynthesizedDraft:
    """Synthesize one of the Track A White-Box 2D `torcwa` RCWA frontier tasks."""
    if family_id not in WHITEBOX_2D_FAMILY_SYNTHESIZERS:
        raise KeyError(
            f"Unknown whitebox 2D family {family_id!r}. Available: {list(WHITEBOX_2D_PHYSICS_FAMILIES)}"
        )
    return WHITEBOX_2D_FAMILY_SYNTHESIZERS[family_id](
        concepts=concepts,
        hardness=hardness,
        seed=seed,
        incumbent_witness=incumbent_witness,
        **kwargs,
    )


__all__ = [
    "WB2D_01_ABSORBER_PAIRS",
    "WB2D_01_CONT_SPECS",
    "WB2D_01_MAT_TOP_CHOICES",
    "WB2D_01_PUBLIC_MATERIALS",
    "WB2D_01_TOPO_MODES",
    "WB2D_02_CONT_SPECS",
    "WB2D_02_MAT_SP1_CHOICES",
    "WB2D_02_MAT_SP2_CHOICES",
    "WB2D_02_MAT_TOP_CHOICES",
    "WB2D_02_PUBLIC_MATERIALS",
    "WB2D_02_TOPO_MODES",
    "WHITEBOX_2D_FAMILY_SUBDOMAINS",
    "WHITEBOX_2D_FAMILY_SYNTHESIZERS",
    "WHITEBOX_2D_PHYSICS_FAMILIES",
    "synthesize_wb2d_01_angular_thermal",
    "synthesize_wb2d_02_adaptive_cooler",
    "synthesize_whitebox_2d_family",
]
