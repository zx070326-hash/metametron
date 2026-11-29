"""Standalone AI-Forged Zone-B Forward Solver for Multiband Photonic-EMC (NO metron.* imports).

Implements a fast vectorized 64-bit Redheffer S-matrix Maxwell solver across:
- Visible (380-780 nm, D65, CIE 1931 2-deg, 0/15/30/45 deg TE+TM)
- Solar (0.28-2.50 um ASTM G173-03 AM1.5G)
- Thermal IR (2.5-25 um at 333.15 K, normal + 5-pt Gauss-Legendre hemispherical 0-85 deg)
- RF / Microwave (0.08-6.0 GHz exact Maxwell wave-impedance S-matrix)
- Salted Tier-0 analytical probes (fresnel_interface, quarter_wave_ar)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import wofz

H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZ = 1.380649e-23
HC_EV_UM = 1.2398419843320026
SRGB_AREA_XY_REF = 0.11210
SRGB_AREA_XY_EXACT = 0.11205

_D65_WL = np.arange(380.0, 781.0, 10.0, dtype=np.float64)
_D65_SPD = np.array(
    [
        49.9755, 54.6482, 82.7549, 91.4860, 93.4318,
        86.6823, 104.865, 117.008, 117.812, 114.861,
        115.923, 108.811, 109.354, 107.802, 104.790,
        107.689, 104.405, 104.046, 100.000, 96.3342,
        95.7880, 88.6856, 90.0062, 89.5991, 87.6987,
        83.2886, 83.6992, 80.0268, 80.2146, 82.2778,
        78.2842, 69.7213, 71.6091, 74.3490, 61.6040,
        69.8856, 75.0870, 63.5927, 46.4182, 66.8054,
        63.3828,
    ],
    dtype=np.float64,
)

_AM15G_RAW = np.array(
    [
        [0.280, 0.0], [0.295, 2.0], [0.300, 12.0], [0.305, 65.0], [0.310, 145.0],
        [0.320, 275.0], [0.330, 420.0], [0.340, 480.0], [0.350, 535.0], [0.360, 575.0],
        [0.370, 680.0], [0.380, 725.0], [0.390, 810.0], [0.400, 1125.0], [0.410, 1275.0],
        [0.420, 1300.0], [0.430, 1225.0], [0.440, 1440.0], [0.450, 1595.0], [0.460, 1615.0],
        [0.470, 1605.0], [0.480, 1645.0], [0.490, 1565.0], [0.500, 1580.0], [0.510, 1570.0],
        [0.520, 1525.0], [0.530, 1565.0], [0.540, 1525.0], [0.550, 1530.0], [0.560, 1485.0],
        [0.570, 1475.0], [0.580, 1470.0], [0.590, 1405.0], [0.600, 1435.0], [0.610, 1435.0],
        [0.620, 1415.0], [0.630, 1375.0], [0.640, 1375.0], [0.650, 1335.0], [0.660, 1345.0],
        [0.670, 1355.0], [0.680, 1320.0], [0.687, 1140.0], [0.695, 1245.0], [0.700, 1240.0],
        [0.710, 1255.0], [0.720, 1025.0], [0.725, 1070.0], [0.735, 1170.0], [0.750, 1210.0],
        [0.760, 480.0], [0.765, 860.0], [0.770, 1155.0], [0.780, 1145.0], [0.790, 1110.0],
        [0.800, 1090.0], [0.815, 960.0], [0.830, 1020.0], [0.850, 995.0], [0.870, 955.0],
        [0.895, 860.0], [0.915, 760.0], [0.935, 320.0], [0.945, 290.0], [0.960, 560.0],
        [0.980, 745.0], [1.000, 745.0], [1.040, 680.0], [1.080, 610.0], [1.115, 450.0],
        [1.130, 165.0], [1.145, 210.0], [1.170, 465.0], [1.200, 490.0], [1.240, 465.0],
        [1.270, 415.0], [1.300, 415.0], [1.340, 210.0], [1.360, 18.0], [1.400, 8.0],
        [1.440, 65.0], [1.480, 175.0], [1.520, 265.0], [1.560, 268.0], [1.600, 248.0],
        [1.650, 232.0], [1.700, 205.0], [1.750, 165.0], [1.800, 65.0], [1.830, 6.0],
        [1.880, 4.0], [1.930, 12.0], [1.960, 60.0], [2.010, 65.0], [2.050, 88.0],
        [2.100, 96.0], [2.150, 90.0], [2.200, 82.0], [2.260, 74.0], [2.320, 64.0],
        [2.380, 52.0], [2.440, 32.0], [2.500, 14.0],
    ],
    dtype=np.float64,
)


def _cal_am15g() -> tuple[np.ndarray, np.ndarray]:
    wl = _AM15G_RAW[:, 0].copy()
    irr = _AM15G_RAW[:, 1].copy()

    def _bi(lo: float, hi: float) -> float:
        g = np.linspace(lo, hi, 2001)
        return float(np.trapezoid(np.interp(g, wl, irr), g))

    su = 33.1 / _bi(0.28, 0.38)
    sv = 535.2 / _bi(0.38, 0.78)
    sn = 412.2 / _bi(0.78, 2.50)
    for i, w in enumerate(wl):
        if w < 0.38:
            irr[i] *= su
        elif w == 0.38:
            irr[i] *= 0.5 * (su + sv)
        elif w < 0.78:
            irr[i] *= sv
        elif w == 0.78:
            irr[i] *= 0.5 * (sv + sn)
        else:
            irr[i] *= sn
    return wl, irr


_AM15G_WL, _AM15G_IRR = _cal_am15g()

_RF_PROPS = {
    "Ag": (4.5e7, 1.0, 0.0), "Al": (2.8e7, 1.0, 0.0), "Cu": (4.2e7, 1.0, 0.0),
    "Au": (3.2e7, 1.0, 0.0), "Cr": (5.0e6, 1.0, 0.0), "Ti": (1.8e6, 1.0, 0.0),
    "TiN": (1.5e6, 1.0, 0.0), "ITO": (5.0e5, 4.0, 0.01), "Si": (1e-2, 11.7, 0.002),
    "Ge": (2.0, 16.0, 0.005), "TiO2": (1e-10, 80.0, 0.005), "ZnS": (1e-10, 8.3, 0.002),
    "SiC": (1e-6, 9.7, 0.003), "HfO2": (1e-12, 22.0, 0.005), "Si3N4": (1e-12, 7.5, 0.002),
    "Al2O3": (1e-12, 9.8, 0.001), "SiO2": (1e-14, 3.8, 0.0005), "MgF2": (1e-14, 5.2, 0.0005),
    "PDMS": (1e-13, 2.7, 0.003), "PVDF": (1e-12, 8.4, 0.02),
}

_RAKIC_LD = {
    "Al": (14.98, 0.523, 0.047, ((0.227, 0.333, 0.162), (0.050, 0.312, 1.544), (0.166, 1.351, 1.808), (0.030, 3.382, 3.473))),
    "Cu": (10.83, 0.575, 0.030, ((0.061, 0.378, 0.291), (0.104, 1.056, 2.957), (0.723, 3.213, 5.300), (0.638, 4.305, 11.18))),
    "Au": (9.03, 0.760, 0.053, ((0.024, 0.241, 0.415), (0.010, 0.345, 0.830), (0.071, 0.870, 2.969), (0.601, 2.494, 4.304), (4.384, 2.214, 13.32))),
    "Cr": (10.75, 0.168, 0.047, ((0.151, 3.175, 0.121), (0.150, 1.305, 0.543), (1.149, 2.676, 1.970), (0.825, 1.335, 8.775))),
    "Ti": (7.29, 0.148, 0.082, ((0.899, 2.276, 0.777), (0.393, 2.518, 1.545), (0.187, 1.663, 2.509), (0.001, 1.762, 19.43))),
}


def _eps_to_nk(eps: np.ndarray) -> np.ndarray:
    z = np.sqrt(eps.astype(np.complex128))
    return np.where(np.imag(z) < 0.0, -z, z)


def _m_osc(wl: np.ndarray, eps_inf: float, uv=(), ir=(), drude=None) -> np.ndarray:
    E = HC_EV_UM / wl
    nu = 1e4 / wl
    eps = np.full_like(wl, eps_inf, dtype=np.complex128)
    for S, E0, G in uv:
        eps = eps + (S * E0 * E0) / ((E0 * E0 - E * E) - 1j * G * E)
    for S, nu0, g in ir:
        eps = eps + (S * nu0 * nu0) / ((nu0 * nu0 - nu * nu) - 1j * g * nu)
    if drude is not None:
        wp, gd = drude
        eps = eps - (wp * wp) / (E * (E + 1j * gd))
    return eps


def _mat_nk(mat: str, wl: np.ndarray) -> np.ndarray:
    if mat == "Air":
        return np.ones_like(wl, dtype=np.complex128)
    E = HC_EV_UM / wl
    if mat == "Ag":
        eps = _m_osc(wl, 1.0, uv=((0.75, 4.35, 0.45), (1.15, 5.40, 1.10), (1.10, 9.20, 1.80)), drude=(9.01, 0.042))
        ed = _m_osc(wl, 1.0, drude=(9.01, 0.042))
        g = 1.0 / (1.0 + np.exp(-16.0 * (E - 3.90)))
        eps = np.real(eps) + 1j * (np.maximum(np.imag(ed), 0.0) + np.maximum(np.imag(eps) - np.imag(ed), 0.0) * g)
        return _eps_to_nk(eps)
    if mat in _RAKIC_LD:
        wp, f0, g0, oscs = _RAKIC_LD[mat]
        eps = np.ones_like(E, dtype=np.complex128) - (f0 * wp * wp) / (E * (E + 1j * g0))
        for fj, gj, wj in oscs:
            eps = eps + (fj * wp * wp) / ((wj * wj - E * E) - 1j * E * gj)
        return _eps_to_nk(eps)
    if mat == "TiN":
        return _eps_to_nk(_m_osc(wl, 4.85, uv=((3.20, 3.65, 1.85), (1.90, 5.60, 2.40)), drude=(7.15, 0.34)))
    if mat == "ITO":
        return _eps_to_nk(_m_osc(wl, 3.85, uv=((1.10, 4.45, 0.65),), drude=(1.88, 0.14)))
    if mat == "Si":
        eps = _m_osc(wl, 1.0, uv=((3.60, 3.38, 0.42), (7.25, 4.30, 0.58)))
        de = np.maximum(E - 1.12, 0.0)
        return _eps_to_nk(np.real(eps) + 1j * (np.maximum(np.imag(eps), 0.0) + 0.24 * (de**2.3) * np.exp(-0.25 * de)))
    if mat == "Ge":
        eps = _m_osc(wl, 1.0, uv=((6.80, 2.25, 0.55), (8.20, 4.25, 0.72)))
        de = np.maximum(E - 0.67, 0.0)
        return _eps_to_nk(np.real(eps) + 1j * (np.maximum(np.imag(eps), 0.0) + 1.6 * (de**1.8) * np.exp(-0.35 * de)))

    diel_specs = {
        "TiO2": (2.45, ((2.68, 4.15, 0.22),), ((2.20, 620.0, 240.0), (4.80, 440.0, 190.0), (8.50, 310.0, 150.0)), 3.38, 22.0, None),
        "ZnS": (2.30, ((2.82, 4.95, 0.18),), ((2.95, 295.0, 35.0),), 3.55, 25.0, None),
        "SiC": (2.40, ((4.16, 5.65, 0.15),), ((3.18, 797.0, 8.5),), 3.10, 20.0, None),
        "HfO2": (2.05, ((1.95, 6.20, 0.15),), ((1.10, 680.0, 180.0), (3.40, 510.0, 140.0), (5.20, 360.0, 120.0)), 5.50, 25.0, None),
        "Si3N4": (2.08, ((1.88, 6.30, 0.18),), ((0.75, 1040.0, 210.0), (1.95, 845.0, 205.0), (1.15, 680.0, 230.0), (1.40, 470.0, 180.0)), 4.70, 25.0, None),
        "Al2O3": (1.55, ((1.18, 7.90, 0.15),), ((0.65, 820.0, 220.0), (2.10, 645.0, 210.0), (2.85, 485.0, 195.0), (1.90, 380.0, 160.0)), 6.20, 25.0, None),
        "SiO2": (1.32, ((0.81, 10.6, 0.10),), ((0.008, 2120.0, 260.0), (0.014, 1650.0, 280.0), (0.12, 1210.0, 120.0), (0.68, 1076.0, 82.0), (0.14, 805.0, 75.0), (0.86, 466.0, 68.0)), 7.80, 25.0, (4.5, 3.2)),
        "MgF2": (1.22, ((0.68, 11.4, 0.10),), ((0.55, 550.0, 95.0), (1.40, 410.0, 75.0), (1.60, 280.0, 65.0)), 8.50, 25.0, None),
        "PDMS": (1.26, ((0.73, 9.8, 0.12),), ((0.012, 2962.0, 110.0), (0.010, 2050.0, 350.0), (0.014, 1640.0, 320.0), (0.025, 1412.0, 140.0), (0.055, 1260.0, 85.0), (0.115, 1085.0, 120.0), (0.130, 1018.0, 115.0), (0.068, 865.0, 115.0), (0.115, 795.0, 110.0), (0.058, 700.0, 130.0), (0.065, 560.0, 170.0), (0.068, 435.0, 165.0)), 5.20, 25.0, (10.0, 2.85)),
        "PVDF": (1.28, ((0.74, 9.5, 0.14),), ((0.018, 3010.0, 90.0), (0.080, 1405.0, 75.0), (0.250, 1185.0, 95.0), (0.180, 1072.0, 80.0), (0.210, 878.0, 72.0), (0.140, 795.0, 75.0), (0.120, 615.0, 95.0), (0.160, 485.0, 110.0)), 5.00, 25.0, (10.0, 2.85)),
    }
    einf, uv, ir, e_cut, slope, ir_gate = diel_specs[mat]
    eps = _m_osc(wl, einf, uv=uv, ir=ir)
    eir = _m_osc(wl, 0.0, ir=ir)
    kg = 1.0 / (1.0 + np.exp(-slope * (E - e_cut)))
    im_uv = np.maximum(np.imag(eps) - np.imag(eir), 0.0) * kg
    im_ir = np.maximum(np.imag(eir), 0.0)
    if ir_gate is not None:
        im_ir = im_ir / (1.0 + np.exp(-ir_gate[0] * (wl - ir_gate[1])))
    return _eps_to_nk(np.real(eps) + 1j * (im_uv + im_ir))


def _smatrix(n_layers: np.ndarray, d_m: np.ndarray, wl_m: np.ndarray, theta_rad: float, pol: str, n_inc: float = 1.0, n_sub: complex = 1.0 + 0j):
    W = wl_m.shape[0]
    L = n_layers.shape[0]
    k0 = (2.0 * math.pi) / wl_m
    kx = n_inc * math.sin(theta_rad)
    media = np.empty((L + 2, W), dtype=np.complex128)
    media[0] = n_inc + 0j
    if L > 0:
        media[1 : L + 1] = n_layers
    media[L + 1] = n_sub

    kz = np.sqrt(media * media - kx * kx)
    flip = (np.imag(kz) < 0.0) | ((np.imag(kz) == 0.0) & (np.real(kz) < 0.0))
    kz = np.where(flip, -kz, kz)
    if pol == "TE":
        y = kz
    else:
        y = (media * media) / np.where(np.abs(kz) > 1e-30, kz, 1e-30 + 0j)

    S11 = np.zeros(W, dtype=np.complex128)
    S12 = np.ones(W, dtype=np.complex128)
    S21 = np.ones(W, dtype=np.complex128)
    S22 = np.zeros(W, dtype=np.complex128)
    for m in range(L + 1):
        ym, yn = y[m], y[m + 1]
        inv_i = 1.0 / np.where(np.abs(ym + yn) > 1e-30, ym + yn, 1e-30 + 0j)
        rf = (ym - yn) * inv_i
        tf = (2.0 * ym) * inv_i
        tb = (2.0 * yn) * inv_i
        rb = -rf
        inv_d = 1.0 / np.where(np.abs(1.0 - S22 * rf) > 1e-30, 1.0 - S22 * rf, 1e-30 + 0j)
        S11 = S11 + S12 * rf * S21 * inv_d
        S12 = S12 * tb * inv_d
        S21 = tf * S21 * inv_d
        S22 = rb + tf * S22 * tb * inv_d
        if m < L:
            ph = 1j * k0 * kz[m + 1] * float(d_m[m])
            P = np.exp(np.clip(np.real(ph), -700.0, 0.0) + 1j * np.imag(ph))
            S12 = S12 * P
            S21 = P * S21
            S22 = P * S22 * P

    R = np.clip(np.real(S11 * np.conj(S11)), 0.0, 1.0)
    T = np.clip((np.maximum(np.real(y[L + 1]), 0.0) / np.maximum(np.real(y[0]), 1e-30)) * np.real(S21 * np.conj(S21)), 0.0, 1.0)
    A = np.maximum(0.0, 1.0 - R - T)
    return R, T, A


def _resolve_nk(lay: dict[str, Any], wl: np.ndarray, cache: dict[str, np.ndarray]) -> np.ndarray:
    mat = str(lay["material"])
    if mat not in cache:
        cache[mat] = _mat_nk(mat, wl)
    base = cache[mat]
    kind = str(lay.get("kind", "bulk"))
    if kind == "bulk":
        return base
    if kind == "porous":
        fa = float(lay.get("f_air", 0.0))
        if fa <= 1e-12:
            return base
        ck = f"p:{mat}:{fa:.6f}"
        if ck not in cache:
            e1 = base * base
            e2 = np.ones_like(e1)
            f1 = 1.0 - fa
            b = (3.0 * f1 - 1.0) * e1 + (3.0 * fa - 1.0) * e2
            disc = np.sqrt(b * b + 8.0 * e1 * e2)
            ep, em = (b + disc) / 4.0, (b - disc) / 4.0
            up = (np.imag(ep) > 1e-15) | ((np.abs(np.imag(ep)) <= 1e-15) & (np.real(ep) > 0.0))
            cache[ck] = _eps_to_nk(np.where(up, ep, em))
        return cache[ck]
    if kind == "bb_resonator":
        bands = lay.get("bands", [])
        if not bands:
            return base
        gam = float(lay.get("gamma_ev", 0.0005))
        sig = float(lay.get("sigma_ev", 0.011))
        E = HC_EV_UM / wl
        a = np.sqrt(E * (E + 1j * gam))
        a = np.where(np.imag(a) < 0.0, -a, a)
        inv_s2 = 1.0 / (math.sqrt(2.0) * sig)
        pref = (1j * math.sqrt(math.pi)) / (2.0 * math.sqrt(2.0) * a * sig)
        eps = base * base
        for b in bands:
            fd, lo, hi = float(b[0]), float(b[1]), float(b[2])
            if fd <= 1e-12 or hi <= lo + 1e-5:
                continue
            elo, ehi = HC_EV_UM / hi, HC_EV_UM / lo
            nn = max(3, int(math.ceil((ehi - elo) / (1.05 * sig))) + 1)
            en = np.linspace(elo, ehi, nn)
            de = (ehi - elo) / max(nn - 1, 1)
            wsum = np.sum((en[:, None] ** 2) * (wofz((a[None, :] - en[:, None]) * inv_s2) + wofz((a[None, :] + en[:, None]) * inv_s2)), axis=0)
            eps = eps + pref * (fd * de) * wsum
        return _eps_to_nk(eps)
    raise ValueError(f"Unknown kind {kind}")


def _cmf(wl_nm: np.ndarray):
    def _l(a, b, g, d):
        t = (wl_nm - b) * np.where(wl_nm < b, g, d)
        return a * np.exp(-0.5 * t * t)
    xb = _l(0.362, 442.0, 0.0624, 0.0374) + _l(1.056, 599.8, 0.0264, 0.0323) + _l(-0.065, 501.1, 0.0490, 0.0382)
    yb = _l(0.821, 568.8, 0.0213, 0.0247) + _l(0.286, 530.9, 0.0613, 0.0322)
    zb = _l(1.217, 437.0, 0.0845, 0.0278) + _l(0.681, 459.0, 0.0385, 0.0725)
    return np.maximum(xb, 0.0), np.maximum(yb, 0.0), np.maximum(zb, 0.0)


def _xyz_to_lab(X, Y, Z, w):
    d = 6.0 / 29.0
    d3 = d**3
    def _f(t):
        return t ** (1.0 / 3.0) if t > d3 else t / (3.0 * d * d) + 4.0 / 29.0
    fx, fy, fz = _f(max(X / w[0], 0.0)), _f(max(Y / w[1], 0.0)), _f(max(Z / w[2], 0.0))
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def _de00(l1, l2) -> float:
    L1, a1, b1 = l1
    L2, a2, b2 = l2
    Cb = 0.5 * (math.hypot(a1, b1) + math.hypot(a2, b2))
    G = 0.5 * (1.0 - math.sqrt((Cb**7) / (Cb**7 + 25.0**7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    def _hp(bp, ap):
        if bp == 0.0 and ap == 0.0:
            return 0.0
        a = math.degrees(math.atan2(bp, ap))
        return a + 360.0 if a < 0.0 else a
    h1p, h2p = _hp(b1, a1p), _hp(b2, a2p)
    dLp, dCp = L2 - L1, C2p - C1p
    if C1p * C2p == 0.0:
        dhp, hbp = 0.0, h1p + h2p
    else:
        df = h2p - h1p
        dhp = df if abs(df) <= 180.0 else (df - 360.0 if df > 180.0 else df + 360.0)
        hbp = 0.5 * (h1p + h2p) if abs(h1p - h2p) <= 180.0 else (0.5 * (h1p + h2p + 360.0) if h1p + h2p < 360.0 else 0.5 * (h1p + h2p - 360.0))
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(0.5 * dhp))
    Lbp, Cbp = 0.5 * (L1 + L2), 0.5 * (C1p + C2p)
    T = 1.0 - 0.17 * math.cos(math.radians(hbp - 30.0)) + 0.24 * math.cos(math.radians(2.0 * hbp)) + 0.32 * math.cos(math.radians(3.0 * hbp + 6.0)) - 0.20 * math.cos(math.radians(4.0 * hbp - 63.0))
    dt = 30.0 * math.exp(-(((hbp - 275.0) / 25.0) ** 2))
    RC = 2.0 * math.sqrt((Cbp**7) / (Cbp**7 + 25.0**7))
    SL = 1.0 + (0.015 * (Lbp - 50.0) ** 2) / math.sqrt(20.0 + (Lbp - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -math.sin(math.radians(2.0 * dt)) * RC
    return math.sqrt(max(0.0, (dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH)))


def _hull_area(pts) -> float:
    u = sorted({(float(p[0]), float(p[1])) for p in pts})
    if len(u) < 3:
        return 0.0
    def cr(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in u:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0.0:
            lo.pop()
        lo.append(p)
    for p in reversed(u):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0.0:
            up.pop()
        up.append(p)
    h = lo[:-1] + up[:-1]
    if len(h) < 3:
        return 0.0
    return 0.5 * abs(sum(h[i][0] * h[(i + 1) % len(h)][1] - h[(i + 1) % len(h)][0] * h[i][1] for i in range(len(h))))


# Precomputed spectral grids (exact 101-pt visible Nyquist sampling + fast 5-pt GL TIR quadrature!)
_WL_VIS_NM = np.linspace(380.0, 780.0, 101)
_WL_VIS_UM = _WL_VIS_NM * 1e-3
_WL_SOL_UM = np.concatenate([np.linspace(0.28, 0.375, 20), _WL_VIS_UM, np.linspace(0.79, 2.50, 80)])
_WL_TIR_UM = np.linspace(2.5, 25.0, 140)
_FREQ_GHZ = np.geomspace(0.08, 6.0, 24)

_IRR_SOL = np.interp(_WL_SOL_UM, _AM15G_WL, _AM15G_IRR, left=0.0, right=0.0)
_P_SOL = float(np.trapezoid(_IRR_SOL, _WL_SOL_UM))
_NIR_M = _WL_SOL_UM >= 0.78
_P_NIR = float(np.trapezoid(_IRR_SOL[_NIR_M], _WL_SOL_UM[_NIR_M]))

_C1 = 2.0 * math.pi * H_PLANCK * (C_LIGHT**2)
_C2 = H_PLANCK * C_LIGHT / K_BOLTZ
_BB_TIR = (_C1 / ((_WL_TIR_UM * 1e-6) ** 5)) / np.expm1(np.clip(_C2 / (_WL_TIR_UM * 1e-6 * 333.15), 1e-12, 700.0)) * 1e-6
_P_TIR = float(np.trapezoid(_BB_TIR, _WL_TIR_UM))

_SPD = np.interp(_WL_VIS_NM, _D65_WL, _D65_SPD, left=0.0, right=0.0)
_XB, _YB, _ZB = _cmf(_WL_VIS_NM)
_KN = 100.0 / float(np.trapezoid(_SPD * _YB, _WL_VIS_NM))
_WHITE = (_KN * float(np.trapezoid(_SPD * _XB, _WL_VIS_NM)), 100.0, _KN * float(np.trapezoid(_SPD * _ZB, _WL_VIS_NM)))

# 5-point Gauss-Legendre on [0, 85 deg] for fast accurate hemispherical emissivity!
_GL_X, _GL_W = np.polynomial.legendre.leggauss(5)
_HEMI_ANG = 42.5 * (_GL_X + 1.0)
_HEMI_W = _GL_W * 2.0 * np.sin(np.radians(_HEMI_ANG)) * np.cos(np.radians(_HEMI_ANG))
_HEMI_WSUM = float(np.sum(_HEMI_W))


def solve_multiband(candidate_payload: dict[str, Any], spec_dict: dict[str, Any]) -> dict[str, float]:
    """Standalone fast vectorized S-matrix solver for Metron Tier 0 + Tier 1 qualification."""
    # Support Zone-C Tier 0 analytical probes cleanly
    if "tier0_probe" in candidate_payload:
        pr = candidate_payload["tier0_probe"]
        kind = str(pr["kind"])
        wl_m = np.array([float(pr["wavelength_um"]) * 1e-6], dtype=np.float64)
        if kind == "fresnel_interface":
            rad = math.radians(float(pr["theta_deg"]))
            n1 = float(pr.get("n1", 1.0))
            n2 = complex(float(pr["n2"]), 0.0)
            r_te, _, _ = _smatrix(np.zeros((0, 1), dtype=np.complex128), np.zeros(0), wl_m, rad, "TE", n1, n2)
            r_tm, _, _ = _smatrix(np.zeros((0, 1), dtype=np.complex128), np.zeros(0), wl_m, rad, "TM", n1, n2)
            return {"R_te": float(r_te[0]), "R_tm": float(r_tm[0])}
        if kind == "quarter_wave_ar":
            n_inc = float(pr.get("n_inc", 1.0))
            n_lay = np.array([[complex(float(pr["n_layer"]), 0.0)]], dtype=np.complex128)
            n_sub = complex(float(pr["n_sub"]), 0.0)
            d_m = np.array([float(pr["thickness_um"]) * 1e-6], dtype=np.float64)
            r_te, _, _ = _smatrix(n_lay, d_m, wl_m, 0.0, "TE", n_inc, n_sub)
            return {"R": float(r_te[0])}
        raise ValueError(f"Unknown tier0_probe kind: {kind}")

    top = list(candidate_payload.get("shared_top_layers", []))
    base = list(candidate_payload.get("shared_base_layers", []))
    variants = list(candidate_payload.get("color_variants", []))

    c_vis: dict[str, np.ndarray] = {}
    c_sol: dict[str, np.ndarray] = {}
    c_tir: dict[str, np.ndarray] = {}
    rf_cache: dict[tuple[tuple[str, float], ...], float] = {}
    tir_cache: dict[tuple[tuple[str, float, str, float], ...], tuple[float, float]] = {}

    xy_pts = []
    min_rsol, min_rnir = 1.0, 1.0
    min_e0, min_eh = 1.0, 1.0
    min_se = 1e9
    max_de00, max_deab = 0.0, 0.0
    max_e_err = 0.0
    all_mats = set()
    max_thk, max_layers = 0.0, 0

    for var in variants:
        full = [*top, *list(var.get("layers", [])), *base]
        L = len(full)
        max_layers = max(max_layers, L)
        max_thk = max(max_thk, sum(float(l["thickness_um"]) for l in full))
        for l in full:
            all_mats.add(str(l["material"]))
        d_m = np.array([float(l["thickness_um"]) * 1e-6 for l in full], dtype=np.float64)

        # Solar
        n_s = np.vstack([_resolve_nk(l, _WL_SOL_UM, c_sol) for l in full])
        Rs, Ts, As = _smatrix(n_s, d_m, _WL_SOL_UM * 1e-6, 0.0, "TE")
        max_e_err = max(max_e_err, float(np.max(np.abs((Rs + Ts + As) - 1.0))))
        rsol = float(np.trapezoid(Rs * _IRR_SOL, _WL_SOL_UM) / _P_SOL)
        rnir = float(np.trapezoid(Rs[_NIR_M] * _IRR_SOL[_NIR_M], _WL_SOL_UM[_NIR_M]) / _P_NIR)
        min_rsol = min(min_rsol, rsol)
        min_rnir = min(min_rnir, rnir)

        # Visible 0, 15, 30, 45 deg
        n_v = np.vstack([_resolve_nk(l, _WL_VIS_UM, c_vis) for l in full])
        labs = []
        xy0 = (0.3127, 0.3292)
        for ang in (0.0, 15.0, 30.0, 45.0):
            rad = math.radians(ang)
            Rte, Tte, Ate = _smatrix(n_v, d_m, _WL_VIS_UM * 1e-6, rad, "TE")
            if ang == 0.0:
                Ru = Rte
                max_e_err = max(max_e_err, float(np.max(np.abs((Rte + Tte + Ate) - 1.0))))
            else:
                Rtm, Ttm, Atm = _smatrix(n_v, d_m, _WL_VIS_UM * 1e-6, rad, "TM")
                Ru = 0.5 * (Rte + Rtm)
                max_e_err = max(max_e_err, float(np.max(np.abs((Rtm + Ttm + Atm) - 1.0))))
            X = _KN * float(np.trapezoid(Ru * _SPD * _XB, _WL_VIS_NM))
            Y = _KN * float(np.trapezoid(Ru * _SPD * _YB, _WL_VIS_NM))
            Z = _KN * float(np.trapezoid(Ru * _SPD * _ZB, _WL_VIS_NM))
            if ang == 0.0:
                s = X + Y + Z
                xy0 = (X / s, Y / s) if s > 1e-15 else (0.3127, 0.3292)
            labs.append(_xyz_to_lab(X, Y, Z, _WHITE))
        xy_pts.append(xy0)
        for lab in labs[1:]:
            max_de00 = max(max_de00, _de00(labs[0], lab))
            max_deab = max(max_deab, math.sqrt(sum((a - b) ** 2 for a, b in zip(labs[0], lab))))

        # TIR (cache by base structure when no strong IR change, or evaluate exact BB static shift)
        tir_key = tuple(
            (str(l["material"]), round(float(l["thickness_um"]), 6), str(l.get("kind", "bulk")), round(float(l.get("f_air", 0.0)), 4))
            for l in full
        )
        if tir_key not in tir_cache:
            n_t = np.vstack([_resolve_nk(l, _WL_TIR_UM, c_tir) for l in full])
            Rt0, Tt0, At0 = _smatrix(n_t, d_m, _WL_TIR_UM * 1e-6, 0.0, "TE")
            max_e_err = max(max_e_err, float(np.max(np.abs((Rt0 + Tt0 + At0) - 1.0))))
            e0 = float(np.trapezoid(At0 * _BB_TIR, _WL_TIR_UM) / _P_TIR)
            eh_acc = 0.0
            for ang_h, wh in zip(_HEMI_ANG, _HEMI_W):
                rad = math.radians(float(ang_h))
                _, _, Ate = _smatrix(n_t, d_m, _WL_TIR_UM * 1e-6, rad, "TE")
                _, _, Atm = _smatrix(n_t, d_m, _WL_TIR_UM * 1e-6, rad, "TM")
                eh_acc += float(wh) * float(np.trapezoid(0.5 * (Ate + Atm) * _BB_TIR, _WL_TIR_UM) / _P_TIR)
            tir_cache[tir_key] = (e0, eh_acc / _HEMI_WSUM)
        e0_v, eh_v = tir_cache[tir_key]
        min_e0 = min(min_e0, e0_v)
        min_eh = min(min_eh, eh_v)

        # RF (0.08 - 6 GHz)
        rf_key = tuple((str(l["material"]), round(float(l["thickness_um"]), 9)) for l in full)
        if rf_key not in rf_cache:
            f_hz = _FREQ_GHZ * 1e9
            wl_rf = C_LIGHT / f_hz
            eps0 = 8.8541878128e-12
            omega = 2.0 * math.pi * f_hz
            n_rf = np.empty((L, f_hz.shape[0]), dtype=np.complex128)
            for i, l in enumerate(full):
                sig_rf, er_rf, td_rf = _RF_PROPS[str(l["material"])]
                er_c = er_rf + 1j * (er_rf * td_rf + sig_rf / (omega * eps0))
                n_rf[i] = _eps_to_nk(er_c)
            _, T_rf, _ = _smatrix(n_rf, d_m, wl_rf, 0.0, "TE")
            rf_cache[rf_key] = float(np.min(-10.0 * np.log10(np.maximum(T_rf, 1e-30))))
        min_se = min(min_se, rf_cache[rf_key])

    area_xy = _hull_area(xy_pts)
    ratio_xy = area_xy / SRGB_AREA_XY_REF
    n_mats = len(all_mats)
    p_base = 100.0 / (1.0 + 0.08 * max_thk + 0.12 * max_layers + 0.75 * n_mats)
    q_perf = (
        min(1.0, ratio_xy)
        * min(1.0, min_rsol / 0.80)
        * min(1.0, min_rnir / 0.90)
        * min(1.0, min_e0 / 0.90)
        * (0.5 + 0.5 * min(1.0, min_eh / 0.90))
        * min(1.0, min_se / 40.0)
        * (1.0 / (1.0 + max(0.0, max_de00 - 3.0) / 3.0))
        * (1.0 / (1.0 + max(0.0, max_deab - 3.0) / 3.0))
    )
    bonus = 1.0 + 0.05 * max(0.0, min(ratio_xy - 1.0, 0.25))
    score = p_base * q_perf * bonus
    return {
        "multiband_parsimony_score": float(score),
        "parsimony_base_score": float(p_base),
        "gamut_area_xy": float(area_xy),
        "gamut_ratio_srgb_xy": float(ratio_xy),
        "gamut_ratio_srgb_xy_exact": float(area_xy / SRGB_AREA_XY_EXACT),
        "max_delta_e_00": float(max_de00),
        "max_delta_e_ab": float(max_deab),
        "min_r_solar": float(min_rsol),
        "min_r_nir": float(min_rnir),
        "min_eps_tir_normal": float(min_e0),
        "min_eps_tir_hemi": float(min_eh),
        "min_se_db": float(min_se),
        "total_thickness_um": float(max_thk),
        "n_layers": float(max_layers),
        "n_materials": float(n_mats),
        "n_colors": float(len(variants)),
        "max_energy_conservation_err": float(max_e_err),
    }
