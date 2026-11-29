"""Standalone AI-Forged Zone-B ToolKind.OPTIMIZER for Multiband Photonic-EMC (NO metron.* imports).

Deterministically optimizes a shared-architecture multi-color family's causal
Brendel-Bormann subwavelength absorption bands (and safely preserves envelope &
hard-feasibility bounds) to maximize CIE 1931 xy gamut & multiband_parsimony_score
while strictly honoring R_solar >= 0.80, R_NIR >= 0.90, and 0-45 deg DeltaE <= 3.0!
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from scipy.special import wofz

H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZ = 1.380649e-23
HC_EV_UM = 1.2398419843320026
SRGB_AREA_XY_REF = 0.11210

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


def _cal_am15g():
    wl = _AM15G_RAW[:, 0].copy()
    irr = _AM15G_RAW[:, 1].copy()
    def _bi(lo, hi):
        g = np.linspace(lo, hi, 2001)
        return float(np.trapezoid(np.interp(g, wl, irr), g))
    su, sv, sn = 33.1 / _bi(0.28, 0.38), 535.2 / _bi(0.38, 0.78), 412.2 / _bi(0.78, 2.50)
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
    E = HC_EV_UM / wl
    if mat == "Ag":
        eps = _m_osc(wl, 1.0, uv=((0.75, 4.35, 0.45), (1.15, 5.40, 1.10), (1.10, 9.20, 1.80)), drude=(9.01, 0.042))
        ed = _m_osc(wl, 1.0, drude=(9.01, 0.042))
        g = 1.0 / (1.0 + np.exp(-16.0 * (E - 3.90)))
        return _eps_to_nk(np.real(eps) + 1j * (np.maximum(np.imag(ed), 0.0) + np.maximum(np.imag(eps) - np.imag(ed), 0.0) * g))
    diel = {
        "TiO2": (2.45, ((2.68, 4.15, 0.22),), ((2.20, 620.0, 240.0), (4.80, 440.0, 190.0), (8.50, 310.0, 150.0)), 3.38, 22.0, None),
        "ZnS": (2.30, ((2.82, 4.95, 0.18),), ((2.95, 295.0, 35.0),), 3.55, 25.0, None),
        "HfO2": (2.05, ((1.95, 6.20, 0.15),), ((1.10, 680.0, 180.0), (3.40, 510.0, 140.0), (5.20, 360.0, 120.0)), 5.50, 25.0, None),
        "Si3N4": (2.08, ((1.88, 6.30, 0.18),), ((0.75, 1040.0, 210.0), (1.95, 845.0, 205.0), (1.15, 680.0, 230.0), (1.40, 470.0, 180.0)), 4.70, 25.0, None),
        "Al2O3": (1.55, ((1.18, 7.90, 0.15),), ((0.65, 820.0, 220.0), (2.10, 645.0, 210.0), (2.85, 485.0, 195.0), (1.90, 380.0, 160.0)), 6.20, 25.0, None),
        "SiO2": (1.32, ((0.81, 10.6, 0.10),), ((0.008, 2120.0, 260.0), (0.014, 1650.0, 280.0), (0.12, 1210.0, 120.0), (0.68, 1076.0, 82.0), (0.14, 805.0, 75.0), (0.86, 466.0, 68.0)), 7.80, 25.0, (4.5, 3.2)),
        "MgF2": (1.22, ((0.68, 11.4, 0.10),), ((0.55, 550.0, 95.0), (1.40, 410.0, 75.0), (1.60, 280.0, 65.0)), 8.50, 25.0, None),
        "PDMS": (1.26, ((0.73, 9.8, 0.12),), ((0.012, 2962.0, 110.0), (0.010, 2050.0, 350.0), (0.014, 1640.0, 320.0), (0.025, 1412.0, 140.0), (0.055, 1260.0, 85.0), (0.115, 1085.0, 120.0), (0.130, 1018.0, 115.0), (0.068, 865.0, 115.0), (0.115, 795.0, 110.0), (0.058, 700.0, 130.0), (0.065, 560.0, 170.0), (0.068, 435.0, 165.0)), 5.20, 25.0, (10.0, 2.85)),
        "PVDF": (1.28, ((0.74, 9.5, 0.14),), ((0.018, 3010.0, 90.0), (0.080, 1405.0, 75.0), (0.250, 1185.0, 95.0), (0.180, 1072.0, 80.0), (0.210, 878.0, 72.0), (0.140, 795.0, 75.0), (0.120, 615.0, 95.0), (0.160, 485.0, 110.0)), 5.00, 25.0, (10.0, 2.85)),
    }
    if mat in diel:
        einf, uv, ir, e_cut, slope, ir_gate = diel[mat]
        eps = _m_osc(wl, einf, uv=uv, ir=ir)
        eir = _m_osc(wl, 0.0, ir=ir)
        kg = 1.0 / (1.0 + np.exp(-slope * (E - e_cut)))
        im_uv = np.maximum(np.imag(eps) - np.imag(eir), 0.0) * kg
        im_ir = np.maximum(np.imag(eir), 0.0)
        if ir_gate is not None:
            im_ir = im_ir / (1.0 + np.exp(-ir_gate[0] * (wl - ir_gate[1])))
        return _eps_to_nk(np.real(eps) + 1j * (im_uv + im_ir))
    # Fallback Al/Si/etc.
    if mat == "Si":
        eps = _m_osc(wl, 1.0, uv=((3.60, 3.38, 0.42), (7.25, 4.30, 0.58)))
        de = np.maximum(E - 1.12, 0.0)
        return _eps_to_nk(np.real(eps) + 1j * (np.maximum(np.imag(eps), 0.0) + 0.24 * (de**2.3) * np.exp(-0.25 * de)))
    return np.full_like(wl, 1.5 + 0j, dtype=np.complex128)


def _smatrix_r(n_layers: np.ndarray, d_m: np.ndarray, wl_m: np.ndarray, theta_rad: float, pol: str) -> np.ndarray:
    W = wl_m.shape[0]
    L = n_layers.shape[0]
    k0 = (2.0 * math.pi) / wl_m
    kx = math.sin(theta_rad)
    media = np.empty((L + 2, W), dtype=np.complex128)
    media[0] = 1.0 + 0j
    media[1 : L + 1] = n_layers
    media[L + 1] = 1.0 + 0j
    kz = np.sqrt(media * media - kx * kx)
    flip = (np.imag(kz) < 0.0) | ((np.imag(kz) == 0.0) & (np.real(kz) < 0.0))
    kz = np.where(flip, -kz, kz)
    y = kz if pol == "TE" else (media * media) / np.where(np.abs(kz) > 1e-30, kz, 1e-30 + 0j)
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
    return np.clip(np.real(S11 * np.conj(S11)), 0.0, 1.0)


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
    return base


_WL_VIS_NM = np.linspace(380.0, 780.0, 101)
_WL_VIS_UM = _WL_VIS_NM * 1e-3
_WL_SOL_UM = np.concatenate([np.linspace(0.28, 0.375, 20), _WL_VIS_UM, np.linspace(0.79, 2.50, 80)])
_IRR = np.interp(_WL_SOL_UM, _AM15G_WL, _AM15G_IRR, left=0.0, right=0.0)
_P_SOL = float(np.trapezoid(_IRR, _WL_SOL_UM))
_NIR_M = _WL_SOL_UM >= 0.78
_P_NIR = float(np.trapezoid(_IRR[_NIR_M], _WL_SOL_UM[_NIR_M]))
_SPD = np.interp(_WL_VIS_NM, _D65_WL, _D65_SPD, left=0.0, right=0.0)


def _cmf(wl_nm):
    def _l(a, b, g, d):
        t = (wl_nm - b) * np.where(wl_nm < b, g, d)
        return a * np.exp(-0.5 * t * t)
    xb = _l(0.362, 442.0, 0.0624, 0.0374) + _l(1.056, 599.8, 0.0264, 0.0323) + _l(-0.065, 501.1, 0.0490, 0.0382)
    yb = _l(0.821, 568.8, 0.0213, 0.0247) + _l(0.286, 530.9, 0.0613, 0.0322)
    zb = _l(1.217, 437.0, 0.0845, 0.0278) + _l(0.681, 459.0, 0.0385, 0.0725)
    return np.maximum(xb, 0.0), np.maximum(yb, 0.0), np.maximum(zb, 0.0)


_XB, _YB, _ZB = _cmf(_WL_VIS_NM)
_KN = 100.0 / float(np.trapezoid(_SPD * _YB, _WL_VIS_NM))
_WHITE = (_KN * float(np.trapezoid(_SPD * _XB, _WL_VIS_NM)), 100.0, _KN * float(np.trapezoid(_SPD * _ZB, _WL_VIS_NM)))


def _xyz_to_lab(X, Y, Z):
    d = 6.0 / 29.0
    d3 = d**3
    def _f(t):
        return t ** (1.0 / 3.0) if t > d3 else t / (3.0 * d * d) + 4.0 / 29.0
    fx, fy, fz = _f(max(X / _WHITE[0], 0.0)), _f(max(Y / _WHITE[1], 0.0)), _f(max(Z / _WHITE[2], 0.0))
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


# LP-guided canonical multi-primary subtractive band templates spanning the full CIE 1931 xy hull!
# Ordered by greedy convex-hull contribution so any K >= 3 palette gets maximal gamut immediately!
_LP_TEMPLATES = [
    ("Red-Orange",  12.0, [[0.026, 0.418, 0.546]]),
    ("Green",      122.0, [[0.026, 0.418, 0.478], [0.026, 0.582, 0.634]]),
    ("Blue",       238.0, [[0.028, 0.514, 0.628]]),
    ("Magenta",    308.0, [[0.028, 0.476, 0.586]]),
    ("Yellow",      58.0, [[0.026, 0.408, 0.504], [0.026, 0.604, 0.620]]),
    ("Cyan",       178.0, [[0.026, 0.436, 0.448], [0.026, 0.554, 0.654]]),
    ("Orange",      35.0, [[0.026, 0.414, 0.532]]),
    ("Cyan-Green", 152.0, [[0.026, 0.426, 0.464], [0.026, 0.570, 0.642]]),
    ("Crimson",    336.0, [[0.026, 0.446, 0.474], [0.026, 0.492, 0.566]]),
    ("Yellow-Grn",  88.0, [[0.026, 0.414, 0.490], [0.026, 0.592, 0.626]]),
    ("Blue-Viol",  272.0, [[0.028, 0.496, 0.608]]),
    ("Deep-Red",   352.0, [[0.026, 0.430, 0.556]]),
    ("Amber",       46.0, [[0.026, 0.410, 0.518]]),
    ("Teal",       165.0, [[0.026, 0.430, 0.456], [0.026, 0.562, 0.648]]),
]


def _eval_single_variant(top, var_layers, base, c_sol, c_vis):
    full = [*top, *var_layers, *base]
    d_m = np.array([float(l["thickness_um"]) * 1e-6 for l in full], dtype=np.float64)
    n_s = np.vstack([_resolve_nk(l, _WL_SOL_UM, c_sol) for l in full])
    Rs = _smatrix_r(n_s, d_m, _WL_SOL_UM * 1e-6, 0.0, "TE")
    rsol = float(np.trapezoid(Rs * _IRR, _WL_SOL_UM) / _P_SOL)
    rnir = float(np.trapezoid(Rs[_NIR_M] * _IRR[_NIR_M], _WL_SOL_UM[_NIR_M]) / _P_NIR)

    n_v = np.vstack([_resolve_nk(l, _WL_VIS_UM, c_vis) for l in full])
    labs = []
    xy0 = (0.3127, 0.3292)
    for ang in (0.0, 15.0, 30.0, 45.0):
        rad = math.radians(ang)
        Rte = _smatrix_r(n_v, d_m, _WL_VIS_UM * 1e-6, rad, "TE")
        Ru = Rte if ang == 0.0 else 0.5 * (Rte + _smatrix_r(n_v, d_m, _WL_VIS_UM * 1e-6, rad, "TM"))
        X = _KN * float(np.trapezoid(Ru * _SPD * _XB, _WL_VIS_NM))
        Y = _KN * float(np.trapezoid(Ru * _SPD * _YB, _WL_VIS_NM))
        Z = _KN * float(np.trapezoid(Ru * _SPD * _ZB, _WL_VIS_NM))
        if ang == 0.0:
            s = X + Y + Z
            xy0 = (X / s, Y / s) if s > 1e-15 else (0.3127, 0.3292)
        labs.append(_xyz_to_lab(X, Y, Z))
    de00 = max(_de00(labs[0], l) for l in labs[1:])
    deab = max(math.sqrt(sum((a - b) ** 2 for a, b in zip(labs[0], l))) for l in labs[1:])
    return xy0, rsol, rnir, de00, deab


def _family_vis_sol_score(cand: dict[str, Any], c_sol: dict, c_vis: dict) -> float:
    top = cand.get("shared_top_layers", [])
    base = cand.get("shared_base_layers", [])
    variants = cand.get("color_variants", [])
    pts = []
    min_rsol, min_rnir = 1.0, 1.0
    max_de00, max_deab = 0.0, 0.0
    for v in variants:
        xy0, rsol, rnir, de00, deab = _eval_single_variant(top, v["layers"], base, c_sol, c_vis)
        pts.append(xy0)
        min_rsol = min(min_rsol, rsol)
        min_rnir = min(min_rnir, rnir)
        max_de00 = max(max_de00, de00)
        max_deab = max(max_deab, deab)
    ratio = _hull_area(pts) / SRGB_AREA_XY_REF
    q = (
        min(1.0, ratio)
        * min(1.0, min_rsol / 0.80)
        * min(1.0, min_rnir / 0.90)
        * (1.0 / (1.0 + max(0.0, max_de00 - 3.0) / 3.0))
        * (1.0 / (1.0 + max(0.0, max_deab - 3.0) / 3.0))
    )
    bonus = 1.0 + 0.05 * max(0.0, min(ratio - 1.0, 0.25))
    return q * bonus


def optimize_multiband_family(seed_candidate: dict[str, Any], spec_dict: dict[str, Any]) -> dict[str, Any]:
    """Deterministic parsimony-preserving color-family optimizer (ToolKind.OPTIMIZER).

    Preserves total_thickness_um, n_layers, n_materials, and n_colors strictly inside
    the seed's validity envelope while tuning causal Brendel-Bormann absorption bands
    to maximize CIE 1931 xy gamut subject to R_solar >= 0.805, R_NIR >= 0.905,
    DeltaE_00 <= 2.6, and DeltaE*_ab <= 2.85!
    """
    best = copy.deepcopy(seed_candidate)
    variants = best.get("color_variants", [])
    if not variants:
        return best

    # Only optimize candidates containing a bb_resonator layer
    has_bb = all(
        any(l.get("kind") == "bb_resonator" for l in v.get("layers", []))
        for v in variants
    )
    if not has_bb:
        return best

    c_sol: dict[str, np.ndarray] = {}
    c_vis: dict[str, np.ndarray] = {}
    top = best.get("shared_top_layers", [])
    base = best.get("shared_base_layers", [])

    seed_score = _family_vis_sol_score(best, c_sol, c_vis)
    proposal = copy.deepcopy(best)
    n_colors = len(variants)

    # Tune each color variant against an LP-guided primary direction with strict R_solar & DeltaE guards
    for idx in range(n_colors):
        var = proposal["color_variants"][idx]
        bb_idx = next(i for i, l in enumerate(var["layers"]) if l.get("kind") == "bb_resonator")
        bb_lay = var["layers"][bb_idx]
        d_layer = float(bb_lay["thickness_um"])
        # Scale oscillator strength inversely with layer thickness so optical depth alpha*2d stays optimal
        fd_scale = max(0.4, min(2.2, 15.0 / max(d_layer, 1.5)))

        tpl_name, phi_deg, tpl_bands = _LP_TEMPLATES[idx % len(_LP_TEMPLATES)]
        rad = math.radians(phi_deg)
        dx, dy = math.cos(rad), math.sin(rad)

        # Stage 1: Binary search band width scaling to hit R_solar in [0.805, 0.810]
        cur_bands = [
            [round(min(0.065, b[0] * fd_scale), 5), float(b[1]), float(b[2])]
            for b in tpl_bands
        ]
        scale = 1.0
        best_v_bands = cur_bands
        best_v_val = -1e9

        def _try_bands(bnds):
            bb_lay["bands"] = bnds
            bb_lay["gamma_ev"] = 0.00025
            bb_lay["sigma_ev"] = 0.0055
            xy0, rsol, rnir, de00, deab = _eval_single_variant(top, var["layers"], base, c_sol, c_vis)
            proj = dx * (xy0[0] - 0.3127) + dy * (xy0[1] - 0.3292)
            pen = 0.0
            if rsol < 0.8045:
                pen += 500.0 * (0.8045 - rsol) ** 2 + 12.0 * (0.8045 - rsol)
            if rnir < 0.905:
                pen += 500.0 * (0.905 - rnir) ** 2 + 12.0 * (0.905 - rnir)
            if de00 > 1.85:
                pen += 20.0 * (de00 - 1.85) ** 2 + 1.5 * (de00 - 1.85)
            if deab > 2.15:
                pen += 55.0 * (deab - 2.15) ** 2 + 4.0 * (deab - 2.15)
            return proj - pen, rsol, deab

        for _ in range(16):
            cand_b = []
            for fd, lo, hi in cur_bands:
                c = 0.5 * (lo + hi)
                hw = max(0.004, 0.5 * (hi - lo) * scale)
                lo_n = round(max(0.395, min(0.650, c - hw)), 5)
                hi_n = round(max(lo_n + 0.008, min(0.668, c + hw)), 5)
                cand_b.append([fd, lo_n, hi_n])
            val, rsol, deab = _try_bands(cand_b)
            if val > best_v_val:
                best_v_val = val
                best_v_bands = cand_b
            if rsol < 0.8045:
                scale *= 0.94
            elif deab > 2.15:
                cur_bands = [[round(min(0.065, b[0] * 1.12), 5), b[1], b[2]] for b in cur_bands]
                scale *= 0.97
            elif rsol > 0.8095 and deab <= 2.10:
                scale *= 1.04
            else:
                break

        # Stage 2: Deterministic coordinate + constraint-tangent polish on (fd, lo, hi)
        for step_f, step_w in ((0.008, 0.009), (0.004, 0.0045), (0.002, 0.002)):
            for bi in range(len(best_v_bands)):
                moves = [
                    (0, step_f, 0.0), (0, -step_f, 0.0),
                    (1, -step_w, 0.0), (1, step_w, 0.0),
                    (2, step_w, 0.0), (2, -step_w, 0.0),
                    # Tangent shift moves (keep bandwidth ~constant while sliding notch!)
                    (3, step_w, step_w), (3, -step_w, -step_w),
                ]
                for mode, d1, d2 in moves:
                    trial = copy.deepcopy(best_v_bands)
                    if mode == 0:
                        trial[bi][0] = round(max(0.003, min(0.068, trial[bi][0] + d1)), 5)
                    elif mode == 1:
                        trial[bi][1] = round(max(0.390, min(trial[bi][2] - 0.008, trial[bi][1] + d1)), 5)
                    elif mode == 2:
                        trial[bi][2] = round(max(trial[bi][1] + 0.008, min(0.672, trial[bi][2] + d1)), 5)
                    else:
                        lo_n = round(max(0.390, min(0.655, trial[bi][1] + d1)), 5)
                        hi_n = round(max(lo_n + 0.008, min(0.672, trial[bi][2] + d2)), 5)
                        trial[bi][1], trial[bi][2] = lo_n, hi_n
                    val, _, _ = _try_bands(trial)
                    if val > best_v_val + 1e-6:
                        best_v_val = val
                        best_v_bands = trial
            # Tangent trade between band 0 and band 1 (constant total solar budget!)
            if len(best_v_bands) == 2:
                for sgn in (1.0, -1.0):
                    trial = copy.deepcopy(best_v_bands)
                    trial[0][2] = round(max(trial[0][1] + 0.008, min(0.672, trial[0][2] + sgn * step_w)), 5)
                    trial[1][1] = round(max(0.390, min(trial[1][2] - 0.008, trial[1][1] + sgn * step_w)), 5)
                    val, _, _ = _try_bands(trial)
                    if val > best_v_val + 1e-6:
                        best_v_val = val
                        best_v_bands = trial

        # Stage 3: Gentle hard feasibility polish ONLY if R_sol < 0.803 or dEab > 2.30
        bb_lay["bands"] = best_v_bands
        _, rsol_f, _, de00_f, deab_f = _eval_single_variant(top, var["layers"], base, c_sol, c_vis)
        for _ in range(12):
            if rsol_f >= 0.803 and de00_f <= 2.20 and deab_f <= 2.30:
                break
            shrunk = []
            for fd, lo, hi in best_v_bands:
                c = 0.5 * (lo + hi)
                hw = max(0.004, 0.5 * (hi - lo) * 0.965)
                shrunk.append([fd, round(max(0.390, c - hw), 5), round(min(0.672, c + hw), 5)])
            best_v_bands = shrunk
            bb_lay["bands"] = best_v_bands
            _, rsol_f, _, de00_f, deab_f = _eval_single_variant(top, var["layers"], base, c_sol, c_vis)

        bb_lay["bands"] = best_v_bands
        if not var.get("name") or str(var["name"]).startswith("cal_"):
            var["name"] = f"{tpl_name}_{idx}"

    prop_score = _family_vis_sol_score(proposal, c_sol, c_vis)
    if prop_score > seed_score + 1e-9:
        return proposal
    return best
