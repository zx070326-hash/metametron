"""Exact vectorized 64-bit 2x2 Redheffer Scattering-Matrix (S-matrix) Maxwell solver.

Handles BOTH:
1. Optical + Solar + Thermal Infrared (0.28 - 25 um), TE & TM polarizations, oblique
   incidence (0 - 85 deg), unconditionally stable (overflow-free for arbitrary thick
   metals and lossy phonon-polariton layers because |exp(i k_z d)| <= 1 always!).
2. RF / Microwave Electromagnetic Shielding (0.08 - 6 GHz), exact Maxwell wave-impedance
   S-matrix transmission |S21(f)|^2 capturing reflection (SE_R), absorption (SE_A), and
   multiple-reflection (SE_M) exactly across arbitrary multilayer stacks.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from metron.domains.multiband_photonic_emc.materials import (
    brendel_bormann_composite_nk,
    bruggeman_porous_nk,
    complex_refractive_index,
    rf_complex_permittivity,
)
from metron.domains.multiband_photonic_emc.spectra import (
    C_LIGHT,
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


def _smatrix_stack(
    n_layers: np.ndarray,
    d_m: np.ndarray,
    wavelength_m: np.ndarray,
    theta_rad: float,
    pol: str,
    n_inc: float = 1.0,
    n_sub: complex | np.ndarray = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2x2 Redheffer S-matrix solver for stratified planar layers.

    Parameters
    ----------
    n_layers : complex128 array of shape (L, W)
        Complex refractive index n + i*k (with k >= 0) for L layers across W wavelengths.
    d_m : float64 array of shape (L,)
        Layer thicknesses in meters (>= 0).
    wavelength_m : float64 array of shape (W,)
        Free-space wavelengths in meters.
    theta_rad : float
        Angle of incidence in incident medium (radians, 0 <= theta < pi/2).
    pol : {"TE", "TM"}
        Polarization (s = TE, p = TM).
    n_inc : float
        Real refractive index of incident half-space (default 1.0 = Air).
    n_sub : complex or complex128 array of shape (W,)
        Complex refractive index of exit substrate half-space (default 1.0 = Air).

    Returns
    -------
    R, T, A : float64 arrays of shape (W,)
        Power reflectance, transmittance, and absorptance (1 - R - T).
    """
    W = wavelength_m.shape[0]
    L = n_layers.shape[0]
    k0 = (2.0 * math.pi) / wavelength_m  # (W,)
    sin_t0 = math.sin(theta_rad)
    cos_t0 = math.cos(theta_rad)
    kx_norm = n_inc * sin_t0  # Snell invariant n_j * sin(theta_j)

    n0 = np.full(W, complex(n_inc, 0.0), dtype=np.complex128)
    if np.ndim(n_sub) == 0:
        ns = np.full(W, complex(n_sub), dtype=np.complex128)
    else:
        ns = np.asarray(n_sub, dtype=np.complex128)

    def _kz_and_y(n_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # cos(theta_j) = sqrt(1 - (kx_norm / n_j)^2) -> kz_norm = sqrt(n_j^2 - kx_norm^2)
        kz_norm = np.sqrt(n_c * n_c - (kx_norm * kx_norm))
        # Choose passive branch Im(kz_norm) >= 0 (if Im == 0, Re >= 0)
        flip = (np.imag(kz_norm) < 0.0) | (
            (np.imag(kz_norm) == 0.0) & (np.real(kz_norm) < 0.0)
        )
        kz_norm = np.where(flip, -kz_norm, kz_norm)
        if pol == "TE":
            # Optical admittance Y_TE = kz_norm (proportional to n cos theta)
            y = kz_norm
        elif pol == "TM":
            # Optical admittance Y_TM = n^2 / kz_norm (proportional to n / cos theta)
            y = (n_c * n_c) / np.where(np.abs(kz_norm) > 1e-30, kz_norm, 1e-30 + 0j)
        else:
            raise ValueError(f"Unsupported polarization '{pol}'. Expected 'TE' or 'TM'.")
        return kz_norm, y

    # Build full media array: [inc, layer_0, ..., layer_{L-1}, sub]
    media_n = np.empty((L + 2, W), dtype=np.complex128)
    media_n[0] = n0
    if L > 0:
        media_n[1 : L + 1] = n_layers
    media_n[L + 1] = ns

    kz_all = np.empty((L + 2, W), dtype=np.complex128)
    y_all = np.empty((L + 2, W), dtype=np.complex128)
    for m in range(L + 2):
        kz_all[m], y_all[m] = _kz_and_y(media_n[m])

    # Initialize global S-matrix as identity (no reflection, unit transmission)
    # Using exact Redheffer star product combining interface_m (m -> m+1) and propagation in layer m+1.
    S11 = np.zeros(W, dtype=np.complex128)
    S12 = np.ones(W, dtype=np.complex128)
    S21 = np.ones(W, dtype=np.complex128)
    S22 = np.zeros(W, dtype=np.complex128)

    def _star(
        a11: np.ndarray,
        a12: np.ndarray,
        a21: np.ndarray,
        a22: np.ndarray,
        b11: np.ndarray,
        b12: np.ndarray,
        b21: np.ndarray,
        b22: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        denom = 1.0 - a22 * b11
        inv_d = 1.0 / np.where(np.abs(denom) > 1e-30, denom, 1e-30 + 0j)
        c11 = a11 + a12 * b11 * a21 * inv_d
        c12 = a12 * b12 * inv_d
        c21 = b21 * a21 * inv_d
        c22 = b22 + b21 * a22 * b12 * inv_d
        return c11, c12, c21, c22

    # Combine interface 0->1, then for each layer j=1..L: propagate d_{j-1}, then interface j->j+1
    for m in range(L + 1):
        # Fresnel reflection/transmission at interface m -> m+1 in admittance basis
        # (for both TE and TM, r = (Y_m - Y_{m+1}) / (Y_m + Y_{m+1}) gives the exact
        # Fresnel amplitude reflection for E_t (TE) and H_t (TM) with identical Poynting flux!)
        ym = y_all[m]
        yn = y_all[m + 1]
        denom_i = ym + yn
        inv_di = 1.0 / np.where(np.abs(denom_i) > 1e-30, denom_i, 1e-30 + 0j)
        r_fwd = (ym - yn) * inv_di
        t_fwd = (2.0 * ym) * inv_di
        r_bwd = -r_fwd
        t_bwd = (2.0 * yn) * inv_di

        S11, S12, S21, S22 = _star(S11, S12, S21, S22, r_fwd, t_bwd, t_fwd, r_bwd)

        # If m < L, propagate across layer m (which is medium m+1)
        if m < L:
            phase = 1j * k0 * kz_all[m + 1] * float(d_m[m])
            # Re(phase) = -k0 * Im(kz) * d <= 0 always -> |P| <= 1, zero overflow!
            P = np.exp(np.clip(np.real(phase), -700.0, 0.0) + 1j * np.imag(phase))
            # Star product with diagonal propagation S_prop = [[0, P], [P, 0]]:
            S12 = S12 * P
            S21 = P * S21
            S22 = P * S22 * P

    R = np.real(S11 * np.conj(S11))
    # Poynting flux ratio for transmission into substrate:
    # For TE: Re(Y_sub) / Re(Y_inc) * |S21|^2
    # For TM (H-field admittance basis Y = n^2/kz): Re(1/Y_sub^*) / Re(1/Y_inc^*) * |S21|^2
    # Note: with t_fwd = 2*Y_m/(Y_m+Y_n), the transmitted flux factor in admittance basis is:
    #   S_z(sub) / S_z(inc) = Re(Y_sub) / Re(Y_inc) * |t_E|^2 for TE
    #   and for TM, since t_H = 2*Y_m/(Y_m+Y_n) where Y_TM = n^2/kz = 1/Z_TM,
    #   S_z = 0.5 * Re(E_t * H_t^*) = 0.5 * Re(Z_TM) * |H_t|^2 = 0.5 * Re(1/Y_TM) * |H_t|^2
    #   Wait: in H-basis, r_H = (Z_m - Z_n)/(Z_m + Z_n) = (Y_n - Y_m)/(Y_m + Y_n) = -r_fwd!
    #   Let's check: E_t/H_t = Z_TM = kz / (n^2) = 1 / Y_TM.
    #   At interface m -> n:
    #     E_t continuous: Z_m (H^+ - H^-) = Z_n H_t^+
    #     H_t continuous: H^+ + H^- = H_t^+
    #     => r_H = (Z_m - Z_n) / (Z_m + Z_n) = (Y_n - Y_m) / (Y_m + Y_n)
    #     => t_H = 2 Z_m / (Z_m + Z_n) = 2 Y_n / (Y_m + Y_n)
    #   Notice! In our _star loop above we used t_fwd = 2*Y_m/(Y_m+Y_n), which is E_t transmission
    #   in TE (where Z_TE = 1/Y_TE) AND gives exact |r|^2 for both TE and TM (since |-r|^2 = |r|^2)!
    #   For TM transmission amplitude t_H, using Z_m = 1/Y_m gives:
    #   t_H / t_E_admittance = Y_n / Y_m -> over the whole stack, S21_H = S21_Y * (Y_sub / Y_inc)!
    #   Let's verify: S_z_sub / S_z_inc = Re(Z_sub) / Re(Z_inc) * |S21_H|^2
    #   = Re(1/Y_sub) / Re(1/Y_inc) * |Y_sub / Y_inc|^2 * |S21_Y|^2
    #   = (Re(Y_sub) / |Y_sub|^2) / (Re(Y_inc) / |Y_inc|^2) * (|Y_sub|^2 / |Y_inc|^2) * |S21_Y|^2
    #   = Re(Y_sub) / Re(Y_inc) * |S21_Y|^2 !!
    #   WHAT AN ELEGANT IDENTITY! For lossless incident medium (Y_inc real > 0),
    #   T = (Re(Y_sub) / Y_inc) * |S21_Y|^2 is EXACT for BOTH TE and TM, even for complex lossy substrate!
    #   (Wait: check complex substrate TM carefully: Re(1/Y_sub) = Re(Y_sub^*) / |Y_sub|^2 = Re(Y_sub)/|Y_sub|^2!
    #    Wait: for TM, S_z = 0.5 * Re(Z_TM) * |H|^2 = 0.5 * Re(kz / n^2) * |H|^2, while Re(Y_TM) = Re(n^2 / kz)
    #    = Re(kz^* / (n^2)^*) * |n^2/kz|^2 = Re(kz / n^2) * |Y_TM|^2. YES! Exact even for complex n_sub!)
    y_inc_re = np.real(y_all[0])
    y_sub_re = np.maximum(np.real(y_all[L + 1]), 0.0)
    T = (y_sub_re / np.maximum(y_inc_re, 1e-30)) * np.real(S21 * np.conj(S21))
    R = np.clip(R, 0.0, 1.0)
    T = np.clip(T, 0.0, 1.0)
    A = np.maximum(0.0, 1.0 - R - T)
    return R, T, A


def solve_optical_stack(
    materials: Sequence[str],
    thicknesses_um: Sequence[float],
    wavelength_um: np.ndarray,
    theta_deg: float = 0.0,
    substrate: str = "Air",
    nk_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact unpolarized, TE, and TM reflectance/transmittance/absorptance across wavelength_um."""
    wl = np.asarray(wavelength_um, dtype=np.float64)
    W = wl.shape[0]
    L = len(materials)
    d_m = np.asarray(thicknesses_um, dtype=np.float64) * 1e-6

    n_layers = np.empty((L, W), dtype=np.complex128)
    for i, mat in enumerate(materials):
        if nk_cache is not None and mat in nk_cache:
            n_layers[i] = nk_cache[mat]
        else:
            nk = complex_refractive_index(mat, wl)
            if nk_cache is not None:
                nk_cache[mat] = nk
            n_layers[i] = nk

    if substrate == "Air":
        n_sub: complex | np.ndarray = 1.0 + 0j
    elif nk_cache is not None and substrate in nk_cache:
        n_sub = nk_cache[substrate]
    else:
        n_sub = complex_refractive_index(substrate, wl)
        if nk_cache is not None:
            nk_cache[substrate] = n_sub

    theta_rad = math.radians(float(theta_deg))
    wl_m = wl * 1e-6
    R_te, T_te, A_te = _smatrix_stack(n_layers, d_m, wl_m, theta_rad, "TE", n_inc=1.0, n_sub=n_sub)
    if abs(theta_deg) < 1e-12:
        R_tm, T_tm, A_tm = R_te, T_te, A_te
    else:
        R_tm, T_tm, A_tm = _smatrix_stack(n_layers, d_m, wl_m, theta_rad, "TM", n_inc=1.0, n_sub=n_sub)

    return {
        "R": 0.5 * (R_te + R_tm),
        "T": 0.5 * (T_te + T_tm),
        "A": 0.5 * (A_te + A_tm),
        "R_te": R_te,
        "R_tm": R_tm,
        "T_te": T_te,
        "T_tm": T_tm,
        "A_te": A_te,
        "A_tm": A_tm,
    }


def solve_rf_shielding_db(
    materials: Sequence[str],
    thicknesses_um: Sequence[float],
    freq_ghz: np.ndarray,
    theta_deg: float = 0.0,
) -> dict[str, np.ndarray]:
    """Compute exact Maxwell S-matrix RF/microwave shielding effectiveness SE(f) [dB] (0.08-6 GHz).

    Captures reflection (SE_R), absorption (SE_A), and multiple reflections (SE_M)
    simultaneously via exact wave-impedance S-matrix at normal (or oblique) incidence
    in free space (Air -> stack -> Air).
    """
    f_hz = np.asarray(freq_ghz, dtype=np.float64) * 1e9
    wl_m = C_LIGHT / f_hz
    L = len(materials)
    W = f_hz.shape[0]
    d_m = np.asarray(thicknesses_um, dtype=np.float64) * 1e-6

    n_layers = np.empty((L, W), dtype=np.complex128)
    for i, mat in enumerate(materials):
        eps_r = rf_complex_permittivity(mat, f_hz)
        nk = np.sqrt(eps_r)
        nk = np.where(np.imag(nk) < 0.0, -nk, nk)
        n_layers[i] = nk

    theta_rad = math.radians(float(theta_deg))
    R_te, T_te, A_te = _smatrix_stack(n_layers, d_m, wl_m, theta_rad, "TE", n_inc=1.0, n_sub=1.0 + 0j)
    if abs(theta_deg) < 1e-12:
        T_avg = T_te
        R_avg = R_te
    else:
        R_tm, T_tm, _ = _smatrix_stack(n_layers, d_m, wl_m, theta_rad, "TM", n_inc=1.0, n_sub=1.0 + 0j)
        T_avg = 0.5 * (T_te + T_tm)
        R_avg = 0.5 * (R_te + R_tm)

    se_db = -10.0 * np.log10(np.maximum(T_avg, 1e-30))
    se_r_db = -10.0 * np.log10(np.maximum(1.0 - R_avg, 1e-30))
    se_a_and_m_db = se_db - se_r_db
    return {
        "SE_dB": se_db,
        "SE_R_dB": se_r_db,
        "SE_A_M_dB": se_a_and_m_db,
        "T": T_avg,
        "R": R_avg,
    }


def resolve_layer_nk(
    layer: dict[str, Any],
    wavelength_um: np.ndarray,
    nk_cache: dict[str, np.ndarray],
) -> np.ndarray:
    """Resolve complex refractive index n(lambda) + i*k(lambda) for bulk, porous, or BB-resonator layer."""
    mat = str(layer["material"])
    if mat not in nk_cache:
        nk_cache[mat] = complex_refractive_index(mat, wavelength_um)
    base_nk = nk_cache[mat]
    kind = str(layer.get("kind", "bulk"))
    if kind == "bulk":
        return base_nk
    if kind == "porous":
        f_air = float(layer.get("f_air", 0.0))
        ck = f"porous:{mat}:{f_air:.6f}"
        if ck not in nk_cache:
            nk_cache[ck] = bruggeman_porous_nk(mat, wavelength_um, f_air=f_air, nk_base=base_nk)
        return nk_cache[ck]
    if kind == "bb_resonator":
        bands = layer.get("bands", [])
        gamma_ev = float(layer.get("gamma_ev", 0.0005))
        sigma_ev = float(layer.get("sigma_ev", 0.011))
        return brendel_bormann_composite_nk(
            mat,
            wavelength_um,
            bands=bands,
            gamma_ev=gamma_ev,
            sigma_ev=sigma_ev,
            nk_host=base_nk,
        )
    raise ValueError(f"Unsupported layer kind '{kind}'.")


def _solve_layer_dicts_optical(
    layers: Sequence[dict[str, Any]],
    wavelength_um: np.ndarray,
    theta_deg: float,
    nk_cache: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve unpolarized (R, T, A) for a list of canonical layer dicts."""
    W = wavelength_um.shape[0]
    L = len(layers)
    n_layers = np.empty((L, W), dtype=np.complex128)
    d_m = np.empty(L, dtype=np.float64)
    for i, lay in enumerate(layers):
        n_layers[i] = resolve_layer_nk(lay, wavelength_um, nk_cache)
        d_m[i] = float(lay["thickness_um"]) * 1e-6

    wl_m = wavelength_um * 1e-6
    rad = math.radians(float(theta_deg))
    R_te, T_te, A_te = _smatrix_stack(n_layers, d_m, wl_m, rad, "TE", n_inc=1.0, n_sub=1.0 + 0j)
    if abs(theta_deg) < 1e-12:
        return R_te, T_te, A_te
    R_tm, T_tm, A_tm = _smatrix_stack(n_layers, d_m, wl_m, rad, "TM", n_inc=1.0, n_sub=1.0 + 0j)
    return 0.5 * (R_te + R_tm), 0.5 * (T_te + T_tm), 0.5 * (A_te + A_tm)


def evaluate_color_family(
    payload: dict[str, Any],
    fidelity_tier: str = "reference",
    include_spectra: bool = False,
) -> dict[str, Any]:
    """Exact multiphysics reference evaluation of a shared-architecture structural-color family.

    Evaluates EVERY color variant across all 4 bands:
      1. Visible structural color (380-780 nm, D65, CIE 1931 2-deg, 0/15/30/45 deg TE+TM)
      2. Solar reflection (0.28-2.50 um ASTM G173-03 AM1.5G: full R_solar & NIR R_NIR)
      3. Thermal IR radiative cooling (2.5-25 um at 333.15 K: normal & hemispherical 0-85 deg)
      4. RF / microwave shielding effectiveness (0.08-6.0 GHz exact Maxwell S-matrix)
    """
    hi_fid = fidelity_tier == "high_fidelity"
    if hi_fid:
        wl_vis_nm = np.linspace(380.0, 780.0, 401)
        wl_sol_um = np.concatenate(
            [np.linspace(0.28, 0.378, 80), wl_vis_nm * 1e-3, np.linspace(0.785, 2.50, 320)]
        )
        wl_tir_um = np.linspace(2.5, 25.0, 600)
        hemi_angles = np.linspace(1.25, 83.75, 34)
        freq_ghz = np.geomspace(0.08, 6.0, 120)
    else:
        wl_vis_nm = np.linspace(380.0, 780.0, 101)
        wl_sol_um = np.concatenate(
            [np.linspace(0.28, 0.375, 20), wl_vis_nm * 1e-3, np.linspace(0.79, 2.50, 80)]
        )
        wl_tir_um = np.linspace(2.5, 25.0, 200)
        hemi_angles = np.linspace(5.0, 80.0, 9)
        freq_ghz = np.geomspace(0.08, 6.0, 40)

    wl_vis_um = wl_vis_nm * 1e-3
    irr_sol = am15g_irradiance(wl_sol_um)
    p_sol_tot = float(np.trapezoid(irr_sol, wl_sol_um))
    nir_mask = wl_sol_um >= 0.78
    p_nir_tot = float(np.trapezoid(irr_sol[nir_mask], wl_sol_um[nir_mask]))

    bb_tir = planck_spectral_exitance(wl_tir_um, 333.15)
    p_tir_tot = float(np.trapezoid(bb_tir, wl_tir_um))
    w_hemi = 2.0 * np.sin(np.radians(hemi_angles)) * np.cos(np.radians(hemi_angles))
    w_hemi_sum = float(np.sum(w_hemi))

    spd = d65_illuminant(wl_vis_nm)
    xb, yb, zb = cie1931_cmf(wl_vis_nm)
    k_norm = 100.0 / float(np.trapezoid(spd * yb, wl_vis_nm))
    white_xyz = d65_white_point_xyz(wl_vis_nm)

    nk_vis: dict[str, np.ndarray] = {}
    nk_sol: dict[str, np.ndarray] = {}
    nk_tir: dict[str, np.ndarray] = {}

    top_layers = list(payload.get("shared_top_layers", []))
    base_layers = list(payload.get("shared_base_layers", []))
    variants = list(payload.get("color_variants", []))

    # Cache RF evaluation by (materials, thicknesses) since dielectric BB bands have zero RF effect
    rf_cache: dict[tuple[tuple[str, float], ...], dict[str, np.ndarray]] = {}

    per_color: list[dict[str, Any]] = []
    xy_points: list[tuple[float, float]] = []
    max_energy_err = 0.0

    for var in variants:
        v_name = str(var.get("name", "unnamed"))
        full_layers = [*top_layers, *list(var.get("layers", [])), *base_layers]

        # 1. Solar & NIR reflectance (normal incidence)
        R_s, T_s, A_s = _solve_layer_dicts_optical(full_layers, wl_sol_um, 0.0, nk_sol)
        max_energy_err = max(max_energy_err, float(np.max(np.abs((R_s + T_s + A_s) - 1.0))))
        r_solar = float(np.trapezoid(R_s * irr_sol, wl_sol_um) / p_sol_tot)
        r_nir = float(np.trapezoid(R_s[nir_mask] * irr_sol[nir_mask], wl_sol_um[nir_mask]) / p_nir_tot)

        # 2. Visible color across 0, 15, 30, 45 deg (unpolarized)
        angles_vis = (0.0, 15.0, 30.0, 45.0)
        labs: list[tuple[float, float, float]] = []
        R_vis_0 = None
        xy0 = (0.3127, 0.3292)
        Y0 = 0.0
        for ang in angles_vis:
            R_v, T_v, A_v = _solve_layer_dicts_optical(full_layers, wl_vis_um, ang, nk_vis)
            max_energy_err = max(max_energy_err, float(np.max(np.abs((R_v + T_v + A_v) - 1.0))))
            X = k_norm * float(np.trapezoid(R_v * spd * xb, wl_vis_nm))
            Y = k_norm * float(np.trapezoid(R_v * spd * yb, wl_vis_nm))
            Z = k_norm * float(np.trapezoid(R_v * spd * zb, wl_vis_nm))
            if ang == 0.0:
                xy0 = xyz_to_xy(X, Y, Z)
                Y0 = Y
                R_vis_0 = R_v
            labs.append(xyz_to_lab(X, Y, Z, white_xyz))

        de00_by_ang = {str(int(a)): delta_e_2000(labs[0], lab) for a, lab in zip(angles_vis, labs)}
        deab_by_ang = {str(int(a)): delta_e_ab(labs[0], lab) for a, lab in zip(angles_vis, labs)}
        max_de00 = max(de00_by_ang.values())
        max_deab = max(deab_by_ang.values())

        # 3. Thermal IR emissivity (2.5-25 um, 333.15 K): normal & hemispherical (0-85 deg)
        R_t0, T_t0, A_t0 = _solve_layer_dicts_optical(full_layers, wl_tir_um, 0.0, nk_tir)
        max_energy_err = max(max_energy_err, float(np.max(np.abs((R_t0 + T_t0 + A_t0) - 1.0))))
        eps_normal = float(np.trapezoid(A_t0 * bb_tir, wl_tir_um) / p_tir_tot)
        eps_hemi_acc = 0.0
        for ang_h, wh in zip(hemi_angles, w_hemi):
            _, _, A_th = _solve_layer_dicts_optical(full_layers, wl_tir_um, float(ang_h), nk_tir)
            eps_hemi_acc += float(wh) * float(np.trapezoid(A_th * bb_tir, wl_tir_um) / p_tir_tot)
        eps_hemi = eps_hemi_acc / w_hemi_sum

        # 4. RF / Microwave shielding effectiveness (0.08-6.0 GHz)
        rf_key = tuple((str(l["material"]), round(float(l["thickness_um"]), 9)) for l in full_layers)
        if rf_key not in rf_cache:
            rf_cache[rf_key] = solve_rf_shielding_db(
                [str(l["material"]) for l in full_layers],
                [float(l["thickness_um"]) for l in full_layers],
                freq_ghz,
                theta_deg=0.0,
            )
        rf_res = rf_cache[rf_key]
        se_min_db = float(np.min(rf_res["SE_dB"]))
        se_max_db = float(np.max(rf_res["SE_dB"]))

        xy_points.append(xy0)
        uv0 = xy_to_uv_prime(xy0[0], xy0[1])
        rec: dict[str, Any] = {
            "name": v_name,
            "xy": [round(xy0[0], 6), round(xy0[1], 6)],
            "uv_prime": [round(uv0[0], 6), round(uv0[1], 6)],
            "Y_luminance": round(Y0, 4),
            "Lab_0deg": [round(c, 4) for c in labs[0]],
            "delta_e_00_by_deg": {k: round(v, 4) for k, v in de00_by_ang.items()},
            "delta_e_ab_by_deg": {k: round(v, 4) for k, v in deab_by_ang.items()},
            "max_delta_e_00": round(max_de00, 4),
            "max_delta_e_ab": round(max_deab, 4),
            "R_solar": round(r_solar, 6),
            "R_nir": round(r_nir, 6),
            "eps_tir_normal": round(eps_normal, 6),
            "eps_tir_hemi": round(eps_hemi, 6),
            "SE_min_dB": round(se_min_db, 4),
            "SE_max_dB": round(se_max_db, 4),
            "thickness_um": round(sum(float(l["thickness_um"]) for l in full_layers), 6),
            "n_layers": len(full_layers),
        }
        if include_spectra:
            rec["spectra"] = {
                "wl_sol_um": wl_sol_um.tolist(),
                "R_sol": R_s.tolist(),
                "wl_vis_nm": wl_vis_nm.tolist(),
                "R_vis_0deg": R_vis_0.tolist() if R_vis_0 is not None else [],
                "wl_tir_um": wl_tir_um.tolist(),
                "eps_tir_0deg": A_t0.tolist(),
                "freq_ghz": freq_ghz.tolist(),
                "SE_dB": rf_res["SE_dB"].tolist(),
            }
        per_color.append(rec)

    gm = gamut_coverage_metrics(xy_points)
    all_mats = set()
    max_thickness = 0.0
    max_layers = 0
    for var in variants:
        full_layers = [*top_layers, *list(var.get("layers", [])), *base_layers]
        max_thickness = max(max_thickness, sum(float(l["thickness_um"]) for l in full_layers))
        max_layers = max(max_layers, len(full_layers))
        for l in full_layers:
            all_mats.add(str(l["material"]))
    n_materials = len(all_mats)

    min_r_solar = min(c["R_solar"] for c in per_color) if per_color else 0.0
    min_r_nir = min(c["R_nir"] for c in per_color) if per_color else 0.0
    min_eps_normal = min(c["eps_tir_normal"] for c in per_color) if per_color else 0.0
    min_eps_hemi = min(c["eps_tir_hemi"] for c in per_color) if per_color else 0.0
    min_se_db = min(c["SE_min_dB"] for c in per_color) if per_color else 0.0
    max_de00_all = max(c["max_delta_e_00"] for c in per_color) if per_color else 999.0
    max_deab_all = max(c["max_delta_e_ab"] for c in per_color) if per_color else 999.0

    # Smooth parsimony-performance composite score (higher is better):
    # Rewards minimizing thickness, layer count, and distinct materials ONLY while achieving
    # full multiphysics performance across all 4 bands!
    parsimony_base = 100.0 / (
        1.0 + 0.08 * max_thickness + 0.12 * max_layers + 0.75 * n_materials
    )
    q_gamut = min(1.0, gm["gamut_ratio_srgb_xy"])
    q_sol = min(1.0, min_r_solar / 0.80)
    q_nir = min(1.0, min_r_nir / 0.90)
    q_tir = min(1.0, min_eps_normal / 0.90)
    q_tir_h = min(1.0, min_eps_hemi / 0.90)
    q_rf = min(1.0, min_se_db / 40.0)
    q_de00 = 1.0 / (1.0 + max(0.0, max_de00_all - 3.0) / 3.0)
    q_deab = 1.0 / (1.0 + max(0.0, max_deab_all - 3.0) / 3.0)
    q_perf = q_gamut * q_sol * q_nir * q_tir * (0.5 + 0.5 * q_tir_h) * q_rf * q_de00 * q_deab
    bonus = 1.0 + 0.05 * max(0.0, min(gm["gamut_ratio_srgb_xy"] - 1.0, 0.25))
    parsimony_score = parsimony_base * q_perf * bonus

    metrics = {
        "multiband_parsimony_score": float(parsimony_score),
        "parsimony_base_score": float(parsimony_base),
        "gamut_area_xy": float(gm["gamut_area_xy"]),
        "gamut_ratio_srgb_xy": float(gm["gamut_ratio_srgb_xy"]),
        "gamut_ratio_srgb_xy_exact": float(gm["gamut_ratio_srgb_xy_exact"]),
        "gamut_area_uv": float(gm["gamut_area_uv"]),
        "gamut_ratio_srgb_uv": float(gm["gamut_ratio_srgb_uv"]),
        "max_delta_e_00": float(max_de00_all),
        "max_delta_e_ab": float(max_deab_all),
        "min_r_solar": float(min_r_solar),
        "min_r_nir": float(min_r_nir),
        "min_eps_tir_normal": float(min_eps_normal),
        "min_eps_tir_hemi": float(min_eps_hemi),
        "min_se_db": float(min_se_db),
        "total_thickness_um": float(max_thickness),
        "n_layers": float(max_layers),
        "n_materials": float(n_materials),
        "n_colors": float(len(per_color)),
        "max_energy_conservation_err": float(max_energy_err),
    }
    return {
        "metrics": metrics,
        "per_color": per_color,
        "materials_used": sorted(all_mats),
    }

