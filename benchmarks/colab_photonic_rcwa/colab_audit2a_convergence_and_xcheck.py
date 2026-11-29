"""Audit 2a: 3D Full-Wave RCWA Unitarity, Fourier Harmonic Convergence (N_G), and torcwa vs grcwa Cross-Check.

Strictly verifies on REAL 3D periodic nanodisk arrays before running full palette sweeps:
  1. Exact 3D lossless unitarity |R_tot + T_tot - 1| < 1e-6 at 0 deg and 45 deg (all orders, co+cross pol)
  2. Fourier harmonic convergence: order = [3,3] (49) -> [4,4] (81) -> [5,5] (121) -> [6,6] (169) -> [7,7] (225)
     for three distinct physical 3D meta-atom mechanisms on Ag(60)/Al2O3(2.5)/Al(100):
       - Si Mie nanodisk array (p=220 nm, r=65 nm, h=95 nm, spacer=15 nm PDMS)
       - Ag MIM gap-plasmon nanodisk array (p=200 nm, r=55 nm, h=35 nm, Al2O3 gap=22 nm)
       - TiO2 lossless-dielectric nanodisk array (p=240 nm, r=75 nm, h=160 nm, spacer=20 nm PDMS)
  3. Cross-solver agreement between PyTorch `torcwa` (CUDA T4 complex128) and Stanford `grcwa` (complex128)
     on the SAME 3D patterned nanodisk arrays!
  4. Timing benchmark per wavelength on T4 GPU.
"""

from __future__ import annotations

import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torcwa
import grcwa

sys.path.insert(0, "/content")
import materials as mat_mod
import spectra as spec_mod

for _pkg in ("metron", "metron.domains", "metron.domains.multiband_photonic_emc"):
    sys.modules.setdefault(_pkg, types.ModuleType(_pkg))
sys.modules["metron.domains.multiband_photonic_emc.materials"] = mat_mod
sys.modules["metron.domains.multiband_photonic_emc.spectra"] = spec_mod
import tmm_reference as ref_mod

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _disk_mask_2d(nx: int, ny: int, p_um: float, r_um: float, oversample: int = 4) -> np.ndarray:
    """Subpixel-antialiased circular disk fill fraction on [0, p_um) x [0, p_um)."""
    # Exact subpixel averaging prevents staircasing jitter across radius sweeps!
    dx = p_um / nx
    dy = p_um / ny
    xs = (np.arange(nx) + 0.5) * dx - 0.5 * p_um
    ys = (np.arange(ny) + 0.5) * dy - 0.5 * p_um
    offs = (np.arange(oversample) + 0.5) / oversample - 0.5
    acc = np.zeros((nx, ny), dtype=np.float64)
    r2 = r_um * r_um
    for ox in offs:
        xx = xs + ox * dx
        x2 = xx * xx
        for oy in offs:
            yy = ys + oy * dy
            acc += (x2[:, None] + (yy * yy)[None, :] <= r2).astype(np.float64)
    return acc / float(oversample * oversample)


def _all_orders_tensor(order_xy: list[int]) -> list[list[int]]:
    ox, oy = order_xy
    return [[m, n] for m in range(-ox, ox + 1) for n in range(-oy, oy + 1)]


def solve_torcwa_3d_single(
    wl_um: float,
    theta_deg: float,
    phi_deg: float,
    p_um: float,
    order_xy: list[int],
    layers_spec: list[dict],
) -> tuple[float, float, float, float]:
    """Solve exact 3D RCWA (all propagating diffraction orders, co+cross pol) with torcwa complex128.

    layers_spec entries:
      - uniform: {"d_um": float, "eps": complex}
      - patterned: {"d_um": float, "eps_bg": complex, "eps_obj": complex, "mask": np.ndarray (nx, ny)}
    Returns: (R_te, R_tm, T_te, T_tm)
    """
    sim = torcwa.rcwa(
        freq=1.0 / float(wl_um),
        order=order_xy,
        L=[float(p_um), float(p_um)],
        dtype=torch.complex128,
        device=DEV,
    )
    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=1.0)
    sim.set_incident_angle(inc_ang=math.radians(theta_deg), azi_ang=math.radians(phi_deg))

    for lay in layers_spec:
        d = float(lay["d_um"])
        if "mask" in lay:
            m_t = torch.as_tensor(lay["mask"], dtype=torch.float64, device=DEV)
            eps_grid = complex(lay["eps_bg"]) * (1.0 - m_t) + complex(lay["eps_obj"]) * m_t
            sim.add_layer(thickness=d, eps=eps_grid.to(torch.complex128))
        else:
            sim.add_layer(thickness=d, eps=complex(lay["eps"]))

    sim.solve_global_smatrix()
    orders = _all_orders_tensor(order_xy)

    r_ss = sim.S_parameters(orders=orders, direction="f", port="r", polarization="ss", power_norm=True)
    r_ps = sim.S_parameters(orders=orders, direction="f", port="r", polarization="ps", power_norm=True)
    r_pp = sim.S_parameters(orders=orders, direction="f", port="r", polarization="pp", power_norm=True)
    r_sp = sim.S_parameters(orders=orders, direction="f", port="r", polarization="sp", power_norm=True)

    t_ss = sim.S_parameters(orders=orders, direction="f", port="t", polarization="ss", power_norm=True)
    t_ps = sim.S_parameters(orders=orders, direction="f", port="t", polarization="ps", power_norm=True)
    t_pp = sim.S_parameters(orders=orders, direction="f", port="t", polarization="pp", power_norm=True)
    t_sp = sim.S_parameters(orders=orders, direction="f", port="t", polarization="sp", power_norm=True)

    R_te = float(torch.sum(torch.abs(r_ss) ** 2 + torch.abs(r_ps) ** 2).item())
    R_tm = float(torch.sum(torch.abs(r_pp) ** 2 + torch.abs(r_sp) ** 2).item())
    T_te = float(torch.sum(torch.abs(t_ss) ** 2 + torch.abs(t_ps) ** 2).item())
    T_tm = float(torch.sum(torch.abs(t_pp) ** 2 + torch.abs(t_sp) ** 2).item())
    return R_te, R_tm, T_te, T_tm


def solve_grcwa_3d_single(
    wl_um: float,
    theta_deg: float,
    phi_deg: float,
    p_um: float,
    nG: int,
    layers_spec: list[dict],
) -> tuple[float, float, float, float]:
    """Independent Stanford grcwa 3D RCWA verification on the exact same 3D geometry."""
    obj = grcwa.obj(
        int(nG),
        [float(p_um), 0.0],
        [0.0, float(p_um)],
        1.0 / float(wl_um),
        math.radians(theta_deg),
        math.radians(phi_deg),
        verbose=0,
    )
    obj.Add_LayerUniform(0.0, 1.0)
    grid_eps_list = []
    for lay in layers_spec:
        d = float(lay["d_um"])
        if "mask" in lay:
            mask = lay["mask"]
            nx, ny = mask.shape
            obj.Add_LayerGrid(d, nx, ny)
            ep_grid = complex(lay["eps_bg"]) * (1.0 - mask) + complex(lay["eps_obj"]) * mask
            grid_eps_list.append(ep_grid.reshape(-1))
        else:
            obj.Add_LayerUniform(d, complex(lay["eps"]))
    obj.Add_LayerUniform(0.0, 1.0)
    obj.Init_Setup()
    if grid_eps_list:
        obj.GridLayer_geteps(np.concatenate(grid_eps_list))

    obj.MakeExcitationPlanewave(p_amp=0.0, p_phase=0.0, s_amp=1.0, s_phase=0.0, order=0)
    R_te, T_te = obj.RT_Solve(normalize=1)
    obj.MakeExcitationPlanewave(p_amp=1.0, p_phase=0.0, s_amp=0.0, s_phase=0.0, order=0)
    R_tm, T_tm = obj.RT_Solve(normalize=1)
    return float(R_te), float(R_tm), float(T_te), float(T_tm)


def _eps_at(mat: str, wl_um: float, porous_f_air: float = 0.0) -> complex:
    wl_arr = np.array([wl_um], dtype=np.float64)
    if porous_f_air > 0.0:
        nk = mat_mod.bruggeman_porous_nk(mat, wl_arr, f_air=porous_f_air)[0]
    else:
        nk = mat_mod.complex_refractive_index(mat, wl_arr)[0]
    return complex(nk * nk)


def build_stack(kind: str, wl_um: float, nx: int = 128) -> tuple[float, list[dict]]:
    eps_ppdms = _eps_at("PDMS", wl_um, porous_f_air=0.60)
    eps_pdms = _eps_at("PDMS", wl_um)
    eps_ag = _eps_at("Ag", wl_um)
    eps_alox = _eps_at("Al2O3", wl_um)
    eps_al = _eps_at("Al", wl_um)

    if kind == "lossless_tio2_unitarity":
        p = 0.30
        mask = _disk_mask_2d(nx, nx, p, 0.09)
        return p, [
            {"d_um": 0.18, "eps_bg": 1.0 + 0j, "eps_obj": (2.45 + 0j) ** 2, "mask": mask},
            {"d_um": 0.50, "eps": (1.46 + 0j) ** 2},
        ]
    if kind == "si_mie_on_bimetal":
        p = 0.22
        h = 0.095
        spacer = 0.015
        mask = _disk_mask_2d(nx, nx, p, 0.065)
        eps_si = _eps_at("Si", wl_um)
        return p, [
            {"d_um": 2.2, "eps": eps_ppdms},
            {"d_um": 13.8 - h - spacer, "eps": eps_pdms},
            {"d_um": h, "eps_bg": eps_pdms, "eps_obj": eps_si, "mask": mask},
            {"d_um": spacer, "eps": eps_pdms},
            {"d_um": 0.060, "eps": eps_ag},
            {"d_um": 0.0025, "eps": eps_alox},
            {"d_um": 0.100, "eps": eps_al},
        ]
    if kind == "ag_mim_on_bimetal":
        p = 0.20
        h = 0.035
        gap = 0.022
        mask = _disk_mask_2d(nx, nx, p, 0.055)
        return p, [
            {"d_um": 2.2, "eps": eps_ppdms},
            {"d_um": 13.8 - h - gap, "eps": eps_pdms},
            {"d_um": h, "eps_bg": eps_pdms, "eps_obj": eps_ag, "mask": mask},
            {"d_um": gap, "eps": eps_alox},
            {"d_um": 0.060, "eps": eps_ag},
            {"d_um": 0.0025, "eps": eps_alox},
            {"d_um": 0.100, "eps": eps_al},
        ]
    if kind == "tio2_mie_on_bimetal":
        p = 0.24
        h = 0.160
        spacer = 0.020
        mask = _disk_mask_2d(nx, nx, p, 0.075)
        eps_tio2 = _eps_at("TiO2", wl_um)
        return p, [
            {"d_um": 2.2, "eps": eps_ppdms},
            {"d_um": 13.8 - h - spacer, "eps": eps_pdms},
            {"d_um": h, "eps_bg": eps_pdms, "eps_obj": eps_tio2, "mask": mask},
            {"d_um": spacer, "eps": eps_pdms},
            {"d_um": 0.060, "eps": eps_ag},
            {"d_um": 0.0025, "eps": eps_alox},
            {"d_um": 0.100, "eps": eps_al},
        ]
    raise ValueError(kind)


def main():
    t0 = time.perf_counter()
    print(f"Running Audit 2a on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

    # 1. Exact lossless 3D unitarity test (including oblique 45 deg + phi=25 deg + propagating higher diffraction orders!)
    unitarity = []
    for wl in (0.42, 0.55):
        p, layers = build_stack("lossless_tio2_unitarity", wl, nx=128)
        for ang, phi in ((0.0, 0.0), (30.0, 0.0), (45.0, 25.0)):
            Rte, Rtm, Tte, Ttm = solve_torcwa_3d_single(wl, ang, phi, p, [5, 5], layers)
            err_te = abs((Rte + Tte) - 1.0)
            err_tm = abs((Rtm + Ttm) - 1.0)
            unitarity.append({
                "wl_um": wl, "theta_deg": ang, "phi_deg": phi,
                "R_te": Rte, "T_te": Tte, "err_te": err_te,
                "R_tm": Rtm, "T_tm": Ttm, "err_tm": err_tm,
            })
            print(f"  [Unitarity 3D lossless TiO2] wl={wl:.2f}um th={ang:4.1f} phi={phi:4.1f}: |R+T-1| TE={err_te:.2e}, TM={err_tm:.2e}", flush=True)

    # 2. Fourier harmonic convergence (order 3..7 -> N_G = 49..225) + grcwa cross-check!
    conv_report = {}
    for kind, wl_test in [("si_mie_on_bimetal", 0.55), ("ag_mim_on_bimetal", 0.55), ("tio2_mie_on_bimetal", 0.55)]:
        p, layers = build_stack(kind, wl_test, nx=128)
        rows = []
        print(f"\n=== Convergence & Cross-Check: {kind} @ {wl_test*1e3:.0f} nm (theta=30 deg) ===", flush=True)
        for o in (3, 4, 5, 6, 7):
            nG_sq = (2 * o + 1) ** 2
            ts = time.perf_counter()
            Rte, Rtm, Tte, Ttm = solve_torcwa_3d_single(wl_test, 30.0, 0.0, p, [o, o], layers)
            dt = time.perf_counter() - ts
            R_avg = 0.5 * (Rte + Rtm)
            rows.append({
                "order": o, "N_G": nG_sq,
                "R_te": Rte, "R_tm": Rtm, "R_unpol": R_avg, "T_unpol": 0.5 * (Tte + Ttm),
                "time_ms": round(dt * 1e3, 1),
            })
            print(f"  torcwa order=[{o},{o}] (N_G={nG_sq:3d}): R_TE={Rte:.6f}, R_TM={Rtm:.6f}, R_avg={R_avg:.6f} ({dt*1e3:.1f} ms)", flush=True)

        # Cross-check against Stanford grcwa at nG=121 and nG=197!
        grcwa_rows = []
        for nG_g in (81, 121, 197):
            ts = time.perf_counter()
            Rte_g, Rtm_g, Tte_g, Ttm_g = solve_grcwa_3d_single(wl_test, 30.0, 0.0, p, nG_g, layers)
            dt = time.perf_counter() - ts
            grcwa_rows.append({
                "nG_req": nG_g, "R_te": Rte_g, "R_tm": Rtm_g,
                "R_unpol": 0.5 * (Rte_g + Rtm_g), "time_ms": round(dt * 1e3, 1),
            })
            print(f"  grcwa  nG={nG_g:3d}           : R_TE={Rte_g:.6f}, R_TM={Rtm_g:.6f}, R_avg={0.5*(Rte_g+Rtm_g):.6f} ({dt*1e3:.1f} ms)", flush=True)

        conv_report[kind] = {
            "wl_um": wl_test,
            "theta_deg": 30.0,
            "torcwa_convergence": rows,
            "grcwa_crosscheck": grcwa_rows,
            "delta_order5_vs_order7": abs(rows[2]["R_unpol"] - rows[4]["R_unpol"]),
            "delta_torcwa7_vs_grcwa197": abs(rows[4]["R_unpol"] - grcwa_rows[-1]["R_unpol"]),
        }

    out = {
        "unitarity_lossless_3d": unitarity,
        "max_unitarity_err": max(max(u["err_te"], u["err_tm"]) for u in unitarity),
        "convergence_and_crosscheck": conv_report,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    Path("/content/audit2a_convergence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nAudit 2a DONE in {out['elapsed_sec']}s! max lossless unitarity err = {out['max_unitarity_err']:.2e}", flush=True)


if __name__ == "__main__":
    main()
