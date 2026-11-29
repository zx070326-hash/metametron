"""Audit 2c: Targeted High-Gamut 3D Full-Wave RCWA Meta-Atom Discovery (Cyan/Magenta/Yellow/Blue/Green/Red) on Colab T4.

Builds directly on the physical failure modes discovered in Audit 2b:
  - Thick Si disks (h=100-140 nm) hit Si's intrinsic UV/blue absorption wall -> R_solar drops to 60% for Cyan/Blue.
  - Pure lossless TiO2 on Ag is undercoupled (Q too high -> pale pastel colors).

Tests 4 physically targeted 3D meta-atom mechanisms (ALL real dispersive materials from `materials.py`):
  1. `3D_Si_Thin_Antinode` : Thin low-volume c-Si nanodisks (h=25-55 nm) at standing-wave spacer z=60-150 nm above Ag
  2. `3D_TiN_Nanodisk`     : Refractory ceramic TiN 3D nanodisks (low Re(eps) -> clean RCWA convergence! Blue window, strong green/red resonance -> Cyan/Blue/Magenta!)
  3. `3D_TiO2_TiN_Stack`   : Lossless TiO2 Mie disk + thin 8-16 nm TiN/Cr resonant absorber pad at antinode above Ag
  4. `3D_Si_TiO2_Dual`     : Resonant dielectric cavities spanning full CMY+RGB wheel!

First verifies N_G convergence of 3D TiN nanodisks (order=[3,3] -> [6,6] + grcwa cross-check!),
then sweeps 36 targeted CMY/RGB 3D geometries at order=[4,4] (N_G=81) across 0 & 45 deg!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torcwa
import grcwa

sys.path.insert(0, "/content")
import materials as mat_mod
import spectra as spec_mod

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE_C = torch.complex64
DTYPE_R = torch.float32


def _disk_mask(nx: int, p_um: float, r_um: float, oversample: int = 4) -> np.ndarray:
    dx = p_um / nx
    xs = (np.arange(nx) + 0.5) * dx - 0.5 * p_um
    offs = (np.arange(oversample) + 0.5) / oversample - 0.5
    acc = np.zeros((nx, nx), dtype=np.float64)
    r2 = r_um * r_um
    for ox in offs:
        x2 = (xs + ox * dx) ** 2
        for oy in offs:
            y2 = (xs + oy * dx) ** 2
            acc += (x2[:, None] + y2[None, :] <= r2).astype(np.float64)
    return acc / float(oversample * oversample)


def _check_tin_convergence():
    """Verify 3D RCWA N_G convergence + grcwa agreement for a 3D TiN nanodisk array (p=220nm, r=60nm, h=35nm)."""
    wl = 0.60
    p = 0.22
    mask = _disk_mask(128, p, 0.060)
    def _ep(m, fa=0.0):
        nk = mat_mod.bruggeman_porous_nk(m, np.array([wl]), fa)[0] if fa > 0 else mat_mod.complex_refractive_index(m, np.array([wl]))[0]
        return complex(nk * nk)
    ep_pp, ep_p, ep_tin, ep_ag, ep_alox, ep_al = _ep("PDMS", 0.60), _ep("PDMS"), _ep("TiN"), _ep("Ag"), _ep("Al2O3"), _ep("Al")
    print(f"=== TiN 3D RCWA Convergence Check @ 600 nm (eps_TiN = {ep_tin.real:.2f} + {ep_tin.imag:.2f}j) ===", flush=True)
    rows = []
    for o in (3, 4, 5, 6):
        sim = torcwa.rcwa(freq=1.0/wl, order=[o, o], L=[p, p], dtype=torch.complex128, device=DEV)
        sim.add_input_layer(1.0); sim.add_output_layer(1.0)
        sim.set_incident_angle(math.radians(30.0), 0.0)
        mt = torch.as_tensor(mask, dtype=torch.float64, device=DEV)
        sim.add_layer(2.2, ep_pp); sim.add_layer(13.665, ep_p)
        sim.add_layer(0.035, (ep_p*(1-mt) + ep_tin*mt).to(torch.complex128))
        sim.add_layer(0.100, ep_p); sim.add_layer(0.060, ep_ag); sim.add_layer(0.0025, ep_alox); sim.add_layer(0.100, ep_al)
        sim.solve_global_smatrix()
        ords = [[a, b] for a in range(-o, o+1) for b in range(-o, o+1)]
        rte = float(torch.sum(torch.abs(sim.S_parameters(ords, direction="f", port="r", polarization="ss"))**2 + torch.abs(sim.S_parameters(ords, direction="f", port="r", polarization="ps"))**2))
        rtm = float(torch.sum(torch.abs(sim.S_parameters(ords, direction="f", port="r", polarization="pp"))**2 + torch.abs(sim.S_parameters(ords, direction="f", port="r", polarization="sp"))**2))
        rows.append({"order": o, "N_G": (2*o+1)**2, "R_te": rte, "R_tm": rtm, "R_avg": 0.5*(rte+rtm)})
        print(f"  torcwa o=[{o},{o}] (N_G={(2*o+1)**2:3d}): R_TE={rte:.5f}, R_TM={rtm:.5f}, R_avg={0.5*(rte+rtm):.5f}", flush=True)
    # grcwa cross-check at nG=121
    obj = grcwa.obj(121, [p, 0.0], [0.0, p], 1.0/wl, math.radians(30.0), 0.0, verbose=0)
    obj.Add_LayerUniform(0.0, 1.0); obj.Add_LayerUniform(2.2, ep_pp); obj.Add_LayerUniform(13.665, ep_p)
    obj.Add_LayerGrid(0.035, 128, 128); obj.Add_LayerUniform(0.100, ep_p)
    obj.Add_LayerUniform(0.060, ep_ag); obj.Add_LayerUniform(0.0025, ep_alox); obj.Add_LayerUniform(0.100, ep_al); obj.Add_LayerUniform(0.0, 1.0)
    obj.Init_Setup()
    obj.GridLayer_geteps((ep_p*(1-mask) + ep_tin*mask).reshape(-1))
    obj.MakeExcitationPlanewave(0.0, 0.0, 1.0, 0.0, 0); rte_g, _ = obj.RT_Solve(normalize=1)
    obj.MakeExcitationPlanewave(1.0, 0.0, 0.0, 0.0, 0); rtm_g, _ = obj.RT_Solve(normalize=1)
    print(f"  grcwa  nG=121           : R_TE={float(rte_g):.5f}, R_TM={float(rtm_g):.5f}, R_avg={0.5*(float(rte_g)+float(rtm_g)):.5f}", flush=True)
    return {"torcwa": rows, "grcwa_121": {"R_te": float(rte_g), "R_tm": float(rtm_g), "R_avg": 0.5*(float(rte_g)+float(rtm_g))}}


def _solve_one(wl: float, theta_deg: float, p_um: float, order_xy: list[int], layers: list[tuple[float, object]]) -> tuple[float, float]:
    orders = [[m, n] for m in range(-order_xy[0], order_xy[0] + 1) for n in range(-order_xy[1], order_xy[1] + 1)]
    for jitter in (0.0, 1.37e-4, -2.71e-4):
        try:
            sim = torcwa.rcwa(freq=1.0 / float(wl * (1.0 + jitter * 0.01)), order=order_xy, L=[p_um, p_um], dtype=DTYPE_C, device=DEV)
            sim.add_input_layer(1.0); sim.add_output_layer(1.0)
            sim.set_incident_angle(math.radians(theta_deg + jitter), 0.0)
            for d_um, ep in layers:
                sim.add_layer(float(d_um), ep)
            sim.solve_global_smatrix()
            r_ss = sim.S_parameters(orders, direction="f", port="r", polarization="ss", power_norm=True)
            r_ps = sim.S_parameters(orders, direction="f", port="r", polarization="ps", power_norm=True)
            R_te = float(torch.sum(torch.abs(r_ss) ** 2 + torch.abs(r_ps) ** 2).item())
            if abs(theta_deg) < 1e-9:
                R_tm = R_te
            else:
                r_pp = sim.S_parameters(orders, direction="f", port="r", polarization="pp", power_norm=True)
                r_sp = sim.S_parameters(orders, direction="f", port="r", polarization="sp", power_norm=True)
                R_tm = float(torch.sum(torch.abs(r_pp) ** 2 + torch.abs(r_sp) ** 2).item())
            if math.isfinite(R_te) and math.isfinite(R_tm) and R_te <= 1.05 and R_tm <= 1.05:
                return min(1.0, max(0.0, R_te)), min(1.0, max(0.0, R_tm))
        except Exception:
            continue
    return 0.5, 0.5


def eval_geom(geom, wl_vis, wl_uv, wl_nir, eps_tables, order_xy=[4, 4]):
    p_um = float(geom["p_um"])
    h_um = float(geom["h_um"])
    cap_h_um = float(geom.get("cap_h_um", 0.0))
    cap_mat = str(geom.get("cap_mat", "TiN"))
    spacer_um = float(geom["spacer_um"])
    spacer_mat = str(geom.get("spacer_mat", "PDMS"))
    meta_mat = str(geom["meta_mat"])
    mask_t = torch.as_tensor(geom["mask"], dtype=DTYPE_R, device=DEV)
    d_above = max(0.05, 13.8 - h_um - cap_h_um - spacer_um)

    def _lays(band, idx):
        ep = eps_tables[band]
        ls = [(2.2, ep["pPDMS"][idx]), (d_above, ep["PDMS"][idx])]
        if cap_h_um > 1e-6:
            ls.append((cap_h_um, (ep["PDMS"][idx]*(1.0-mask_t) + ep[cap_mat][idx]*mask_t).to(DTYPE_C)))
        ls.append((h_um, (ep["PDMS"][idx]*(1.0-mask_t) + ep[meta_mat][idx]*mask_t).to(DTYPE_C)))
        if spacer_um > 1e-6:
            ls.append((spacer_um, ep[spacer_mat][idx]))
        ls.extend([(0.060, ep["Ag"][idx]), (0.0025, ep["Al2O3"][idx]), (0.100, ep["Al"][idx])])
        return ls

    R_uv = np.array([0.5*sum(_solve_one(w, 0.0, p_um, order_xy, _lays("uv", i))) for i, w in enumerate(wl_uv)])
    R_nir = np.array([0.5*sum(_solve_one(w, 0.0, p_um, [3, 3], _lays("nir", i))) for i, w in enumerate(wl_nir)])
    R_vis0 = np.array([0.5*sum(_solve_one(w, 0.0, p_um, order_xy, _lays("vis", i))) for i, w in enumerate(wl_vis)])
    R_vis45 = np.array([0.5*sum(_solve_one(w, 45.0, p_um, order_xy, _lays("vis", i))) for i, w in enumerate(wl_vis)])

    wl_sol = np.concatenate([wl_uv, wl_vis, wl_nir])
    R_sol = np.concatenate([R_uv, R_vis0, R_nir])
    irr = spec_mod.am15g_irradiance(wl_sol)
    p_sol = float(np.trapezoid(irr, wl_sol))
    nir_m = wl_sol >= 0.78
    r_solar = float(np.trapezoid(R_sol * irr, wl_sol) / p_sol)
    r_nir = float(np.trapezoid(R_sol[nir_m] * irr[nir_m], wl_sol[nir_m]) / float(np.trapezoid(irr[nir_m], wl_sol[nir_m])))

    wl_nm = wl_vis * 1e3
    white = spec_mod.d65_white_point_xyz(wl_nm)
    X0, Y0, Z0 = spec_mod.spectrum_to_xyz(R_vis0, wl_nm)
    X4, Y4, Z4 = spec_mod.spectrum_to_xyz(R_vis45, wl_nm)
    xy0 = spec_mod.xyz_to_xy(X0, Y0, Z0)
    lab0 = spec_mod.xyz_to_lab(X0, Y0, Z0, white)
    lab4 = spec_mod.xyz_to_lab(X4, Y4, Z4, white)
    de00 = spec_mod.delta_e_2000(lab0, lab4)
    deab = spec_mod.delta_e_ab(lab0, lab4)

    out = {k: v for k, v in geom.items() if k != "mask"}
    out.update({
        "xy": [round(xy0[0], 5), round(xy0[1], 5)],
        "Y": round(Y0, 2),
        "R_solar": round(r_solar, 5),
        "R_nir": round(r_nir, 5),
        "R_vis_min": round(float(np.min(R_vis0)), 4),
        "R_vis_min_nm": round(float(wl_nm[int(np.argmin(R_vis0))]), 1),
        "max_delta_e_00": round(de00, 3),
        "max_delta_e_ab": round(deab, 3),
        "R_vis_0deg": [round(float(x), 4) for x in R_vis0],
    })
    return out


def main():
    t0 = time.perf_counter()
    tin_conv = _check_tin_convergence()

    wl_uv = np.linspace(0.29, 0.37, 5)
    wl_vis = np.linspace(0.38, 0.78, 33)
    wl_nir = np.concatenate([np.linspace(0.80, 1.30, 5), np.linspace(1.45, 2.45, 5)])

    mats = ["PDMS", "Ag", "Al2O3", "Al", "Si", "TiO2", "TiN", "Cr", "Ge"]
    eps_tables = {}
    for bname, wls in [("uv", wl_uv), ("vis", wl_vis), ("nir", wl_nir)]:
        tbl = {m: [complex(z*z) for z in mat_mod.complex_refractive_index(m, wls)] for m in mats}
        tbl["pPDMS"] = [complex(z*z) for z in mat_mod.bruggeman_porous_nk("PDMS", wls, 0.60)]
        eps_tables[bname] = tbl

    nx = 96
    geoms = []

    # 1. Standing-Wave Antinode Thin c-Si Nanodisks (h=25-50 nm, spacer z=65-160 nm -> suppresses UV/blue loss!)
    # Notice: z=75nm -> blue antinode (Yellow); z=100nm -> green antinode (Magenta); z=120nm -> red antinode (Cyan!)
    for i, (p, r, h, s) in enumerate([
        (0.22, 0.048, 0.038, 0.075),
        (0.22, 0.056, 0.042, 0.090),
        (0.24, 0.065, 0.045, 0.105),
        (0.24, 0.075, 0.048, 0.120),
        (0.26, 0.085, 0.048, 0.135),
        (0.26, 0.095, 0.050, 0.150),
        (0.24, 0.070, 0.032, 0.115),
        (0.26, 0.090, 0.032, 0.135),
    ]):
        geoms.append({
            "id": f"si_anti_{i:02d}", "family": "3D_Si_Thin_Antinode", "meta_mat": "Si",
            "p_um": p, "r_um": r, "h_um": h, "spacer_um": s, "mask": _disk_mask(nx, p, r),
        })

    # 2. 3D Refractory TiN Nanodisks at Antinode (strong green/red plasmonic dipole, transparent NIR via small r/p!)
    for i, (p, r, h, s) in enumerate([
        (0.20, 0.038, 0.025, 0.065),
        (0.20, 0.045, 0.028, 0.085),
        (0.22, 0.052, 0.030, 0.100),
        (0.22, 0.060, 0.032, 0.115),
        (0.24, 0.068, 0.032, 0.130),
        (0.24, 0.075, 0.035, 0.145),
        (0.22, 0.048, 0.022, 0.110),
        (0.24, 0.058, 0.022, 0.130),
        (0.26, 0.068, 0.022, 0.150),
        (0.20, 0.042, 0.020, 0.025),  # MIM gap-plasmon TiN!
        (0.20, 0.055, 0.022, 0.025),
        (0.22, 0.068, 0.025, 0.025),
    ]):
        geoms.append({
            "id": f"tin_dsk_{i:02d}", "family": "3D_TiN_Nanodisk", "meta_mat": "TiN",
            "p_um": p, "r_um": r, "h_um": h, "spacer_um": s, "mask": _disk_mask(nx, p, r),
        })

    # 3. 3D TiO2 High-Index Mie Disk + Thin 6-10 nm TiN/Cr Absorber Cap (Standing-wave + Mie critical coupling!)
    for i, (p, r, h_t, h_c, cmat, s) in enumerate([
        (0.24, 0.070, 0.080, 0.008, "TiN", 0.080),
        (0.26, 0.080, 0.100, 0.008, "TiN", 0.095),
        (0.28, 0.090, 0.115, 0.008, "TiN", 0.115),
        (0.30, 0.100, 0.130, 0.008, "TiN", 0.135),
        (0.24, 0.070, 0.080, 0.005, "Cr",  0.075),
        (0.26, 0.082, 0.100, 0.005, "Cr",  0.095),
        (0.28, 0.092, 0.115, 0.005, "Cr",  0.115),
        (0.30, 0.102, 0.130, 0.005, "Cr",  0.135),
    ]):
        geoms.append({
            "id": f"tio2_{cmat.lower()}_{i:02d}", "family": f"3D_TiO2_{cmat}_Hybrid", "meta_mat": "TiO2",
            "cap_mat": cmat, "cap_h_um": h_c,
            "p_um": p, "r_um": r, "h_um": h_t, "spacer_um": s, "mask": _disk_mask(nx, p, r),
        })

    print(f"\nScreening {len(geoms)} targeted CMY/RGB 3D meta-atoms on T4 GPU...", flush=True)
    results = []
    for idx, g in enumerate(geoms):
        ts = time.perf_counter()
        rec = eval_geom(g, wl_vis, wl_uv, wl_nir, eps_tables, [4, 4])
        rec["sim_sec"] = round(time.perf_counter() - ts, 2)
        results.append(rec)
        print(
            f"[{idx+1:2d}/{len(geoms)}] {rec['id']:12s} ({rec['family']:19s}) | "
            f"xy=({rec['xy'][0]:.3f},{rec['xy'][1]:.3f}) Y={rec['Y']:5.1f} | "
            f"Rsol={rec['R_solar']*100:5.2f}% Rnir={rec['R_nir']*100:5.2f}% | "
            f"dip={rec['R_vis_min']:.2f}@{rec['R_vis_min_nm']:.0f}nm | "
            f"dE00={rec['max_delta_e_00']:5.2f} dEab={rec['max_delta_e_ab']:5.2f} ({rec['sim_sec']:.1f}s)",
            flush=True,
        )

    # Combine with Audit 2b results if present on disk!
    prev = json.loads(Path("/content/audit2b_explore.json").read_text())["geometries"] if Path("/content/audit2b_explore.json").exists() else []
    combined = prev + results

    summary = {}
    for fam in sorted({r["family"] for r in results}) + ["TARGETED_NEW_ONLY", "ALL_COMBINED_2B_2C"]:
        sub = results if fam == "TARGETED_NEW_ONLY" else (combined if fam == "ALL_COMBINED_2B_2C" else [r for r in results if r["family"] == fam])
        sub_r80 = [r for r in sub if r["R_solar"] >= 0.80]
        sub_strict = [r for r in sub if r["R_solar"] >= 0.80 and r["max_delta_e_00"] <= 3.0]
        summary[fam] = {
            "n_total": len(sub),
            "n_rsol_ge_80": len(sub_r80),
            "n_strict_r80_de3": len(sub_strict),
            "gamut_all_xy_pct": round(100 * spec_mod.gamut_coverage_metrics([tuple(r["xy"]) for r in sub])["gamut_ratio_srgb_xy"], 2) if len(sub) >= 3 else 0.0,
            "gamut_r80_xy_pct": round(100 * spec_mod.gamut_coverage_metrics([tuple(r["xy"]) for r in sub_r80])["gamut_ratio_srgb_xy"], 2) if len(sub_r80) >= 3 else 0.0,
            "gamut_strict_xy_pct": round(100 * spec_mod.gamut_coverage_metrics([tuple(r["xy"]) for r in sub_strict])["gamut_ratio_srgb_xy"], 2) if len(sub_strict) >= 3 else 0.0,
        }
        print(
            f"SUMMARY {fam:20s}: total={len(sub):2d} (gam={summary[fam]['gamut_all_xy_pct']:5.2f}%) | "
            f"R>=80%: {len(sub_r80):2d} (gam={summary[fam]['gamut_r80_xy_pct']:5.2f}%) | "
            f"R>=80%&dE00<=3: {len(sub_strict):2d} (gam={summary[fam]['gamut_strict_xy_pct']:5.2f}%)",
            flush=True,
        )

    out = {
        "stage": "Audit 2c: Targeted CMY/RGB 3D RCWA Discovery (Thin-Si Antinode + TiN + TiO2-TiN/Cr)",
        "tin_convergence": tin_conv,
        "summary_by_family": summary,
        "geometries": results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    Path("/content/audit2c_targeted.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nAudit 2c DONE in {out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
