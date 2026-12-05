"""Optional Open-Source Physics Solver Adapter & Independent Cross-Validation (`external_solvers.py`).

Checks available community physics solvers (`torcwa`, `meep`, `S4`, `skfem`, `fenicsx`, `jax`)
without requiring heavy native dependencies in CI. When an applicable community solver is
installed, runs an independent cross-validation check; when absent, falls back gracefully to:
  1. Independent analytical conservation `self_test()` verification
  2. Witness physical passivity / energy bounds audit
  3. Two-scale finite-difference convergence & Lipschitz smoothness check around `witness_solution`
  4. Independent 2x2 Abeles characteristic-matrix optical energy-conservation (`R + T + A = 1`)
     and Lorentz reciprocity (`T_fwd = T_bwd`) cross-check for planar multilayer optical stacks
     grounded in `public_materials.py`.

Stores a structured `external_solver_validation` record suitable for `task.metadata`.
"""

from __future__ import annotations

import copy
import importlib
import importlib.metadata
import importlib.util
import math
import time
from typing import Any

import numpy as np

from metron.generator.verifier_audit import (
    _collect_continuous_leaves,
    _set_nested,
    run_verifier_on_candidates,
    run_verifier_self_test,
)
from metron.packs import load_pack_script

_MAT_LIB = load_pack_script("metamaterials", "materials_lib.py")
PUBLIC_MATERIAL_CATALOG = _MAT_LIB.PUBLIC_MATERIAL_CATALOG
eval_optical_permittivity = _MAT_LIB.eval_optical_permittivity

SOLVER_SPECS: dict[str, dict[str, Any]] = {
    "torcwa": {
        "module": "torcwa",
        "package": "torcwa",
        "domains": (
            "photonic",
            "optical",
            "thermal",
            "diffractive",
            "grating",
            "emc",
            "camo",
            "window",
            "cooling",
            "metasurface",
            "radiative",
            "angular",
            "infrared",
            "solar",
            "thermochromic",
            "rcwa",
        ),
        "role": "PyTorch Rigorous Coupled-Wave Analysis (RCWA) for periodic/planar optics",
    },
    "meep": {
        "module": "meep",
        "package": "meep",
        "domains": ("photonic", "optical", "thermal", "diffractive", "grating", "emc", "rf", "camo", "window"),
        "role": "MIT FDTD full-wave Maxwell solver",
    },
    "S4": {
        "module": "S4",
        "package": "S4",
        "domains": ("photonic", "optical", "thermal", "diffractive", "grating", "emc", "window"),
        "role": "Stanford Stratified Structure Solver (RCWA/FMM)",
    },
    "skfem": {
        "module": "skfem",
        "package": "scikit-fem",
        "domains": (
            "mechanical",
            "elastodynamic",
            "acoustic",
            "phononic",
            "truss",
            "bistable",
            "auxetic",
            "elastic",
            "structural",
            "nonlinear",
            "pde",
            "fluid",
            "heatsink",
            "topology",
            "darcy",
            "conduction",
            "convection",
            "helmholtz",
            "compliant",
            "fem",
        ),
        "role": "Pure-Python finite-element elasticity, Darcy-thermal, & Helmholtz PDE solver",
    },
    "fenicsx": {
        "module": "dolfinx",
        "package": "fenics-dolfinx",
        "domains": ("mechanical", "elastodynamic", "acoustic", "phononic", "truss", "bistable"),
        "role": "FEniCSx / DOLFINx high-order finite-element PDE solver",
    },
    "jax": {
        "module": "jax",
        "package": "jax",
        "domains": ("photonic", "mechanical", "acoustic", "elastodynamic", "thermal", "multiphysics"),
        "role": "Differentiable array/autodiff physics cross-verification",
    },
}


def detect_available_external_solvers() -> dict[str, dict[str, Any]]:
    """Probe installed optional community physics solvers without crashing or requiring them."""
    report: dict[str, dict[str, Any]] = {}
    for key, spec in SOLVER_SPECS.items():
        mod_name = str(spec["module"])
        pkg_name = str(spec["package"])
        available = False
        version: str | None = None
        try:
            found = importlib.util.find_spec(mod_name) is not None
            if found:
                available = True
                try:
                    version = importlib.metadata.version(pkg_name)
                except Exception:
                    try:
                        version = importlib.metadata.version(mod_name)
                    except Exception:
                        version = "unknown"
        except Exception:
            available = False
            version = None

        report[key] = {
            "available": available,
            "module": mod_name,
            "version": version,
            "domains": list(spec["domains"]),
            "role": str(spec["role"]),
        }
    return report


def _match_solvers_for_subdomain(
    subdomain: str,
    available_map: dict[str, dict[str, Any]],
) -> list[str]:
    low = subdomain.lower()
    is_non_optical_pde = any(
        tok in low for tok in ("pde", "fluid", "heatsink", "darcy", "conduction", "convection", "compliant")
    ) and not any(
        opt in low for opt in ("photonic", "optical", "rcwa", "radiative", "emissiv", "metasurface", "solar")
    )
    matched: list[str] = []
    for key, info in available_map.items():
        if not info.get("available"):
            continue
        if key in ("torcwa", "meep", "S4") and is_non_optical_pde:
            continue
        if any(tok in low for tok in info.get("domains", ())):
            matched.append(key)
    return matched


def _abeles_planar_rt(
    lam_um: np.ndarray,
    mats: list[str],
    d_nm: list[float],
    theta_deg: float = 20.0,
    pol: str = "TE",
    n_inc: float = 1.0,
    n_sub: float = 1.46,
    lossless_test: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent 2x2 Abeles characteristic-matrix planar TMM (distinct from Redheffer S-matrix)."""
    lam = np.asarray(lam_um, dtype=np.float64)
    sin_t = n_inc * math.sin(math.radians(theta_deg))
    n0 = np.full_like(lam, complex(n_inc, 0.0), dtype=np.complex128)
    ns = np.full_like(lam, complex(n_sub, 0.0), dtype=np.complex128)

    def _kz(n_arr: np.ndarray) -> np.ndarray:
        q = np.sqrt((n_arr * n_arr - sin_t * sin_t).astype(np.complex128))
        return np.where(np.imag(q) < 0.0, -q, q)

    def _adm(n_arr: np.ndarray, kz_arr: np.ndarray) -> np.ndarray:
        if pol == "TE":
            return kz_arr
        return (n_arr * n_arr) / np.where(np.abs(kz_arr) < 1e-12, 1e-12 + 0j, kz_arr)

    kz0 = _kz(n0)
    kzs = _kz(ns)
    y0 = _adm(n0, kz0)
    ys = _adm(ns, kzs)

    m00 = np.ones_like(lam, dtype=np.complex128)
    m01 = np.zeros_like(lam, dtype=np.complex128)
    m10 = np.zeros_like(lam, dtype=np.complex128)
    m11 = np.ones_like(lam, dtype=np.complex128)

    for m_id, thick_nm in zip(mats, d_nm):
        eps = eval_optical_permittivity(m_id, lam, thickness_nm=float(thick_nm))
        if lossless_test:
            # Project to strictly lossless real permittivity (Im=0, Re>=1.2) to test true unitary R+T=1
            eps = np.maximum(np.real(eps), 1.2).astype(np.complex128)
        nl = np.sqrt(eps.astype(np.complex128))
        nl = np.where(np.imag(nl) < 0.0, -nl, nl)
        kzl = _kz(nl)
        yl = _adm(nl, kzl)
        # Clamp Im(delta) to avoid overflow in raw Abeles matrix for ultra-thick metallic layers
        delta = (2.0 * np.pi / np.maximum(lam, 1e-6)) * kzl * (float(thick_nm) * 1e-3)
        delta = np.real(delta) + 1j * np.clip(np.imag(delta), -40.0, 40.0)
        cd = np.cos(delta)
        sd = np.sin(delta)
        a00 = cd
        a01 = -1j * sd / np.where(np.abs(yl) < 1e-12, 1e-12 + 0j, yl)
        a10 = -1j * yl * sd
        a11 = cd
        n00 = m00 * a00 + m01 * a10
        n01 = m00 * a01 + m01 * a11
        n10 = m10 * a00 + m11 * a10
        n11 = m10 * a01 + m11 * a11
        m00, m01, m10, m11 = n00, n01, n10, n11

    denom = y0 * m00 + y0 * ys * m01 + m10 + ys * m11
    r = (y0 * m00 + y0 * ys * m01 - m10 - ys * m11) / denom
    t = (2.0 * y0) / denom
    R = np.real(r * np.conj(r))
    T = np.real(ys) / np.maximum(np.real(y0), 1e-12) * np.real(t * np.conj(t))
    A = 1.0 - R - T
    return R, T, A


def _redheffer_planar_rt(
    lam_um: np.ndarray,
    mats: list[str],
    d_nm: list[float],
    theta_deg: float = 20.0,
    pol: str = "TE",
    n_inc: float = 1.0,
    n_sub: float = 1.46,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent unconditionally-stable Redheffer S-matrix planar TMM for cross-checking Abeles TMM."""
    lam = np.asarray(lam_um, dtype=np.float64)
    n_w = len(lam)
    sin_t = n_inc * math.sin(math.radians(theta_deg))
    n_list: list[np.ndarray] = [np.full(n_w, complex(n_inc, 0.0), dtype=np.complex128)]
    for m_id, thick_nm in zip(mats, d_nm):
        eps = eval_optical_permittivity(m_id, lam, thickness_nm=float(thick_nm))
        nl = np.sqrt(eps.astype(np.complex128))
        nl = np.where(np.imag(nl) < 0.0, -nl, nl)
        n_list.append(nl)
    n_list.append(np.full(n_w, complex(n_sub, 0.0), dtype=np.complex128))

    kz_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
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
        r_ba = -r_ab
        denom = 1.0 - s22 * r_ab
        s11, s12, s21, s22 = (
            s11 + (s12 * r_ab * s21) / denom,
            (s12 * t_ba) / denom,
            (t_ab * s21) / denom,
            r_ba + (t_ab * s22 * t_ba) / denom,
        )
        if i < len(d_nm):
            phi = np.exp(1j * (2.0 * math.pi * float(d_nm[i]) * 1e-3 / np.maximum(lam, 1e-6)) * kz_list[i + 1])
            s12 = s12 * phi
            s21 = s21 * phi
            s22 = s22 * phi * phi

    R = np.real(np.abs(s11) ** 2)
    T = np.real(np.maximum(0.0, np.real(q_list[-1]) / np.maximum(np.real(q_list[0]), 1e-12)) * (np.abs(s21) ** 2))
    return R, T


def _extract_planar_stack_from_candidate(candidate: dict[str, Any]) -> tuple[list[str], list[float]] | None:
    """Detect if `candidate` describes a planar multilayer stack over `PUBLIC_MATERIAL_CATALOG`."""
    if not isinstance(candidate, dict):
        return None
    mats = candidate.get("materials")
    thicks = candidate.get("thicknesses_nm")
    if isinstance(mats, list) and isinstance(thicks, list) and len(mats) == len(thicks) and mats:
        if all(isinstance(m, str) and m in PUBLIC_MATERIAL_CATALOG for m in mats):
            opt_models = {"drude_lorentz_metal", "sellmeier_phonon_dielectric", "thermochromic_mott", "phase_change_dual", "electrochromic_states"}
            if all(PUBLIC_MATERIAL_CATALOG[m].properties.get("model") in opt_models for m in mats):
                try:
                    return list(mats), [float(x) for x in thicks]
                except Exception:
                    return None
    return None


def _check_metric_passivity(report: dict[str, Any]) -> dict[str, Any]:
    """Verify bounded optical/thermal/acoustic fractions & finiteness in witness report."""
    metrics = report.get("metrics") or {}
    violations: list[str] = []
    checked_count = 0
    bounded_prefixes = (
        "reflectance", "transmittance", "absorptance", "emissivity",
        "r_", "t_", "a_", "eps_", "alpha_", "abs_",
    )
    for k, v in metrics.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        fv = float(v)
        checked_count += 1
        if not math.isfinite(fv):
            violations.append(f"non-finite metric `{k}`={v}")
            continue
        kl = str(k).lower()
        # Exclude dimensional / non-fractional quantities (dB, thermal resistance K/W, K, mW, Pa, g, lengths, etc.)
        if any(
            ex in kl
            for ex in (
                "db", "delta", "thickness", "um", "nm", "mm", "ghz", "hz", "ratio", "gap",
                "score", "margin", "error", "err", "temp", "deg", "count", "layer", "rl_",
                "r_th", "k_w", "_mw", "_pa", "_kpa", "_mpa", "_gpa", "_ohm", "mass", "_ml",
                "_k", "_w", "fluid", "spread", "feat", "perim", "stress", "disp",
            )
        ):
            continue
        if kl.startswith(bounded_prefixes) and (fv < -1e-6 or fv > 1.0 + 1e-6):
            violations.append(f"fractional metric `{k}`={fv:.4f} outside [0, 1]")
    return {
        "passed": len(violations) == 0,
        "metrics_checked": checked_count,
        "violations": violations,
    }


def _check_twoscale_convergence(
    verifier_source: str,
    candidate_schema: dict[str, Any],
    witness_solution: dict[str, Any],
    witness_score: float,
    timeout_sec: float,
) -> dict[str, Any]:
    """Two-scale finite-difference convergence & Lipschitz consistency check (`h` vs `2h`)."""
    leaves = _collect_continuous_leaves(candidate_schema, witness_solution)
    if not leaves:
        return {"passed": True, "skipped": True, "reason": "no continuous dimensions"}

    selected = leaves[: min(4, len(leaves))]
    cands: list[dict[str, Any]] = []
    meta: list[tuple[str, float, float]] = []
    for path, val, lo, hi in selected:
        span = hi - lo if math.isfinite(hi - lo) else 1.0
        h1 = max(abs(val) * 1e-3, span * 1e-3, 1e-7)
        h2 = 2.0 * h1
        # Choose inward direction so both h1 and h2 stay inside [lo, hi]
        direction = 1.0 if (val + h2 <= hi) else -1.0
        if val + direction * h2 < lo or val + direction * h2 > hi:
            continue
        c1 = copy.deepcopy(witness_solution)
        c2 = copy.deepcopy(witness_solution)
        _set_nested(c1, path, val + direction * h1)
        _set_nested(c2, path, val + direction * h2)
        cands.extend([c1, c2])
        meta.append((".".join(str(p) for p in path), direction * h1, direction * h2))

    if not cands:
        return {"passed": True, "skipped": True, "reason": "no interior perturbation room"}

    eff_per_call = min(timeout_sec, 15.0) if timeout_sec > 20.0 else min(timeout_sec, 6.0)
    evals = run_verifier_on_candidates(
        verifier_source,
        cands,
        timeout_sec=timeout_sec,
        per_call_timeout=eff_per_call,
        skip_ast_check=True,
    )
    finite_ok = True
    converged_ok = True
    max_slope_ratio_err = 0.0
    max_step_jump_rel = 0.0
    dim_reports: list[dict[str, Any]] = []
    score_scale = max(abs(witness_score), 1.0)
    for idx, (label, dh1, dh2) in enumerate(meta):
        e1 = evals[2 * idx]
        e2 = evals[2 * idx + 1]
        if not (e1.get("ok") and e2.get("ok") and e1.get("primary_score") is not None and e2.get("primary_score") is not None):
            finite_ok = False
            converged_ok = False
            dim_reports.append({"dim": label, "ok": False})
            continue
        s1 = float(e1["primary_score"])
        s2 = float(e2["primary_score"])
        if not (math.isfinite(s1) and math.isfinite(s2)):
            finite_ok = False
            converged_ok = False
            dim_reports.append({"dim": label, "ok": False})
            continue
        d1 = (s1 - witness_score) / dh1
        d2 = (s2 - witness_score) / dh2
        denom = max(abs(d1), abs(d2), 1e-3 * score_scale)
        rel_diff = abs(d1 - d2) / denom
        jump_rel = max(abs(s1 - witness_score), abs(s2 - witness_score)) / score_scale
        max_slope_ratio_err = max(max_slope_ratio_err, rel_diff)
        max_step_jump_rel = max(max_step_jump_rel, jump_rel)
        # Reject genuine discontinuities / step jumps while allowing smooth extrema & mild min()-corner kinks
        dim_smooth = not ((rel_diff >= 0.90 and jump_rel >= 0.05) or jump_rel >= 0.50)
        if not dim_smooth:
            converged_ok = False
        dim_reports.append(
            {
                "dim": label,
                "ok": dim_smooth,
                "fd_h": round(d1, 6),
                "fd_2h": round(d2, 6),
                "rel_diff": round(rel_diff, 4),
                "jump_rel": round(jump_rel, 6),
            }
        )

    return {
        "passed": bool(finite_ok and converged_ok),
        "finite_ok": finite_ok,
        "converged_ok": converged_ok,
        "dims_tested": len(dim_reports),
        "max_fd_convergence_rel_diff": round(max_slope_ratio_err, 6),
        "max_step_jump_rel": round(max_step_jump_rel, 6),
        "details": dim_reports,
    }


def _extract_optical_materials_from_candidate(candidate: dict[str, Any]) -> list[str]:
    """Collect any optical/phase-change public material IDs referenced anywhere in `candidate`."""
    opt_models = {
        "drude_lorentz_metal",
        "sellmeier_phonon_dielectric",
        "thermochromic_mott",
        "phase_change_dual",
        "electrochromic_states",
    }
    found: list[str] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, str):
            tokens = [obj] if obj in PUBLIC_MATERIAL_CATALOG else [tok.strip() for tok in obj.replace("/", "+").split("+")]
            for tok in tokens:
                if tok in PUBLIC_MATERIAL_CATALOG:
                    if PUBLIC_MATERIAL_CATALOG[tok].properties.get("model") in opt_models and tok not in found:
                        found.append(tok)
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _walk(v)

    _walk(candidate)
    return found


def _extract_mechanical_material_from_candidate(candidate: dict[str, Any]) -> tuple[str, float, float]:
    """Return `(material_id, E_gpa, nu)` from candidate if present, else canonical `Ti6Al4V`."""
    def _walk(obj: Any) -> str | None:
        if isinstance(obj, str) and obj in PUBLIC_MATERIAL_CATALOG:
            if PUBLIC_MATERIAL_CATALOG[obj].properties.get("model") == "isotropic_elastic_solid":
                return obj
        elif isinstance(obj, dict):
            for v in obj.values():
                hit = _walk(v)
                if hit:
                    return hit
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                hit = _walk(v)
                if hit:
                    return hit
        return None

    mid = _walk(candidate) or "Ti6Al4V"
    props = PUBLIC_MATERIAL_CATALOG[mid].properties
    return mid, float(props.get("E_gpa", 114.0)), float(props.get("nu", 0.34))


def _torcwa_total_rt(sim: Any, order_n: int, *, compute_t: bool = True) -> tuple[float, float]:
    """Sum total power reflectance & transmittance across all 2D diffraction orders and TE/TM pols."""
    orders = [[ox, oy] for ox in range(-order_n, order_n + 1) for oy in range(-order_n, order_n + 1)]
    r_ss = sim.S_parameters(orders=orders, direction="forward", port="reflection", polarization="ss")
    r_ps = sim.S_parameters(orders=orders, direction="forward", port="reflection", polarization="ps")
    r_pp = sim.S_parameters(orders=orders, direction="forward", port="reflection", polarization="pp")
    r_sp = sim.S_parameters(orders=orders, direction="forward", port="reflection", polarization="sp")
    r_s = float((r_ss.abs() ** 2 + r_ps.abs() ** 2).sum().item())
    r_p = float((r_pp.abs() ** 2 + r_sp.abs() ** 2).sum().item())
    r_tot = 0.5 * (r_s + r_p)
    if not compute_t:
        return r_tot, 0.0
    t_ss = sim.S_parameters(orders=orders, direction="forward", port="transmission", polarization="ss")
    t_ps = sim.S_parameters(orders=orders, direction="forward", port="transmission", polarization="ps")
    t_pp = sim.S_parameters(orders=orders, direction="forward", port="transmission", polarization="pp")
    t_sp = sim.S_parameters(orders=orders, direction="forward", port="transmission", polarization="sp")
    t_s = float((t_ss.abs() ** 2 + t_ps.abs() ** 2).sum().item())
    t_p = float((t_pp.abs() ** 2 + t_sp.abs() ** 2).sum().item())
    t_tot = 0.5 * (t_s + t_p)
    return r_tot, t_tot


def _try_community_solver_cross_check(
    solver_key: str,
    candidate: dict[str, Any],
    subdomain: str,
    verifier_source: str = "",
) -> dict[str, Any] | None:
    """Run a lightweight real cross-check if an applicable community solver is installed."""
    if solver_key == "torcwa":
        try:
            import torch
            import torcwa

            stack = _extract_planar_stack_from_candidate(candidate)
            if stack is not None:
                mats, thicks = stack
                lam = 1.55
                theta_deg = 25.0
                sim = torcwa.rcwa(freq=1.0 / lam, order=[0, 0], L=[1.0, 1.0], dtype=torch.complex128)
                sim.add_input_layer(eps=1.0)
                sim.add_output_layer(eps=1.46 ** 2)
                sim.set_incident_angle(inc_ang=math.radians(theta_deg), azi_ang=0.0)
                for m_id, d_nm in zip(mats, thicks):
                    eps_c = complex(eval_optical_permittivity(m_id, [lam], thickness_nm=d_nm)[0])
                    sim.add_layer(thickness=max(d_nm * 1e-3, 1e-4), eps=eps_c)
                sim.solve_global_smatrix()
                R_te = float(sim.S_parameters(orders=[0, 0], direction="forward", port="reflection", polarization="ss", ref_order=[0, 0]).abs().item() ** 2)
                T_te = float(sim.S_parameters(orders=[0, 0], direction="forward", port="transmission", polarization="ss", ref_order=[0, 0]).abs().item() ** 2)
                R_tm = float(sim.S_parameters(orders=[0, 0], direction="forward", port="reflection", polarization="pp", ref_order=[0, 0]).abs().item() ** 2)
                T_tm = float(sim.S_parameters(orders=[0, 0], direction="forward", port="transmission", polarization="pp", ref_order=[0, 0]).abs().item() ** 2)
                # Cross-check live torcwa against independent Redheffer planar S-matrix!
                Rr_te, Tr_te = _redheffer_planar_rt(np.array([lam]), mats, thicks, theta_deg=theta_deg, pol="TE", n_inc=1.0, n_sub=1.46)
                Rr_tm, Tr_tm = _redheffer_planar_rt(np.array([lam]), mats, thicks, theta_deg=theta_deg, pol="TM", n_inc=1.0, n_sub=1.46)
                xerr = float(
                    max(
                        abs(R_te - float(Rr_te[0])),
                        abs(T_te - float(Tr_te[0])),
                        abs(R_tm - float(Rr_tm[0])),
                        abs(T_tm - float(Tr_tm[0])),
                    )
                )
                passive_ok = bool(
                    0.0 <= R_te <= 1.0 + 1e-4
                    and 0.0 <= T_te <= 1.0 + 1e-4
                    and R_te + T_te <= 1.0 + 1e-4
                    and 0.0 <= R_tm <= 1.0 + 1e-4
                    and 0.0 <= T_tm <= 1.0 + 1e-4
                    and R_tm + T_tm <= 1.0 + 1e-4
                )
                return {
                    "solver": "torcwa",
                    "mode": "planar_oblique_te_tm_vs_redheffer",
                    "passed": bool(passive_ok and xerr < 1e-4),
                    "lambda_um": lam,
                    "theta_deg": theta_deg,
                    "R_torcwa_te": round(R_te, 6),
                    "T_torcwa_te": round(T_te, 6),
                    "R_torcwa_tm": round(R_tm, 6),
                    "T_torcwa_tm": round(T_tm, 6),
                    "max_torcwa_vs_redheffer_err": round(xerr, 10),
                }

            # 2D Periodic / Patterned Optical Metasurface live torcwa RCWA cross-check:
            # 1. Lossless multi-order diffraction energy conservation (sum_{m,n} |S_R|^2 + |S_T|^2 == 1)
            # 2. Lorentz reciprocity (|T_fwd(0,0) - T_bwd(0,0)| == 0)
            # 3. Lossy dispersive harmonic convergence (order [2,2] vs [3,3]) using candidate materials
            period_um = 2.4
            if isinstance(candidate, dict):
                for pk in ("period_um", "pitch_um", "lattice_um"):
                    val = candidate.get(pk)
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and 0.2 <= float(val) <= 20.0:
                        period_um = float(val)
                        break

            n_grid = 48
            coords = torch.linspace(0.0, 1.0, n_grid, dtype=torch.float64)
            gx, gy = torch.meshgrid(coords, coords, indexing="ij")
            rad = torch.sqrt((gx - 0.5) ** 2 + (gy - 0.5) ** 2 + 1e-10)
            mask_smooth = torch.sigmoid((0.28 - rad) / 0.025).to(torch.complex128)

            # (1) & (2): Lossless 2D periodic dielectric slab at oblique AND normal incidence with propagating conical orders
            lam_ll = max(0.42 * period_um, 0.55)
            sim_ll = torcwa.rcwa(freq=1.0 / lam_ll, order=[2, 2], L=[period_um, period_um], dtype=torch.complex128)
            sim_ll.add_input_layer(eps=1.0)
            sim_ll.add_output_layer(eps=1.0)
            sim_ll.set_incident_angle(inc_ang=math.radians(23.0), azi_ang=math.radians(17.0))
            eps_ll_grid = (1.5 + (6.25 - 1.5) * mask_smooth)
            sim_ll.add_layer(thickness=0.32 * period_um, eps=eps_ll_grid)
            sim_ll.solve_global_smatrix()
            r_ll, t_ll = _torcwa_total_rt(sim_ll, 2, compute_t=True)
            energy_err = abs(r_ll + t_ll - 1.0)
            t_fwd_00 = sim_ll.S_parameters(orders=[0, 0], direction="forward", port="transmission", polarization="ss")
            t_bwd_00 = sim_ll.S_parameters(orders=[0, 0], direction="backward", port="transmission", polarization="ss")
            recip_err = float(torch.abs(t_fwd_00 - t_bwd_00).item())

            # (2b): Normal-incidence exact Maxwell Poynting flux conservation over conical propagating orders
            sim_n0 = torcwa.rcwa(freq=1.0 / lam_ll, order=[2, 2], L=[period_um, period_um], dtype=torch.complex128)
            sim_n0.add_input_layer(eps=1.0)
            sim_n0.add_output_layer(eps=1.0)
            sim_n0.set_incident_angle(inc_ang=0.0, azi_ang=0.0)
            sim_n0.add_layer(thickness=0.32 * period_um, eps=eps_ll_grid)
            sim_n0.solve_global_smatrix()
            g_n0 = lam_ll / period_um
            prop_n0 = [
                [ox, oy]
                for ox in range(-2, 3)
                for oy in range(-2, 3)
                if (ox * g_n0) ** 2 + (oy * g_n0) ** 2 < 1.0 - 1e-4
            ] or [[0, 0]]
            kx_n0 = torch.tensor([o[0] * g_n0 for o in prop_n0], dtype=torch.float64)
            ky_n0 = torch.tensor([o[1] * g_n0 for o in prop_n0], dtype=torch.float64)
            kz_n0 = torch.sqrt(torch.clamp(1.0 - kx_n0 * kx_n0 - ky_n0 * ky_n0, min=1e-12))
            ex_r = sim_n0.S_parameters(orders=prop_n0, direction="forward", port="reflection", polarization="xx", power_norm=False)
            ey_r = sim_n0.S_parameters(orders=prop_n0, direction="forward", port="reflection", polarization="yx", power_norm=False)
            ez_r = -(kx_n0 * ex_r + ky_n0 * ey_r) / kz_n0
            ex_t = sim_n0.S_parameters(orders=prop_n0, direction="forward", port="transmission", polarization="xx", power_norm=False)
            ey_t = sim_n0.S_parameters(orders=prop_n0, direction="forward", port="transmission", polarization="yx", power_norm=False)
            ez_t = -(kx_n0 * ex_t + ky_n0 * ey_t) / kz_n0
            r_n0 = float((kz_n0 * (ex_r.abs() ** 2 + ey_r.abs() ** 2 + ez_r.abs() ** 2)).sum().item())
            t_n0 = float((kz_n0 * (ex_t.abs() ** 2 + ey_t.abs() ** 2 + ez_t.abs() ** 2)).sum().item())
            normal_energy_err = abs(r_n0 + t_n0 - 1.0)

            # (3): Dispersive lossy 2D patterned cell convergence (order [2,2] vs [3,3]) over opaque Ag backplane
            cand_mats = _extract_optical_materials_from_candidate(candidate)
            mat_hi = next((m for m in cand_mats if PUBLIC_MATERIAL_CATALOG[m].category in ("dielectric", "phase_change")), "Ge")
            mat_lo = next((m for m in cand_mats if m != mat_hi and PUBLIC_MATERIAL_CATALOG[m].category == "dielectric"), "SiO2")
            lam_ir = max(1.25 * period_um, 3.8) if period_um >= 1.2 else 1.55
            eps_hi = complex(eval_optical_permittivity(mat_hi, [lam_ir], temp_c=35.0)[0])
            eps_lo = complex(eval_optical_permittivity(mat_lo, [lam_ir], temp_c=35.0)[0])
            eps_ag = complex(eval_optical_permittivity("Ag", [lam_ir])[0])
            eps_disp_grid = eps_lo + (eps_hi - eps_lo) * mask_smooth
            r_by_ord: dict[int, float] = {}
            for ord_n in (2, 3):
                sim_d = torcwa.rcwa(freq=1.0 / lam_ir, order=[ord_n, ord_n], L=[period_um, period_um], dtype=torch.complex128)
                sim_d.add_input_layer(eps=1.0)
                sim_d.add_output_layer(eps=eps_ag)
                sim_d.set_incident_angle(inc_ang=math.radians(30.0), azi_ang=math.radians(15.0))
                sim_d.add_layer(thickness=max(0.18 * period_um, 0.25), eps=eps_disp_grid)
                sim_d.solve_global_smatrix()
                r_d, _ = _torcwa_total_rt(sim_d, ord_n, compute_t=False)
                r_by_ord[ord_n] = r_d

            conv_diff = abs(r_by_ord[3] - r_by_ord[2])
            passive_2d = (
                0.0 <= r_by_ord[2] <= 1.0 + 1e-4
                and 0.0 <= r_by_ord[3] <= 1.0 + 1e-4
                and energy_err < 1e-6
                and normal_energy_err < 1e-6
                and recip_err < 1e-6
                and conv_diff < 0.30
            )
            return {
                "solver": "torcwa",
                "mode": "2d_periodic_rcwa_energy_reciprocity_and_harmonic_convergence",
                "passed": bool(passive_2d and math.isfinite(conv_diff)),
                "period_um": round(period_um, 4),
                "materials_checked": [mat_hi, mat_lo, "Ag"],
                "lossless_R_plus_T_err": round(energy_err, 12),
                "normal_conical_R_plus_T_err": round(normal_energy_err, 12),
                "lorentz_reciprocity_err": round(recip_err, 12),
                "R_order2": round(r_by_ord[2], 6),
                "R_order3": round(r_by_ord[3], 6),
                "order2_vs_order3_diff": round(conv_diff, 6),
                "verifier_uses_torcwa": bool("torcwa" in verifier_source),
            }
        except Exception as exc:
            return {"solver": "torcwa", "passed": False, "error": f"{type(exc).__name__}: {exc}"}

    if solver_key == "skfem":
        try:
            import skfem
            from skfem import Basis, BilinearForm, ElementTriP1, ElementVector, MeshTri, condense, solve
            from skfem.helpers import ddot, dot, grad, sym_grad, trace
            from scipy.sparse.linalg import eigsh

            mid, E_gpa, nu = _extract_mechanical_material_from_candidate(candidate)
            mesh = MeshTri().refined(3)
            e_scalar = ElementTriP1()
            basis_vec = Basis(mesh, ElementVector(e_scalar))

            # 2D plane-stress linear elasticity bilinear form
            E_val = E_gpa
            lam_ps = E_val * nu / (1.0 - nu * nu)
            mu_ps = E_val / (2.0 * (1.0 + nu))

            @BilinearForm
            def _elasticity_form(u: Any, v: Any, _: Any) -> Any:
                eu, ev = sym_grad(u), sym_grad(v)
                return 2.0 * mu_ps * ddot(eu, ev) + lam_ps * trace(eu) * trace(ev)

            K = _elasticity_form.assemble(basis_vec)
            sym_err = float(abs(K - K.T).max())

            # Rigid-body translation nullspace check: u_x = 1, u_y = -0.5 -> K @ u_rb == 0
            n_dofs = basis_vec.N
            u_rb = np.zeros(n_dofs, dtype=np.float64)
            u_rb[0::2] = 1.0
            u_rb[1::2] = -0.5
            rb_err = float(np.max(np.abs(K @ u_rb)) / max(float(abs(K).max()), 1.0))

            # Exact uniaxial tensile patch test: u_exact = (eps0 * x, -nu * eps0 * y)
            eps0 = 1e-3
            coords = basis_vec.doflocs
            u_exact = np.zeros(n_dofs, dtype=np.float64)
            u_exact[0::2] = eps0 * coords[0, 0::2]
            u_exact[1::2] = -nu * eps0 * coords[1, 1::2]
            b_dofs = basis_vec.get_dofs().all()
            u_sol = solve(*condense(K, np.zeros(n_dofs), x=u_exact, D=b_dofs))
            patch_err = float(np.max(np.abs(u_sol - u_exact)))

            # Strain energy check: 0.5 * u^T K u == 0.5 * E * eps0^2 * Area (Area = 1.0)
            w_fem = 0.5 * float(u_sol @ (K @ u_sol))
            w_exact = 0.5 * E_val * (eps0 ** 2) * 1.0
            energy_rel_err = abs(w_fem - w_exact) / max(w_exact, 1e-18)

            out: dict[str, Any] = {
                "solver": "skfem",
                "skfem_version": str(getattr(skfem, "__version__", "unknown")),
                "mode": "2d_plane_stress_elasticity_patch_test",
                "material_checked": mid,
                "E_gpa": E_val,
                "nu": nu,
                "stiffness_sym_err": sym_err,
                "rigid_body_nullspace_err": rb_err,
                "patch_test_max_err": patch_err,
                "strain_energy_rel_err": energy_rel_err,
            }
            passed_ok = bool(sym_err < 1e-10 and rb_err < 1e-10 and patch_err < 1e-10 and energy_rel_err < 1e-9)

            # For thermal-fluid / Darcy-conduction PDE subdomains, verify 2D Darcy mass conservation
            # and conjugate conduction-convection energy balance + linear-gradient patch test in skfem!
            low_sub = subdomain.lower()
            if any(tok in low_sub for tok in ("fluid", "heatsink", "darcy", "conduction", "convection", "pde")):
                from skfem import LinearForm

                basis_sc = Basis(mesh, e_scalar)
                k_val = 140.0
                h_val = 2500.0
                q0 = 5.0e5

                @BilinearForm
                def _diff_form(u: Any, v: Any, _: Any) -> Any:
                    return k_val * dot(grad(u), grad(v))

                @BilinearForm
                def _robin_form(u: Any, v: Any, _: Any) -> Any:
                    return k_val * dot(grad(u), grad(v)) + h_val * u * v

                @LinearForm
                def _src_form(v: Any, _: Any) -> Any:
                    return q0 * v

                # 1. Exact uniform conduction-convection balance: T_exact == q0 / h_val everywhere
                A_cc = _robin_form.assemble(basis_sc)
                b_cc = _src_form.assemble(basis_sc)
                t_cc = solve(A_cc, b_cc)
                t_exact_const = q0 / h_val
                cc_const_err = float(np.max(np.abs(t_cc - t_exact_const)) / t_exact_const)

                # 2. Exact 2D Darcy linear pressure gradient patch test & inlet/outlet flux conservation
                A_diff = _diff_form.assemble(basis_sc)
                in_dofs = basis_sc.get_dofs(lambda x: np.isclose(x[0], 0.0)).all()
                out_dofs = basis_sc.get_dofs(lambda x: np.isclose(x[0], 1.0)).all()
                p_bc = np.zeros(basis_sc.N, dtype=np.float64)
                p_bc[in_dofs] = 100.0
                p_sol = solve(*condense(A_diff, np.zeros(basis_sc.N), x=p_bc, D=np.union1d(in_dofs, out_dofs)))
                p_exact = 100.0 * (1.0 - basis_sc.doflocs[0])
                darcy_patch_err = float(np.max(np.abs(p_sol - p_exact)) / 100.0)
                res_darcy = A_diff @ p_sol
                flux_in = float(np.sum(res_darcy[in_dofs]))
                flux_out = float(-np.sum(res_darcy[out_dofs]))
                flux_cons_err = abs(flux_in - flux_out) / max(abs(flux_in), 1e-18)

                out["mode"] = "2d_darcy_conduction_convection_and_elasticity_fem"
                out["darcy_linear_patch_rel_err"] = darcy_patch_err
                out["darcy_flux_conservation_rel_err"] = flux_cons_err
                out["conjugate_energy_balance_rel_err"] = cc_const_err
                out["verifier_uses_skfem"] = bool("skfem" in verifier_source)
                passed_ok = bool(
                    passed_ok
                    and darcy_patch_err < 1e-10
                    and flux_cons_err < 1e-10
                    and cc_const_err < 1e-10
                )

            # For acoustic/phononic subdomains, also verify 2D Dirichlet Laplacian fundamental mode (2*pi^2)
            if any(tok in low_sub for tok in ("acoustic", "phononic", "elastodynamic", "helmholtz")):
                basis_sc = Basis(mesh, e_scalar)

                @BilinearForm
                def _lap_form(u: Any, v: Any, _: Any) -> Any:
                    return dot(grad(u), grad(v))

                @BilinearForm
                def _mass_form(u: Any, v: Any, _: Any) -> Any:
                    return u * v

                A_sc = _lap_form.assemble(basis_sc)
                M_sc = _mass_form.assemble(basis_sc)
                d_nodes = mesh.boundary_nodes()
                A_int, M_int = condense(A_sc, M_sc, D=d_nodes, expand=False)
                eigvals, _ = eigsh(A_int, k=1, M=M_int, sigma=0.0, which="LM")
                lam1_fem = float(eigvals[0])
                lam1_exact = 2.0 * (math.pi ** 2)
                eig_rel_err = abs(lam1_fem - lam1_exact) / lam1_exact
                out["mode"] = "2d_elasticity_and_helmholtz_eigenvalue_fem"
                out["helmholtz_lam1_fem"] = round(lam1_fem, 6)
                out["helmholtz_lam1_exact"] = round(lam1_exact, 6)
                out["helmholtz_eig_rel_err"] = round(eig_rel_err, 6)
                passed_ok = bool(passed_ok and eig_rel_err < 0.05)

            out["passed"] = passed_ok
            return out
        except Exception as exc:
            return {"solver": "skfem", "passed": False, "error": f"{type(exc).__name__}: {exc}"}

    if solver_key == "jax":
        try:
            import jax.numpy as jnp

            stack = _extract_planar_stack_from_candidate(candidate)
            if stack is None:
                return None
            mats, thicks = stack
            lams = np.array([0.55, 1.55, 10.0])
            R_l, T_l, _ = _abeles_planar_rt(lams, mats, thicks, theta_deg=0.0, pol="TE", lossless_test=True)
            R_ab, T_ab, _ = _abeles_planar_rt(lams, mats, thicks, theta_deg=0.0, pol="TE")
            R_rd, T_rd = _redheffer_planar_rt(lams, mats, thicks, theta_deg=0.0, pol="TE")
            err = float(jnp.max(jnp.abs(jnp.asarray(R_l) + jnp.asarray(T_l) - 1.0)))
            x_err = float(max(jnp.max(jnp.abs(jnp.asarray(R_ab) - jnp.asarray(R_rd))), jnp.max(jnp.abs(jnp.asarray(T_ab) - jnp.asarray(T_rd)))))
            return {
                "solver": "jax",
                "passed": bool(err < 1e-9 and x_err < 1e-6),
                "max_lossless_energy_err": err,
                "max_abeles_vs_redheffer_err": x_err,
            }
        except Exception as exc:
            return {"solver": "jax", "passed": False, "error": f"{type(exc).__name__}: {exc}"}

    return None


def cross_validate_task_physics(
    task: Any,
    witness_solution: dict[str, Any] | None = None,
    *,
    timeout_sec: float = 20.0,
) -> dict[str, Any]:
    """Cross-validate a task's physics against available external solvers or independent fallback checks.

    Accepts `OpenWorldTask`, `SynthesizedDraft`, or a mapping with keys
    `verifier_source`, `candidate_schema`, `subdomain`, and `witness_solution`.
    Returns a structured `external_solver_validation` dictionary for `task.metadata`.
    """
    t0 = time.perf_counter()
    if isinstance(task, dict):
        verifier_source = str(task["verifier_source"])
        candidate_schema = dict(task["candidate_schema"])
        subdomain = str(task.get("subdomain", "unknown"))
        witness = witness_solution if witness_solution is not None else dict(task["witness_solution"])
    else:
        verifier_source = str(task.verifier_source)
        candidate_schema = dict(task.candidate_schema)
        subdomain = str(task.subdomain)
        witness = witness_solution if witness_solution is not None else dict(task.witness_solution)

    available_map = detect_available_external_solvers()
    available_names = sorted(k for k, v in available_map.items() if v.get("available"))
    matched_solvers = _match_solvers_for_subdomain(subdomain, available_map)

    checks: dict[str, Any] = {}
    community_results: list[dict[str, Any]] = []
    for solver_key in matched_solvers:
        res = _try_community_solver_cross_check(
            solver_key,
            witness,
            subdomain,
            verifier_source=verifier_source,
        )
        if res is not None:
            community_results.append(res)

    # Always run independent fallback verification checks (self_test, passivity, convergence, reciprocity)
    single_cap = min(timeout_sec, 25.0) if timeout_sec > 20.0 else min(timeout_sec, 12.0)
    st_ok, st_details, st_err = run_verifier_self_test(verifier_source, timeout_sec=single_cap)
    checks["analytical_self_test"] = {
        "passed": bool(st_ok),
        "error": st_err,
        "details": st_details,
    }

    w_ev = run_verifier_on_candidates(
        verifier_source,
        [witness],
        timeout_sec=max(single_cap, min(timeout_sec, 30.0)),
        per_call_timeout=single_cap,
        skip_ast_check=True,
    )[0]
    w_rep = w_ev.get("report") or {}
    w_score = float(w_ev["primary_score"]) if w_ev.get("primary_score") is not None else 0.0
    checks["witness_verification"] = {
        "passed": bool(w_ev.get("ok") and w_ev.get("passed")),
        "primary_score": w_ev.get("primary_score"),
        "min_margin": w_ev.get("min_margin"),
        "error": w_ev.get("error"),
    }
    checks["passivity_and_bounds"] = _check_metric_passivity(w_rep)
    checks["twoscale_fd_convergence"] = _check_twoscale_convergence(
        verifier_source,
        candidate_schema,
        witness,
        w_score,
        timeout_sec=timeout_sec,
    )

    # Independent Abeles TMM vs Redheffer S-matrix cross-check, true lossless R+T=1 energy conservation, & TE/TM reciprocity
    planar = _extract_planar_stack_from_candidate(witness)
    if planar is not None:
        mats, thicks = planar
        lams = np.array([0.45, 0.55, 0.70, 1.06, 1.55, 4.0, 10.6], dtype=np.float64)
        R_te, T_te, A_te = _abeles_planar_rt(lams, mats, thicks, theta_deg=25.0, pol="TE", n_inc=1.0, n_sub=1.46)
        R_tm, T_tm, A_tm = _abeles_planar_rt(lams, mats, thicks, theta_deg=25.0, pol="TM", n_inc=1.0, n_sub=1.46)
        # 1. Non-tautological lossless unitary energy conservation: |R + T - 1.0| (without using A = 1 - R - T!)
        Rl_te, Tl_te, _ = _abeles_planar_rt(lams, mats, thicks, theta_deg=25.0, pol="TE", n_inc=1.0, n_sub=1.46, lossless_test=True)
        Rl_tm, Tl_tm, _ = _abeles_planar_rt(lams, mats, thicks, theta_deg=25.0, pol="TM", n_inc=1.0, n_sub=1.46, lossless_test=True)
        energy_err = float(max(np.max(np.abs(Rl_te + Tl_te - 1.0)), np.max(np.abs(Rl_tm + Tl_tm - 1.0))))
        # 2. Independent two-algorithm cross-check: Abeles 2x2 matrix vs Redheffer S-matrix on the actual lossy stack
        Rr_te, Tr_te = _redheffer_planar_rt(lams, mats, thicks, theta_deg=25.0, pol="TE", n_inc=1.0, n_sub=1.46)
        Rr_tm, Tr_tm = _redheffer_planar_rt(lams, mats, thicks, theta_deg=25.0, pol="TM", n_inc=1.0, n_sub=1.46)
        xmethod_err = float(
            max(
                np.max(np.abs(R_te - Rr_te)),
                np.max(np.abs(T_te - Tr_te)),
                np.max(np.abs(R_tm - Rr_tm)),
                np.max(np.abs(T_tm - Tr_tm)),
            )
        )
        # 3. Lorentz reciprocity: forward (air -> stack -> air) vs reversed (air -> rev(stack) -> air) for TE & TM
        _, T_fwd_te, _ = _abeles_planar_rt(lams, mats, thicks, theta_deg=25.0, pol="TE", n_inc=1.0, n_sub=1.0)
        _, T_bwd_te, _ = _abeles_planar_rt(lams, list(reversed(mats)), list(reversed(thicks)), theta_deg=25.0, pol="TE", n_inc=1.0, n_sub=1.0)
        _, T_fwd_tm, _ = _abeles_planar_rt(lams, mats, thicks, theta_deg=25.0, pol="TM", n_inc=1.0, n_sub=1.0)
        _, T_bwd_tm, _ = _abeles_planar_rt(lams, list(reversed(mats)), list(reversed(thicks)), theta_deg=25.0, pol="TM", n_inc=1.0, n_sub=1.0)
        recip_err = float(max(np.max(np.abs(T_fwd_te - T_bwd_te)), np.max(np.abs(T_fwd_tm - T_bwd_tm))))
        passive_ok = bool(
            np.all(R_te >= -1e-7) and np.all(T_te >= -1e-7) and np.all(R_te + T_te <= 1.0 + 1e-6)
            and np.all(R_tm >= -1e-7) and np.all(T_tm >= -1e-7) and np.all(R_tm + T_tm <= 1.0 + 1e-6)
        )
        checks["independent_abeles_tmm_reciprocity"] = {
            "passed": bool(passive_ok and energy_err < 1e-9 and xmethod_err < 1e-6 and recip_err < 1e-8),
            "max_energy_conservation_err": energy_err,
            "max_abeles_vs_redheffer_err": xmethod_err,
            "max_lorentz_reciprocity_err": recip_err,
            "passive_RTA_nonnegative": passive_ok,
        }

    if community_results:
        checks["community_solvers"] = community_results
        validation_mode = "community_solver_plus_independent_audit"
        comm_ok = all(bool(c.get("passed", False)) for c in community_results)
    else:
        validation_mode = "independent_fallback_physics_audit"
        comm_ok = True

    all_passed = (
        comm_ok
        and checks["analytical_self_test"]["passed"]
        and checks["witness_verification"]["passed"]
        and checks["passivity_and_bounds"]["passed"]
        and checks["twoscale_fd_convergence"]["passed"]
        and checks.get("independent_abeles_tmm_reciprocity", {}).get("passed", True)
    )

    notes = (
        f"Cross-validated using installed solvers: {matched_solvers}."
        if community_results
        else (
            "No applicable external community physics solver installed in environment "
            f"(available={available_names}); completed independent analytical self_test, "
            "passivity, two-scale finite-difference convergence, and reciprocity audit."
        )
    )

    return {
        "passed": bool(all_passed),
        "status": "validated" if all_passed else "failed",
        "validation_mode": validation_mode,
        "subdomain": subdomain,
        "available_solvers": available_names,
        "matched_solvers": matched_solvers,
        "solver_inventory": available_map,
        "checks": checks,
        "notes": notes,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


__all__ = [
    "SOLVER_SPECS",
    "cross_validate_task_physics",
    "detect_available_external_solvers",
]
