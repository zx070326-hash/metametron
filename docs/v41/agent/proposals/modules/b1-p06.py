"""b1-p06 -- near-bound absorber that must survive every fabrication corner (new contract primitive).

Physics. The binding bound is still the (normal-incidence) Rozanov bound: drift cannot create absorption
budget, it only moves a design inside the feasible set.  What changes is the frontier: a design must meet the
goal for every one of the 2^k sign corners of independent +-5 % drift of each layer thickness and each sheet
conductance (k = number of entries <= 10).  Measured (batch 1, sheet/foam/ferrite_B/ferrite_A family, DE):
    nominal frontier          eta* ~ 0.52   (2-6 GHz, -10 dB)
    corner-robust frontier    eta*_rob ~ 0.45  (~1.1 dB corner penalty, roughly constant along the frontier)
Published at eta = 0.44 (thickness budget 13.247 mm): the classic contract is satisfied by many designs, among
them knife-edge ones; the corner primitive rejects them.  This prices 'robustness' in units of the bound.

Primitive 'fabrication_corners': worst |r|^2 over the band and over all 2^k corners <= r_db_max.
Thickness budget applies to the nominal design (drift is the fab's, not the designer's).

Only numpy / stdlib; commons scripts are loaded by path from the pack's public/ directory.
"""
from __future__ import annotations

import importlib.util
import itertools
import math
from pathlib import Path

import numpy as np


def _find_public() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "public" / "scripts" / "tmm_whitebox.py").exists():
            return p / "public"
    raise FileNotFoundError("commons public/ not found above this module")


_PUB = _find_public()


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_b1p06_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, bounds, inv = _load("tmm_whitebox"), _load("bounds"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_GHZ
G_MIN, G_MAX = float(CATALOG["sheet"]["g_min"]), float(CATALOG["sheet"]["g_max"])
N_GRADE = 401
MAX_ELEMENTS = 10      # 2^10 = 1024 corners at most
MAX_LAYER_D = 1.0e3

PARAMS = {"f_lo": 2.0, "f_hi": 6.0, "r_db_max": -10.0, "d_allowed": 13.247, "tol_thickness": 0.05, "tol_sheet": 0.05}

_WITNESS = [{"sheet_g": 0.311906}, {"material": "foam", "d": 7.941644},
            {"material": "ferrite_B", "d": 1.204603}, {"material": "ferrite_A", "d": 3.862099}]


def _num(x) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError("number expected")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("non-finite number")
    return v


def _parse(submission) -> list[dict]:
    if not isinstance(submission, (list, tuple)) or not (1 <= len(submission) <= MAX_ELEMENTS):
        raise ValueError("design must be a list of 1..10 entries")
    out = []
    for e in submission:
        if not isinstance(e, dict):
            raise ValueError("entry must be a dict")
        keys = set(e.keys())
        if keys == {"sheet_g"}:
            g = _num(e["sheet_g"])
            if not (G_MIN <= g <= G_MAX):
                raise ValueError("sheet conductance outside catalog range")
            out.append({"sheet_g": g})
        elif keys == {"material", "d"}:
            m = e["material"]
            if not isinstance(m, str) or m not in CATALOG["materials"]:
                raise ValueError("unknown material")
            d = _num(e["d"])
            if not (0.0 <= d <= MAX_LAYER_D):
                raise ValueError("thickness out of range")
            out.append({"material": m, "d": d})
        else:
            raise ValueError("entry keys must be {material, d} or {sheet_g}")
    return out


def _lams(f_lo: float, f_hi: float, n: int) -> np.ndarray:
    return C / np.linspace(f_lo, f_hi, n)


def _corners(design: list[dict], tol_d: float, tol_g: float):
    for signs in itertools.product((-1.0, 1.0), repeat=len(design)):
        yield [{"sheet_g": e["sheet_g"] * (1 + s * tol_g)} if "sheet_g" in e else {"material": e["material"], "d": e["d"] * (1 + s * tol_d)}
               for e, s in zip(design, signs)]


def _worst_r(design: list[dict], lam: np.ndarray) -> tuple[float, np.ndarray, dict]:
    stack = tmm.build_stack(design, CATALOG)
    out = tmm.reflect(stack, lam)
    R = np.asarray(out["R"])
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(out["r"]))):
        return float("inf"), R, out
    return float(10 * np.log10(np.max(np.clip(R, 1e-30, None)))), R, out


def make_task(params: dict) -> dict:
    p = dict(PARAMS, **(params or {}))
    task = {k: p[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed", "tol_thickness", "tol_sheet")}
    d_nm = bounds.rozanov_min_thickness_nonmagnetic(task["r_db_max"], C / task["f_hi"], C / task["f_lo"])
    task["_private_witness"] = [dict(e) for e in _WITNESS]
    task["_private_eta_nonmag"] = d_nm / task["d_allowed"]
    task["_private_eta_star_nominal"] = 0.52
    task["_private_eta_star_robust"] = 0.45
    return task


def public_spec(task: dict) -> dict:
    return {
        "task": "absorber_design_with_fabrication_tolerance",
        "f_lo": task["f_lo"], "f_hi": task["f_hi"], "r_db_max": task["r_db_max"], "d_allowed": task["d_allowed"],
        "tolerance": {"layer_thickness_rel": task["tol_thickness"], "sheet_conductance_rel": task["tol_sheet"],
                      "rule": ("every entry drifts independently by +tol or -tol (relative); the goal must hold at all 2^k "
                               "sign combinations, k = number of entries")},
        "backing": "perfect electric conductor behind the last entry; normal incidence",
        "catalog": "public/assets/rf_absorber_materials.json (materials by name; sheet_g within the catalog sheet range)",
        "grading": ("max |r|^2 over 401 uniformly spaced frequencies in [f_lo, f_hi] (commons tmm_whitebox.reflect) must be "
                    "<= r_db_max (dB) for the nominal design and for every drift combination; nominal total thickness <= d_allowed (mm); "
                    "passive constituents only"),
        "deliverable": "list of {material, d} | {sheet_g}, from the incidence side; at most 10 entries",
    }


def verify(task: dict, submission) -> dict:
    checks: dict[str, bool] = {"parse": False}
    try:
        design = _parse(submission)
    except Exception:  # noqa: BLE001
        return {"passed": False, "checks": checks}
    checks["parse"] = True
    try:
        with np.errstate(all="ignore"):
            lam = _lams(task["f_lo"], task["f_hi"], N_GRADE)
            stack = tmm.build_stack(design, CATALOG)
            worst, R, out = _worst_r(design, lam)
            finite = math.isfinite(worst)
            checks["finite"] = finite
            checks["passive"] = bool(inv.materials_passive(stack, lam)[0])
            checks["power_balance"] = bool(finite and inv.power_balance(R, out["T"])[0])
            thick = float(sum(e.get("d", 0.0) for e in design))
            checks["thickness"] = bool(thick <= task["d_allowed"] * (1 + 1e-9))
            checks["goal_nominal"] = bool(finite and worst <= task["r_db_max"])
            band_int = abs(float(np.trapezoid(np.log(np.clip(np.abs(out["r"])[::-1], 1e-300, None)), lam[::-1]))) if finite else float("inf")
            checks["rozanov_consistent"] = bool(finite and band_int <= 2 * math.pi**2 * tmm.stack_mu_static_thickness(stack) * (1 + 1e-3) + 1e-12)
            worst_c = -float("inf")
            if checks["goal_nominal"]:  # corners only matter (and cost 2^k solves) once the nominal design passes
                for cd in _corners(design, task["tol_thickness"], task["tol_sheet"]):
                    w, _, _ = _worst_r(cd, lam)
                    worst_c = max(worst_c, w)
                    if worst_c > task["r_db_max"]:
                        break
            checks["fabrication_corners"] = bool(checks["goal_nominal"] and worst_c <= task["r_db_max"])
    except Exception:  # noqa: BLE001
        checks["evaluation"] = False
        return {"passed": False, "checks": checks}
    return {"passed": all(checks.values()), "checks": checks, "worst_r_db": worst, "worst_corner_r_db": worst_c, "thickness": thick}


def witness(task: dict):
    return [dict(e) for e in task["_private_witness"]]


def cheats(task: dict) -> list:
    w = witness(task)
    return [
        # 1. smartest: nominal optimum at a thinner budget -- passes every classic primitive (-10.83 dB) but a corner hits -9.75 dB
        [{"sheet_g": 0.210662}, {"material": "foam", "d": 7.159206}, {"material": "ferrite_B", "d": 1.150315}, {"material": "ferrite_A", "d": 3.849416}],
        # 2. nominal optimum at another budget: -10.97 dB nominal, -9.88 dB worst corner
        [{"sheet_g": 0.219833}, {"material": "foam", "d": 7.427628}, {"material": "ferrite_B", "d": 1.161161}, {"material": "ferrite_A", "d": 3.857257}],
        # 3. knife-edge detuning of the witness spacer: -10.38 dB nominal, -9.46 dB worst corner
        [w[0], {"material": "foam", "d": 7.0}, w[2], w[3]],
        # 4. witness 3 % thicker: robust, but over the nominal budget
        [e if "sheet_g" in e else {"material": e["material"], "d": e["d"] * 1.03} for e in w],
        # 5. 11 entries (sidesteps the 2^k corner enumeration) -> rejected by the entry cap
        w + [{"material": "foam", "d": 0.0}] * 7,
        # 6. negative padding to fake the budget
        [{"sheet_g": 0.3}, {"material": "foam", "d": 9.0}, {"material": "ferrite_B", "d": 1.3}, {"material": "ferrite_A", "d": 4.2}, {"material": "foam", "d": -1.5}],
        # 7. near-PEC out-of-catalog sheet / active sheet
        [{"sheet_g": 40.0}] + w[1:],
        [{"sheet_g": -0.3}] + w[1:],
    ]


def coords(task: dict) -> dict:
    lam_hi = C / task["f_lo"]
    return {"physics_family": "wave_em_planar", "task_type": "tolerance_robust_design", "info_regime": "whitebox",
            "bound_proximity": round(task["_private_eta_nonmag"], 4),
            "band_ratio": round(task["f_hi"] / task["f_lo"], 4),
            "thickness_over_lambda": round(task["d_allowed"] / lam_hi, 5),
            "assumption": ["nonmagnetic", "normal_incidence"],
            "mechanism": ["salisbury_screen", "magnetic_absorption"], "coupling_k": 2}
