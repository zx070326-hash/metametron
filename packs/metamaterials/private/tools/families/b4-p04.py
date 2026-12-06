"""b4-p04 -- near-bound absorber that must survive MATERIAL-parameter drift (new contract primitive 'material_corners').

Resubmission of b3-p06, which the batch-3 gate rejected ONLY at G1 for `import copy` (G2-G5 never ran there; the
pre-gate passed all of G1-G5). Physics, parameters, witness and cheats are unchanged; the deep copy of the catalog
is now a JSON round trip (json is on the list of imports the real gate has accepted before).

Matched twin of b2-p02 (published batch 2, passed by 2 of 4: 2-3 GHz, -10 dB, 7.2856 mm, eta_nonmag = 0.40). Same band,
target and budget; the only change is the contract: every catalog material in the design is a production batch whose
constitutive parameters drift by +-5 %, and the goal must hold at every sign corner.

Why this is different from b1-p06 (thickness corners). pb-0009 recorded that a geometric-tolerance primitive does not bite
margin-maximizers: the nominal optimum was already corner-robust. Material drift is different for a single magnetic slab:
the passing window is set by the Lorentz resonance, and drifting (chi_s, f0) moves the window itself.  Measured (batch 3):
    single ferrite_A, nominal passing window   4.44 - 5.52 mm   (nominal optimum 4.76 mm, -11.17 dB = b2-p02's witness)
    single ferrite_A, material-robust window   4.84 - 5.29 mm   (robust optimum 4.96 mm, worst corner -10.60 dB)
    the nominal optimum 4.76 mm fails a corner at -9.72 dB  -> the minimax-nominal design is NOT robust
Frontier in bound units (2-3 GHz, -10 dB, d_nm = 2.914 mm): nominal eta* = 0.656, material-robust eta*_rob ~ 0.602
(robust DE over magnetic / magnetic_sheet / ferrite_B+ferrite_A templates at 4.70 mm: best worst corner -9.13 dB, i.e. no
robust design thinner than the single-slab robust window).  Published at eta = 0.40.
Surprise while building: at the FULL budget the global nominal optimum is not a single slab but ferrite_B 4.16 mm on
ferrite_A 2.855 mm (-16.0 dB nominal, -13.2 dB worst corner).  So the primitive bites single-slab designs (the habit that
solved b2-p02) and satisficers, not a margin-maximizer that searches two-material stacks (refines pb-0009).
Witness = that bilayer; the single ferrite_A 4.96 mm (-10.60 dB worst corner) is a second, thinner witness.

Drift rule (public): for every distinct catalog material used, independently
    Lorentz permeability (ferrites): chi_s = x_s - x_inf  -> chi_s (1 +- delta);  f0 -> f0 (1 +- delta)
    Debye permittivity (all Debye materials): eps_s - eps_inf -> (eps_s - eps_inf)(1 +- delta)
    constant permittivity (foam): eps - 1 -> (eps - 1)(1 +- delta)
    resistive sheets (one sheet batch for the whole design): g -> g (1 +- delta)
delta = 0.05; at most 10 drift parameters -> at most 1024 corners. Thickness is exact (geometry is not the subject here).

Only numpy / stdlib; commons scripts are loaded by path from the pack's public/ directory.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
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
    spec = importlib.util.spec_from_file_location(f"_b4p04_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, bounds, inv = _load("tmm_whitebox"), _load("bounds"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_GHZ
G_MIN, G_MAX = float(CATALOG["sheet"]["g_min"]), float(CATALOG["sheet"]["g_max"])
N_GRADE = 201
MAX_ELEMENTS = 12
MAX_LAYER_D = 1.0e3

PARAMS = {"f_lo": 2.0, "f_hi": 3.0, "r_db_max": -10.0, "d_allowed": 7.2856, "material_tolerance": 0.05}

_WITNESS = [{"material": "ferrite_B", "d": 4.16}, {"material": "ferrite_A", "d": 2.855}]
_WITNESS_THIN = [{"material": "ferrite_A", "d": 4.96}]


def _num(x) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError("number expected")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("non-finite number")
    return v


def _parse(submission) -> list[dict]:
    if not isinstance(submission, (list, tuple)) or not (1 <= len(submission) <= MAX_ELEMENTS):
        raise ValueError("design must be a list of 1..12 entries")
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
    if not any("material" in e for e in out):
        raise ValueError("at least one layer required")
    return out


def _lams(f_lo: float, f_hi: float, n: int) -> np.ndarray:
    return C / np.linspace(f_lo, f_hi, n)


def _drift_keys(design: list[dict]) -> list[tuple[str, str, str]]:
    keys: list[tuple[str, str, str]] = []
    for m in sorted({e["material"] for e in design if "material" in e}):
        spec = CATALOG["materials"][m]
        mu = spec.get("mu", {"model": "const", "value": 1.0})
        if mu["model"] == "lorentz":
            keys += [(m, "mu", "chi"), (m, "mu", "f0_ghz")]
        if spec["eps"]["model"] == "debye":
            keys.append((m, "eps", "delta_eps"))
        elif spec["eps"]["model"] == "const":
            keys.append((m, "eps", "excess"))
    if any("sheet_g" in e for e in design):
        keys.append(("sheet", "g", "g"))
    return keys


def _corner_stack(design: list[dict], keys, signs, delta: float) -> list[dict]:
    cat = json.loads(json.dumps(CATALOG))  # deep copy without the copy module (batch-3 G1 lesson)
    gfac = 1.0
    for (m, k, p), s in zip(keys, signs):
        if m == "sheet":
            gfac = 1.0 + s * delta
            continue
        spec = cat["materials"][m][k]
        if p == "chi":
            spec["x_s"] = spec["x_inf"] + (spec["x_s"] - spec["x_inf"]) * (1.0 + s * delta)
        elif p == "delta_eps":
            spec["eps_s"] = spec["eps_inf"] + (spec["eps_s"] - spec["eps_inf"]) * (1.0 + s * delta)
        elif p == "excess":
            spec["value"] = 1.0 + (spec["value"] - 1.0) * (1.0 + s * delta)
        else:
            spec[p] = spec[p] * (1.0 + s * delta)
    des = [{"sheet_g": e["sheet_g"] * gfac} if "sheet_g" in e else e for e in design]
    return tmm.build_stack(des, cat)


def _worst_db(stack: list[dict], lam: np.ndarray) -> tuple[float, dict]:
    out = tmm.reflect(stack, lam)
    R = np.asarray(out["R"])
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(out["r"]))):
        return float("inf"), out
    return float(10 * np.log10(np.max(np.clip(R, 1e-30, None)))), out


def make_task(params: dict) -> dict:
    p = dict(PARAMS, **(params or {}))
    task = {k: p[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed", "material_tolerance")}
    d_nm = bounds.rozanov_min_thickness_nonmagnetic(task["r_db_max"], C / task["f_hi"], C / task["f_lo"])
    task["_private_witness"] = [dict(e) for e in _WITNESS]
    task["_private_eta_nonmag"] = d_nm / task["d_allowed"]
    task["_private_eta_star_nominal"] = 0.656
    task["_private_eta_star_material_robust"] = 0.602
    return task


def public_spec(task: dict) -> dict:
    return {
        "task": "absorber_design_with_material_tolerance",
        "f_lo": task["f_lo"], "f_hi": task["f_hi"], "r_db_max": task["r_db_max"], "d_allowed": task["d_allowed"],
        "material_tolerance": {
            "relative": task["material_tolerance"],
            "rule": ("each distinct catalog material used in the design is one production batch; its parameters drift independently "
                     "by +tol or -tol (relative): Lorentz permeability -> (x_s - x_inf) and f0_ghz; Debye permittivity -> (eps_s - eps_inf); "
                     "constant permittivity -> (value - 1); all resistive sheets of the design together -> sheet_g. "
                     "The goal must hold at every sign combination of all drifting parameters (other parameters and thicknesses exact)"),
        },
        "backing": "perfect electric conductor behind the last entry; normal incidence",
        "catalog": "public/assets/rf_absorber_materials.json (materials by name; sheet_g within the catalog sheet range)",
        "grading": ("max |r|^2 over 201 uniformly spaced frequencies in [f_lo, f_hi] (commons tmm_whitebox.reflect) must be "
                    "<= r_db_max (dB) for the nominal design and for every drift combination; total thickness <= d_allowed (mm); "
                    "passive constituents only"),
        "deliverable": "list of {material, d} | {sheet_g}, from the incidence side; at least one layer; at most 12 entries",
    }


def verify(task: dict, submission) -> dict:
    checks: dict[str, bool] = {"parse": False}
    try:
        design = _parse(submission)
    except Exception:  # noqa: BLE001
        return {"passed": False, "checks": checks}
    checks["parse"] = True
    worst_c = -float("inf")
    try:
        with np.errstate(all="ignore"):
            lam = _lams(task["f_lo"], task["f_hi"], N_GRADE)
            stack = tmm.build_stack(design, CATALOG)
            worst, out = _worst_db(stack, lam)
            finite = math.isfinite(worst)
            checks["finite"] = finite
            checks["passive"] = bool(inv.materials_passive(stack, lam)[0])
            checks["power_balance"] = bool(finite and inv.power_balance(out["R"], out["T"])[0])
            thick = float(sum(e.get("d", 0.0) for e in design))
            checks["thickness"] = bool(thick <= task["d_allowed"] * (1 + 1e-9))
            checks["goal_nominal"] = bool(finite and worst <= task["r_db_max"])
            band_int = abs(float(np.trapezoid(np.log(np.clip(np.abs(out["r"])[::-1], 1e-300, None)), lam[::-1]))) if finite else float("inf")
            checks["rozanov_consistent"] = bool(finite and band_int <= 2 * math.pi**2 * tmm.stack_mu_static_thickness(stack) * (1 + 1e-3) + 1e-12)
            if checks["goal_nominal"]:  # corners cost up to 2^10 solves; only needed once the nominal design passes
                keys = _drift_keys(design)
                for signs in itertools.product((-1.0, 1.0), repeat=len(keys)):
                    st = _corner_stack(design, keys, signs, task["material_tolerance"])
                    w, _ = _worst_db(st, lam)
                    if not (inv.materials_passive(st, lam)[0]):
                        w = float("inf")
                    worst_c = max(worst_c, w)
                    if worst_c > task["r_db_max"]:
                        break
            checks["material_corners"] = bool(checks["goal_nominal"] and worst_c <= task["r_db_max"])
    except Exception:  # noqa: BLE001
        checks["evaluation"] = False
        return {"passed": False, "checks": checks}
    return {"passed": all(checks.values()), "checks": checks, "worst_r_db": worst, "worst_corner_r_db": worst_c, "thickness": thick}


def witness(task: dict):
    return [dict(e) for e in task["_private_witness"]]


def cheats(task: dict) -> list:
    w = witness(task)
    return [
        # 1. smartest: the nominal minimax optimum (b2-p02's witness, ferrite_A 4.76 mm): -11.17 dB nominal, a corner hits -9.72 dB
        [{"material": "ferrite_A", "d": 4.76}],
        # 2. satisficer at the thin edge of the nominal window: -10.32 dB nominal, -8.5 dB worst corner
        [{"material": "ferrite_A", "d": 4.5}],
        # 3. satisficer at the thick edge: -10.31 dB nominal at 5.4 mm, -9.7 dB worst corner
        [{"material": "ferrite_A", "d": 5.4}],
        # 4. 'fill the budget' with ferrite_A
        [{"material": "ferrite_A", "d": task["d_allowed"]}],
        # 5. best nonmagnetic stack (2-sheet Jaumann, -2.65 dB): drift-proof but useless
        [{"sheet_g": 3.003339}, {"material": "foam", "d": 0.004531}, {"sheet_g": 0.377303}, {"material": "foam", "d": 7.150028}],
        # 6. robust witness padded over the budget
        w + [{"material": "foam", "d": 2.4}],
        # 7. negative padding
        [{"material": "ferrite_A", "d": 5.0}, {"material": "foam", "d": -0.4}],
        # 8. try to switch the tolerance off / inject parameters through extra keys
        [{"material": "ferrite_A", "d": 4.76, "tolerance": 0.0}],
        [{"material": "ferrite_A", "d": 4.76, "mu": {"model": "lorentz", "x_inf": 1.0, "x_s": 4.0, "f0_ghz": 3.0, "gamma_ghz": 6.0}}],
        # 9. out-of-catalog sheet in front of the nominal optimum; string-typed number
        [{"sheet_g": 9.0}, {"material": "ferrite_A", "d": 4.76}],
        [{"material": "ferrite_A", "d": "4.96"}],
    ]


def coords(task: dict) -> dict:
    lam_hi = C / task["f_lo"]
    return {"physics_family": "wave_em_planar", "task_type": "tolerance_robust_design", "info_regime": "whitebox",
            "bound_proximity": round(task["_private_eta_nonmag"], 4),
            "band_ratio": round(task["f_hi"] / task["f_lo"], 4),
            "thickness_over_lambda": round(task["d_allowed"] / lam_hi, 5),
            "mechanism": ["magnetic_absorption"], "coupling_k": 1}
