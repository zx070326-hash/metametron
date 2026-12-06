"""Evaluate a design (TASK.json deliverable format) at nominal + every drift sign corner.

Usage: python scratch/evalcorners.py design.json
Drift model (TASK.json material_tolerance): per distinct catalog material, independent +/-tol on
 Lorentz mu: (x_s - x_inf) and f0_ghz ; Debye eps: (eps_s - eps_inf) ; const eps: (value - 1);
 all sheets together: sheet_g. Lorentz eps / Debye mu / const mu handled the same way for safety.
"""
from __future__ import annotations

import copy
import importlib.util
import itertools
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("tmm", ROOT / "public" / "scripts" / "tmm_whitebox.py")
tmm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(tmm)  # type: ignore

TASK = json.loads((ROOT / "TASK.json").read_text(encoding="utf-8"))
CAT = tmm.load_catalog(str(ROOT / "public" / "assets" / "rf_absorber_materials.json"))
TOL = TASK["material_tolerance"]["relative"]
F = np.linspace(TASK["f_lo"], TASK["f_hi"], 201)
LAM = tmm.C_MM_GHZ / F


def drift_params(mat_names):
    """List of (material, field, subkey) drift handles for the given materials."""
    out = []
    for m in mat_names:
        spec = CAT["materials"][m]
        for field in ("eps", "mu"):
            s = spec.get(field, {"model": "const", "value": 1.0})
            if s["model"] == "lorentz":
                out.append((m, field, "lorentz_amp"))
                out.append((m, field, "lorentz_f0"))
            elif s["model"] == "debye":
                out.append((m, field, "debye_amp"))
            elif s["model"] == "const":
                if abs(complex(s["value"]) - 1.0) > 0:  # value - 1 drifts; zero if vacuum-like
                    out.append((m, field, "const"))
    return out


def apply(cat, handle, sign):
    m, field, kind = handle
    s = cat["materials"][m][field]
    k = 1.0 + sign * TOL
    if kind == "lorentz_amp":
        s["x_s"] = s["x_inf"] + (s["x_s"] - s["x_inf"]) * k
    elif kind == "lorentz_f0":
        s["f0_ghz"] = s["f0_ghz"] * k
    elif kind == "debye_amp":
        s["eps_s"] = s["eps_inf"] + (s["eps_s"] - s["eps_inf"]) * k
    elif kind == "const":
        s["value"] = 1.0 + (s["value"] - 1.0) * k


def corners(design):
    mats = sorted({e["material"] for e in design if "material" in e})
    has_sheet = any("sheet_g" in e for e in design)
    handles = drift_params(mats)
    n = len(handles) + (1 if has_sheet else 0)
    yield "nominal", CAT, 1.0
    for signs in itertools.product((-1, 1), repeat=n):
        cat = copy.deepcopy(CAT)
        for h, s in zip(handles, signs[: len(handles)]):
            apply(cat, h, s)
        gk = 1.0 + signs[-1] * TOL if has_sheet else 1.0
        yield signs, cat, gk


def r2db_design(design, cat, gk):
    d2 = [({"sheet_g": e["sheet_g"] * gk} if "sheet_g" in e else e) for e in design]
    stack = tmm.build_stack(d2, cat)
    o = tmm.reflect(stack, LAM, exit="pec")
    return 10 * np.log10(np.max(o["R"])), o


def check(design, verbose=True):
    worst = -np.inf; wc = None
    for signs, cat, gk in corners(design):
        v, _ = r2db_design(design, cat, gk)
        if v > worst:
            worst, wc = v, signs
    thick = sum(float(e["d"]) for e in design if "d" in e)
    gs = [e["sheet_g"] for e in design if "sheet_g" in e]
    ok_g = all(CAT["sheet"]["g_min"] <= g <= CAT["sheet"]["g_max"] for g in gs)
    ok = worst <= TASK["r_db_max"] and thick <= TASK["d_allowed"] and ok_g and 1 <= len(design) <= 12
    if verbose:
        print(f"worst max|r|^2 = {worst:.4f} dB at corner {wc}; thickness {thick:.4f} mm "
              f"(allowed {TASK['d_allowed']}); sheets in range {ok_g}; entries {len(design)} -> PASS={ok}")
    return ok, worst, thick


if __name__ == "__main__":
    d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    check(d)
