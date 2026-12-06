"""Generator-agent search helpers (batch 1): DE witness search with custom templates,
oblique incidence / polarization, and fabrication-corner robustness.

Generic: templates are lists of {"sheet": 1} | {"m": material}; decoding is the same as
absorber_tasks.decode (total thickness = d_allowed * sigmoid(x0), softmax split, sheet g = exp(x)).
Commons loaded by path; nothing outside the pack.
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
    raise FileNotFoundError("public/ commons not found above this file")


_PUB = _find_public()


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_agent_commons_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, bounds, inv = _load("tmm_whitebox"), _load("bounds"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_GHZ

TEMPLATES = {
    "salisbury": [{"sheet": 1}, {"m": "foam"}],
    "jaumann2": [{"sheet": 1}, {"m": "foam"}, {"sheet": 1}, {"m": "foam"}],
    "jaumann3": [{"sheet": 1}, {"m": "foam"}, {"sheet": 1}, {"m": "foam"}, {"sheet": 1}, {"m": "foam"}],
    "dielectric": [{"m": "fr4_like"}, {"m": "lossy_dielectric_A"}],
    "lossyA": [{"m": "lossy_dielectric_A"}],
    "sheet_lossyA": [{"sheet": 1}, {"m": "lossy_dielectric_A"}],
    "sheet_fr4": [{"sheet": 1}, {"m": "fr4_like"}],
    "fr4_sheet_fr4": [{"m": "fr4_like"}, {"sheet": 1}, {"m": "fr4_like"}],
    "sheet_fr4_sheet_fr4": [{"sheet": 1}, {"m": "fr4_like"}, {"sheet": 1}, {"m": "fr4_like"}],
    "magnetic": [{"m": "lossy_dielectric_A"}, {"m": "ferrite_A"}],
    "magnetic_sheet": [{"sheet": 1}, {"m": "foam"}, {"m": "ferrite_A"}],
    "magB_sheet": [{"sheet": 1}, {"m": "foam"}, {"m": "ferrite_B"}],
    "mag2_sheet": [{"sheet": 1}, {"m": "foam"}, {"m": "ferrite_B"}, {"m": "ferrite_A"}],
    "jaumann_mag": [{"sheet": 1}, {"m": "foam"}, {"sheet": 1}, {"m": "foam"}, {"m": "ferrite_A"}],
    "ferriteA": [{"m": "ferrite_A"}],
    "ferriteAB": [{"m": "ferrite_B"}, {"m": "ferrite_A"}],
}

NONMAG_T = ("salisbury", "jaumann2", "jaumann3", "dielectric", "lossyA", "sheet_lossyA", "sheet_fr4", "fr4_sheet_fr4", "sheet_fr4_sheet_fr4")
MAG_T = ("magnetic", "magnetic_sheet", "magB_sheet", "mag2_sheet", "jaumann_mag", "ferriteA", "ferriteAB")


def decode(tmpl: list[dict], x: np.ndarray, d_allowed: float) -> list[dict]:
    nd = sum(1 for t in tmpl if "m" in t)
    total = d_allowed / (1.0 + math.exp(-x[0]))
    w = np.exp(x[1:1 + nd] - np.max(x[1:1 + nd])); w = w / w.sum()
    gs = iter(np.clip(np.exp(x[1 + nd:]), CATALOG["sheet"]["g_min"], CATALOG["sheet"]["g_max"]))
    ws = iter(w)
    return [{"sheet_g": float(next(gs))} if "sheet" in t else {"material": t["m"], "d": float(total * next(ws))} for t in tmpl]


def lams(f_lo: float, f_hi: float, n: int) -> np.ndarray:
    return C / np.linspace(f_lo, f_hi, n)


def worst_db(design: list[dict], f_lo: float, f_hi: float, conds=((0.0, "TE"),), n: int = 201) -> float:
    lam = lams(f_lo, f_hi, n)
    st = tmm.build_stack(design, CATALOG)
    w = 0.0
    for th, pol in conds:
        r = tmm.reflect(st, lam, theta_deg=th, pol=pol)["R"]
        w = max(w, float(np.max(np.clip(r, 1e-30, None))))
    return 10 * math.log10(w)


def perturb(design: list[dict], dd: float, dg: float, signs: tuple) -> list[dict]:
    out, k = [], 0
    for e in design:
        s = signs[k % len(signs)]; k += 1
        if "sheet_g" in e:
            out.append({"sheet_g": e["sheet_g"] * (1 + s * dg)})
        else:
            out.append({"material": e["material"], "d": e["d"] * (1 + s * dd)})
    return out


def corner_designs(design: list[dict], dd: float, dg: float) -> list[list[dict]]:
    """All 2^k sign corners of independent +-dd (layers) / +-dg (sheets) drifts (k = #elements)."""
    k = len(design)
    return [perturb(design, dd, dg, s) for s in itertools.product((-1.0, 1.0), repeat=k)]


def search(tmpl_name: str, f_lo: float, f_hi: float, d: float, conds=((0.0, "TE"),), seed: int = 11,
           maxiter: int = 60, popsize: int = 12, n: int = 48, corners: tuple | None = None):
    from scipy.optimize import differential_evolution
    tmpl = TEMPLATES[tmpl_name]
    dim = 1 + sum(1 for t in tmpl if "m" in t) + sum(1 for t in tmpl if "sheet" in t)

    def obj(x):
        des = decode(tmpl, x, d)
        if corners:
            return max(worst_db(c, f_lo, f_hi, conds, n) for c in corner_designs(des, *corners))
        return worst_db(des, f_lo, f_hi, conds, n)

    res = differential_evolution(obj, [(-4, 4)] * dim, maxiter=maxiter, popsize=popsize, seed=seed, tol=1e-4, polish=True)
    des = decode(tmpl, res.x, d)
    return des, worst_db(des, f_lo, f_hi, conds, 401)


def d_nonmag(r_db: float, f_lo: float, f_hi: float) -> float:
    return bounds.rozanov_min_thickness_nonmagnetic(r_db, C / f_hi, C / f_lo)
