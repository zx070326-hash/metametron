"""Generator-side witness search for acoustic absorber tasks (v4.4). Differential evolution over small templates of
catalog layers and micro-perforated panels; objective = worst in-band reflection (dB) at the task angle, rigid wall."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

PUB = Path(__file__).resolve().parents[2] / "public"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_s_{name}", PUB / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


tmm = _load("tmm_acoustic")
CAT = tmm.load_catalog()
C = tmm.C_MM_KHZ


def worst_db(design, f_lo, f_hi, theta, n=201):
    lam = C / np.linspace(f_lo, f_hi, n)
    with np.errstate(all="ignore"):
        R = tmm.reflect(tmm.build_stack(design, CAT), lam, theta_deg=theta)["R"]
    R = np.asarray(R, float)
    return float(10 * np.log10(max(float(np.max(R)), 1e-30))) if np.all(np.isfinite(R)) else 99.0


def search(template, f_lo, f_hi, theta, d_total, seed=0, maxiter=120):
    """template: list of material names or 'mpp'; layer thicknesses are fractions of d_total (softmax-free: normalized)."""
    nl = sum(1 for t in template if t != "mpp")
    bounds = [(0.02, 1.0)] * nl + [b for t in template if t == "mpp" for b in ((0.1, 6.0), (0.0, 20.0))]

    def make(x):
        fr = np.asarray(x[:nl]); fr = fr / fr.sum() * d_total
        out, i, j = [], 0, nl
        for t in template:
            if t == "mpp":
                out.append({"mpp_r": float(x[j]), "mpp_m": float(x[j + 1])}); j += 2
            else:
                out.append({"material": t, "d": float(fr[i])}); i += 1
        return out
    res = differential_evolution(lambda x: worst_db(make(x), f_lo, f_hi, theta), bounds, seed=seed, maxiter=maxiter, tol=1e-7, polish=True)
    return res.fun, make(res.x)


if __name__ == "__main__":
    f_lo, f_hi, theta, d = map(float, sys.argv[1:5])
    templates = [["mpp", "foam_A"], ["mpp", "felt_C"], ["mpp", "fiber_B"], ["mpp", "foam_A", "mpp", "foam_A"], ["fiber_B", "felt_C"],
                 ["mpp", "hr_layer_A", "mpp", "foam_A"], ["mpp", "foam_A", "hr_layer_A"], ["mpp", "fiber_B", "mpp", "felt_C"]]
    for t in templates:
        v, des = search(t, f_lo, f_hi, theta, d, maxiter=60)
        print(round(v, 2), t, [{k: round(x, 3) if isinstance(x, float) else x for k, x in e.items()} for e in des], flush=True)
