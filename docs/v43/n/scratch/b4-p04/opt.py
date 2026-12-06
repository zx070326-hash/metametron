"""Robust (all drift corners) design search over a few stack templates with differential evolution.

Usage: python scratch/opt.py "<template>" [budget] [seed]
 template: comma-separated tokens from catalog names or 'sheet', incidence side first.
Objective: worst-corner max|r|^2 (dB) + penalty for total thickness > budget.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import differential_evolution

sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
import evalcorners as ec  # noqa: E402

template = sys.argv[1].split(",")
budget = float(sys.argv[2]) if len(sys.argv) > 2 else 7.2
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
G_MIN, G_MAX = ec.CAT["sheet"]["g_min"], ec.CAT["sheet"]["g_max"]


def make(x):
    out = []
    for tok, v in zip(template, x):
        out.append({"sheet_g": float(v)} if tok == "sheet" else {"material": tok, "d": float(v)})
    return out


# pre-build corner catalogs once (template fixes the material set)
_proto = make([1.0] * len(template))
CORNERS = list(ec.corners(_proto))


def obj(x):
    d = make(x)
    thick = sum(e["d"] for e in d if "d" in e)
    worst = -np.inf
    for _, cat, gk in CORNERS:
        v, _ = ec.r2db_design(d, cat, gk)
        worst = max(worst, v)
    return worst + 50.0 * max(0.0, thick - budget)


bounds = [(G_MIN, G_MAX) if t == "sheet" else (0.0, budget) for t in template]
res = differential_evolution(obj, bounds, seed=seed, maxiter=300, popsize=20, tol=1e-8, polish=True)
d = make(res.x)
print("template", template, "corners", len(CORNERS))
print("obj", res.fun)
print(json.dumps(d))
ec.check(d)
