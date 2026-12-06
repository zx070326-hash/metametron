"""Template optimizer: differential evolution on minimax |r|^2 (dB) over the grader grid.
Template = list of tokens: material names (thickness variable) or 'S' (sheet, g variable)."""
import sys, json, itertools; sys.path.insert(0, 'scratch')
import numpy as np, grade
from scipy.optimize import differential_evolution
DMAX = grade.TASK["d_allowed"] * 0.995   # keep a small thickness margin
GMIN, GMAX = grade.CAT["sheet"]["g_min"], grade.CAT["sheet"]["g_max"]

def decode(tpl, x):
    nl = sum(1 for t in tpl if t != 'S')
    ds = np.abs(x[:nl]); gs = x[nl:]
    tot = ds.sum()
    if tot > DMAX: ds = ds * DMAX / tot
    des, i, j = [], 0, 0
    for t in tpl:
        if t == 'S': des.append({"sheet_g": float(gs[j])}); j += 1
        else: des.append({"material": t, "d": float(ds[i])}); i += 1
    return des

def obj(x, tpl):
    o, _ = grade.evaluate(decode(tpl, x))
    return 10 * np.log10(o["R"].max())

def run(tpl, seed=0, maxiter=300):
    nl = sum(1 for t in tpl if t != 'S'); ns = len(tpl) - nl
    bounds = [(0.05, DMAX)] * nl + [(GMIN, GMAX)] * ns
    r = differential_evolution(obj, bounds, args=(tpl,), seed=seed, maxiter=maxiter, popsize=20, tol=1e-8, polish=True)
    return r.fun, decode(tpl, r.x)

if __name__ == "__main__":
    tpls = [
        ["ferrite_B", "ferrite_A"],
        ["S", "ferrite_A"],
        ["ferrite_A", "S", "foam"],
        ["S", "ferrite_A", "S", "foam"],
        ["ferrite_B", "S", "ferrite_A"],
        ["S", "ferrite_B", "ferrite_A"],
        ["ferrite_B", "ferrite_A", "S", "foam"],
        ["foam", "S", "ferrite_A"],
        ["lossy_dielectric_A", "ferrite_A"],
        ["ferrite_B", "lossy_dielectric_A", "ferrite_A"],
        ["S", "foam", "S", "ferrite_A"],
        ["ferrite_A", "ferrite_B", "ferrite_A"],
    ]
    out = []
    for tpl in tpls:
        v, des = run(tpl)
        out.append((v, tpl, des))
        print(f"{v:8.3f} dB  {tpl}  {json.dumps(des)}", flush=True)
