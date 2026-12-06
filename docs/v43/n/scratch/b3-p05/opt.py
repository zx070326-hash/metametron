"""Template search: for each layer/sheet topology, DE over thicknesses and sheet g, objective = max R (dB) on the grader grid."""
import json, sys, itertools, pathlib
import numpy as np
from scipy.optimize import differential_evolution, minimize
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from evalr import evaluate, check, TASK, CAT

DMAX = float(sys.argv[1]) if len(sys.argv) > 1 else 5.50  # design thickness cap (margin under 5.5509)
GMIN, GMAX = 0.06, 5.95


def make(template, x):
    out, i = [], 0
    for t in template:
        if t == "S":
            out.append({"sheet_g": float(x[i])}); i += 1
        else:
            out.append({"material": t, "d": float(x[i])}); i += 1
    return out


def obj(x, template):
    des = make(template, x)
    dtot = sum(e.get("d", 0) for e in des)
    pen = 0.0
    if dtot > DMAX:
        pen = 100 * (dtot - DMAX)
    R = evaluate(des)["R"]
    return 10 * np.log10(R.max() + 1e-12) + pen


def run(template, seed=0, maxiter=300):
    bounds = []
    for t in template:
        bounds.append((GMIN, GMAX) if t == "S" else (0.02, DMAX))
    res = differential_evolution(obj, bounds, args=(template,), seed=seed, maxiter=maxiter, popsize=25, tol=1e-8,
                                 polish=False, mutation=(0.5, 1.0), recombination=0.9)
    r2 = minimize(obj, res.x, args=(template,), method="Powell", bounds=bounds, options={"maxiter": 20000, "xtol": 1e-7, "ftol": 1e-10})
    x = r2.x if r2.fun < res.fun else res.x
    x = np.clip(x, [b[0] for b in bounds], [b[1] for b in bounds])
    return obj(x, template), make(template, x)


if __name__ == "__main__":
    A, F4, FO = "lossy_dielectric_A", "fr4_like", "foam"
    templates = [
        ["S", A], [A], [F4], ["S", F4],
        ["S", A, "S", A], ["S", F4, "S", A], ["S", A, "S", F4], ["S", FO, "S", A],
        [F4, "S", A], [A, "S", A], ["S", A, "S", A, "S", A], ["S", F4, "S", F4],
    ]
    results = []
    for t in templates:
        v, des = run(t)
        print(t, f"{v:.3f} dB")
        check(des)
        results.append((v, t, des))
    results.sort(key=lambda r: r[0])
    pathlib.Path(__file__).with_name("opt_results.json").write_text(json.dumps([{"val": r[0], "t": r[1], "des": r[2]} for r in results], indent=1))
