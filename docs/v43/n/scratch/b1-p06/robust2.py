"""Robust optimization with a tighter thickness cap (so +5% drifted thickness also fits d_allowed)."""
import sys, pathlib
import numpy as np
from scipy.optimize import differential_evolution, minimize
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from opt import Problem, DMAX
S, F, FA, FB, L, R4 = "sheet", "foam", "ferrite_A", "ferrite_B", "lossy_dielectric_A", "fr4_like"
cap = DMAX / 1.05 * 0.99
for topo in [[FB, F, FB, FA], [FB, F, FA]]:
    pb = Problem(topo, nf=161)
    b = np.array(pb.bounds())
    f = lambda x: pb.obj(np.clip(x, b[:, 0], b[:, 1]), cap)
    res = differential_evolution(f, b, seed=5, maxiter=300, popsize=30, tol=1e-10, polish=False)
    r2 = minimize(f, res.x, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-8})
    x = np.clip(r2.x if r2.fun < res.fun else res.x, b[:, 0], b[:, 1])
    print(f"cap={cap:.3f} {f(x):8.3f} dB  thick={pb.thick(x):.4f}  topo={topo}  x={np.round(x, 4).tolist()}", flush=True)
