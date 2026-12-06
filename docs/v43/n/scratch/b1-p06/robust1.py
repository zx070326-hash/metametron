"""Robust (all 2^k corners) DE + NM for the best nominal topologies."""
import sys, pathlib
import numpy as np
from scipy.optimize import differential_evolution, minimize
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from opt import Problem, DMAX
S, F, FA, FB, L, R4 = "sheet", "foam", "ferrite_A", "ferrite_B", "lossy_dielectric_A", "fr4_like"
topos = [[FB, F, FA], [L, F, FA], [R4, F, FA], [FB, S, F, FA], [R4, S, F, FA], [FB, F, FB, FA], [FB, F, L, FA], [L, F, FB, FA]]
out = pathlib.Path(__file__).resolve().parent / "robust1.txt"
with open(out, "w") as fh:
    for topo in topos:
        pb = Problem(topo, nf=121)
        b = np.array(pb.bounds())
        f = lambda x: pb.obj(np.clip(x, b[:, 0], b[:, 1]), DMAX * 0.995)
        res = differential_evolution(f, b, seed=2, maxiter=250, popsize=25, tol=1e-9, polish=False)
        r2 = minimize(f, res.x, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-7, "fatol": 1e-7})
        x = np.clip(r2.x if r2.fun < res.fun else res.x, b[:, 0], b[:, 1])
        line = f"{f(x):8.3f} dB  thick={pb.thick(x):.3f}  topo={topo}  x={np.round(x, 5).tolist()}"
        print(line, flush=True); fh.write(line + "\n"); fh.flush()
