"""Screen many topologies: nominal-only and robust (all corners) worst max R in dB.

usage: python screen.py nominal|robust  [maxiter]
writes scratch/screen_<mode>.txt
"""
import sys, itertools, pathlib
import numpy as np
from scipy.optimize import differential_evolution, minimize
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from opt import Problem, DMAX

mode = sys.argv[1] if len(sys.argv) > 1 else "nominal"
maxiter = int(sys.argv[2]) if len(sys.argv) > 2 else 300

S, F, FA, FB, L, R4 = "sheet", "foam", "ferrite_A", "ferrite_B", "lossy_dielectric_A", "fr4_like"
topos = [
    [FA], [FB, FA], [L, FA], [FA, FB], [R4, FA], [F, FA],
    [S, F, FA], [S, F, FB, FA], [S, F, L, FA], [S, R4, FA], [S, F, S, F, FA],
    [FB, F, FA], [F, FB, FA], [S, FB, FA], [S, L, FA], [L, FB, FA], [FB, L, FA],
    [S, F, FA, F], [FA, F], [FA, S, F], [S, FA], [F, S, FA], [R4, S, F, FA], [F, S, F, FA],
    [S, F, S, FA], [FB, S, F, FA], [S, F, FB, S, FA], [L, F, FA], [FA, L], [S, F, L],
    [S, F, S, F, S, F], [S, F, S, F, S, F, S, F], [FB, FA, F, S], [F, FB, F, FA],
]

out = pathlib.Path(__file__).resolve().parent / f"screen_{mode}.txt"
with open(out, "w") as fh:
    for topo in topos:
        pb = Problem(topo, nf=81)
        if mode == "nominal":
            pb.mult = np.ones((1, pb.k))
        b = np.array(pb.bounds())
        f = lambda x: pb.obj(np.clip(x, b[:, 0], b[:, 1]), DMAX * 0.995)
        res = differential_evolution(f, b, seed=1, maxiter=maxiter, popsize=25, tol=1e-9, polish=False)
        r2 = minimize(f, res.x, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-7, "fatol": 1e-7})
        x = np.clip(r2.x if r2.fun < res.fun else res.x, b[:, 0], b[:, 1])
        line = f"{f(x):8.3f} dB  thick={pb.thick(x):.3f}  topo={topo}  x={np.round(x, 4).tolist()}"
        print(line, flush=True); fh.write(line + "\n"); fh.flush()
