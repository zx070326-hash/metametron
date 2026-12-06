"""Epigraph SLSQP refinement (min t s.t. R_dB(f_k) <= t, sum d <= DMAX) for fixed material sequences, multistart."""
import sys, json; sys.path.insert(0, 'scratch')
import numpy as np, grade
from scipy.optimize import minimize
DMAX = float(sys.argv[1]) if len(sys.argv) > 1 else grade.TASK["d_allowed"] * 0.995
def RdB(ds, seq):
    o, _ = grade.evaluate([{"material": m, "d": float(d)} for m, d in zip(seq, ds)])
    return 10 * np.log10(o["R"])
def refine(seq, x0):
    n = len(seq)
    z0 = np.r_[x0, RdB(x0, seq).max()]
    cons = [{"type": "ineq", "fun": lambda z: z[-1] - RdB(z[:n], seq)},
            {"type": "ineq", "fun": lambda z: DMAX - z[:n].sum()}]
    r = minimize(lambda z: z[-1], z0, method="SLSQP", constraints=cons, bounds=[(1e-3, DMAX)] * n + [(-40, 10)],
                 options={"maxiter": 500, "ftol": 1e-10})
    ds = r.x[:n]; return RdB(ds, seq).max(), ds
rng = np.random.default_rng(0)
A, B, L, F = "ferrite_A", "ferrite_B", "lossy_dielectric_A", "foam"
seqs = [[A, B, A], [B, A], [A, B, A, B, A], [B, A, B, A], [A, B, A, B, A, B, A], [A, L, A], [A, B, L, A], [A, F, A], [A, B, A, F],
        [L, A, B, A], [A, B, A, L, A], [B, A, B, A, B, A, B, A]]
for seq in seqs:
    best = (1e9, None)
    for k in range(12):
        x0 = rng.dirichlet(np.ones(len(seq))) * DMAX * rng.uniform(0.9, 1.0)
        v, ds = refine(seq, x0)
        if v < best[0]: best = (v, ds)
    print(f"{best[0]:8.4f} dB  {[s[:9] for s in seq]}  d={np.round(best[1], 4).tolist()} sum={best[1].sum():.4f}", flush=True)
