"""Mixed categorical DE: N slots, each slot = (material index, thickness); optional sheets excluded
(earlier template runs drove every sheet to g_min, i.e. sheets do not help here)."""
import sys, json; sys.path.insert(0, 'scratch')
import numpy as np, grade
from scipy.optimize import differential_evolution
MATS = ["ferrite_A", "ferrite_B", "lossy_dielectric_A", "fr4_like", "foam"]
DMAX = grade.TASK["d_allowed"] * 0.995

def decode(x, N):
    ds = np.abs(x[:N]); ms = np.clip(np.round(x[N:]).astype(int), 0, len(MATS) - 1)
    tot = ds.sum()
    if tot > DMAX: ds = ds * DMAX / tot
    return [{"material": MATS[m], "d": float(d)} for d, m in zip(ds, ms)]

def obj(x, N):
    o, _ = grade.evaluate(decode(x, N))
    return 10 * np.log10(o["R"].max())

if __name__ == "__main__":
    N = int(sys.argv[1]); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    bounds = [(0.0, DMAX)] * N + [(0, len(MATS) - 1)] * N
    integ = [False] * N + [True] * N
    r = differential_evolution(obj, bounds, args=(N,), seed=seed, maxiter=600, popsize=25, tol=1e-9,
                               integrality=integ, polish=False, mutation=(0.5, 1.0), recombination=0.7)
    des = decode(r.x, N)
    print(f"N={N} seed={seed} {r.fun:.4f} dB")
    print(json.dumps(des))
