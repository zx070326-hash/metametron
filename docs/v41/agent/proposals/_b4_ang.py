import sys, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _b4_probe import *
f_lo, f_hi, r = 2.0, 3.0, -10.0
th = float(sys.argv[1]); d = float(sys.argv[2])
conds = ((0.0, "TE"),) + tuple((t, p) for t in np.arange(15.0, th + 1e-9, 15.0) for p in ("TE", "TM"))
print("conds", conds)
for name in sys.argv[3].split(","):
    t0 = time.time()
    des, w = ag.search(name, f_lo, f_hi, d, conds=conds, seed=5, maxiter=40, popsize=10, n=41)
    print(name, round(w, 3), [{k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()} for e in des], round(time.time() - t0, 1), "s", flush=True)
