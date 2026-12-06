import sys, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _b4_probe import *
f_lo, f_hi, r = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
etas = [float(x) for x in sys.argv[4].split(",")]
names = sys.argv[5].split(",")
seeds = [int(s) for s in (sys.argv[6].split(",") if len(sys.argv) > 6 else ["5"])]
dn = d_nm(r, f_lo, f_hi)
print("d_nm", round(dn, 4), flush=True)
for eta in etas:
    d = dn / eta
    for name in names:
        best = None
        for sd in seeds:
            des, w = ag.search(name, f_lo, f_hi, d, seed=sd, maxiter=60, popsize=12, n=48)
            if best is None or w < best[1]:
                best = (des, w)
        print(f"eta {eta:.3f} d {d:.3f} {name:14s} {best[1]:7.3f}", [{k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()} for e in best[0]], flush=True)
