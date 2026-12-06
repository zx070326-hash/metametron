import sys, math; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _b4_probe import *
ES = float(sys.argv[1]); f_lo, f_hi = float(sys.argv[2]), float(sys.argv[3])
lam = C / np.linspace(f_lo, f_hi, 201)
for m in ("fr4_like", "ferrite_A", "ferrite_B", "lossy_dielectric_A"):
    best = (9, 0)
    rows = []
    for d in np.arange(0.2, 14.0, 0.05):
        R = tmm.reflect(tmm.build_stack([{"material": m, "d": float(d)}], CAT), lam, exit={"eps": ES})["R"]
        w = 10 * math.log10(float(R.max()))
        rows.append((d, w))
        if w < best[0]:
            best = (w, d)
    passing = {t: [round(d, 2) for d, w in rows if w <= t] for t in (-8, -10, -12, -15)}
    print(m, "best", round(best[0], 2), "at", round(best[1], 2), {t: (v[0], v[-1]) if v else None for t, v in passing.items()})
