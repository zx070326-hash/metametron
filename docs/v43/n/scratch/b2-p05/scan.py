"""Quick scans: single-material slabs and two-layer combos over PEC at 45 deg TE."""
import sys, itertools; sys.path.insert(0, 'scratch')
import numpy as np, grade
mats = list(grade.CAT["materials"])
print("single layers:")
for m in mats:
    best = (1e9, None)
    for d in np.linspace(0.2, 4.666, 120):
        o, _ = grade.evaluate([{"material": m, "d": float(d)}])
        v = 10*np.log10(o["R"].max())
        if v < best[0]: best = (v, d)
    print(f"  {m:20s} best {best[0]:7.3f} dB at d={best[1]:.3f}")
print("two layers (top, bottom) with total <= 4.666:")
res = []
for a, b in itertools.product(mats, mats):
    if a == b: continue
    best = (1e9, None)
    for d1 in np.linspace(0.1, 4.5, 45):
        for d2 in np.linspace(0.1, 4.666 - d1, 30):
            if d2 <= 0: continue
            o, _ = grade.evaluate([{"material": a, "d": float(d1)}, {"material": b, "d": float(d2)}])
            v = 10*np.log10(o["R"].max())
            if v < best[0]: best = (v, (d1, d2))
    res.append((best[0], a, b, best[1]))
for r in sorted(res)[:10]: print(f"  {r[0]:7.3f} dB  {r[1]} / {r[2]}  d={r[3]}")
