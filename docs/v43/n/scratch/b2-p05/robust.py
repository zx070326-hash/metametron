"""Robustness checks of a design: dense grid, angle/thickness perturbations, normal incidence, Rozanov TE ratio."""
import sys, json, pathlib; sys.path.insert(0, 'scratch')
import numpy as np, grade
des = json.loads(pathlib.Path(sys.argv[1]).read_text())
grade.grade(des)
fd = np.linspace(2, 6, 40001)
o, _ = grade.evaluate(des, f=fd); print("dense grid max R dB:", 10*np.log10(o["R"].max()))
for th in (40, 43, 44, 45, 46, 47, 50):
    o, _ = grade.evaluate(des, theta=th); print(f"theta {th}: {10*np.log10(o['R'].max()):.3f}")
for s in (0.98, 0.99, 1.0, 1.005):
    d2 = [dict(e, d=e["d"]*s) for e in des]
    o, _ = grade.evaluate(d2); print(f"thick x{s}: {10*np.log10(o['R'].max()):.3f}")
rng = np.random.default_rng(1); w = -99
for _ in range(200):
    d2 = [dict(e, d=e["d"]*(1+rng.uniform(-0.02, 0.02))) for e in des]
    o, _ = grade.evaluate(d2); w = max(w, 10*np.log10(o["R"].max()))
print("worst over +-2% random per-layer thickness:", round(w, 3))
o, _ = grade.evaluate(des, pol="TM"); print("TM 45 (not graded):", 10*np.log10(o["R"].max()))
