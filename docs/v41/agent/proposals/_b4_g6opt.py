import sys, time, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agent_gatecheck as gc, agent_search as ag
import numpy as np
from scipy.optimize import differential_evolution
mod = gc.load(Path(__file__).resolve().parent / "modules" / "b4-p05.py")
task = mod.make_task(mod.PARAMS)
tmpl = ag.TEMPLATES["dielectric"]; dim = 3
best = []
def obj(x):
    des = ag.decode(tmpl, x, 30.0)
    if not mod.assumptions_hold(task, des):
        return 0.0
    lhs, rhs = mod.bound_terms(task, des)
    best.append((lhs / rhs, des))
    return -(lhs / rhs) if rhs > 0 else 0.0
t0 = time.time()
r = differential_evolution(obj, [(-4, 4)] * dim, maxiter=20, popsize=8, seed=3, polish=False, tol=1e-6)
best.sort(key=lambda t: -t[0])
for b in best[:5]:
    print(round(b[0], 6), [(e["material"][:6], e["d"]) for e in b[1]])
print("sec", round(time.time() - t0, 1))
