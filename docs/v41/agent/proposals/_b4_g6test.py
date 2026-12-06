import sys, time, json, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agent_gatecheck as gc
import agent_search as ag
import numpy as np
mod = gc.load(Path(__file__).resolve().parent / "modules" / "b4-p05.py")
task = mod.make_task(mod.PARAMS)
w = mod.witness(task); print("witness", mod.verify(task, w))
for c in mod.cheats(task):
    r = mod.verify(task, c); print(r["passed"], [k for k, v in r["checks"].items() if not v], round(r.get("worst_r_db", float("nan")), 2) if "worst_r_db" in r else "")
print("eta", task["_private_eta_nonmag"], task["_private_eta_nonmag_rigorous"])
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
worst, n, t0 = 0.0, 0, time.time()
ratios = []
for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 40):
    d = gc._rand_design(rng, ag.CATALOG)
    if not mod.assumptions_hold(task, d):
        continue
    lhs, rhs = mod.bound_terms(task, d)
    n += 1; ratios.append(lhs / rhs)
    if lhs / rhs > 0.999:
        print("near/over", round(lhs / rhs, 6), [(e.get('material', 'sheet')[:6], round(e.get('d', e.get('sheet_g')), 3)) for e in d], flush=True)
print("n", n, "max ratio", round(max(ratios), 6), "min", round(min(ratios), 4), "sec", round(time.time() - t0, 1))
