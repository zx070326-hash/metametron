import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agent_gatecheck as gc, agent_search as ag
mod = gc.load(Path(__file__).resolve().parent / "modules" / "b4-p04.py")
task = mod.make_task(mod.PARAMS)
for name in ("magnetic", "magnetic_sheet", "salisbury", "jaumann2"):
    best = None
    for sd in (3, 11):
        des, w = ag.search(name, 2.0, 3.0, task["d_allowed"], seed=sd, maxiter=60, popsize=12, n=48)
        if best is None or w < best[1]:
            best = (des, w)
    r = mod.verify(task, best[0])
    print(name, round(best[1], 3), [{k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()} for e in best[0]],
          "passed", r["passed"], "corner", round(r.get("worst_corner_r_db", float("nan")), 3), flush=True)
