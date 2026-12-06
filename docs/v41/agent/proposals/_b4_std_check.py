import sys, json, math; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _b4_probe import *
import importlib.util
spec = importlib.util.spec_from_file_location("at", Path(__file__).resolve().parents[1] / "tools" / "absorber_tasks.py")
at = importlib.util.module_from_spec(spec); spec.loader.exec_module(at)


def task(ttype, f_lo, f_hi, r, eta):
    dn = d_nm(r, f_lo, f_hi); da = round(dn / eta, 4)
    t = {"task_type": ttype, "f_lo": f_lo, "f_hi": f_hi, "r_db_max": r, "d_allowed": da, "eta_nonmag": dn / da}
    t["coords"] = at.coords(t); return t


def show(name, t, w, cheats):
    v = at.verify(t, w)
    print(name, "d_allowed", t["d_allowed"], "eta", round(t["eta_nonmag"], 4), "coords", t["coords"])
    print("  witness", v["passed"], round(v["worst_r_db"], 3), round(v["thickness"], 4))
    for c in cheats:
        r = at.verify(t, c)
        print("  cheat", r["passed"], [k for k, vv in r["checks"].items() if not vv], round(r.get("worst_r_db", float('nan')), 3))

if __name__ == "__main__":
    # P1: Salisbury edge, 2-4 GHz -10 dB, eta 0.185
    t1 = task("near_bound_design", 2.0, 4.0, -10.0, 0.185)
    for d in (23.0, 23.2, 23.4, 23.5, 23.6):
        print("sal", d, sal_best_g(d, 2, 4))
    print("budget*0.982", 0.982 * t1["d_allowed"], sal_best_g(0.982 * t1["d_allowed"], 2, 4))
    # P2: thick, eta 0.05
    t2 = task("near_bound_design", 2.0, 4.0, -10.0, 0.05)
    print("t1", t1["d_allowed"], t1["coords"]); print("t2", t2["d_allowed"], t2["coords"])
    for d in (t2["d_allowed"], 0.982 * t2["d_allowed"], 50.0, 72.0, 75.0):
        print("sal fill", round(d, 3), sal_best_g(d, 2, 4))
