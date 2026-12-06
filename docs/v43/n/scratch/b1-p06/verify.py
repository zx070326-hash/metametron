"""Independent grader replica: commons build_stack + reflect, 401 freqs, nominal + all 2^k +/-tol corners,
plus dense-grid, larger-tolerance stress and passivity/power-balance invariants."""
import json, sys, itertools, pathlib, importlib.util
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent
def load(name):
    s = importlib.util.spec_from_file_location(name, ROOT / "public" / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
tmm, inv = load("tmm_whitebox"), load("invariants")
task = json.loads((ROOT / "TASK.json").read_text())
cat = tmm.load_catalog(str(ROOT / "public" / "assets" / "rf_absorber_materials.json"))
design = json.loads(pathlib.Path(sys.argv[1]).read_text())

def drift(design, signs, tol_d, tol_g):
    out = []
    for e, s in zip(design, signs):
        if "sheet_g" in e: out.append({"sheet_g": e["sheet_g"] * (1 + s * tol_g)})
        else: out.append({"material": e["material"], "d": e["d"] * (1 + s * tol_d)})
    return out

def worst_db(design, nf, tol_d, tol_g, lattice=(-1, 1)):
    f = np.linspace(task["f_lo"], task["f_hi"], nf); lam = tmm.C_MM_GHZ / f
    w = -1e9; wc = None
    combos = [tuple([0] * len(design))] + list(itertools.product(lattice, repeat=len(design)))
    for sg in combos:
        st = tmm.build_stack(drift(design, sg, tol_d, tol_g), cat)
        o = tmm.reflect(st, lam, exit="pec", theta_deg=0.0, pol="TE")
        v = 10 * np.log10(o["R"].max())
        if v > w: w, wc = v, sg
    return w, wc

assert len(design) <= 10
for e in design:
    if "sheet_g" in e: assert cat["sheet"]["g_min"] <= e["sheet_g"] <= cat["sheet"]["g_max"]
    else: assert e["material"] in cat["materials"] and e["d"] > 0
thick = sum(e.get("d", 0.0) for e in design)
print("entries", len(design), "nominal thickness", round(thick, 6), "<= d_allowed", thick <= task["d_allowed"],
      "| +tol thickness", round(thick * 1.05, 4))
tl = task["tolerance"]
w, wc = worst_db(design, 401, tl["layer_thickness_rel"], tl["sheet_conductance_rel"])
print(f"GRADER 401pt, all corners: worst {w:.3f} dB at {wc}  PASS={w <= task['r_db_max']}")
w, wc = worst_db(design, 4001, tl["layer_thickness_rel"], tl["sheet_conductance_rel"])
print(f"dense 4001pt: worst {w:.3f} dB at {wc}")
for t in (0.075, 0.10):
    w, wc = worst_db(design, 401, t, t, lattice=(-1, 0, 1))
    print(f"stress tol {t}: 3-level lattice worst {w:.3f} dB")
f = np.linspace(task["f_lo"], task["f_hi"], 401); lam = tmm.C_MM_GHZ / f
st = tmm.build_stack(design, cat)
print("passive", inv.materials_passive(st, lam))
o = tmm.reflect(st, lam)
print("power balance", inv.power_balance(o["R"], o["T"]))
print("nominal max R dB", 10 * np.log10(o["R"].max()), "at f", f[o["R"].argmax()])
print("selftest", tmm.self_test())
