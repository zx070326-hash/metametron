"""Stress test of final design beyond the graded rule: thickness jitter, wider tol, extra drifting params, passivity, dense grid."""
import sys, json, copy, itertools, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import evalcorners as ec
spec = __import__("importlib.util").util.spec_from_file_location("inv", ec.ROOT / "public" / "scripts" / "invariants.py")
inv = __import__("importlib.util").util.module_from_spec(spec); spec.loader.exec_module(inv)
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
# 1) passivity + power balance at nominal + every corner, dense grid
lam_dense = ec.tmm.C_MM_GHZ / np.linspace(2.0, 3.0, 2001)
worst_dense = -1e9
for signs, cat, gk in ec.corners(d):
    st = ec.tmm.build_stack(d, cat)
    o = ec.tmm.reflect(st, lam_dense)
    assert inv.materials_passive(st, lam_dense)[0] and inv.power_balance(o["R"], o["T"])[0]
    worst_dense = max(worst_dense, 10*np.log10(o["R"].max()))
print("dense-grid worst over corners (dB):", round(worst_dense, 4))
# 2) larger tolerance on the graded rule
for tol in (0.05, 0.08, 0.10):
    ec.TOL = tol
    print("tol", tol, "worst", round(ec.check(d, verbose=False)[1], 3))
ec.TOL = 0.05
# 3) every numeric material parameter drifts +-5% (incl. x_inf, eps_inf, gamma, f_relax) independently -- superset
mats = sorted({e["material"] for e in d})
handles = []
for m in mats:
    for field in ("eps", "mu"):
        s = ec.CAT["materials"][m][field]
        for k, v in s.items():
            if k != "model" and isinstance(v, (int, float)) and not (s["model"] == "const" and v == 1.0):
                handles.append((m, field, k))
worst = -1e9
for signs in itertools.product((-1, 1), repeat=len(handles)):
    cat = copy.deepcopy(ec.CAT)
    for (m, f, k), sg in zip(handles, signs):
        cat["materials"][m][f][k] *= (1 + sg*0.05)
    worst = max(worst, ec.r2db_design(d, cat, 1.0)[0])
print("all-params +-5% (", len(handles), "params ) worst dB:", round(worst, 3))
# 4) thickness jitter +-0.05 mm on each layer, combined with graded corners
w = -1e9
for dd in itertools.product((-0.05, 0, 0.05), repeat=sum("d" in e for e in d)):
    it = iter(dd)
    d2 = [dict(e, d=e["d"] + next(it)) if "d" in e else e for e in d]
    w = max(w, ec.check(d2, verbose=False)[1])
print("thickness +-0.05mm x graded corners worst dB:", round(w, 3))
