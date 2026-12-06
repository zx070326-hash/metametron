import json, sys, importlib.util, copy
import numpy as np
spec = importlib.util.spec_from_file_location("tmm", "public/scripts/tmm_whitebox.py")
tmm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tmm)
task = json.load(open("TASK.json"))
cat = tmm.load_catalog(task["catalog"])
f = np.linspace(task["f_lo"], task["f_hi"], 101)
lam = tmm.C_MM_GHZ / f

def metric(design, mods=None):
    st = tmm.build_stack(design, cat)
    if mods:
        for i, m in mods.items():
            L = st[i]
            if m in ("re_eps", "re_both"):
                e = L["eps"]; L["eps"] = (lambda lam, e=e: np.real(tmm._eval(e, np.atleast_1d(lam))))
            if m in ("re_mu", "re_both"):
                u = L["mu"]; L["mu"] = (lambda lam, u=u: np.real(tmm._eval(u, np.atleast_1d(lam))))
    return float(np.mean(tmm.reflect(st, lam)["A"]))

D = task["design"]
A0 = metric(D)
print("baseline A =", A0)
for i, e in enumerate(D):
    res = {}
    # (i)
    d1 = copy.deepcopy(D)
    if "sheet_g" in e: d1.pop(i); res["i"] = metric(d1)
    else:
        d1[i] = {"material": "fr4_like" if e["material"] == "foam" else "foam", "d": e["d"]}; res["i"] = metric(d1)
    # (ii)
    if "sheet_g" in e:
        d2 = copy.deepcopy(D); d2.pop(i); res["ii"] = metric(d2)
    else:
        res["ii"] = metric(D, {i: "re_both"})
    # (iii)
    d3 = copy.deepcopy(D); d3.pop(i); res["iii"] = metric(d3)
    drops = {k: A0 - v for k, v in res.items()}
    line = f"elem {i} {e}: " + "  ".join(f"{k}: A={res[k]:.4f} drop={drops[k]:+.4f}" for k in res)
    if "sheet_g" not in e:
        de = A0 - metric(D, {i: "re_eps"}); dm = A0 - metric(D, {i: "re_mu"})
        line += f" | drop(Im eps=0)={de:+.4f} drop(Im mu=0)={dm:+.4f}"
    print(line)
