"""Scratch probe (batch 3): material-parameter drift corners for the 2-3 GHz / -10 dB / 7.2856 mm setup (b2-p02 twin)."""
import sys, itertools, copy, math, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agent_search as ag
import numpy as np
tmm, CAT = ag.tmm, ag.CATALOG
DELTA = 0.05


def drift_keys(design):
    mats = sorted({e["material"] for e in design if "material" in e})
    keys = []
    for m in mats:
        spec = CAT["materials"][m]
        if spec.get("mu", {}).get("model") == "lorentz":
            keys += [(m, "mu", "chi"), (m, "mu", "f0_ghz")]
        if spec["eps"]["model"] == "debye":
            keys += [(m, "eps", "deps")]
            if m == "lossy_dielectric_A":
                keys += [(m, "eps", "f_relax_ghz")]
        elif spec["eps"]["model"] == "const":
            keys += [(m, "eps", "excess")]
    if any("sheet_g" in e for e in design):
        keys.append(("sheet", "g", "g"))
    return keys


def corner_stack(design, keys, signs, delta=DELTA):
    cat = copy.deepcopy(CAT)
    gfac = 1.0
    for (m, k, p), s in zip(keys, signs):
        if m == "sheet":
            gfac = 1 + s * delta; continue
        spec = cat["materials"][m][k]
        if p == "chi":
            spec["x_s"] = spec["x_inf"] + (spec["x_s"] - spec["x_inf"]) * (1 + s * delta)
        elif p == "deps":
            spec["eps_s"] = spec["eps_inf"] + (spec["eps_s"] - spec["eps_inf"]) * (1 + s * delta)
        elif p == "excess":
            spec["value"] = 1 + (spec["value"] - 1) * (1 + s * delta)
        else:
            spec[p] = spec[p] * (1 + s * delta)
    des = [{"sheet_g": e["sheet_g"] * gfac} if "sheet_g" in e else e for e in design]
    return tmm.build_stack(des, cat)


def worst_corner(design, f_lo=2.0, f_hi=3.0, n=101, delta=DELTA, only=None):
    keys = drift_keys(design)
    if only is not None:
        keys = [k for k in keys if k[2] in only]
    lam = ag.lams(f_lo, f_hi, n)
    w = -1e9
    for signs in itertools.product((-1.0, 1.0), repeat=len(keys)):
        R = tmm.reflect(corner_stack(design, keys, signs, delta), lam)["R"]
        w = max(w, 10 * math.log10(float(np.max(R))))
    return w


if __name__ == "__main__":
    for p in (("chi",), ("f0_ghz",), ("deps",), None):
        print("single ferrite_A 4.76 mm, drift", p, round(worst_corner([{"material": "ferrite_A", "d": 4.76}], only=p), 3))
    # robust 1-D scan
    for d in np.arange(4.7, 5.4, 0.02):
        des = [{"material": "ferrite_A", "d": float(d)}]
        print("A", round(d, 2), "nominal", round(ag.worst_db(des, 2, 3, n=201), 3), "worst corner", round(worst_corner(des, n=201), 3))
