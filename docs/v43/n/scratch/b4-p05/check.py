"""Grader replica: in-band max R (dB), thickness, out-of-band |r|<=|r_bare| on several grids."""
import importlib.util, json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tmm", ROOT / "public/scripts/tmm_whitebox.py")
tmm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tmm)
TASK = json.loads((ROOT / "TASK.json").read_text())
CAT = tmm.load_catalog(str(ROOT / "public/assets/rf_absorber_materials.json"))
EX = {"eps": TASK["backing"]["eps_sub"]}

def r_of(design, f, **kw):
    lam = tmm.C_MM_GHZ / np.asarray(f, float)
    return tmm.reflect(tmm.build_stack(design, CAT), lam, exit=EX, **kw)["r"]

def r_bare():
    return abs(tmm.reflect([], np.array([75.0]), exit=EX)["r"][0])

def evaluate(design, verbose=True):
    fl, fh = TASK["f_lo"], TASK["f_hi"]
    f_in = np.linspace(fl, fh, 401)
    R = np.abs(r_of(design, f_in))**2
    rdb = 10*np.log10(R.max())
    d = sum(e["d"] for e in design)
    rb = r_bare()
    grids = {
        "lin3001_from0": np.linspace(0, 10*fh, 3002)[1:],
        "lin3001_step": np.linspace(10*fh/3001, 10*fh, 3001),
        "lin3001_incl0_drop": np.linspace(0, 10*fh, 3001)[1:],
        "fine": np.concatenate([np.logspace(-6, 0, 2000), np.linspace(1e-3, 10*fh, 200001)]),
    }
    oob = {}
    for k, g in grids.items():
        a = np.abs(r_of(design, g))
        i = int(np.argmax(a - rb))
        oob[k] = (float((a - rb).max()), float(g[i]))
    ok = rdb <= TASK["r_db_max"] and d <= TASK["d_allowed"] and all(v[0] <= 0 for v in oob.values()) and len(design) <= 16
    if verbose:
        print(f"maxR_dB={rdb:.3f}  d={d:.4f}  n={len(design)}  rbare={rb:.6f}")
        for k, v in oob.items():
            print(f"  oob {k:20s} max(|r|-|rb|)={v[0]:.3e} at f={v[1]:.4f}")
        print("PASS" if ok else "FAIL")
    return ok, rdb, d, oob

if __name__ == "__main__":
    design = json.loads(sys.argv[1]) if len(sys.argv) > 1 else json.loads(pathlib.Path(sys.argv[2]).read_text())
    evaluate(design)
