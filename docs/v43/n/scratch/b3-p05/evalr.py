"""Grader-replica: evaluate a design JSON exactly as TASK.json describes (commons reflect, 401 freqs)."""
import importlib.util, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tmm", ROOT / "public" / "scripts" / "tmm_whitebox.py")
tmm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tmm)
TASK = json.loads((ROOT / "TASK.json").read_text(encoding="utf-8"))
CAT = tmm.load_catalog(str(ROOT / "public" / "assets" / "rf_absorber_materials.json"))
F = np.linspace(TASK["f_lo"], TASK["f_hi"], 401)
LAM = tmm.C_MM_GHZ / F


def evaluate(design, theta=None, pol=None, f=None):
    lam = LAM if f is None else tmm.C_MM_GHZ / np.asarray(f)
    st = tmm.build_stack(design, CAT)
    o = tmm.reflect(st, lam, exit="pec", theta_deg=TASK["incidence_angle_deg"] if theta is None else theta,
                    pol=TASK["polarization"] if pol is None else pol)
    return o


def check(design, verbose=True):
    allowed = set(TASK["constituents"]["materials"])
    gmin, gmax = CAT["sheet"]["g_min"], CAT["sheet"]["g_max"]
    errs = []
    if not (1 <= len(design) <= 32):
        errs.append("entry count")
    dtot = 0.0
    for e in design:
        if "sheet_g" in e:
            if set(e) != {"sheet_g"}: errs.append(f"extra keys {e}")
            if not (gmin <= e["sheet_g"] <= gmax): errs.append(f"sheet out of range {e}")
        else:
            if set(e) != {"material", "d"}: errs.append(f"extra keys {e}")
            if e["material"] not in allowed: errs.append(f"material not allowed {e}")
            if e["d"] <= 0: errs.append(f"nonpositive d {e}")
            dtot += e["d"]
    o = evaluate(design)
    R = o["R"]
    rdb = 10 * np.log10(R.max())
    ok = (not errs) and dtot <= TASK["d_allowed"] and rdb <= TASK["r_db_max"]
    if verbose:
        print(f"d_total={dtot:.5f} (allowed {TASK['d_allowed']}), max R = {rdb:.3f} dB at f={F[R.argmax()]:.3f} GHz, "
              f"minA={o['A'].min():.4f}, errs={errs}, PASS={ok}")
    return ok, dtot, rdb


if __name__ == "__main__":
    d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    check(d)
