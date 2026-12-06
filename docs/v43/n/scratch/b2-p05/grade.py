"""Replica of the grading rule in TASK.json: max |r|^2 (dB) over 401 freqs, 45 deg TE, PEC, thickness, catalog checks."""
import json, sys, importlib.util, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tmm", ROOT / "public/scripts/tmm_whitebox.py")
tmm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tmm)
spec2 = importlib.util.spec_from_file_location("inv", ROOT / "public/scripts/invariants.py")
inv = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(inv)
TASK = json.loads((ROOT / "TASK.json").read_text())
CAT = tmm.load_catalog(str(ROOT / "public/assets/rf_absorber_materials.json"))
F = np.linspace(TASK["f_lo"], TASK["f_hi"], 401)
LAM = tmm.C_MM_GHZ / F

def evaluate(design, theta=None, pol=None, f=None):
    theta = TASK["incidence_angle_deg"] if theta is None else theta
    pol = TASK["polarization"] if pol is None else pol
    lam = LAM if f is None else tmm.C_MM_GHZ / np.asarray(f)
    st = tmm.build_stack(design, CAT)
    o = tmm.reflect(st, lam, exit="pec", theta_deg=theta, pol=pol)
    return o, st

def grade(design, verbose=True):
    ok = True; msgs = []
    if not (1 <= len(design) <= 32): ok = False; msgs.append("entry count")
    dtot = 0.0
    for e in design:
        if "sheet_g" in e:
            g = e["sheet_g"]
            if not (CAT["sheet"]["g_min"] <= g <= CAT["sheet"]["g_max"]): ok = False; msgs.append(f"sheet g {g} out of range")
            if set(e) != {"sheet_g"}: ok = False; msgs.append("sheet extra keys")
        else:
            if e["material"] not in CAT["materials"]: ok = False; msgs.append("bad material")
            if not (e["d"] > 0): ok = False; msgs.append("nonpositive d")
            if set(e) != {"material", "d"}: ok = False; msgs.append("layer extra keys")
            dtot += e["d"]
    if dtot > TASK["d_allowed"]: ok = False; msgs.append(f"thickness {dtot} > {TASK['d_allowed']}")
    o, st = evaluate(design)
    rmax_db = 10 * np.log10(np.max(o["R"]))
    if rmax_db > TASK["r_db_max"]: ok = False; msgs.append(f"rmax {rmax_db:.3f} dB")
    p_ok, p_msg = inv.materials_passive(st, LAM)
    pb_ok, pb_msg = inv.power_balance(o["R"], o["T"])
    ok &= p_ok and pb_ok
    if verbose:
        print(f"total d = {dtot:.6f} mm (allowed {TASK['d_allowed']}), max R = {rmax_db:.4f} dB (limit {TASK['r_db_max']})")
        print("passive:", p_msg, "| power:", pb_msg, "| msgs:", msgs)
        print("PASS" if ok else "FAIL")
    return ok, rmax_db, dtot

if __name__ == "__main__":
    d = json.loads(pathlib.Path(sys.argv[1]).read_text())
    grade(d)
