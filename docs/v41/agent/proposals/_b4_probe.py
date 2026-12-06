"""Scratch probe (batch 4): frontier scans for the batch-4 matched pairs. Pack-local only."""
import sys, math, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agent_search as ag
import numpy as np
from scipy.optimize import minimize_scalar, minimize
tmm, CAT, C = ag.tmm, ag.CATALOG, ag.C


def wdb(design, f_lo, f_hi, n=201, th=0.0, pol="TE"):
    return ag.worst_db(design, f_lo, f_hi, conds=((th, pol),), n=n)


def sal_best_g(d, f_lo, f_hi, n=201):
    res = minimize_scalar(lambda lg: wdb([{"sheet_g": float(np.exp(lg))}, {"material": "foam", "d": d}], f_lo, f_hi, n),
                          bounds=(np.log(0.05), np.log(6.0)), method="bounded", options={"xatol": 1e-5})
    return float(np.exp(res.x)), float(res.fun)


def d_nm(r_db, f_lo, f_hi):
    return ag.d_nonmag(r_db, f_lo, f_hi)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "sal":
        f_lo, f_hi, r = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
        dn = d_nm(r, f_lo, f_hi)
        for d in np.arange(float(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])):
            g, w = sal_best_g(d, f_lo, f_hi)
            print(f"d {d:.3f} eta {dn/d:.4f} g {g:.4f} worst {w:.3f}")
