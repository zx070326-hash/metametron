"""v4.1 difficulty-axis analysis (role-neutral statistics; no physics, no pack access).

Rows are (task, panel member) outcomes. For an axis x (larger = predicted harder) we report:
  bins       success rate per bin with s.e. (bins with n < MIN_BIN_N are dropped from the inversion count)
  inversions adjacent populated bins where success RISES with x by more than 1 s.e. of the difference
             (the prereg P5 criterion: "any adjacent bin inversion beyond 1 s.e.")
  auc        P(x_success < x_failure): how well the axis orders outcomes (0.5 = no ordering, 1 = perfect)
  spearman   rank correlation of x with success (negative = harder means less success)
Decomposition: logit p = c_member + a*log(rho) + b*log(eta*). eta = rho*eta*, so b/a = 1 means eta alone
carries the signal, b/a = 0 means rho alone does.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

MIN_BIN_N = 8
ETA_BINS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]
RHO_BINS = [0.0, 0.4, 0.6, 0.8, 0.95, 1.01, math.inf]


def binned(rows: list[dict], key: str, edges: list[float]) -> list[dict]:
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        xs = [r["success"] for r in rows if lo <= r[key] < hi or (hi == math.inf and r[key] == math.inf)]
        if xs:
            p = float(np.mean(xs))
            out.append({"bin": f"[{lo},{hi})", "n": len(xs), "p": round(p, 3), "se": round(math.sqrt(max(p * (1 - p), 1e-9) / len(xs)), 3)})
    return out


def inversions(bins: list[dict]) -> list[str]:
    pop = [b for b in bins if b["n"] >= MIN_BIN_N]
    return [f"{a['bin']}->{b['bin']}" for a, b in zip(pop[:-1], pop[1:]) if b["p"] - a["p"] > math.hypot(a["se"], b["se"])]


def auc(rows: list[dict], key: str) -> float | None:
    s = np.array([r[key] for r in rows if r["success"]], float)
    f = np.array([r[key] for r in rows if not r["success"]], float)
    if len(s) == 0 or len(f) == 0:
        return None
    s, f = np.where(np.isinf(s), 1e9, s), np.where(np.isinf(f), 1e9, f)
    less = (s[:, None] < f[None, :]).mean() + 0.5 * (s[:, None] == f[None, :]).mean()
    return round(float(less), 3)


def axis_report(rows: list[dict], key: str, edges: list[float]) -> dict[str, Any]:
    b = binned(rows, key, edges)
    xs = [min(r[key], 1e9) for r in rows]
    sp = spearmanr(xs, [r["success"] for r in rows]).statistic if len(set(xs)) > 1 else float("nan")
    return {"bins": b, "inversions": inversions(b), "monotone": not inversions(b), "auc": auc(rows, key),
            "spearman": None if math.isnan(sp) else round(float(sp), 3), "n": len(rows)}


def decompose(rows: list[dict]) -> dict[str, Any]:
    """logit p = c_member + a log rho + b log eta_star (ridge 1e-3 for separation safety)."""
    members = sorted({r["member"] for r in rows})
    X = np.array([[1.0 * (r["member"] == m) for m in members] + [math.log(r["rho"]), math.log(r["eta_star"])] for r in rows])
    y = np.array([r["success"] for r in rows], float)

    def nll(w: np.ndarray) -> float:
        z = X @ w
        return float(np.sum(np.logaddexp(0, z) - y * z) + 1e-3 * np.sum(w**2))

    w = minimize(nll, np.zeros(X.shape[1]), method="BFGS").x
    a, b = float(w[-2]), float(w[-1])
    return {"a_log_rho": round(a, 3), "b_log_eta_star": round(b, 3), "b_over_a": round(b / a, 3) if abs(a) > 1e-6 else None}


def full_report(rows: list[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {"pooled": {"eta": axis_report(rows, "eta", ETA_BINS), "rho": axis_report(rows, "rho", RHO_BINS),
                                      "rho_view": axis_report(rows, "rho_view", RHO_BINS)},
                           "decomposition": decompose(rows), "members": {}}
    for m in sorted({r["member"] for r in rows}):
        rm = [r for r in rows if r["member"] == m]
        out["members"][m] = {k: {kk: axis_report(rm, k, e)[kk] for kk in ("monotone", "inversions", "auc", "spearman")}
                             for k, e in (("eta", ETA_BINS), ("rho", RHO_BINS), ("rho_view", RHO_BINS))}
        out["members"][m]["success"] = round(float(np.mean([r["success"] for r in rm])), 3)
    return out
