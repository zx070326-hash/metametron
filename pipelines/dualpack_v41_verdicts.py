"""v4.1: mechanical verdicts for prereg A4 (docs/METRON_V4_PREREG_A4.md). Written before the confirmatory results were read.

Usage: python pipelines/dualpack_v41_verdicts.py --runs runs/v41 --out docs/metron_v41_run4.json
Inputs in --runs: probe_confirm.json, backoff_sparse.json, backoff_zpd.json, agent_summary.json, agent_audit.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _v(ok: bool | None, falsified: bool | None = None, **kw) -> dict:
    if ok is None:
        return {"verdict": "indeterminate", **kw}
    if ok:
        return {"verdict": "pass", **kw}
    return {"verdict": "falsified" if (falsified is None or falsified) else "not_met", **kw}


def q2(probe: dict) -> dict:
    P = probe["report"]["pooled"]
    eta, rho, rv = P["eta"], P["rho"], P["rho_view"]
    out = {"P5_literal_scripted_panel": {"inversions": eta["inversions"], "pass": not eta["inversions"]}}
    out["Q2a"] = _v(eta["auc"] is not None and eta["auc"] < 0.6, auc_eta=eta["auc"], inversions=eta["inversions"])
    out["Q2b"] = _v(not (rho["auc"] is not None and rho["auc"] >= 0.6 and not rho["inversions"]), auc_rho=rho["auc"], inversions=rho["inversions"])
    bins = {b["bin"]: b for b in rv["bins"]}
    beyond = bins.get("[1.01,inf)")
    others = [b for k, b in bins.items() if k != "[1.01,inf)" and b["n"] >= 8]
    lowest = beyond is not None and all(b["p"] - beyond["p"] > math.hypot(b["se"], beyond["se"]) for b in others) and bool(others)
    out["Q2c"] = _v(rv["auc"] is not None and rv["auc"] >= 0.75 and lowest, auc_rho_view=rv["auc"], beyond_reach=beyond,
                    within=[(b["bin"], b["n"], b["p"]) for b in others])
    lo, mid = bins.get("[0.0,0.4)"), bins.get("[0.4,0.6)")
    out["Q2d"] = _v(None if (lo is None or mid is None) else mid["p"] - lo["p"] > math.hypot(lo["se"], mid["se"]), low=lo, mid=mid)
    mem = probe["report"]["members"]
    res, ok = {}, True
    for m in ("habit2", "restart6"):
        a = {ax: mem[m][ax]["auc"] for ax in ("eta", "rho", "rho_view")}
        res[m] = a
        if None in a.values():
            ok = None if ok is not False else False
        elif not a["rho_view"] > max(a["eta"], a["rho"]):
            ok = False
    out["Q2e"] = _v(ok, aucs=res)
    z = probe["zpd_steer"]
    out["Q2f"] = _v(z["rho_view"]["in_zpd"] and not z["eta"]["in_zpd"] and not z["rho"]["in_zpd"],
                    p={k: (z[k]["p"], z[k]["n"]) for k in z})
    out["decomposition"] = probe["report"]["decomposition"]
    out["member_aucs"] = {m: {ax: v[ax]["auc"] for ax in ("eta", "rho", "rho_view")} | {"success": v["success"]} for m, v in mem.items()}
    return out


def _arm_sum(bo: dict, arm: str, key: str) -> list:
    return [bo["per_seed"][s]["arms"][arm][key] for s in bo["per_seed"]]


def q3(sp: dict, zp: dict) -> dict:
    out = {}
    pooled = _arm_sum(sp, "learn_A4", "pooled_events")
    out["Q3a"] = _v(sum(x >= 1 for x in pooled) >= 3, pooled_events_per_seed=pooled)
    sk = {a: sum(_arm_sum(sp, a, "skills")) for a in ("learn_A3", "learn_A4")}
    out["Q3b"] = _v(sk["learn_A4"] < sk["learn_A3"], skills=sk)
    dec = {}
    for a in ("learn_A3", "learn_A4"):
        fin = [f for s in sp["per_seed"] for f in sp["per_seed"][s]["arms"][a]["final"].values()]
        dec[a] = round(sum(f["status"] != "provisional" for f in fin) / max(1, len(fin)), 3)
    out["Q3c"] = _v(dec["learn_A4"] > dec["learn_A3"], decided_fraction=dec)
    ho = {a: [h for s in sp["per_seed"] for h in sp["per_seed"][s]["arms"][a]["heldout"]] for a in ("learn_A3", "learn_A4")}
    big = [h for h in ho["learn_A4"] if h["n"] >= 5]
    g = [h["gain"] for h in big]
    out["Q3d"] = _v(None if not big else (min(g) >= 0 and float(np.mean(g)) >= 0.10), heldout_A4_n_ge_5=big,
                    mean_gain=None if not g else round(float(np.mean(g)), 3),
                    heldout_A3_n_ge_5=[h for h in ho["learn_A3"] if h["n"] >= 5],
                    promotions_total={a: len(ho[a]) for a in ho})
    d = [sp["per_seed"][s]["late_success"]["learn_A4"] - sp["per_seed"][s]["late_success"]["frozen"] for s in sp["per_seed"]]
    d3 = [sp["per_seed"][s]["late_success"]["learn_A3"] - sp["per_seed"][s]["late_success"]["frozen"] for s in sp["per_seed"]]
    m = float(np.mean(d))
    out["Q3e"] = _v(m >= 0.05, falsified=m <= 0, learn_A4_minus_frozen_pp=round(100 * m, 1), per_seed_pp=[round(100 * x, 1) for x in d],
                    learn_A3_minus_frozen_pp=round(100 * float(np.mean(d3)), 1))
    zs, ss = sum(_arm_sum(zp, "learn_A3", "skills")), sum(_arm_sum(sp, "learn_A3", "skills"))
    out["Q3f"] = _v(zs < ss, skills_A3={"zpd": zs, "sparse": ss})
    out["zpd_stream"] = {"success": {s: zp["per_seed"][s]["success"] for s in zp["per_seed"]},
                         "pooled_events": _arm_sum(zp, "learn_A4", "pooled_events"), "skills_A4": sum(_arm_sum(zp, "learn_A4", "skills"))}
    out["sparse_stream_success"] = {s: sp["per_seed"][s]["success"] for s in sp["per_seed"]}
    return out


def q14(summ: dict, aud: dict) -> dict:
    b = {x["batch"]: x for x in summ["batches"]}
    first, last = b.get(1), b.get(max(b) if b else 0)
    out = {"Q1a": _v(sum(x["novel_published"] for x in summ["batches"]) >= 1,
                     novel_published=sum(x["novel_published"] for x in summ["batches"]), novel_proposed=sum(x["novel_proposed"] for x in summ["batches"])),
           "Q1b": _v(aud["breached"] == 0, audited=aud["audited"], breached=aud["breached"])}
    if first and last and last is not first:
        out["Q4a"] = _v(None if first["brier_p_panel"] is None or last["brier_p_panel"] is None else last["brier_p_panel"] < first["brier_p_panel"],
                        brier={k: v["brier_p_panel"] for k, v in b.items()})
        ind = first["n_rho"] < 2 or last["n_rho"] < 2
        out["Q4b"] = _v(None if ind else last["mae_rho"] < first["mae_rho"], mae_rho={k: (v["mae_rho"], v["n_rho"]) for k, v in b.items()})
        out["Q4c"] = _v(None if first["cell_match"] is None or last["cell_match"] is None else last["cell_match"] >= first["cell_match"],
                        cell_match={k: (v["cell_match"], v["n_cell"]) for k, v in b.items()})
    out["per_batch"] = summ["batches"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/v41")
    ap.add_argument("--out", default="docs/metron_v41_run4.json")
    a = ap.parse_args()
    R = Path(a.runs)
    ld = lambda n: json.loads((R / n).read_text(encoding="utf-8")) if (R / n).is_file() else None  # noqa: E731
    probe, sp, zp, summ, aud = (ld(n) for n in ("probe_confirm.json", "backoff_sparse.json", "backoff_zpd.json", "agent_summary.json", "agent_audit.json"))
    sha = (ROOT / "docs" / "METRON_V4_PREREG_A4.sha256").read_text(encoding="utf-8").split()[0]
    out = {"prereg": "docs/METRON_V4_PREREG_A4.md", "prereg_sha256": sha,
           "prereg_sha256_recomputed": hashlib.sha256((ROOT / "docs" / "METRON_V4_PREREG_A4.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
           "Q2": q2(probe) if probe else None, "Q3": q3(sp, zp) if sp and zp else None, "Q1_Q4": q14(summ, aud) if summ and aud else None}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    for sec in ("Q2", "Q3", "Q1_Q4"):
        if out[sec]:
            print(sec, {k: v.get("verdict") for k, v in out[sec].items() if isinstance(v, dict) and "verdict" in v})


if __name__ == "__main__":
    main()
