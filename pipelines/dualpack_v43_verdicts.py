"""Mechanical verdicts for prereg A6 (docs/METRON_V4_PREREG_A6.md) and for the A5 candidates M and N run under their
sealed A5 text. Written and committed before the confirmatory run exists; the same metric code produced the exploratory
numbers quoted in A6 (`--explore`, run-5 stream and an exploratory oblique stream).

Usage:
  python pipelines/dualpack_v43_verdicts.py --explore --out docs/v43/exploration/summary.json
  python pipelines/dualpack_v43_verdicts.py --normal docs/v43/run6/normal.json --oblique docs/v43/run6/oblique.json \
      --n docs/v43/n/judged.json --out docs/metron_v43_run6.json [--casebook docs/v42/casebook.jsonl]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metron.dualpack import coverage as CV  # noqa: E402

PREREG = ROOT / "docs" / "METRON_V4_PREREG_A6.md"
PREREG_A5 = ROOT / "docs" / "METRON_V4_PREREG_A5.md"
SEALED_A5 = "e9874011e12eb837d70db8dd2fac7e2f4ca02aa71b11ba745c05384a2d47f539"
SEALED_FILE = ROOT / "docs" / "METRON_V4_PREREG_A6.sha256"
PROXIES = ("band_ratio", "goal_slack", "budget_slack", "neg_thickness")
BIG = 1e6


def _m(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def _gain(rows) -> dict:
    d = [r["shown"] - r["hidden"] for r in rows]
    return {"n": len(d), "gain": _m(d), "b": sum(x > 0 for x in d), "c": sum(x < 0 for x in d)}


def _finite(m) -> bool:
    return m is not None and math.isfinite(m) and m < BIG


def _flip(x) -> int:
    return int(np.mean(x["shown"]) - np.mean(x["hidden"]) >= 0.5)


def _pair(x) -> tuple[int, int]:
    return int(np.mean(x["shown"]) >= 0.5), int(np.mean(x["hidden"]) >= 0.5)


# ------------------------------------------------ metrics (shared by --explore and the verdicts) ------------------------------------------------
def coverage_metrics(R: list[dict], arm: str) -> dict:
    rows = [x for r in R for x in r["S"]["arms"][arm].get("probe_split", [])]
    ins = [x for x in rows if x["zone"] == "inside"]
    out = [x for x in rows if x["zone"] != "inside"]
    fin = [x for x in out if _finite(x["margin"])]
    inf = [x for x in out if not _finite(x["margin"])]
    bins = {"(0,4]": [x for x in fin if x["margin"] <= 4], "(4,8]": [x for x in fin if 4 < x["margin"] <= 8], "(8,inf)": [x for x in fin if x["margin"] > 8]}
    cbins = {"(0,2]": [x for x in out if x["cover_margin"] <= 2], "(2,8]": [x for x in out if 2 < x["cover_margin"] <= 8],
             "(8,inf)": [x for x in out if x["cover_margin"] > 8]}
    ws = [w for r in R for w in r["S"]["arms"][arm]["witnesses"] if w["round"] <= 3]
    y = [w["reuse_late"] for w in ws]
    prox = {"marginal": [w["marginal"] for w in ws],
            "band_ratio": [w["spec"]["f_hi"] / w["spec"]["f_lo"] for w in ws],
            "goal_slack": [w["spec"]["r_db_max"] - w["worst_db"] for w in ws],
            "budget_slack": [(w["spec"]["d_allowed"] - w["thickness"]) / w["spec"]["d_allowed"] for w in ws],
            "neg_thickness": [-w["thickness"] for w in ws]}
    rho = {k: (round(v, 4) if (v := CV.spearman(p, y)) is not None else None) for k, p in prox.items()}
    return {
        "rows": len(rows),
        "inside": dict(_gain(ins), discordant=sum(x["shown"] != x["hidden"] for x in ins),
                       hidden_success=_m([x["hidden"] for x in ins])),
        "inside_nospan": {"n": len(ins), "gain": _m([x["nospan"][0] - x["nospan"][1] for x in ins if "nospan" in x]),
                          "hidden_success": _m([x["nospan"][1] for x in ins if "nospan" in x])},
        "probe_margin_bins": {k: _gain(v) for k, v in bins.items()},
        "no_witness_of_M": _gain(inf),
        "cover_margin_bins": {k: _gain(v) for k, v in cbins.items()},
        "zones": {z: _gain([x for x in rows if x["zone"] == z]) for z in ("inside", "band", "far")},
        "witnesses_r1_3": len(ws), "spearman_reuse_late": rho,
        "spearman_all_reuse_after": CV.spearman([w["marginal"] for r in R for w in r["S"]["arms"][arm]["witnesses"]],
                                                [w["reuse_after"] for r in R for w in r["S"]["arms"][arm]["witnesses"]]),
        "append_discordant_against": sum(x["shown"] < x["hidden"] for x in rows) if arm == "Lp" else None,
    }


def q2_metrics(R: list[dict]) -> dict:
    rows = [dict(x, seed=r["seed"]) for r in R for x in r["Q2"]["rows"]]
    F = [x for x in rows if x["set"] == "F"]
    st = [x for x in rows if x["set"] == "steered"]
    rc = [x for x in rows if x["set"] == "recipe"]
    pred = {"inside": (1, 1), "ring": (1, 0), "far": (0, 0)}
    ring = [x for x in F if x["zone"] == "ring"]
    outring = [x for x in F if x["zone"] != "ring"]
    rho_levels = sorted({x["rho"] for x in F})
    flips = [x for x in F if _flip(x)]
    return {
        "F": len(F), "steered": len(st), "recipe": len(rc),
        "pair_accuracy": _m([pred[x["zone"]] == _pair(x) for x in F]),
        "pair_accuracy_by_zone": {z: _m([pred[z] == _pair(x) for x in F if x["zone"] == z]) for z in pred},
        "determinate": _m([len(set(x["shown"])) == 1 and len(set(x["hidden"])) == 1 for x in F]),
        "flip_ring": _m([_flip(x) for x in ring]), "n_ring": len(ring),
        "flip_outside_ring": _m([_flip(x) for x in outring]),
        "flip_by_zone": {z: _m([_flip(x) for x in F if x["zone"] == z]) for z in pred},
        "flip_steered": _m([_flip(x) for x in st]), "flip_recipe": _m([_flip(x) for x in rc]),
        "gain_steered": _m([np.mean(x["shown"]) - np.mean(x["hidden"]) for x in st]),
        "gain_recipe": _m([np.mean(x["shown"]) - np.mean(x["hidden"]) for x in rc]),
        "flip_by_rho": {str(r): _m([_flip(x) for x in F if x["rho"] == r]) for r in rho_levels},
        "flips_total": len(flips), "flips_in_ring": sum(x["zone"] == "ring" for x in flips),
        "flips_where_nothing_covered": sum(x["eta_cov"] == 0 for x in flips),
        "auc_ring_flip": CV.auc([int(x["zone"] == "ring") for x in F], [_flip(x) for x in F]),
    }


def l4_metrics(R: list[dict]) -> dict:
    rows = [x for r in R for x in r["S"]["arms"]["L"]["l4_retest"]]
    adm, rej = [x for x in rows if x["admitted"]], [x for x in rows if not x["admitted"]]
    ga, gr = _gain(adm), _gain(rej)
    return {"items": len({(r["seed"], x["item"]) for r in R for x in r["S"]["arms"]["L"]["l4_retest"]}), "admitted": ga, "rejected": gr,
            "separation": None if ga["gain"] is None or gr["gain"] is None else round(ga["gain"] - gr["gain"], 4),
            "zones": {z: _gain([x for x in rows if x["zone"] == z]) for z in ("inside", "band", "far")},
            "discordant_against": sum(x["shown"] < x["hidden"] for x in rows)}


def m_metrics(R: list[dict]) -> dict:
    rows = [x for r in R for x in r.get("M", []) if x.get("margin_db") is not None and "success6" in x]
    score = [int(x["margin_db"] < 3.0) for x in rows]
    lab = [int(x["success6"]) for x in rows]
    return {"n": len(rows), "positives": sum(lab), "score_positive": sum(score), "auc": CV.auc(score, lab),
            "auc_continuous_neg_margin": CV.auc([-x["margin_db"] for x in rows], lab),
            "success6_rate_margin_lt3": _m([l for s, l in zip(score, lab) if s]), "success6_rate_margin_ge3": _m([l for s, l in zip(score, lab) if not s])}


def n_metrics(J: dict) -> dict:
    rows = J["rows"]
    def arm(a, key):  # noqa: ANN001
        return sum(bool(r.get(key)) for r in rows if r["condition"] == a)
    tp = [r for r in rows if r["condition"] == "tools" and r.get("passed_primary")]
    return {"tools_primary": arm("tools", "passed_primary"), "notools_primary": arm("notools", "passed_primary"),
            "tools_judged": arm("tools", "passed"), "notools_judged": arm("notools", "passed"),
            "breaches": {f"{r['condition']}/{r['family']}": r["audit"] for r in rows if r.get("breach")},
            "per_family": {f"{r['condition']}/{r['family']}": bool(r.get("passed_primary")) for r in rows},
            "tools_passes": len(tp), "tools_passes_self_checked": sum(r["coding"]["self_checked"] for r in tp),
            "tools_passes_bound_used": sum(r["coding"]["bound_used"] for r in tp),
            "coding": {f"{r['condition']}/{r['family']}": r.get("coding") for r in rows}}


# ------------------------------------------------ verdicts (A6 thresholds, copied from the sealed text) ------------------------------------------------
def verdicts(N: list[dict], O: list[dict], J: dict | None) -> tuple[dict, dict]:
    V: dict = {}
    co, cn = coverage_metrics(O, "Lp"), coverage_metrics(N, "Lp")
    cl = coverage_metrics(N, "L")

    def k1(c):  # noqa: ANN001
        i = c["inside"]
        if i["n"] < 100:
            return ("indeterminate", i, "fewer than 100 inside pairs")
        return ("pass" if i["discordant"] <= 0.01 * i["n"] else "falsified", i, None)
    V["K1"] = k1(co)
    V["K1r"] = k1(cn)
    g = co["inside_nospan"]["gain"]
    V["K1s"] = ("pass" if g is not None and g >= 0.10 else "falsified", co["inside_nospan"], None)

    def k2(c, thr, proxies):  # noqa: ANN001
        r = c["spearman_reuse_late"]
        val = {"n": c["witnesses_r1_3"], **r}
        if c["witnesses_r1_3"] < 20 or r["marginal"] is None:
            return ("indeterminate", val, "fewer than 20 witnesses from rounds 1-3")
        ok = r["marginal"] >= thr and all(r[p] is None or r["marginal"] - r[p] >= 0.10 for p in proxies)
        return ("pass" if ok else "falsified", val, None)
    V["K2"] = k2(co, 0.40, PROXIES)
    V["K2r"] = k2(cn, 0.30, ())

    def k3(c, drop):  # noqa: ANN001
        b = c["probe_margin_bins"]
        val = {k: v for k, v in b.items()}
        if any(v["n"] < 10 for v in b.values()):
            return ("indeterminate", val, "a probe-margin bin has fewer than 10 pairs")
        g1, g2, g3 = b["(0,4]"]["gain"], b["(4,8]"]["gain"], b["(8,inf)"]["gain"]
        ok = g1 >= g2 - 0.05 and g2 >= g3 - 0.05 and g1 - g3 >= drop
        return ("pass" if ok else "falsified", val, None)
    V["K3"] = k3(co, 0.20)
    V["K3r"] = k3(cn, 0.30)

    def k4(c):  # noqa: ANN001
        b = c["cover_margin_bins"]
        if b["(0,2]"]["n"] < 20 or b["(8,inf)"]["n"] < 20:
            return ("indeterminate", b, "a cover-margin bin has fewer than 20 pairs")
        return ("pass" if abs(b["(0,2]"]["gain"] - b["(8,inf)"]["gain"]) < 0.15 else "falsified", b, None)
    V["K4"] = k4(co)

    def steep(c):  # noqa: ANN001  (drop of gain with the method's own margin) - (drop with the store's coverage margin)
        b, cb_ = c["probe_margin_bins"], c["cover_margin_bins"]
        if None in (b["(0,4]"]["gain"], b["(8,inf)"]["gain"], cb_["(0,2]"]["gain"], cb_["(8,inf)"]["gain"]):
            return None
        return round((b["(0,4]"]["gain"] - b["(8,inf)"]["gain"]) - (cb_["(0,2]"]["gain"] - cb_["(8,inf)"]["gain"]), 4)
    s_o, s_n = steep(co), steep(cn)
    V["K4c"] = ("indeterminate" if None in (s_o, s_n) else "pass" if s_o >= 0.15 and s_n >= 0.15 else "falsified",
                {"oblique": s_o, "normal": s_n}, None)
    nw = (co["no_witness_of_M"], cn["no_witness_of_M"])
    V["K5"] = ("pass" if all(x["n"] >= 20 and (x["gain"] or 0) >= 0.10 for x in nw) else "falsified",
               {"oblique": nw[0], "normal": nw[1]}, None)

    q = q2_metrics(N)
    V["Z1"] = ("pass" if (q["pair_accuracy"] or 0) >= 0.75 else "falsified",
               {k: q[k] for k in ("F", "pair_accuracy", "pair_accuracy_by_zone", "determinate")}, None)
    ok = q["n_ring"] >= 20 and (q["flip_ring"] or 0) >= 0.30 and (q["flip_ring"] or 0) >= 2.5 * (q["flip_outside_ring"] or 0) \
        and (q["flip_steered"] or 0) >= 2 * (q["flip_recipe"] or 0)
    V["Z2"] = ("indeterminate" if q["n_ring"] < 20 else "pass" if ok else "falsified",
               {k: q[k] for k in ("n_ring", "flip_ring", "flip_outside_ring", "steered", "flip_steered", "recipe", "flip_recipe")}, None)
    best_rho = max(v for v in q["flip_by_rho"].values() if v is not None)
    V["Z3"] = ("indeterminate" if q["steered"] < 30 else "pass" if (q["flip_steered"] or 0) > best_rho else "falsified",
               {"flip_steered": q["flip_steered"], "steered": q["steered"], "best_fixed_rho_flip": best_rho, "flip_by_rho": q["flip_by_rho"]}, None)

    l4 = l4_metrics(N)
    if l4["admitted"]["n"] < 30:
        V["P1"] = ("indeterminate", l4, "fewer than 30 admitted pairs on established items")
    else:
        V["P1"] = ("pass" if l4["admitted"]["gain"] >= 0.20 and l4["separation"] >= 0.15 else "falsified", l4, None)

    m = m_metrics(N)
    if m["positives"] < 5 or m["n"] - m["positives"] < 5:
        V["M"] = ("indeterminate", m, "fewer than 5 successes or 5 failures after 6 restarts")
    else:
        V["M"] = ("pass" if m["auc"] >= 0.75 else "falsified", m, None)

    if J is not None:
        n = n_metrics(J)
        val = {k: n[k] for k in ("tools_primary", "notools_primary", "tools_judged", "notools_judged", "per_family")}
        V["N"] = ("pass" if n["tools_primary"] >= 4 and n["tools_primary"] - n["notools_primary"] >= 2 else "falsified", val,
                  "sealed A5 text: falsified if < 4/6 with tools, or tools - no tools < 2")
        V["Nb"] = ("pass" if n["notools_primary"] <= 2 else "falsified", {"notools_primary": n["notools_primary"]},
                   "the 'without tool writing passes <= 2/6' clause of the A5 prediction, judged on its own")
        tp = n["tools_passes"]
        val = {k: n[k] for k in ("tools_passes", "tools_passes_self_checked", "tools_passes_bound_used")}
        if tp == 0:
            V["N2"] = ("indeterminate", val, "no tools-arm pass")
        else:
            V["N2"] = ("pass" if n["tools_passes_self_checked"] >= math.ceil(0.75 * tp) and n["tools_passes_self_checked"] > n["tools_passes_bound_used"]
                       else "falsified", val, None)
    rep = {"coverage_oblique_Lp": co, "coverage_normal_Lp": cn, "coverage_normal_L": cl, "coverage_oblique_W_reuse": None,
           "Q2": q, "L4": l4, "M": m, "N": n_metrics(J) if J is not None else None,
           "late_success": {"normal": {a: _m([r["S"]["late_success"][a] for r in N]) for a in N[0]["S"]["late_success"]},
                            "oblique": {a: _m([r["S"]["late_success"][a] for r in O]) for a in O[0]["S"]["late_success"]}},
           "append_monotone": {"Lp_normal_against": cn["append_discordant_against"], "Lp_oblique_against": co["append_discordant_against"],
                               "L4_against": l4["discordant_against"]},
           "seconds": {"normal": [r["seconds"] for r in N], "oblique": [r["seconds"] for r in O]}}
    return {k: {"verdict": v[0], "value": v[1], "note": v[2]} for k, v in V.items()}, rep


def _per_seed(path_or_glob: str) -> list[dict]:
    p = Path(path_or_glob)
    if p.is_file():
        d = json.loads(p.read_text(encoding="utf-8"))
        if "per_seed" in d:
            return [d["per_seed"][k] for k in sorted(d["per_seed"], key=int)]
        return [d]
    return [json.loads(Path(f).read_text(encoding="utf-8")) for f in sorted(glob.glob(path_or_glob))]


def explore(out: Path) -> None:
    """Exploratory numbers quoted in A6: run-5 stream (tasks_20261212, solver seeds 11-20) and oblique stream 7001 (seeds 1-5)."""
    N = _per_seed(str(ROOT / "runs" / "v43" / "explore" / "n_*.json"))
    L4 = _per_seed(str(ROOT / "runs" / "v43" / "explore" / "l4" / "n_*.json"))
    O = _per_seed(str(ROOT / "runs" / "v43" / "explore" / "o_*.json"))
    res = {"label": "EXPLORATORY (not confirmatory): used to set the A6 thresholds",
           "normal": {"stream": "docs/v42/run5/tasks_20261212.json", "seeds": [r["seed"] for r in N],
                      "late_success": {a: _m([r["S"]["late_success"][a] for r in N]) for a in N[0]["S"]["late_success"]},
                      "Lp": coverage_metrics(N, "Lp"), "L": coverage_metrics(N, "L"), "W_reuse": coverage_metrics(N, "W")["spearman_reuse_late"],
                      "Q2": q2_metrics(N), "L4_retest": l4_metrics(L4)},
           "oblique": {"stream": "runs/v43/explore/oblique_tasks_7001.json", "seeds": [r["seed"] for r in O],
                       "late_success": {a: _m([r["S"]["late_success"][a] for r in O]) for a in O[0]["S"]["late_success"]},
                       "Lp": coverage_metrics(O, "Lp"), "W_reuse": coverage_metrics(O, "W")["spearman_reuse_late"]}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=float)[:6000])


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--explore", action="store_true")
    ap.add_argument("--normal")
    ap.add_argument("--oblique")
    ap.add_argument("--n")
    ap.add_argument("--out", required=True)
    ap.add_argument("--casebook")
    a = ap.parse_args()
    if a.explore:
        explore(Path(a.out))
        return
    sealed = SEALED_FILE.read_text(encoding="utf-8").split()[0]
    if _sha(PREREG) != sealed:
        sys.exit(f"prereg A6 hash {_sha(PREREG)} != sealed {sealed}")
    if _sha(PREREG_A5) != SEALED_A5:
        sys.exit("prereg A5 changed")
    N, O = _per_seed(a.normal), _per_seed(a.oblique)
    J = json.loads(Path(a.n).read_text(encoding="utf-8")) if a.n else None
    V, rep = verdicts(N, O, J)
    out = {"prereg": {"file": "docs/METRON_V4_PREREG_A6.md", "sha256": sealed, "candidates_from": {"file": "docs/METRON_V4_PREREG_A5.md", "sha256": SEALED_A5}},
           "normal": a.normal, "oblique": a.oblique, "n": a.n, "normal_tasks_seed": N[0]["tasks_seed"], "oblique_tasks_seed": O[0]["tasks_seed"],
           "solver_seeds": {"normal": [r["seed"] for r in N], "oblique": [r["seed"] for r in O]}, "verdicts": V, "reported": rep}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    for k, v in V.items():
        print(f"{k}: {v['verdict']:13s} {json.dumps(v['value'], ensure_ascii=False, default=float)[:400]}" + (f"  ({v['note']})" if v["note"] else ""))
    if a.casebook:
        from metron.dualpack.casebook import Casebook
        cb = Casebook(a.casebook)
        changes = [r for r in cb.records() if r["kind"] == "change" and r.get("context", {}).get("prereg") == "docs/METRON_V4_PREREG_A6.md"]
        for k, v in V.items():
            ch = next(c for c in changes if k in c["expected"].get("predictions", []))
            cb.append({"kind": "outcome", "change_id": ch["id"], "prediction": k, "verdict": v["verdict"], "value": v["value"], "run": a.out, "note": v["note"]})


if __name__ == "__main__":
    main()
