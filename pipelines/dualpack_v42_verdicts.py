"""Mechanical verdicts for prereg A5 (docs/METRON_V4_PREREG_A5.md, sha256 e9874011..., sealed in ff0b961).
Written and committed before the confirmatory run exists. Reads the merged run (dualpack_v42.py merge), applies the sealed
criteria verbatim, writes the verdict file and (with --casebook) appends one outcome per prediction to the casebook.

Usage: python pipelines/dualpack_v42_verdicts.py --run docs/v42/run5/run5.json --out docs/metron_v42_run5.json [--casebook docs/v42/casebook.jsonl]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PREREG = ROOT / "docs" / "METRON_V4_PREREG_A5.md"
SEALED = "e9874011e12eb837d70db8dd2fac7e2f4ca02aa71b11ba745c05384a2d47f539"


def _m(xs) -> float | None:
    xs = list(xs)
    return round(float(np.mean(xs)), 4) if xs else None


def verdicts(run: dict) -> tuple[dict, dict]:
    R = [run["per_seed"][k] for k in sorted(run["per_seed"], key=int)]
    late = lambda arm: [r["S"]["late_success"][arm] for r in R]  # noqa: E731
    diff = lambda a, b: [x - y for x, y in zip(late(a), late(b))]  # noqa: E731

    def promos(arm):
        hs = [h for r in R for h in r["S"]["arms"][arm]["heldout"] if h["n"] >= 5]
        return hs, [h for h in hs if h["gain"] <= 0], [h for h in hs if h["gain"] > 0]

    V: dict = {}
    hsS, nS, pS = promos("S")
    hsA, nA, pA = promos("A3")
    shS, shA = (len(nS) / len(hsS) if hsS else 0.0), (len(nA) / len(hsA) if hsA else 0.0)
    val = {"S_null": len(nS), "S_measured": len(hsS), "S_null_share": round(shS, 3), "A3_null": len(nA), "A3_measured": len(hsA), "A3_null_share": round(shA, 3)}
    if len(nS) >= 2:
        V["S1"] = ("falsified", val, "S has >= 2 null promotions")
    elif not nS and not nA:
        V["S1"] = ("pass", val, "first clause holds; comparison indeterminate (no null promotion in either arm)")
    else:
        V["S1"] = ("pass" if shS < shA else "falsified", val, None)
    val = {"S_positive": len(pS), "A3_positive": len(pA)}
    V["S2"] = ("indeterminate", val, "A3 has < 2 positive promotions") if len(pA) < 2 else ("pass" if len(pS) >= 0.5 * len(pA) else "falsified", val, None)
    d = _m(diff("S", "A3"))
    V["S3"] = ("pass" if d >= -0.02 else "falsified", {"mean_late_S_minus_A3": d}, None)
    dl = diff("L", "A3")
    w, l_ = sum(x > 1e-9 for x in dl), sum(x < -1e-9 for x in dl)
    V["L1"] = ("pass" if _m(dl) >= 0.06 and w > l_ else "falsified", {"mean_late_L_minus_A3": _m(dl), "seeds_L_gt_A3": w, "seeds_L_lt_A3": l_}, None)
    d = _m(diff("W", "A3"))
    V["L2"] = ("pass" if d >= 0.03 else "falsified", {"mean_late_W_minus_A3": d}, None)
    d = _m(diff("L", "W"))
    V["L3"] = ("pass" if d > 0 else "falsified", {"mean_late_L_minus_W": d}, None)
    rows = [x for r in R for x in r["S"]["arms"]["L"]["probe_split"]]
    adm = [x["shown"] - x["hidden"] for x in rows if x["admitted"]]
    rej = [x["shown"] - x["hidden"] for x in rows if not x["admitted"]]
    val = {"admitted_n": len(adm), "admitted_gain": _m(adm), "admitted_b_c": [sum(v > 0 for v in adm), sum(v < 0 for v in adm)],
           "rejected_n": len(rej), "rejected_gain": _m(rej), "rejected_b_c": [sum(v > 0 for v in rej), sum(v < 0 for v in rej)]}
    if len(adm) < 20 or not rej:
        V["L4"] = ("indeterminate", val, "admitted n < 20 or no rejected pairs")
    else:
        V["L4"] = ("pass" if _m(adm) >= 0.15 and _m(adm) - _m(rej) >= 0.10 else "falsified", val, None)
    ins = [x["shown"] - x["hidden"] for x in rows if min(x["margin"], x["default_margin"]) <= 0]
    b, c = sum(v > 0 for v in ins), sum(v < 0 for v in ins)
    val = {"inside_span_n": len(ins), "shown_gt_hidden": b, "hidden_gt_shown": c}
    V["L5"] = ("indeterminate", val, "n < 20") if len(ins) < 20 else ("pass" if b <= 1 and c <= 1 else "falsified", val, None)
    skL, skA = sum(r["S"]["arms"]["L"]["skills"] for r in R), sum(r["S"]["arms"]["A3"]["skills"] for r in R)
    hsL, nL, pL = promos("L")
    val = {"L_skills": skL, "A3_skills": skA, "L_measured": len(hsL), "L_null": len(nL), "L_positive": len(pL)}
    V["L6"] = ("pass" if skL <= 0.5 * skA and len(nL) <= 1 else "falsified", val, None)
    r1 = {a: _m(float(np.mean(r["B"]["per_task"][a][:10])) for r in R) for a in ("frozen", "A3", "W", "R", "L")}
    over = {a: _m(r["B"]["success"][a] for r in R) for a in ("frozen", "A3", "W", "R", "L")}
    ok = r1["R"] >= 0.9 and r1["A3"] <= 0.5 and over["R"] - over["A3"] >= 0.3
    V["R1"] = ("pass" if ok else "falsified", {"round1": r1, "overall": over}, None)

    arms = list(R[0]["S"]["late_success"])
    rep = {"late_mean": {a: _m(late(a)) for a in arms}, "late_per_seed": {a: late(a) for a in arms},
           "success_mean": {a: _m(r["S"]["success"][a] for r in R) for a in arms},
           "LS_minus_L": _m(diff("LS", "L")), "LS_minus_S": _m(diff("LS", "S")),
           "promotions": {a: [{k: h[k] for k in ("title", "n", "gain", "b", "c")} | {"seed": r["seed"]} for r in R for h in r["S"]["arms"][a]["heldout"]]
                          for a in ("A3", "S", "W", "L", "LS")},
           "skills": {a: sum(r["S"]["arms"][a]["skills"] for r in R) for a in ("A3", "S", "W", "L", "LS")},
           "via_successes": {a: dict(sum((Counter(r["S"]["arms"][a]["via_successes"]) for r in R), Counter())) for a in ("A3", "S", "W", "L", "LS")},
           "pool_used": {a: [sum(c["n"] for c in r["S"]["arms"][a]["confirms"]) for r in R] for a in ("S", "LS")},
           "confirm_windows": {a: [(r["seed"], c["title"], c["n"], c["b"], c["c"]) for r in R for c in r["S"]["arms"][a]["confirms"]] for a in ("S", "LS")},
           "laws": {a: [r["S"]["arms"][a]["laws"] for r in R] for a in ("W", "L", "LS")},
           "reconfirm_events": {a: sum(1 for r in R for it in r["S"]["arms"][a]["final"].values() for h in it["history"] if h.get("reconfirm"))
                                for a in ("S", "LS")},
           "B_late_rounds23": {a: _m(float(np.mean(r["B"]["per_task"][a][10:])) for r in R) for a in ("frozen", "A3", "W", "R", "L")},
           "seconds": [r["seconds"] for r in R]}
    return {k: {"verdict": v[0], "value": v[1], "note": v[2]} for k, v in V.items()}, rep




def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--casebook")
    a = ap.parse_args()
    sha = hashlib.sha256(PREREG.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if sha != SEALED:
        sys.exit(f"prereg hash {sha} != sealed {SEALED}")
    run = json.loads(Path(a.run).read_text(encoding="utf-8"))
    V, rep = verdicts(run)
    out = {"prereg": {"file": "docs/METRON_V4_PREREG_A5.md", "sha256": SEALED, "commit": "ff0b961"}, "run": a.run,
           "tasks_seed": run["tasks_seed"], "solver_seeds": sorted(int(k) for k in run["per_seed"]), "verdicts": V, "reported": rep}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in V.items():
        print(f"{k}: {v['verdict']:13s} {json.dumps(v['value'], ensure_ascii=False)}" + (f"  ({v['note']})" if v["note"] else ""))
    if a.casebook:
        from metron.dualpack.casebook import Casebook
        cb = Casebook(a.casebook)
        changes = [r for r in cb.records() if r["kind"] == "change" and r.get("context", {}).get("prereg") == "docs/METRON_V4_PREREG_A5.md"]
        for k, v in V.items():
            ch = next(c for c in changes if k in c["expected"].get("predictions", []))
            cb.append({"kind": "outcome", "change_id": ch["id"], "prediction": k, "verdict": v["verdict"], "value": v["value"], "run": a.out, "note": v["note"]})


if __name__ == "__main__":
    main()
