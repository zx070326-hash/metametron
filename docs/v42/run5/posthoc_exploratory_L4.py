"""POST-HOC, EXPLORATORY (written after reading the A5 verdicts; not evidence for any sealed prediction).
Why L4 was falsified: breakdown of L's probe-split pairs on H by item status at the end of S, by family, and by margin.
Usage: python docs/v42/run5/posthoc_exploratory_L4.py  -> docs/v42/run5/posthoc_exploratory_L4.json"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
run = json.loads((HERE / "run5.json").read_text(encoding="utf-8"))
R = [run["per_seed"][k] for k in sorted(run["per_seed"], key=int)]
rows = [dict(x, seed=r["seed"], status=r["S"]["arms"]["L"]["final"][x["item"]]["status"]) for r in R for x in r["S"]["arms"]["L"]["probe_split"]]
adm = [x for x in rows if x["admitted"]]


def g(rs):
    v = [x["shown"] - x["hidden"] for x in rs]
    return {"n": len(v), "gain": round(float(np.mean(v)), 3) if v else None, "b": sum(d > 0 for d in v), "c": sum(d < 0 for d in v),
            "p_shown": round(float(np.mean([x["shown"] for x in rs])), 3) if rs else None, "p_hidden": round(float(np.mean([x["hidden"] for x in rs])), 3) if rs else None}


out = {"admitted_all": g(adm), "rejected_all": g([x for x in rows if not x["admitted"]]),
       "admitted_by_status": {s: g([x for x in adm if x["status"] == s]) for s in ("provisional", "established", "stale")},
       "admitted_by_family": {f: g([x for x in adm if x["family"] == f]) for f in sorted({x["family"] for x in adm})},
       "admitted_by_margin_db": {f"({lo},{hi}]": g([x for x in adm if lo < x["margin"] <= hi]) for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 8))},
       "inside_span": g([x for x in rows if min(x["margin"], x["default_margin"]) <= 0]),
       "hurt_cases": [{k: x[k] for k in ("seed", "family", "task", "margin", "default_margin", "status")} for x in adm if x["hidden"] > x["shown"]],
       "exploration_families": ["jaumann2", "magnetic_sheet"]}
(HERE / "posthoc_exploratory_L4.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
