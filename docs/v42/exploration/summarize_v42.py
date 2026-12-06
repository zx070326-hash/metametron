"""Summarize v4.2 arm outputs (exploration or confirmation): per-arm late success, promotions, confirmation windows,
held-out gains, probe split, success paths. Usage: python summarize_v42.py <seed1.json> <seed2.json> ... [--json out]"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

paths = [p for p in sys.argv[1:] if p.endswith(".json") and "--json" not in p]
out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
if out_json in paths:
    paths.remove(out_json)
runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
summ: dict = {"seeds": [r["seed"] for r in runs], "probe_db": runs[0]["probe_db"], "necessity": runs[0].get("necessity", runs[0].get("contrast_db")), "strict": runs[0].get("strict")}
arms = list(runs[0]["S"]["success"])
barms = list(runs[0]["B"]["success"])
late = {a: [r["S"]["late_success"][a] for r in runs] for a in arms}
summ["late"] = {a: {"per_seed": v, "mean": round(float(np.mean(v)), 3)} for a, v in late.items()}
summ["late_minus_frozen"] = {a: round(float(np.mean(late[a]) - np.mean(late["frozen"])), 3) for a in arms}
summ["B"] = {a: {"per_seed": [r["B"]["success"][a] for r in runs], "mean": round(float(np.mean([r["B"]["success"][a] for r in runs])), 3)} for a in barms}
summ["B_rounds23"] = {a: round(float(np.mean([np.mean(r["B"]["per_task"][a][10:]) for r in runs])), 3) for a in barms}
for a in [x for x in arms if x != "frozen"]:
    recs = [r["S"]["arms"][a] for r in runs]
    ho = [h for rec in recs for h in rec.get("heldout", [])]
    summ[a] = {"skills": sum(x["skills"] for x in recs), "established": sum(x["established"] for x in recs), "stale": sum(x["stale"] for x in recs),
               "decided_fraction": round(sum(x["established"] + x["stale"] for x in recs) / max(1, sum(x["skills"] for x in recs)), 3),
               "heldout": [(h["title"].split()[1], h["n"], h["gain"], h["b"], h["c"]) for h in ho],
               "heldout_ge5_gains": [h["gain"] for h in ho if h["n"] >= 5],
               "confirms": [(c["title"].split()[1], c["n"], c["b"], c["c"]) for rec in recs for c in rec["confirms"]],
               "via": dict(sum((Counter(rec["via_successes"]) for rec in recs), Counter()))}
    ps = [x for rec in recs for x in rec.get("probe_split", [])]
    if ps:
        g = defaultdict(list)
        for x in ps:
            g[x["admitted"]].append(x["shown"] - x["hidden"])
        summ[a]["probe_split"] = {("admitted" if k else "rejected"): {"n": len(v), "gain": round(float(np.mean(v)), 3),
                                                                      "b": sum(d > 0 for d in v), "c": sum(d < 0 for d in v)} for k, v in g.items()}
print(json.dumps(summ, indent=1))
if out_json:
    Path(out_json).write_text(json.dumps(summ, indent=1), encoding="utf-8")
