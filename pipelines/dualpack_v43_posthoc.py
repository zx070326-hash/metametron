"""v4.3 POST-HOC, EXPLORATORY (written after reading the A6 verdicts; changes no verdict).

Question: K3/K3r (skill gain falls with the method's own probe margin) failed on the confirmatory streams, while pairs with
no witness of M gained more than pairs with a close witness. Under append activation the extra attempt is warm-started
from M's rescaled witness when one exists and cold otherwise, so the two cases differ in the start point as well as in the
task. This replays the same confirmatory stream and seed, rebuilds the same stores (deterministic), and re-runs every
non-inside probe-split pair with a finite probe margin with the warm start switched off (same task, same rng): if the
cold shown arm beats the warm shown arm on the same pairs, the warm start anchors the extra attempt.

Usage: python pipelines/dualpack_v43_posthoc.py --family normal|oblique --tasks <stream> --seed <s> --out <json>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

import pipelines.dualpack_v43 as V  # noqa: E402
from pipelines.dualpack_solvers import ScriptedSolver  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    G = V.gen(a.family)
    T = json.loads(Path(a.tasks).read_text(encoding="utf-8"))
    wd = ROOT / "runs" / "v43" / "_work_posthoc" / f"{a.family}_seed{a.seed}"
    if wd.exists():
        V.shutil.rmtree(wd)
    out = V.run_stream(G, T, a.seed, wd, ("Lp",))
    s = out["_state"]["Lp"]
    q = V.make_solver("Lp", None, s["laws"])
    panel = [V.PanelItem(m) for m in ScriptedSolver.STRATS if m not in q.defaults()]
    rows = []
    for it in [*s["store"].items(("provisional", "established", "stale")), *panel]:
        fam = it.applicability.get("family")
        if it.layer != "skills" or not fam:
            continue
        for j, t in enumerate(T["H"]):
            spec = G.public_spec(t)
            if spec["task_type"] != "absorber_design":
                continue
            m, dm, cm = q.probe(fam, spec)[0], q.default_margin(spec), q.coverage_margin(spec)[0]
            zone = V.CV.zone(m, dm, 4.0, cm)
            if zone == "inside" or not (math.isfinite(m) and m < 1e6):
                continue
            shown_w = V._solve(G, "Lp", V.Forced(it, True), s["laws"], t, a.seed, 80_000 + j)
            hidden = V._solve(G, "Lp", V.Forced(it, False), s["laws"], t, a.seed, 80_000 + j)
            shown_c = V._solve(G, "Lp", V.Forced(it, True), s["laws"], t, a.seed, 80_000 + j, warm=False)
            rows.append({"item": it.id, "status": it.status, "family": fam, "task": j, "margin": round(m, 3), "zone": zone,
                         "shown_warm": shown_w, "shown_cold": shown_c, "hidden": hidden})
    res = {"label": "POST-HOC EXPLORATORY", "family": a.family, "seed": a.seed, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"seed": a.seed, "rows": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
