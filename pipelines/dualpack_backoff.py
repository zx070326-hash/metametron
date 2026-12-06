"""v4.1 Q3: does evidence back-off (pooling sibling evidence into the parent cell) make paired evaluation work again
when learning signal is sparse, without loosening promotion? (prereg docs/METRON_V4_PREREG_A4.md, section Q3)

Fixed ruler (task side frozen): one task stream S and one held-out set H are generated ONCE by the generator
(A4 own-intent policy, no VIEW adaptation) and saved; every arm solves the same S with the same per-task rngs.
Arms: frozen (no pack) | learn_A3 (Policy() as sealed in A1-A3) | learn_A4 (Policy(pool_siblings=True)).
Promotion thresholds are identical in both learning arms. Validity check of every promotion: on H, each
established skill is forced shown vs forced hidden on the same tasks with the same rngs (paired held-out gain).

Usage: python pipelines/dualpack_backoff.py make  --out <tasks.json> [--seed 20261210]
       python pipelines/dualpack_backoff.py run   --tasks <tasks.json> --seeds 1 2 3 4 5 --out <result.json> --workdir <dir>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from metron.dualpack import CapabilityMap, LayeredStore, Ontology, Policy, ingest_episode  # noqa: E402
from pipelines.dualpack_solvers import ScriptedSolver, declared_methods, template_distiller  # noqa: E402

PACK = ROOT / "packs" / "metamaterials"
ROUNDS_S, ROUNDS_H, PER_ROUND = 6, 4, 10
POLICIES = {"learn_A3": Policy(), "learn_A4": Policy(pool_siblings=True)}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


# ------------------------------ generator side: build the frozen task sets ------------------------------
def make_tasks(seed: int, recipe: str = "zpd") -> dict:
    """recipe 'sparse' = A1-A3 own-intent policy (all near-bound at rho in [0.85, 1]); 'zpd' = A4 (5 of 9 steered to the
    frontier of the solver's declared methods)."""
    A = _load(PACK / "private" / "tools" / "absorber_tasks.py", "_bo_absorber")
    probe = _load(ROOT / "pipelines" / "dualpack_probe.py", "_bo_probe")
    cal = json.loads((PACK / "private" / "meta" / "calibration.json").read_text(encoding="utf-8"))
    keys = sorted(k for k, v in cal.items() if k.endswith("near_bound_design") and isinstance(v, dict) and v.get("eta_star", 0) > 0)
    base = ScriptedSolver(PACK / "public", None)  # the learner's starting declared methods (VIEW-level)
    rng = np.random.default_rng(seed)

    def near_bound(zpd: bool) -> dict:
        while True:
            key = keys[int(rng.integers(len(keys)))]
            rec = cal[key]
            ev = probe.view_reach(rec, base)
            if zpd:  # A4 ZPD: just around the frontier of the methods the solver declares, never beyond the witness
                if ev <= 0:
                    continue
                rho = min(float(rng.uniform(0.9, 1.3)) * ev / rec["eta_star"], 1.0)
            else:     # A1-A3 frontier rule
                rho = float(rng.uniform(0.85, 1.0))
            t = probe.make_task(key, rec, rho)
            t.update(combo=key, zpd=zpd, rho=rho, rho_view=t["eta_nonmag"] / ev if ev > 0 else None, _private_witness=rec["witness"])
            return t

    def block(n_rounds: int) -> list[dict]:
        out = []
        for r in range(n_rounds):
            mech = None
            while mech is None:
                mech = A.realize_mechanism_id(rng)
            out.append(dict(mech, round=r + 1))
            out += [dict(near_bound(zpd=(recipe == "zpd" and i < 5)), round=r + 1) for i in range(PER_ROUND - 1)]
        return out
    return {"seed": seed, "recipe": recipe, "S": block(ROUNDS_S), "H": block(ROUNDS_H)}


# ------------------------------ solver side: arms on the frozen stream ------------------------------
class ForcedStore:
    """Held-out probe: retrieval returns exactly one skill, forced shown or hidden."""
    def __init__(self, item, shown: bool):
        self.it, self.shown = item, shown

    def retrieve(self, coords, k=3, rng=None):  # noqa: ANN001, ARG002
        return [{"id": self.it.id, "shown": self.shown, "title": self.it.title, "path": self.it.path,
                 "status": self.it.status, "applicability": self.it.applicability}]


def run_seed(A, tasks: dict, seed: int, wd: Path) -> dict:
    commons = PACK / "public"
    ont = Ontology.load(commons)
    arms = {"frozen": (ScriptedSolver(commons, None), None, None)}
    for name in POLICIES:
        st = LayeredStore(wd / f"s{seed}_{name}", ont, "solver").init("# solver (back-off experiment)")
        arms[name] = (ScriptedSolver(commons, st), st, CapabilityMap(ont))
    succ = {a: [] for a in arms}
    for i, task in enumerate(tasks["S"]):
        spec = A.public_spec(task)
        for name, (solver, st, cap) in arms.items():
            sub, info = solver.solve(spec, np.random.default_rng([seed, i]), np.random.default_rng([seed, i, 99]))
            v = A.verify(task, sub) if sub is not None else {"passed": False, "checks": {}}
            ok = bool(v["passed"]); succ[name].append(int(ok))
            if st is not None:
                fm = None if ok else next((k for k, x in v.get("checks", {}).items() if not x), "no_submission")
                ingest_episode(st, cap, {"task_id": f"S{i:03d}", "coords": info["coords"], "success": ok, "approach": info["approach"],
                                         "failure_mode": fm, "used_items": [{"id": u["id"], "shown": u["shown"]} for u in info["used"]],
                                         "cell_hint": ont.cell(info["coords"])}, template_distiller, POLICIES[name])
    rounds = [t["round"] for t in tasks["S"]]
    late = [j for j, r in enumerate(rounds) if r >= 4]
    out = {"success": {a: round(float(np.mean(v)), 3) for a, v in succ.items()},
           "late_success": {a: round(float(np.mean([v[j] for j in late])), 3) for a, v in succ.items()}, "arms": {}}
    for name in POLICIES:
        st = arms[name][1]
        items = [it for it in st.items(("provisional", "established", "stale")) if it.layer == "skills"]
        hist = [h["to"] for it in items for h in it.provenance.get("history", [])]
        rec = {"skills": len(items), "established": hist.count("established"), "stale": hist.count("stale"),
               "pooled_events": sum(len(it.provenance.get("pooled_from", [])) for it in items),
               "final": {it.id: {"status": it.status, "cell": it.cell, "stats": it.stats} for it in items}, "heldout": []}
        rec["decided_fraction"] = round(sum(it.status != "provisional" for it in items) / max(1, len(items)), 3)
        loc = ScriptedSolver(commons, None)
        for it in st.items(("established",)):
            if it.layer != "skills":
                continue
            scope = [j for j, t in enumerate(tasks["H"]) if _covers(ont, it.cell, loc.locate(A.public_spec(t)))]
            pairs = []
            for j in scope:
                spec, t = A.public_spec(tasks["H"][j]), tasks["H"][j]
                res = []
                for shown in (True, False):
                    s = ScriptedSolver(commons, ForcedStore(it, shown))
                    sub, _ = s.solve(spec, np.random.default_rng([seed, 7000 + j]), np.random.default_rng([seed, 7000 + j, 99]))
                    res.append(int(bool(A.verify(t, sub)["passed"])) if sub is not None else 0)
                pairs.append(res)
            g = float(np.mean([a - b for a, b in pairs])) if pairs else None
            rec["heldout"].append({"id": it.id, "title": it.title, "cell": it.cell, "n": len(pairs), "gain": None if g is None else round(g, 3),
                                   "shown_s": sum(p[0] for p in pairs), "hidden_s": sum(p[1] for p in pairs)})
        out["arms"][name] = rec
    return out


def _covers(ont: Ontology, item_cell: str, coords: dict) -> bool:
    c = ont.cell(coords)
    return ont.covers(item_cell, c) or ont.cell_distance(c, item_cell) <= 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("make", "run"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--tasks")
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    ap.add_argument("--workdir")
    ap.add_argument("--recipe", choices=("sparse", "zpd"), default="zpd")
    a = ap.parse_args()
    if a.cmd == "make":
        Path(a.out).write_text(json.dumps(make_tasks(a.seed, a.recipe), indent=1, default=float), encoding="utf-8")
        return
    A = _load(PACK / "private" / "tools" / "absorber_tasks.py", "_bo_absorber_run")
    tasks = json.loads(Path(a.tasks).read_text(encoding="utf-8"))
    wd = Path(a.workdir)
    if wd.exists():
        shutil.rmtree(wd)
    t0, per_seed = time.time(), {}
    for s in a.seeds:
        per_seed[s] = run_seed(A, tasks, s, wd)
        print(json.dumps({"seed": s, "success": per_seed[s]["success"], "late": per_seed[s]["late_success"],
                          **{n: {k: per_seed[s]["arms"][n][k] for k in ("skills", "established", "stale", "decided_fraction", "pooled_events")} for n in POLICIES}}), flush=True)
    Path(a.out).write_text(json.dumps({"tasks_seed": tasks["seed"], "recipe": tasks.get("recipe"), "seeds": a.seeds, "seconds": round(time.time() - t0, 1),
                                       "declared_start": declared_methods(ScriptedSolver(PACK / "public", None)), "per_seed": per_seed}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
