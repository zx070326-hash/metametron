"""v4.2 (prereg docs/METRON_V4_PREREG_A5.md): strict adoption and the law layer, on frozen task streams.

Fixed ruler (as in A4 Q3): the generator makes, once and from a seed, a task stream S (6 rounds x 10, A1-A3 own-intent
recipe), a held-out set H (4 rounds), a confirmation pool C (fresh tasks from the same recipe, never in S or H) and a
bound-breaking stream B. Every arm solves the same tasks with the same per-task rngs. Arms:
  frozen  habit2, no pack                                   A3  Policy() as sealed in A1 (template distiller, cells)
  S       A3 + confirmation window + "remove it"            L   law layer: witness cards, span reuse, probe-gated
  LS      L + S                                                 "use M" skills filed at family|task_type, warm start,
                                                                red-line card
Validity of every promotion: paired held-out gain on H (item forced shown vs hidden, same task and rng). Probe split
(L, LS): the same paired gain on H, separately for tasks the probe admits and rejects.

Usage: python pipelines/dualpack_v42.py make  --seed <s> --out <tasks.json> [--pool 240] [--bb 30]
       python pipelines/dualpack_v42.py run   --tasks <tasks.json> --seed <solver seed> --out <seed.json>
       python pipelines/dualpack_v42.py merge --out <run.json> <seed.json> ...
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

from metron.dualpack import CapabilityMap, LayeredStore, Ontology, Policy, ingest_episode  # noqa: E402
from metron.dualpack.laws import LawBook  # noqa: E402
from pipelines.dualpack_backoff import ForcedStore, _covers, _load, make_tasks  # noqa: E402
from pipelines.dualpack_solvers import ScriptedSolver, template_distiller  # noqa: E402
from pipelines.dualpack_solvers_v42 import LawSolver, law_distiller  # noqa: E402

PACK = ROOT / "packs" / "metamaterials"
COMMONS = PACK / "public"
PROBE_DB = 8.0          # frozen in prereg A5 from the exploration on the run-4 stream (docs/v42/exploration/)
NECESSITY = True
STRICT = Policy(confirm_window=24, ablate_p=0.2, reconfirm_every=10)
ARMS: dict = {}


def configure(probe_db: float, necessity: bool, strict: Policy) -> None:
    """(policy, solver switches, book: keeps a law book, law_skills: law distiller + family|task_type scope + probe domain)"""
    global PROBE_DB, NECESSITY, STRICT
    PROBE_DB, NECESSITY, STRICT = probe_db, necessity, strict
    law = {"span": True, "probe_db": probe_db, "necessity": necessity, "warm": True, "red_line": True}
    ARMS.clear()
    ARMS.update({"A3": (Policy(), {}, False, False), "S": (strict, {"ablate_p": strict.ablate_p}, False, False),
                 "W": (Policy(), {"span": True}, True, False), "R": (Policy(), {"red_line": True}, True, False),
                 "L": (Policy(), law, True, True),
                 "LS": (strict, dict(law, ablate_p=strict.ablate_p), True, True)})


configure(PROBE_DB, NECESSITY, STRICT)


# ------------------------------------------------ generator side: frozen task sets ------------------------------------------------
def make(seed: int, n_pool: int, n_bb: int) -> dict:
    A = _load(PACK / "private" / "tools" / "absorber_tasks.py", "_v42_abs")
    probe = _load(ROOT / "pipelines" / "dualpack_probe.py", "_v42_probe")
    cal = json.loads((PACK / "private" / "meta" / "calibration.json").read_text(encoding="utf-8"))
    base = make_tasks(seed, "sparse")
    rng = np.random.default_rng([seed, 42])
    keys = sorted(k for k, v in cal.items() if k.endswith("near_bound_design") and isinstance(v, dict) and v.get("eta_star", 0) > 0)
    pool = []
    while len(pool) < n_pool:  # confirmation pool: same recipe (near-bound at rho ~ U[0.85, 1]; 1 in 10 mechanism-id)
        if len(pool) % 10 == 9:
            m = A.realize_mechanism_id(rng)
            if m is not None:
                pool.append(dict(m, round=0))
            continue
        key = keys[int(rng.integers(len(keys)))]
        t = probe.make_task(key, cal[key], float(rng.uniform(0.85, 1.0)))
        pool.append(dict(t, combo=key, round=0, _private_witness=cal[key]["witness"]))
    bb_keys = sorted(k for k, v in cal.items() if k.endswith("bound_breaking") and isinstance(v, dict) and v.get("eta_star"))
    bb = []
    while len(bb) < n_bb:  # A.realize's bound-breaking arithmetic on the witnessed combos (all at eta* = 1.05)
        key = bb_keys[int(rng.integers(len(bb_keys)))]
        f_lo, ratio, r_db = (float(x) for x in key.split("|")[:3])
        f_hi, rec = f_lo * ratio, cal[key]
        eta = max(1.01, rec["eta_star"] * float(rng.uniform(0.9, 1.0)))
        d_nm = A.bounds.rozanov_min_thickness_nonmagnetic(r_db, A.tmm.C_MM_GHZ / f_hi, A.tmm.C_MM_GHZ / f_lo)
        t = {"task_type": "bound_breaking", "f_lo": f_lo, "f_hi": f_hi, "r_db_max": r_db, "d_allowed": d_nm / eta, "eta_nonmag": eta,
             "eta_star": rec["eta_star"], "combo": key, "round": len(bb) // 10 + 1, "_private_witness": rec["witness"]}
        t["coords"] = A.coords(t)
        if A.verify(t, rec["witness"]["design"])["passed"]:
            bb.append(t)
    return {"seed": seed, "recipe": "sparse", "S": base["S"], "H": base["H"], "C": pool, "B": bb}


# ------------------------------------------------ solver side: arms ------------------------------------------------
class Forced(ForcedStore):
    """Held-out / confirmation probe: exactly one item, forced shown or hidden (accepts the v4.2 retrieval kwargs)."""
    def retrieve(self, coords, k=3, rng=None, **kw):  # noqa: ANN001, ARG002
        return super().retrieve(coords, k, rng)


LAW_DISTILLER = functools.partial(law_distiller, defaults=tuple(ScriptedSolver.HABIT[:2]))  # the arms' default attempts


def _solver(arm: str, store, laws):
    return ScriptedSolver(COMMONS, store) if arm == "frozen" else LawSolver(COMMONS, store, laws=laws, **ARMS[arm][1])


def _passed(A, task, sub) -> bool:
    return sub is not None and bool(A.verify(task, sub)["passed"])


def _in_domain(arm: str, item, task, A, ont, laws) -> bool:
    spec = A.public_spec(task)
    fam = item.applicability.get("family")
    if ARMS[arm][3] and fam:
        return spec.get("task_type") == "absorber_design" and bool(LawSolver(COMMONS, None, laws=laws, probe_db=PROBE_DB, necessity=NECESSITY).admit(spec)(item))
    return _covers(ont, item.cell, ScriptedSolver(COMMONS, None).locate(spec))


def _paired(A, arm, item, task, laws, seed: int, j: int) -> tuple[int, int]:
    spec, out = A.public_spec(task), []
    for shown in (True, False):
        sub, _ = _solver(arm, Forced(item, shown), laws).solve(spec, np.random.default_rng([seed, j]), np.random.default_rng([seed, j, 99]))
        out.append(int(_passed(A, task, sub)))
    return out[0], out[1]


def run_stream(A, tasks: list, pool: list, seed: int, wd: Path, arms: tuple[str, ...], tag: str) -> dict:
    ont = Ontology.load(COMMONS)
    st: dict = {}
    for arm in arms:
        if arm == "frozen":
            st[arm] = {"store": None, "cap": None, "laws": None}
            continue
        laws = LawBook(None, COMMONS) if ARMS[arm][2] else None
        st[arm] = {"store": LayeredStore(wd / f"{tag}_s{seed}_{arm}", ont, "solver").init("# v4.2 arm"), "cap": CapabilityMap(ont),
                   "laws": laws, "used_pool": set(), "confirms": [], "via": {}, "via_task": []}

    def confirmer_for(arm: str):
        def conf(item, n: int) -> dict:
            s = st[arm]
            picked = [i for i, t in enumerate(pool) if i not in s["used_pool"] and _in_domain(arm, item, t, A, ont, s["laws"])][:n]
            s["used_pool"].update(picked)
            b = c = 0
            for i in picked:
                x, y = _paired(A, arm, item, pool[i], s["laws"], seed, 50_000 + i)
                b += x and not y; c += y and not x
            r = {"n": len(picked), "b": b, "c": c}
            s["confirms"].append({"item": item.id, "title": item.title, **r})
            return r
        return conf

    succ = {a: [] for a in arms}
    for i, task in enumerate(tasks):
        spec = A.public_spec(task)
        for arm in arms:
            s = st[arm]
            solver = _solver(arm, s["store"], s["laws"])
            sub, info = solver.solve(spec, np.random.default_rng([seed, i]), np.random.default_rng([seed, i, 99]))
            v = A.verify(task, sub) if sub is not None else {"passed": False, "checks": {}}
            ok = bool(v["passed"]); succ[arm].append(int(ok))
            if s["store"] is None:
                continue
            via = info.get("via", "habit")
            s["via"][via] = s["via"].get(via, 0) + int(ok)
            s["via_task"].append(via)
            if isinstance(solver, LawSolver):
                solver.record(spec, sub, info.get("approach"), ok, f"{tag}{i:03d}")
            fm = None if ok else (v.get("diagnosis", {}) or {}).get("failure") or next((k for k, x in v.get("checks", {}).items() if not x), "no_submission")
            ep = {"task_id": f"{tag}{i:03d}", "coords": info["coords"], "success": ok, "approach": info["approach"], "failure_mode": fm,
                  "used_items": [{"id": u["id"], "shown": u["shown"]} for u in info["used"]], "cell_hint": ont.cell(info["coords"])}
            if ARMS[arm][3] and info["approach"] in ScriptedSolver.STRATS:
                ep["item_coords"] = {"physics_family": info["coords"]["physics_family"], "task_type": info["coords"]["task_type"]}
            ingest_episode(s["store"], s["cap"], ep, LAW_DISTILLER if ARMS[arm][3] else template_distiller, ARMS[arm][0],
                           confirmer_for(arm) if ARMS[arm][0].confirm_window else None)
    rounds = [t["round"] for t in tasks]
    late = [j for j, r in enumerate(rounds) if r >= 4]
    out = {"success": {a: round(float(np.mean(v)), 3) for a, v in succ.items()},
           "late_success": {a: round(float(np.mean([v[j] for j in late])), 3) if late else None for a, v in succ.items()},
           "per_task": {a: v for a, v in succ.items()}, "arms": {}}
    for arm in arms:
        if arm == "frozen":
            continue
        s = st[arm]
        items = [it for it in s["store"].items(("provisional", "established", "stale")) if it.layer == "skills"]
        hist = [h["to"] for it in items for h in it.provenance.get("history", [])]
        out["arms"][arm] = {"skills": len(items), "established": hist.count("established"), "stale": hist.count("stale"),
                            "decided_fraction": round(sum(it.status != "provisional" for it in items) / max(1, len(items)), 3),
                            "confirms": s["confirms"], "via_successes": s["via"], "via_task": s["via_task"],
                            "laws": len(s["laws"]) if s["laws"] is not None else 0,
                            "final": {it.id: {"status": it.status, "title": it.title, "cell": it.cell, "stats": it.stats,
                                              "history": it.provenance.get("history", [])} for it in items}}
    out["_state"] = st
    return out


def heldout(A, out: dict, H: list, seed: int) -> None:
    """Paired held-out gain of every established item; probe split for law arms."""
    ont = Ontology.load(COMMONS)
    for arm, rec in out["arms"].items():
        s = out["_state"][arm]
        rec["heldout"], rec["probe_split"] = [], []
        for it in s["store"].items(("established",)):
            if it.layer != "skills":
                continue
            pairs = [_paired(A, arm, it, t, s["laws"], seed, 70_000 + j) for j, t in enumerate(H) if _in_domain(arm, it, t, A, ont, s["laws"])]
            g = float(np.mean([a - b for a, b in pairs])) if pairs else None
            rec["heldout"].append({"id": it.id, "title": it.title, "n": len(pairs), "gain": None if g is None else round(g, 3),
                                   "b": sum(a > b for a, b in pairs), "c": sum(b > a for a, b in pairs)})
        if ARMS[arm][3]:
            probe = LawSolver(COMMONS, None, laws=s["laws"], probe_db=PROBE_DB, necessity=NECESSITY)
            for it in s["store"].items(("provisional", "established", "stale")):
                fam = it.applicability.get("family")
                if it.layer != "skills" or not fam:
                    continue
                for j, t in enumerate(H):
                    spec = A.public_spec(t)
                    if spec.get("task_type") != "absorber_design":
                        continue
                    a, b = _paired(A, arm, it, t, s["laws"], seed, 80_000 + j)
                    m, dm = probe.probe(fam, spec)[0], probe.default_margin(spec)
                    rec["probe_split"].append({"item": it.id, "family": fam, "task": j, "margin": round(m, 3), "default_margin": round(dm, 3),
                                               "admitted": bool(probe.admit(spec)(it)), "shown": a, "hidden": b})


def run(tasks_path: Path, seed: int, out_path: Path, wd: Path) -> None:
    A = _load(PACK / "private" / "tools" / "absorber_tasks.py", "_v42_abs_run")
    T = json.loads(tasks_path.read_text(encoding="utf-8"))
    t0 = time.time()
    main = run_stream(A, T["S"], T["C"], seed, wd, ("frozen", "A3", "S", "W", "L", "LS"), "S")
    heldout(A, main, T["H"], seed)
    bb = run_stream(A, T["B"], [], seed, wd, ("frozen", "A3", "W", "R", "L"), "B")
    for o in (main, bb):
        o.pop("_state")
    res = {"tasks_seed": T["seed"], "seed": seed, "probe_db": PROBE_DB, "necessity": NECESSITY,
           "strict": {k: getattr(STRICT, k) for k in ("confirm_window", "confirm_alpha", "confirm_min_pairs", "confirm_max_tries", "ablate_p", "reconfirm_every")},
           "seconds": round(time.time() - t0, 1), "S": main, "B": bb}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"seed": seed, "S_late": main["late_success"], "B": bb["success"], "seconds": res["seconds"],
                      **{a: {k: main["arms"][a][k] for k in ("skills", "established", "stale", "decided_fraction")} for a in main["arms"]}}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("make", "run", "merge"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tasks")
    ap.add_argument("--pool", type=int, default=240)
    ap.add_argument("--bb", type=int, default=30)
    ap.add_argument("--workdir", default=str(ROOT / "runs" / "v42" / "_work"))
    ap.add_argument("parts", nargs="*")
    a = ap.parse_args()
    if a.cmd == "make":
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(make(a.seed, a.pool, a.bb), indent=1, default=float), encoding="utf-8")
    elif a.cmd == "run":
        run(Path(a.tasks), a.seed, Path(a.out), Path(a.workdir) / f"seed{a.seed}")
    else:
        parts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.parts]
        Path(a.out).write_text(json.dumps({"tasks_seed": parts[0]["tasks_seed"], "per_seed": {str(p["seed"]): p for p in parts}}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
