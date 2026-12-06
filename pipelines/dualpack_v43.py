"""v4.3 (prereg docs/METRON_V4_PREREG_A6.md): coverage as a law, on two families, with a fixed ruler.

Families. normal = the v4.2 PEC-backed normal-incidence absorber stream (dualpack_v42.make); oblique = the same recipe at the
fixed 45 deg TE slice of the agent's trial family b2-p05 (private/tools/oblique_tasks.py, frontiers measured at the slice).
Streams are frozen from a seed (S 6 rounds x 10, H 40, pool C 240); every arm solves the same tasks with the same rngs.

Arms (solver side, commons only): frozen = CoverSolver with every switch off (= ScriptedSolver habit2 at normal incidence,
evaluated at the slice otherwise); W = witness law book + span; L = the A5 arm (probe 8 dB, necessity, warm, red line,
skill PREPENDED); Lp = L with probe 4 dB and the skill APPENDED as one extra warm attempt (A6). Policy() everywhere.

Logged per law arm: every witness card with its write time and its marginal coverage on a reference sample (the first 120
pool tasks), and the task indices it was later re-used on (span successes carry the law id). Probe split on H: every
skill item (any final status) x every H design task, forced shown vs hidden (same task, same rng), with the item's probe
margin, the default margin, the store's coverage margin and the zone; inside-coverage pairs are replayed once more with
the span step off (control i'). Normal family only: Q2 (boundary summary -> generator zones on a fixed set F, steered ring
tasks, recipe tasks; all paired shown/hidden with 2 rng replicates) and M (frozen arm's failed design tasks: typed-verdict
goal margin, then the same method re-run with 6 restarts).

Usage: python pipelines/dualpack_v43.py make-normal  --seed <s> --out <tasks.json>
       python pipelines/dualpack_v43.py make-oblique --seed <s> --out <tasks.json>
       python pipelines/dualpack_v43.py run --family normal|oblique --tasks <tasks.json> --seed <solver seed> --out <seed.json>
       python pipelines/dualpack_v43.py merge --out <run.json> <seed.json> ...
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

from metron.dualpack import CapabilityMap, LayeredStore, Ontology, Policy, ingest_episode  # noqa: E402
from metron.dualpack import coverage as CV  # noqa: E402
from metron.dualpack.laws import LawBook  # noqa: E402
from pipelines.dualpack_backoff import _load  # noqa: E402
from pipelines.dualpack_solvers import ScriptedSolver, template_distiller  # noqa: E402
from pipelines.dualpack_solvers_v43 import CoverSolver, slice_of  # noqa: E402
from pipelines.dualpack_v42 import LAW_DISTILLER, Forced  # noqa: E402

PACK = ROOT / "packs" / "metamaterials"
COMMONS = PACK / "public"
N_REF = 120
EPS = 0.25                     # ring width in eta units (eta_cov < eta <= (1 + EPS) eta_cov); frozen in A6
RHO_F = (0.4, 0.55, 0.7, 0.8, 0.9, 1.0)
REPS = 2
LAW = {"span": True, "necessity": True, "warm": True, "red_line": True}
ARMS = {  # (policy, solver switches, law skills)
    "W": (Policy(), {"span": True}, False),
    "L": (Policy(), dict(LAW, probe_db=8.0), True),
    "Lp": (Policy(), dict(LAW, probe_db=4.0, activation="append"), True),
}
L4_RETEST = {"probe_db": 4.0, "activation": "append"}
FAMILY_ARMS = {"normal": ("frozen", "W", "L", "Lp"), "oblique": ("frozen", "W", "Lp")}


def gen(family: str):
    """The generator module that owns a family's contract (verify, public_spec)."""
    name = "absorber_tasks" if family == "normal" else "oblique_tasks"
    return _load(PACK / "private" / "tools" / f"{name}.py", f"_v43_{name}")


# ------------------------------------------------ generator side: frozen task sets ------------------------------------------------
def make_normal(seed: int, n_pool: int = 240) -> dict:
    from pipelines.dualpack_v42 import make
    T = make(seed, n_pool, 0)
    T.pop("B", None)
    T["family"] = "normal"
    return T


def make_oblique(seed: int, n_pool: int = 240) -> dict:
    O = gen("oblique")
    cal = json.loads((PACK / "private" / "meta" / "oblique_calibration.json").read_text(encoding="utf-8"))
    keys = sorted(k for k, v in cal.items() if v.get("eta_star"))
    rng = np.random.default_rng([seed, 43])

    def task(r: int) -> dict:
        key = keys[int(rng.integers(len(keys)))]
        return dict(O.make_task(key, cal[key], float(rng.uniform(0.85, 1.0))), round=r)
    return {"seed": seed, "family": "oblique", "S": [task(r + 1) for r in range(6) for _ in range(10)],
            "H": [task(r + 1) for r in range(4) for _ in range(10)], "C": [task(0) for _ in range(n_pool)]}


# ------------------------------------------------ solver side ------------------------------------------------
class PanelItem:
    """Frozen skill panel (v4.3 coverage tests): "use M" for every non-default method M, whether or not the arm learned it,
    so the coverage law is measured on a fixed set of skills rather than on whatever items a run happened to grow."""
    def __init__(self, m: str):
        self.id, self.layer, self.title, self.status, self.path = f"panel-{m}", "skills", f"use {m} for near_bound_design", "panel", ""
        self.applicability = {"family": m}


class ForcedAll:
    """Q2 paired probe: the store's own retrieval (admit filter included), every returned item forced shown or hidden."""
    def __init__(self, store, shown: bool):
        self.st, self.shown = store, shown

    def retrieve(self, coords, k=3, rng=None, **kw):  # noqa: ANN001
        return [dict(u, shown=self.shown) for u in self.st.retrieve(coords, k=k, rng=rng, **kw)]


def make_solver(arm: str, store, laws, **over) -> CoverSolver:
    if arm == "frozen":
        return CoverSolver(COMMONS, None, **over)
    return CoverSolver(COMMONS, store, laws=laws, **dict(ARMS[arm][1], **over))


def _ok(G, task, sub) -> int:
    return int(sub is not None and bool(G.verify(task, sub)["passed"]))


def _solve(G, arm, store, laws, task, a: int, b: int, **over) -> int:
    sub, _ = make_solver(arm, store, laws, **over).solve(G.public_spec(task), np.random.default_rng([a, b]), np.random.default_rng([a, b, 99]))
    return _ok(G, task, sub)


def run_stream(G, T: dict, seed: int, wd: Path, arms: tuple[str, ...]) -> dict:
    ont = Ontology.load(COMMONS)
    ref = [G.public_spec(t) for t in T["C"] if G.public_spec(t)["task_type"] == "absorber_design"][:N_REF]
    st: dict = {}
    for arm in arms:
        if arm == "frozen":
            st[arm] = {"store": None, "laws": None}
            continue
        st[arm] = {"store": LayeredStore(wd / f"s{seed}_{arm}", ont, "solver").init("# v4.3 arm"), "cap": CapabilityMap(ont),
                   "laws": LawBook(None, COMMONS), "wit": [], "cov_ref": np.zeros(len(ref), bool)}
    succ = {a: [] for a in arms}
    via = {a: [] for a in arms}
    law_used = {a: [] for a in arms}
    m_rows = []
    for i, task in enumerate(T["S"]):
        spec = G.public_spec(task)
        for arm in arms:
            s = st[arm]
            solver = make_solver(arm, s["store"], s["laws"])
            sub, info = solver.solve(spec, np.random.default_rng([seed, i]), np.random.default_rng([seed, i, 99]))
            v = G.verify(task, sub) if sub is not None else {"passed": False, "checks": {}}
            ok = bool(v["passed"])
            succ[arm].append(int(ok)); via[arm].append(info.get("via", "habit")); law_used[arm].append(info.get("law"))
            if arm == "frozen":
                if not ok and spec["task_type"] == "absorber_design" and info.get("approach") in ScriptedSolver.STRATS and sub is not None:
                    m_rows.append({"task": i, "approach": info["approach"], "margin_db": v.get("diagnosis", {}).get("margins", {}).get("goal_db"),
                                   "self_check_db": info.get("self_check_db")})
                continue
            card = solver.record(spec, sub, info.get("approach"), ok, f"S{i:03d}")
            if card is not None:
                newly = np.array([(not s["cov_ref"][j]) and slice_of(card["spec"]) == slice_of(r)
                                  and any(solver.self_check(c, r) for c in solver.rescaled(card["design"], card["spec"], r))
                                  for j, r in enumerate(ref)], bool)
                s["wit"].append({"id": card["id"], "task": i, "round": task["round"], "family": card["family"], "worst_db": card["worst_db"],
                                 "thickness": card["thickness"], "spec": card["spec"], "marginal": round(CV.marginal_cover(newly, s["cov_ref"]), 4)})
                s["cov_ref"] |= newly
            fm = None if ok else (v.get("diagnosis", {}) or {}).get("failure") or next((k for k, x in v.get("checks", {}).items() if not x), "no_submission")
            ep = {"task_id": f"S{i:03d}", "coords": info["coords"], "success": ok, "approach": info["approach"], "failure_mode": fm,
                  "used_items": [{"id": u["id"], "shown": u["shown"]} for u in info["used"]], "cell_hint": ont.cell(info["coords"])}
            if ARMS[arm][2] and info["approach"] in ScriptedSolver.STRATS:
                ep["item_coords"] = {"physics_family": info["coords"]["physics_family"], "task_type": info["coords"]["task_type"]}
            ingest_episode(s["store"], s["cap"], ep, LAW_DISTILLER if ARMS[arm][2] else template_distiller, ARMS[arm][0])
    rounds = [t["round"] for t in T["S"]]
    late = [j for j, r in enumerate(rounds) if r >= 4]
    out = {"success": {a: round(float(np.mean(v)), 4) for a, v in succ.items()},
           "late_success": {a: round(float(np.mean([v[j] for j in late])), 4) for a, v in succ.items()},
           "per_task": succ, "via": via, "law_used": law_used, "arms": {}, "m_rows": m_rows}
    for arm in arms:
        if arm == "frozen":
            continue
        s = st[arm]
        for w in s["wit"]:
            uses = [j for j, l in enumerate(law_used[arm]) if l == w["id"]]
            w["reuse_after"] = sum(j > w["task"] for j in uses)
            w["reuse_late"] = sum(rounds[j] >= 4 for j in uses if j > w["task"])
        items = [it for it in s["store"].items(("provisional", "established", "stale")) if it.layer == "skills"]
        out["arms"][arm] = {"skills": len(items), "laws": len(s["laws"]), "witnesses": s["wit"],
                            "antichain": len(CV.antichain(s["laws"].active("witness"))),
                            "final": {it.id: {"status": it.status, "title": it.title, "family": it.applicability.get("family"), "stats": it.stats}
                                      for it in items}}
    out["_state"] = st
    return out


def probe_split(G, out: dict, H: list, seed: int) -> None:
    for arm, rec in out["arms"].items():
        if not ARMS[arm][2]:
            continue
        s = out["_state"][arm]
        q = make_solver(arm, None, s["laws"])
        rows = []
        panel = [PanelItem(m) for m in ScriptedSolver.STRATS if m not in q.defaults()]
        for it in [*s["store"].items(("provisional", "established", "stale")), *panel]:
            fam = it.applicability.get("family")
            if it.layer != "skills" or not fam:
                continue
            for j, t in enumerate(H):
                spec = G.public_spec(t)
                if spec["task_type"] != "absorber_design":
                    continue
                pair = [_solve(G, arm, Forced(it, sh), s["laws"], t, seed, 80_000 + j) for sh in (True, False)]
                m, dm, cm = q.probe(fam, spec)[0], q.default_margin(spec), q.coverage_margin(spec)[0]
                row = {"item": it.id, "family": fam, "status": it.status, "task": j, "margin": round(m, 3), "default_margin": round(dm, 3),
                       "cover_margin": round(cm, 3), "admitted": bool(q.admit(spec)(it)), "shown": pair[0], "hidden": pair[1],
                       "zone": CV.zone(m, dm, ARMS[arm][1]["probe_db"], cm)}
                if row["zone"] == "inside":  # control i': the same pair with the span step off (the skill as the only pointer to the design)
                    row["nospan"] = [_solve(G, arm, Forced(it, sh), s["laws"], t, seed, 81_000 + j, span=False) for sh in (True, False)]
                rows.append(row)
        rec["probe_split"] = rows
        if arm == "L":  # A6 L4 retest: the same established items, precondition at delta = 4 dB, skill appended as one extra attempt
            q4, rows4 = make_solver("L", None, s["laws"], **L4_RETEST), []
            for it in s["store"].items(("established",)):
                fam = it.applicability.get("family")
                if it.layer != "skills" or not fam:
                    continue
                for j, t in enumerate(H):
                    spec = G.public_spec(t)
                    if spec["task_type"] != "absorber_design":
                        continue
                    pair = [_solve(G, "L", Forced(it, sh), s["laws"], t, seed, 82_000 + j, **L4_RETEST) for sh in (True, False)]
                    m, dm, cm = q4.probe(fam, spec)[0], q4.default_margin(spec), q4.coverage_margin(spec)[0]
                    rows4.append({"item": it.id, "family": fam, "task": j, "margin": round(m, 3), "default_margin": round(dm, 3),
                                  "cover_margin": round(cm, 3), "admitted": bool(q4.admit(spec)(it)), "shown": pair[0], "hidden": pair[1],
                                  "zone": CV.zone(m, dm, L4_RETEST["probe_db"], cm)})
            rec["l4_retest"] = rows4


# ------------------------------------------------ Q2: boundary summary, fixed set, steered ring ------------------------------------------------
def q2(G, out: dict, T: dict, seed: int, arm: str = "Lp") -> dict:
    s = out["_state"][arm]
    cal = json.loads((PACK / "private" / "meta" / "calibration.json").read_text(encoding="utf-8"))
    probe = _load(ROOT / "pipelines" / "dualpack_probe.py", "_v43_probe")
    keys = sorted(k for k, v in cal.items() if k.endswith("near_bound_design") and isinstance(v, dict) and v.get("eta_star", 0) > 0)
    combos = [tuple(float(x) for x in k.split("|")[:3]) for k in keys]
    q = make_solver(arm, None, s["laws"])  # solver side: computes the summary from its own store, exports numbers only

    def covered(c, eta):
        f_lo, ratio, r_db = c
        d_nm = q.bounds.rozanov_min_thickness_nonmagnetic(r_db, q.tmm.C_MM_GHZ / (f_lo * ratio), q.tmm.C_MM_GHZ / f_lo)
        return q.covered({"task_type": "absorber_design", "f_lo": f_lo, "f_hi": f_lo * ratio, "r_db_max": r_db, "d_allowed": d_nm / eta})
    grid = [0.02 * 1.06 ** k for k in range(int(math.log(1.0 / 0.02) / math.log(1.06)) + 1)]
    summary = CV.boundary_summary(combos, grid, covered)

    def paired(t, base: int) -> dict:
        sh = [_solve(G, arm, ForcedAll(s["store"], True), s["laws"], t, seed, base + r) for r in range(REPS)]
        hi = [_solve(G, arm, ForcedAll(s["store"], False), s["laws"], t, seed, base + r) for r in range(REPS)]
        return {"shown": sh, "hidden": hi}
    rows = []  # generator side from here on: it sees `summary` (numbers) and its own calibration, nothing else
    for ci, key in enumerate(keys):
        rec = cal[key]
        ec = summary[key.rsplit("|", 1)[0]]
        for ri, rho in enumerate(RHO_F):
            t = probe.make_task(key, rec, rho)
            rows.append({"set": "F", "combo": key, "rho": rho, "eta": t["eta_nonmag"], "eta_cov": ec,
                         "zone": CV.ring_zone(t["eta_nonmag"], ec, EPS), **paired(t, 90_000 + 100 * (ci * 10 + ri))})
    rng = np.random.default_rng([seed, 4242])
    for ci, key in enumerate(keys):
        rec, ec = cal[key], summary[key.rsplit("|", 1)[0]]
        if not (0 < ec < rec["eta_star"]):
            continue
        eta = min(ec * (1 + EPS * float(rng.uniform(1e-3, 1.0))), rec["eta_star"])
        t = probe.make_task(key, rec, eta / rec["eta_star"])
        rows.append({"set": "steered", "combo": key, "eta": eta, "eta_cov": ec, "zone": CV.ring_zone(eta, ec, EPS), **paired(t, 95_000 + 100 * ci)})
    for j, t in enumerate(T["H"]):
        if G.public_spec(t)["task_type"] != "absorber_design":
            continue
        key = t.get("combo", "")
        ec = summary.get(key.rsplit("|", 1)[0], 0.0)
        rows.append({"set": "recipe", "combo": key, "eta": t["eta_nonmag"], "eta_cov": ec, "zone": CV.ring_zone(t["eta_nonmag"], ec, EPS),
                     **paired(t, 97_000 + 100 * j)})
    return {"summary": summary, "rows": rows, "eps": EPS, "reps": REPS}


def m_rerun(G, out: dict, T: dict, seed: int) -> list[dict]:
    s6 = CoverSolver(COMMONS, None, restarts=6)
    for r in out["m_rows"]:
        t = T["S"][r["task"]]
        des, _ = s6._optimize(r["approach"], G.public_spec(t), np.random.default_rng([seed, r["task"], 600]))
        r["success6"] = _ok(G, t, des)
    return out["m_rows"]


def run(family: str, tasks: Path, seed: int, out_path: Path, wd: Path, skip: tuple[str, ...] = ()) -> None:
    G = gen(family)
    T = json.loads(tasks.read_text(encoding="utf-8"))
    if wd.exists():  # a store left by an earlier run with the same seed would be loaded and continue learning
        shutil.rmtree(wd)
    t0 = time.time()
    out = run_stream(G, T, seed, wd, FAMILY_ARMS[family])
    probe_split(G, out, T["H"], seed)
    res = {"family": family, "tasks_seed": T["seed"], "seed": seed, "eps": EPS, "S": out}
    if family == "normal" and "q2" not in skip:
        res["Q2"] = q2(G, out, T, seed)
    if family == "normal" and "m" not in skip:
        res["M"] = m_rerun(G, out, T, seed)
    out.pop("_state")
    res["seconds"] = round(time.time() - t0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"family": family, "seed": seed, "late": out["late_success"], "seconds": res["seconds"],
                      **{a: {"skills": r["skills"], "laws": r["laws"]} for a, r in out["arms"].items()}}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("make-normal", "make-oblique", "run", "merge"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tasks")
    ap.add_argument("--family", choices=("normal", "oblique"))
    ap.add_argument("--pool", type=int, default=240)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--workdir", default=str(ROOT / "runs" / "v43" / "_work"))
    ap.add_argument("parts", nargs="*")
    a = ap.parse_args()
    if a.cmd in ("make-normal", "make-oblique"):
        T = make_normal(a.seed, a.pool) if a.cmd == "make-normal" else make_oblique(a.seed, a.pool)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(T, indent=1, default=float), encoding="utf-8")
    elif a.cmd == "run":
        run(a.family, Path(a.tasks), a.seed, Path(a.out), Path(a.workdir) / f"{a.family}_seed{a.seed}", tuple(a.skip))
    else:
        parts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.parts]
        Path(a.out).write_text(json.dumps({"family": parts[0]["family"], "tasks_seed": parts[0]["tasks_seed"],
                                           "per_seed": {str(p["seed"]): p for p in parts}}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
