"""No-LLM mechanism demo of the v4 dual packs (prereg docs/METRON_V4_PREREG.md, section A).

A scripted solver stands in for the agent. It sees only commons (public/) and its own pack
(solver/); the generator sees its pack (private/) and solver/VIEW.json only. Two solver arms
face the SAME tasks every round: `learning` ingests episodes, `frozen` never updates.
What this demonstrates: the write path, online paired evaluation, linkage, generator calibration,
all on real white-box physics (commons TMM + Rozanov). What it does not demonstrate: anything
about LLM agents — the scripted solver's "skills" are strategy choices, not procedures.

Usage: python pipelines/dualpack_demo.py --workdir /tmp/metron_v4_demo [--rounds 6 --tasks 10 --seed 20261206]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from metron.dualpack import CapabilityMap, Policy, ingest_episode, solver_store, write_view  # noqa: E402
from metron.dualpack.gen import LinkPolicy, generator_store, plan_next, read_solver_view  # noqa: E402


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


from pipelines.dualpack_solvers import ScriptedSolver, template_distiller  # noqa: E402  (solver side, commons-only)


# ============================ generator side (private + VIEW only) ============================
def generator_distiller(ep: dict) -> dict | None:
    """Generator lesson when its model of the solver was wrong about a cell (no LLM)."""
    verb = "solved" if ep["success"] else "failed"
    body = (f"# lesson: solver {verb} unexpectedly\n\nCell `{ep['cell_hint']}`; intent source `{ep.get('approach')}`; "
            f"task {ep['task_id']}. Revisit publish fraction / channel for this cell.\n")
    return {"layer": "knowledge", "kind": "lesson", "title": f"solver {verb} unexpectedly {ep['coords'].get('task_type')} {ep['cell_hint'][-40:]}",
            "body": body, "distiller": "template_no_llm"}


def zpd_intents(gen_cap: CapabilityMap, n: int, rng) -> list[dict]:
    """Own intents steered to the bound-proximity bins where the generator's model of the solver is most
    uncertain (predicted success closest to 0.5). Needs data; returns [] before the model has any."""
    bins = gen_cap.ontology.axes["bound_proximity"]["bins"]
    cands = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo >= 1.0:
            break
        cell = f"physics_family=wave_em_planar|task_type=near_bound_design|bound_proximity=[{lo},{hi})|band_ratio=*|thickness_over_lambda=*"
        rec = gen_cap.cells.get(cell)
        if rec and rec["s"] + rec["f"] >= 2:
            cands.append((abs(gen_cap.predict(cell) - 0.5), f"[{lo},{hi})"))
    if not cands:
        return []
    cands.sort()
    return [{"source": "own", "task_type": "near_bound_design", "zpd": True, "base": {"bound_proximity": cands[i % min(2, len(cands))][1]}} for i in range(n)]

def generate_round(A, intents: list[dict], n: int, rng, cal: dict, counter: Counter) -> tuple[list[dict], Counter]:
    tasks, sources = [], Counter()
    queue = list(intents)
    tries = 0
    while len(tasks) < n and tries < 6 * n:
        tries += 1
        it = queue.pop(0) if queue else {"source": "own", "task_type": "near_bound_design"}
        counter[f"attempt_{it.get('source', 'own')}"] += 1
        t = A.realize(it, rng, cal)
        if t is not None:
            t["task_id"] = f"r{len(tasks):02d}-{int(rng.integers(1 << 30)):08x}"
            tasks.append(t); sources[it.get("source", "own")] += 1
    return tasks, sources


def _task_record(r: int, task: dict, arms: dict) -> dict:
    """Per-task log line (logging only; written to <workdir>/task_log.jsonl, never read back by the run)."""
    intent = task.get("intent") if isinstance(task.get("intent"), dict) else {}
    keep = ("task_type", "f_lo", "f_hi", "r_db_max", "d_allowed", "eta_nonmag", "eta_star", "eta_general")
    rec = {"round": r + 1, "task_id": task["task_id"], **{k: task.get(k) for k in keep},
           "intent_source": intent.get("source", "own"), "zpd": bool(intent.get("zpd")), "coords": task["coords"], "arms": arms}
    if task.get("eta_star"):
        rec["frontier_ratio"] = task["eta_nonmag"] / task["eta_star"]
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--tasks", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261206)
    a = ap.parse_args()
    wd = Path(a.workdir)
    if wd.exists():
        shutil.rmtree(wd)
    shutil.copytree(ROOT / "packs" / "metamaterials", wd, ignore=shutil.ignore_patterns("__pycache__"))
    commons = wd / "public"
    A = _load(wd / "private" / "tools" / "absorber_tasks.py", "_g_absorber")
    counter = Counter()
    _ff = A.feasibility_frontier
    def counted(*args, **kw):  # noqa: E306
        counter["frontier_searches"] += 1
        return _ff(*args, **kw)
    A.feasibility_frontier = counted
    gen = generator_store(wd)
    gen_cap = CapabilityMap.load(gen.root / "meta" / "capability.json", gen.ontology)
    cal_p = wd / "private" / "meta" / "calibration.json"
    cal: dict = json.loads(cal_p.read_text()) if cal_p.exists() else {}
    sol = solver_store(wd).init()
    cap = CapabilityMap.load(sol.root / "meta" / "capability.json", sol.ontology)
    learner, frozen = ScriptedSolver(commons, sol), ScriptedSolver(commons, None)
    grng = np.random.default_rng([a.seed, 7])
    rounds: list[dict] = []
    zpd_log: list[list[bool]] = []
    task_log: list[dict] = []
    for r in range(a.rounds):
        t0 = time.time(); searches0 = counter["frontier_searches"]
        zpd = zpd_intents(gen_cap, (a.tasks - 1) // 2, grng)
        own = ([{"source": "own", "task_type": "mechanism_identification"}] + zpd
               + [{"source": "own", "task_type": "near_bound_design"} for _ in range(a.tasks - 1 - len(zpd))])
        view = read_solver_view(wd) if r > 0 else {"cells": {}}
        intents = plan_next(view, own, a.tasks, A.BREAKABLE, LinkPolicy())
        link_share = sum(i["source"] != "own" for i in intents) / a.tasks
        tasks, sources = generate_round(A, intents, a.tasks, grng, cal, counter)
        res = {"learning": [], "frozen": []}
        by_type: dict = {}
        zpd_outcomes: list[bool] = []
        for i, task in enumerate(tasks):
            spec = A.public_spec(task)
            arms_log: dict = {}
            for arm, solver in (("learning", learner), ("frozen", frozen)):
                sub, info = solver.solve(spec, np.random.default_rng([a.seed, r, i]), np.random.default_rng([a.seed, r, i, 99]))
                verdict = A.verify(task, sub) if sub is not None else {"passed": False, "checks": {}}
                ok = bool(verdict["passed"])
                res[arm].append(ok)
                by_type.setdefault(task["task_type"], {"learning": [], "frozen": []})[arm].append(ok)
                if arm == "learning":
                    fm = None if ok else next((k for k, v in verdict.get("checks", {}).items() if not v), "no_submission")
                    ep = {"task_id": task["task_id"], "coords": info["coords"], "success": ok, "approach": info["approach"],
                          "failure_mode": fm, "used_items": [{"id": u["id"], "shown": u["shown"]} for u in info["used"]],
                          "cell_hint": sol.ontology.cell(info["coords"])}
                    ingest_episode(sol, cap, ep, template_distiller, Policy())
                arms_log[arm] = {"success": ok, "approach": info.get("approach"), "self_check_db": info.get("self_check_db"),
                                 "used": [{"id": u["id"], "shown": u["shown"], "status": u["status"]} for u in info.get("used", [])]}
            task_log.append(_task_record(r, task, arms_log))
            g_ep = {"task_id": task["task_id"], "coords": task["coords"], "success": res["learning"][-1],
                    "approach": task["intent"].get("source", "own") if isinstance(task.get("intent"), dict) else "own",
                    "used_items": [], "cell_hint": gen.ontology.cell(task["coords"])}
            ingest_episode(gen, gen_cap, g_ep, generator_distiller, Policy())
            if isinstance(task.get("intent"), dict) and task["intent"].get("zpd"):
                zpd_outcomes.append(res["learning"][-1])
        write_view(sol, cap)
        items = sol.items(("provisional", "established", "stale"))
        rounds.append({
            "round": r + 1, "n_tasks": len(tasks), "task_types": dict(Counter(t["task_type"] for t in tasks)),
            "intent_sources": dict(Counter(i["source"] for i in intents)), "realized_sources": dict(sources),
            "link_share_planned": round(link_share, 3),
            "bound_breaking_eta": [round(t["eta_nonmag"], 3) for t in tasks if t["task_type"] == "bound_breaking"],
            "assumption_intents": [i.get("break") for i in intents if i["source"] == "assumption"],
            "success_learning": round(float(np.mean(res["learning"])), 3) if tasks else None,
            "success_frozen": round(float(np.mean(res["frozen"])), 3) if tasks else None,
            "success_by_type": {k: {arm: [int(x) for x in v[arm]] for arm in v} for k, v in by_type.items()},
            "solver_items": dict(Counter(f"{it.layer}:{it.status}" for it in items)),
            "frontier_searches_per_task": round((counter["frontier_searches"] - searches0) / max(1, len(tasks)), 3),
            "attempts_cumulative": {k: v for k, v in counter.items() if k.startswith("attempt_")},
            "convergence_fraction": round(cap.convergence_fraction(Policy().converge_k), 3),
            "compile_queue": list(sol.index()["compile_queue"]), "seconds": round(time.time() - t0, 1),
            "zpd_intents": len(zpd), "zpd_success": [int(x) for x in zpd_outcomes],
            "generator_items": dict(Counter(f"{it.layer}:{it.status}" for it in gen.items(("provisional", "established", "stale"))))})
        zpd_log.append(zpd_outcomes)
        print(json.dumps(rounds[-1], ensure_ascii=False))
    cal_p.write_text(json.dumps(cal, indent=1, sort_keys=True, default=str))
    # ---------------- prereg section A evaluation ----------------
    late = rounds[3:] if len(rounds) >= 6 else rounds[len(rounds) // 2:]
    w = lambda key: sum(x[key] * x["n_tasks"] for x in late) / max(1, sum(x["n_tasks"] for x in late))  # noqa: E731
    d1 = w("success_learning") - w("success_frozen")
    hist = [h for it in sol.items(("provisional", "established", "stale")) for h in it.provenance.get("history", [])]
    n_est, n_stale = sum(h["to"] == "established" for h in hist), sum(h["to"] == "stale" for h in hist)
    bb = [e for x in rounds for e in x["bound_breaking_eta"]]
    d3 = (any("nonmagnetic" in x["assumption_intents"] for x in rounds[1:]) and all(e > 1 for e in bb) and bool(bb)
          and all(x["link_share_planned"] <= 1 / 3 + 1e-9 for x in rounds))
    n_skills = sum(1 for it in sol.items(("provisional", "established", "stale")) if it.layer == "skills")
    n_eps = len(sol.read_jsonl("episodes/episodes.jsonl"))
    verdicts = {
        "D1_learning_minus_frozen_pp_rounds4to6": {"value": round(100 * d1, 1), "pass": d1 >= 0.10, "falsified": d1 <= 0},
        "D2_transitions": {"established": n_est, "stale": n_stale, "pass": n_est >= 1 and n_stale >= 1},
        "D3_linkage": {"bound_breaking_tasks": len(bb), "pass": d3},
        "D4_skills_per_episode": {"value": round(n_skills / max(1, n_eps), 3), "pass": n_skills <= 0.35 * n_eps},
        "D5_frontier_searches_per_task": {"round1": rounds[0]["frontier_searches_per_task"], "last": rounds[-1]["frontier_searches_per_task"],
                                          "pass": rounds[-1]["frontier_searches_per_task"] < rounds[0]["frontier_searches_per_task"]},
    }
    out = {"prereg_sha256": (ROOT / "docs" / "METRON_V4_PREREG.sha256").read_text().split()[0], "args": vars(a),
           "rounds": rounds, "prereg_A": verdicts}
    (wd / "demo_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (wd / "task_log.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False, default=float) + "\n" for t in task_log))
    print(json.dumps(verdicts, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
