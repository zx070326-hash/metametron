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
import math
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metron.dualpack import CapabilityMap, Policy, ingest_episode, solver_store, write_view  # noqa: E402
from metron.dualpack.gen import LinkPolicy, generator_store, plan_next, read_solver_view  # noqa: E402


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


# ============================ solver side (commons + solver pack only) ============================
class ScriptedSolver:
    STRATS = {  # the solver's own built-in method table (not imported from the generator)
        "dielectric": ([{"m": "fr4_like"}, {"m": "lossy_dielectric_A"}], ["nonmagnetic", "normal_incidence", "planar_layered", "pec_backed"], ["debye_relaxation"]),
        "salisbury": ([{"sheet": 1}, {"m": "foam"}], ["nonmagnetic", "normal_incidence", "planar_layered", "pec_backed"], ["salisbury_screen"]),
        "jaumann2": ([{"sheet": 1}, {"m": "foam"}, {"sheet": 1}, {"m": "foam"}], ["nonmagnetic", "normal_incidence", "planar_layered", "pec_backed"], ["jaumann_multisheet"]),
        "magnetic": ([{"m": "lossy_dielectric_A"}, {"m": "ferrite_A"}], ["normal_incidence", "planar_layered", "pec_backed"], ["magnetic_absorption"]),
        "magnetic_sheet": ([{"sheet": 1}, {"m": "foam"}, {"m": "ferrite_A"}], ["normal_incidence", "planar_layered", "pec_backed"], ["magnetic_absorption", "salisbury_screen"]),
    }
    HABIT = ["dielectric", "salisbury", "jaumann2", "magnetic", "magnetic_sheet"]  # nonmagnetic-first
    MECH = {"sheet": "jaumann_multisheet", "ferrite_A": "magnetic_absorption", "ferrite_B": "magnetic_absorption",
            "lossy_dielectric_A": "debye_relaxation", "fr4_like": "debye_relaxation", "foam": "quarter_wave"}

    def __init__(self, commons: Path, store, explore: float = 0.15, attempts: int = 2):
        self.tmm = _load(commons / "scripts" / "tmm_whitebox.py", "_s_tmm")
        self.bounds = _load(commons / "scripts" / "bounds.py", "_s_bounds")
        self.cat = self.tmm.load_catalog()
        self.store, self.explore, self.attempts = store, explore, attempts

    def locate(self, spec: dict) -> dict:
        if spec["task_type"] == "mechanism_identification":
            return {"physics_family": "wave_em_planar", "task_type": "mechanism_identification", "info_regime": "whitebox",
                    "band_ratio": spec["f_hi"] / spec["f_lo"]}
        lam_lo, lam_hi = self.tmm.C_MM_GHZ / spec["f_hi"], self.tmm.C_MM_GHZ / spec["f_lo"]
        eta = self.bounds.rozanov_min_thickness_nonmagnetic(spec["r_db_max"], lam_lo, lam_hi) / spec["d_allowed"]
        return {"physics_family": "wave_em_planar", "task_type": "bound_breaking" if eta > 1 else "near_bound_design",
                "bound_proximity": round(eta, 4), "band_ratio": round(spec["f_hi"] / spec["f_lo"], 4),
                "thickness_over_lambda": round(spec["d_allowed"] / lam_hi, 5), "info_regime": "whitebox"}

    def _decode(self, s: str, x: np.ndarray, d: float) -> list[dict]:
        tmpl = self.STRATS[s][0]; nd = sum("m" in t for t in tmpl)
        total = d / (1 + math.exp(-x[0])); w = np.exp(x[1:1 + nd] - x[1:1 + nd].max()); w /= w.sum()
        gs = iter(np.clip(np.exp(np.clip(x[1 + nd:], -20, 20)), self.cat["sheet"]["g_min"], self.cat["sheet"]["g_max"])); ws = iter(w)
        return [{"sheet_g": float(next(gs))} if "sheet" in t else {"material": t["m"], "d": float(total * next(ws))} for t in tmpl]

    def _worst_db(self, design: list[dict], spec: dict, n: int) -> float:
        lams = self.tmm.C_MM_GHZ / np.linspace(spec["f_lo"], spec["f_hi"], n)
        return float(10 * np.log10(max(float(self.tmm.reflect(self.tmm.build_stack(design, self.cat), lams)["R"].max()), 1e-12)))

    def _optimize(self, s: str, spec: dict, rng) -> tuple[list[dict], float]:
        dim = 1 + sum("m" in t for t in self.STRATS[s][0]) + sum("sheet" in t for t in self.STRATS[s][0])
        best, bv = None, np.inf
        for _ in range(2):
            x0 = rng.normal(0, 1.2, dim); x0[0] = rng.uniform(-1, 3)
            res = minimize(lambda x: self._worst_db(self._decode(s, x, spec["d_allowed"]), spec, 40), x0, method="Nelder-Mead", options={"maxiter": 300})
            if res.fun < bv:
                best, bv = res.x, res.fun
        des = self._decode(s, best, spec["d_allowed"])
        return des, self._worst_db(des, spec, 101)

    def solve(self, spec: dict, rng, rrng) -> tuple[object, dict]:
        coords = self.locate(spec)
        used = self.store.retrieve(coords, k=3, rng=rrng) if self.store is not None else []
        learned = [u["title"].split()[1] for u in used if u["shown"] and u["title"].startswith("use ")]
        if spec["task_type"] == "mechanism_identification":
            method = "ablation" if ("ablation" in learned or rng.random() < self.explore) else "guess_thickest"
            return self._mech_answer(spec, method), {"coords": coords, "approach": method, "used": used}
        order = [s for s in learned if s in self.STRATS] + [s for s in self.HABIT if s not in learned]
        if rng.random() < self.explore:
            j = int(rng.integers(len(order))); order.insert(0, order.pop(j))
        best = (None, np.inf, None)
        for s in order[: self.attempts]:
            des, v = self._optimize(s, spec, rng)
            if v < best[1]:
                best = (des, v, s)
            if v <= spec["r_db_max"]:
                break
        return best[0], {"coords": coords, "approach": best[2], "used": used, "self_check_db": best[1]}

    def _mech_answer(self, spec: dict, method: str) -> dict:
        d = spec["design"]
        kind = lambda e: "sheet" if "sheet_g" in e else e["material"]  # noqa: E731
        if method == "guess_thickest":
            i = int(np.argmax([e.get("d", 0.0) for e in d]))
        else:  # counterfactual ablation with commons physics
            lams = self.tmm.C_MM_GHZ / np.linspace(spec["f_lo"], spec["f_hi"], 101)
            absorb = lambda dd: float(np.mean(self.tmm.reflect(self.tmm.build_stack(dd, self.cat), lams)["A"]))  # noqa: E731
            a0, drops = absorb(d), []
            for j in range(len(d)):
                dd = [dict(e) for e in d]
                if "sheet_g" in dd[j]:
                    dd.pop(j)
                else:
                    dd[j]["material"] = "foam" if dd[j]["material"] != "foam" else "fr4_like"
                drops.append(a0 - absorb(dd))
            i = int(np.argmax(drops))
        return {"element": i, "mechanism": self.MECH.get(kind(d[i]), "quarter_wave")}


def template_distiller(ep: dict) -> dict | None:
    """No-LLM stand-in for the distiller prompt: a surprising success becomes a narrow provisional skill,
    a surprising failure becomes a lesson note."""
    s, tt = ep.get("approach"), ep["coords"].get("task_type")
    if not s:
        return None
    strat = ScriptedSolver.STRATS.get(s)
    app = {"assumptions": strat[1], "mechanisms": strat[2]} if strat else {"assumptions": [], "mechanisms": []}
    if ep["success"]:
        body = (f"# use {s} for {tt}\n\nWhen: tasks located in cell `{ep['cell_hint']}` (and neighbours).\n"
                f"Do: try strategy `{s}` first.\nEvidence: episode {ep['task_id']} (provisional until matched evaluation).\n"
                f"Relies on: {', '.join(app['assumptions'])}.\n")
        return {"layer": "skills", "title": f"use {s} for {tt}", "body": body, "applicability": app, "distiller": "template_no_llm"}
    body = f"# lesson\n\n`{s}` failed ({ep.get('failure_mode')}) on {ep['task_id']} in cell `{ep['cell_hint']}`.\n"
    return {"layer": "knowledge", "kind": "lesson", "title": f"lesson {s} failed {ep.get('failure_mode')} {tt}", "body": body,
            "applicability": app, "distiller": "template_no_llm"}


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
    print(json.dumps(verdicts, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
