"""Solver side of the v4 dual packs: scripted solvers that read ONLY commons (public/) and their own pack.

Extracted verbatim from pipelines/dualpack_demo.py (v4.1) so the demo, the frozen solver panel and the
back-off experiment share one solver-only file. This file must never import metron.dualpack.gen or
mention the generator pack directory (checked by tests/test_dualpack_v41.py).

Panel (v4.1, frozen "ruler" for evaluating generators): members differ in method habits, attempt budget and
search restarts; each declares what it can do (methods -> assumptions, mechanisms), never how.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod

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

    def __init__(self, commons: Path, store, explore: float = 0.15, attempts: int = 2, restarts: int = 2):
        self.restarts = restarts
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
        for _ in range(self.restarts):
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


PANEL = {  # name -> (habit order, attempts, restarts); "habit2" is exactly the frozen arm of runs 1-3
    "habit2": (None, 2, 2),
    "habit5": (None, 5, 2),
    "magfirst": (["magnetic", "magnetic_sheet", "jaumann2", "salisbury", "dielectric"], 2, 2),
    "restart6": (None, 2, 6),
}


def make_panel(commons: Path, names: tuple[str, ...] = tuple(PANEL)) -> dict[str, "ScriptedSolver"]:
    """Frozen panel: no store (never learns); same explore rate as the frozen arm, so with seeded rngs a member is
    a fixed function of (task, seed). habit2 here is the frozen arm of runs 1-3, bit for bit."""
    out = {}
    for n in names:
        habit, attempts, restarts = PANEL[n]
        s = ScriptedSolver(commons, None, attempts=attempts, restarts=restarts)
        if habit:
            s.HABIT = list(habit)
        s.name = n
        out[n] = s
    return out


def declared_methods(solver: "ScriptedSolver") -> list[dict]:
    """What the solver can do and what it relies on (VIEW-level), in the order it would try them."""
    order = solver.HABIT[: solver.attempts]
    return [{"method": m, "assumptions": solver.STRATS[m][1], "mechanisms": solver.STRATS[m][2]} for m in order]
