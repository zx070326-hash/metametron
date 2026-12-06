"""v4.2 solver side: the frozen ScriptedSolver plus a law layer (reads ONLY commons public/ and its own pack).

Nothing here may import the generator package or mention the generator pack directory (checked by tests). Every switch
defaults to off, and with all switches off LawSolver.solve is bit-for-bit ScriptedSolver.solve (same rng draws; tested).

Switches (prereg A5):
  span       before optimizing, re-check in commons every witness design in the law book on this spec, as is and rescaled
             (exact dominance: a design that met a wider band / tighter target within thickness t meets this task if
             d_allowed >= t); submit the first that passes the solver's own commons self-check.
  probe_db   executable precondition of a "use M" skill: admitted only if some witness of family M, rescaled to this
             spec, lands within probe_db dB of the target (a few TMM evaluations, no optimization). None = off (cells only).
  warm       a shown "use M" skill starts M's first restart from that rescaled witness (the skill carries a design, not prose).
  red_line   deductive card: Rozanov + {nonmagnetic, normal_incidence, planar_layered, pec_backed} => eta_nonmag > 1 is
             impossible; a method that declares all four is pruned there, with zero episodes.
  necessity  necessity half of the precondition (a skill must be able to change the outcome): "use M" is refused when M
             is one of the solver's default attempts (a reorder of what it tries anyway), when a rescaled witness of M
             already meets the target (inside the span: the span step answers it), and when a rescaled witness of a default
             method does (the default already reaches). Together with probe_db: skills live on the band just outside the span.
  ablate_p   "remove it": established items are hidden with this probability at retrieval.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from metron.dualpack.laws import LawBook
from pipelines.dualpack_solvers import ScriptedSolver, template_distiller

ROZANOV_PREMISES = ["nonmagnetic", "normal_incidence", "planar_layered", "pec_backed"]


class LawSolver(ScriptedSolver):
    def __init__(self, commons: Path, store, *, laws: LawBook | None = None, span: bool = False, probe_db: float | None = None,
                 warm: bool = False, red_line: bool = False, ablate_p: float = 0.0, necessity: bool = False, **kw):
        super().__init__(commons, store, **kw)
        self.laws, self.span, self.probe_db, self.warm, self.red_line, self.ablate_p = laws, span, probe_db, warm, red_line, ablate_p
        self.necessity = necessity
        if red_line and laws is not None and not laws.active("red_line", bound="rozanov"):
            laws.add("red_line", {"bound": "rozanov", "premises": ROZANOV_PREMISES, "region": "eta_nonmag > 1",
                                  "statement": "every design whose layers are all nonmagnetic, PEC-backed, planar, at normal incidence "
                                               "needs thickness >= d_nm (commons bounds.rozanov_min_thickness_nonmagnetic)"},
                     provenance={"source": "commons bounds.py (deduction, no episode)"})
        self.last: dict = {}

    # ---------------- commons physics (the solver's own checks) ----------------
    def worst_db(self, design: list[dict], spec: dict, n: int = 201) -> float:
        return self._worst_db(design, spec, n)

    def self_check(self, design: list[dict], spec: dict) -> bool:
        try:
            return sum(e.get("d", 0.0) for e in design) <= spec["d_allowed"] * (1 + 1e-9) and self.worst_db(design, spec) <= spec["r_db_max"]
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def rescaled(design: list[dict], wspec: dict, spec: dict) -> list[list[dict]]:
        t = sum(e.get("d", 0.0) for e in design)
        if t <= 0:
            return []
        out, d = [], spec["d_allowed"]
        scales = ([1.0] if t <= d * (1 + 1e-9) else []) + [d / t, min(wspec["f_lo"] / spec["f_lo"], d / t)]
        for s in dict.fromkeys(round(x, 9) for x in scales):
            out.append([dict(e, d=e["d"] * s) if "d" in e else dict(e) for e in design])
        return out

    def _witnesses(self, family: str | None, spec: dict, k: int = 8) -> list[dict]:
        if self.laws is None:
            return []
        ws = self.laws.active("witness") if family is None else self.laws.active("witness", family=family)
        key = lambda c: abs(math.log(c["spec"]["f_lo"] / spec["f_lo"])) + abs(math.log(c["spec"]["f_hi"] / spec["f_hi"]))  # noqa: E731
        return sorted(ws, key=key)[:k]

    def probe(self, family: str, spec: dict) -> tuple[float, list[dict] | None]:
        """Best margin (dB above target, <= 0 means already passing) over rescaled witnesses of `family`."""
        best, best_d = math.inf, None
        for c in self._witnesses(family, spec):
            for cand in self.rescaled(c["design"], c["spec"], spec):
                v = self.worst_db(cand, spec, 40) - spec["r_db_max"]
                if v < best:
                    best, best_d = v, cand
        return best, best_d

    def default_margin(self, spec: dict) -> float:
        """Contrastive side of the precondition: how close the solver's DEFAULT methods (what it tries without any skill)
        come, judged by their own rescaled witnesses. A skill can only matter where the default does not already reach."""
        return min([self.probe(m, spec)[0] for m in self.HABIT[: self.attempts]] or [math.inf])

    def defaults(self) -> list[str]:
        return list(self.HABIT[: self.attempts])

    def admit(self, spec: dict):
        def ok(item) -> bool:
            fam = item.applicability.get("family")
            if fam is None:
                return True
            if self.necessity and fam in self.defaults():
                return False
            m = self.probe(fam, spec)[0]
            if m > self.probe_db:  # type: ignore[operator]
                return False
            return not self.necessity or (m > 0 and self.default_margin(spec) > 0)
        return ok

    # ---------------- warm start ----------------
    def encode(self, s: str, design: list[dict], d_allowed: float) -> np.ndarray | None:
        tmpl = self.STRATS[s][0]
        if len(tmpl) != len(design) or any(("sheet" in t) != ("sheet_g" in e) or ("m" in t and e.get("material") != t["m"]) for t, e in zip(tmpl, design)):
            return None
        ds = np.array([e["d"] for e in design if "d" in e], float)
        tot = ds.sum()
        frac = float(np.clip(tot / d_allowed, 0.02, 0.98))
        gs = [math.log(e["sheet_g"]) for e in design if "sheet_g" in e]
        return np.array([math.log(frac / (1 - frac)), *np.log(np.clip(ds / tot, 1e-6, None)), *gs], float)

    def _optimize_from(self, s: str, spec: dict, rng, x_warm: np.ndarray | None) -> tuple[list[dict], float]:
        dim = 1 + sum("m" in t for t in self.STRATS[s][0]) + sum("sheet" in t for t in self.STRATS[s][0])
        best, bv = None, np.inf
        for r in range(self.restarts):
            x0 = rng.normal(0, 1.2, dim); x0[0] = rng.uniform(-1, 3)  # always drawn, so the rng stream matches the cold path
            if r == 0 and x_warm is not None and len(x_warm) == dim:
                x0 = x_warm
            res = minimize(lambda x: self._worst_db(self._decode(s, x, spec["d_allowed"]), spec, 40), x0, method="Nelder-Mead", options={"maxiter": 300})
            if res.fun < bv:
                best, bv = res.x, res.fun
        des = self._decode(s, best, spec["d_allowed"])
        return des, self._worst_db(des, spec, 101)

    # ---------------- solve ----------------
    def solve(self, spec: dict, rng, rrng) -> tuple[object, dict]:
        self.last = {"via": "habit"}
        coords = self.locate(spec)
        if spec["task_type"] == "mechanism_identification":
            return super().solve(spec, rng, rrng)
        if self.span and self.laws is not None:
            for c in self._witnesses(None, spec, k=24):
                for j, cand in enumerate(self.rescaled(c["design"], c["spec"], spec)):
                    if self.self_check(cand, spec):
                        self.last = {"via": "span_exact" if j == 0 and cand == c["design"] else "span_rescaled", "law": c["id"]}
                        return cand, {"coords": coords, "approach": c["family"], "used": [], "self_check_db": self.worst_db(cand, spec, 101), "via": self.last["via"]}
        used = []
        if self.store is not None:
            kw = {"admit": self.admit(spec)} if self.probe_db is not None else {}
            if self.ablate_p:
                kw["ablate_p"] = self.ablate_p
            used = self.store.retrieve(coords, k=3, rng=rrng, **kw)
        learned = [u["title"].split()[1] for u in used if u["shown"] and u["title"].startswith("use ")]
        order = [s for s in learned if s in self.STRATS] + [s for s in self.HABIT if s not in learned]
        if self.red_line and coords.get("bound_proximity", 0) > 1:
            order = [s for s in order if not set(ROZANOV_PREMISES) <= set(self.STRATS[s][1])] or order
            self.last["red_line"] = True
        if rng.random() < self.explore:
            j = int(rng.integers(len(order))); order.insert(0, order.pop(j))
        best = (None, np.inf, None)
        for s in order[: self.attempts]:
            xw = None
            if self.warm and s in learned:
                _, wd = self.probe(s, spec)
                xw = self.encode(s, wd, spec["d_allowed"]) if wd is not None else None
            des, v = self._optimize_from(s, spec, rng, xw) if xw is not None else self._optimize(s, spec, rng)
            if v < best[1]:
                best = (des, v, s)
            if v <= spec["r_db_max"]:
                break
        if best[2] in learned:
            self.last["via"] = "skill"
        return best[0], {"coords": coords, "approach": best[2], "used": used, "self_check_db": best[1], "via": self.last["via"]}

    def record(self, spec: dict, design, approach: str | None, passed: bool, task_id: str) -> None:
        """Law write path: a verified success becomes a witness card (re-checked in commons before writing)."""
        if self.laws is None or not passed or approach not in self.STRATS or not isinstance(design, list):
            return
        pub = {k: spec[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}
        self.laws.add("witness", {"family": approach, "spec": pub, "design": design,
                                  "worst_db": round(self.worst_db(design, spec), 3), "thickness": sum(e.get("d", 0.0) for e in design)},
                      check=lambda p: self.self_check(p["design"], spec), provenance={"episode": task_id})


def law_distiller(ep: dict, defaults: tuple[str, ...] = ()) -> dict | None:
    """v4.2 distiller: a surprising success with method M becomes the claim 'use M' whose domain is decided per task by
    the probe (filed at the coarse scope family|task_type via episode['item_coords']); failures become lessons as before.
    Write-time no-op check: a success with one of the solver's default attempts writes no skill (the solver tries M
    anyway; the success survives as a witness card in the law book)."""
    s, tt = ep.get("approach"), ep["coords"].get("task_type")
    strat = ScriptedSolver.STRATS.get(s) if s else None
    if not strat:  # mechanism identification etc.: exactly the A1-A4 template, so arms differ only where the law layer acts
        return template_distiller(ep)
    app = {"assumptions": strat[1], "mechanisms": strat[2], "family": s}
    if ep["success"] and s in defaults:
        return None
    if ep["success"]:
        body = (f"# use {s} for {tt}\n\nWhen: the probe admits it (a witness of `{s}` from the law book, rescaled to the task, "
                f"lands within the probe margin of the target).\nDo: try `{s}` first, warm-started from that witness.\n"
                f"Evidence: episode {ep['task_id']} (provisional until matched evaluation).\nRelies on: {', '.join(strat[1])}.\n")
        return {"layer": "skills", "title": f"use {s} for {tt}", "body": body, "applicability": app, "distiller": "law_v42"}
    body = f"# lesson\n\n`{s}` failed ({ep.get('failure_mode')}) on {ep['task_id']} in cell `{ep['cell_hint']}`.\n"
    return {"layer": "knowledge", "kind": "lesson", "title": f"lesson {s} failed {ep.get('failure_mode')} {tt}", "body": body,
            "applicability": app, "distiller": "law_v42"}
