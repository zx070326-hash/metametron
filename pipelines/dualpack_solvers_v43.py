"""v4.3 solver side: LawSolver plus three switches (reads ONLY commons public/ and its own pack; tested like v4.2).

With every v4.3 switch at its default, CoverSolver.solve is bit-for-bit LawSolver.solve (tested).

  activation  how a shown "use M" skill acts. "prepend" (v4.2): M goes first and may push a default method out of the
              attempt budget (the 3 hurt pairs of run 5). "append" (v4.3): the default attempts run first, exactly as when
              the skill is hidden (same order, same rng draws), and M is tried as ONE extra attempt, warm-started, only if
              they all failed. Shown can then never do worse than hidden on the same task and rng.
  slice       oblique incidence: a spec may carry incidence_angle_deg / polarization (the agent's oblique family);
              every commons evaluation (self-check, probe, optimizer) is done at that angle and polarization, and the
              coverage partial order is taken within one slice (a witness only covers tasks of its own slice).
  info["law"] the id of the law card a span success re-used (needed to count reuse per witness).

Coverage queries for the v4.3 analysis (no side effects): coverage_margin(spec) = best margin over every active
witness (any family), rescaled; covered(spec) = the span step would answer this task.
"""
from __future__ import annotations

import math

import numpy as np

from pipelines.dualpack_solvers_v42 import ROZANOV_PREMISES, LawSolver


def slice_of(spec: dict) -> tuple[float, str]:
    return float(spec.get("incidence_angle_deg", 0.0) or 0.0), str(spec.get("polarization", "TE") or "TE")


class CoverSolver(LawSolver):
    def __init__(self, commons, store, *, activation: str = "prepend", **kw):
        super().__init__(commons, store, **kw)
        if activation not in ("prepend", "append"):
            raise ValueError(activation)
        self.activation = activation
        self._slice = (0.0, "TE")

    # ---------------- commons physics at the task's slice ----------------
    def _worst_db(self, design: list[dict], spec: dict, n: int) -> float:
        th, pol = slice_of(spec)
        if th == 0.0:
            return super()._worst_db(design, spec, n)
        lams = self.tmm.C_MM_GHZ / np.linspace(spec["f_lo"], spec["f_hi"], n)
        out = self.tmm.reflect(self.tmm.build_stack(design, self.cat), lams, theta_deg=th, pol=pol)
        return float(10 * np.log10(max(float(np.asarray(out["R"]).max()), 1e-12)))

    def _witnesses(self, family: str | None, spec: dict, k: int = 8) -> list[dict]:
        ws = super()._witnesses(family, spec, k=10 ** 6)
        sl = slice_of(spec)
        ws = [c for c in ws if slice_of(c["spec"]) == sl]
        return ws[:k]

    # ---------------- coverage queries ----------------
    def coverage_margin(self, spec: dict, n: int = 40) -> tuple[float, str | None]:
        """Best (worst-dB minus target) over every active witness of this slice, as is and rescaled; <= 0 = covered."""
        best, fam = math.inf, None
        for c in self._witnesses(None, spec, k=24):
            for cand in self.rescaled(c["design"], c["spec"], spec):
                v = self.worst_db(cand, spec, n) - spec["r_db_max"]
                if v < best:
                    best, fam = v, c["family"]
        return best, fam

    def covered(self, spec: dict) -> bool:
        return any(self.self_check(cand, spec) for c in self._witnesses(None, spec, k=24) for cand in self.rescaled(c["design"], c["spec"], spec))

    # ---------------- solve ----------------
    def solve(self, spec: dict, rng, rrng) -> tuple[object, dict]:
        if self.activation == "prepend":
            sub, info = super().solve(spec, rng, rrng)
            if self.last.get("law"):
                info["law"] = self.last["law"]
            return sub, info
        return self._solve_append(spec, rng, rrng)

    def _solve_append(self, spec: dict, rng, rrng) -> tuple[object, dict]:
        self.last = {"via": "habit"}
        coords = self.locate(spec)
        if spec["task_type"] == "mechanism_identification":
            return super(LawSolver, self).solve(spec, rng, rrng)
        if self.span and self.laws is not None:
            for c in self._witnesses(None, spec, k=24):
                for j, cand in enumerate(self.rescaled(c["design"], c["spec"], spec)):
                    if self.self_check(cand, spec):
                        via = "span_exact" if j == 0 and cand == c["design"] else "span_rescaled"
                        self.last = {"via": via, "law": c["id"]}
                        return cand, {"coords": coords, "approach": c["family"], "used": [], "self_check_db": self.worst_db(cand, spec, 101),
                                      "via": via, "law": c["id"]}
        used = []
        if self.store is not None:
            kw = {"admit": self.admit(spec)} if self.probe_db is not None else {}
            if self.ablate_p:
                kw["ablate_p"] = self.ablate_p
            used = self.store.retrieve(coords, k=3, rng=rrng, **kw)
        learned = [u["title"].split()[1] for u in used if u["shown"] and u["title"].startswith("use ")]
        learned = [s for s in learned if s in self.STRATS]
        order = list(self.HABIT)  # the hidden order: a shown skill does not reorder anything
        if self.red_line and coords.get("bound_proximity", 0) > 1:
            order = [s for s in order if not set(ROZANOV_PREMISES) <= set(self.STRATS[s][1])] or order
            self.last["red_line"] = True
        if rng.random() < self.explore:
            j = int(rng.integers(len(order))); order.insert(0, order.pop(j))
        plan = order[: self.attempts]
        extra = next((s for s in learned if s not in plan), None)  # one "use M" at a time (2610.25064)
        best = (None, np.inf, None)
        for s in plan + ([extra] if extra else []):
            xw = None
            if self.warm and s == extra:
                _, wd = self.probe(s, spec)
                xw = self.encode(s, wd, spec["d_allowed"]) if wd is not None else None
            des, v = self._optimize_from(s, spec, rng, xw) if xw is not None else self._optimize(s, spec, rng)
            if v < best[1]:
                best = (des, v, s)
            if v <= spec["r_db_max"]:
                break
        if extra is not None and best[2] == extra:
            self.last["via"] = "skill"
        return best[0], {"coords": coords, "approach": best[2], "used": used, "self_check_db": best[1], "via": self.last["via"]}

    def record(self, spec: dict, design, approach: str | None, passed: bool, task_id: str) -> dict | None:
        """v4.2 write path; the witness card's spec also carries the slice (so coverage stays within one slice)."""
        if self.laws is None or not passed or approach not in self.STRATS or not isinstance(design, list):
            return None
        pub = {k: spec[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}
        th, pol = slice_of(spec)
        if th:
            pub.update(incidence_angle_deg=th, polarization=pol)
        return self.laws.add("witness", {"family": approach, "spec": pub, "design": design,
                                         "worst_db": round(self.worst_db(design, spec), 3), "thickness": sum(e.get("d", 0.0) for e in design)},
                             check=lambda p: self.self_check(p["design"], spec), provenance={"episode": task_id})
