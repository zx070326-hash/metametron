"""Coverage (v4.3): the dominance partial order on design tasks and the quantities the coverage law is stated in.
Pure functions, no physics and no pack access: both packs use them (the solver to export a boundary summary, the
generator to place tasks against that summary, the analysis to score predictions).

Order. A task is a point x = (slice, band [f_lo, f_hi], target r, budget d). A verified design D, measured on its own
task at worst |r|^2 = w over [a, b] with thickness t, covers the up-set
    U(D) = {x : same slice, [f_lo, f_hi] within [a, b], r >= w, d >= t}
(exact: a sub-band maximum cannot exceed the band maximum; the budget is an upper limit). Electric-length rescaling
pushes the covered set one ring further but is only a guess under dispersion, so it is decided by re-checking in commons
(the solver's span step). A store of witnesses W covers U(W) = union of U(D); its antichain of non-dominated witnesses
is the basis; a task's coordinate relative to the store is its margin to the boundary of U(W).

Zones for a "use M" skill on a task (prereg A5 L4/L5, A6): inside = the store already covers it (span answers; a skill
cannot change the outcome); band = M's best rescaled witness misses by 0 < margin <= delta while no default method's
witness reaches; far = everything else.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence


def dominates(witness_spec: dict, worst_db: float, thickness: float, spec: dict, tol: float = 1e-9) -> bool:
    """Exact order: does a design measured at `worst_db` (dB) with `thickness` on `witness_spec` meet `spec` without any
    physics evaluation? (same slice, sub-band, looser-or-equal target, budget at least the thickness)."""
    sl = lambda s: (float(s.get("incidence_angle_deg", 0.0) or 0.0), str(s.get("polarization", "TE") or "TE"))  # noqa: E731
    return (sl(witness_spec) == sl(spec) and witness_spec["f_lo"] <= spec["f_lo"] + tol and spec["f_hi"] <= witness_spec["f_hi"] + tol
            and worst_db <= spec["r_db_max"] + tol and thickness <= spec["d_allowed"] * (1 + tol))


def antichain(cards: Sequence[dict]) -> list[dict]:
    """Non-dominated witnesses (the basis): a card is redundant if another card's up-set contains its own task point,
    i.e. the other design already meets this card's task exactly."""
    keep = []
    for i, c in enumerate(cards):
        spec_i = dict(c["spec"], r_db_max=c["worst_db"], d_allowed=c["thickness"])
        if not any(j != i and dominates(o["spec"], o["worst_db"], o["thickness"], spec_i) and
                   (o["thickness"], o["worst_db"]) != (c["thickness"], c["worst_db"]) for j, o in enumerate(cards)):
            keep.append(c)
    return keep


def zone(margin: float, default_margin: float, delta: float, cover_margin: float | None = None) -> str:
    cm = min(margin, default_margin) if cover_margin is None else min(cover_margin, margin, default_margin)
    if cm <= 0:
        return "inside"
    if margin <= delta:
        return "band"
    return "far"


def marginal_cover(newly: Sequence[bool], before: Sequence[bool]) -> float:
    """Marginal coverage volume of one witness on a reference task sample: share of reference tasks it covers that the
    store did not cover before it (a Monte-Carlo estimate of the measure of U(D) minus U(W) under the task distribution)."""
    n = len(before)
    return sum(bool(a) and not bool(b) for a, b in zip(newly, before)) / max(1, n)


def boundary_summary(combos: Iterable[tuple[float, float, float]], eta_grid: Sequence[float],
                     covered: Callable[[tuple[float, float, float], float], bool], patience: int = 6) -> dict[str, float]:
    """Solver-side export: for each public combo (f_lo, band ratio, target dB) the largest eta on the grid at which the
    store covers the task (0.0 = nothing covered). Carries no design, family or thickness: only where the boundary is.
    The grid is scanned from thick (small eta) to thin; `patience` uncovered points in a row end the scan."""
    out = {}
    for c in combos:
        best, miss = 0.0, 0
        for eta in sorted(eta_grid):
            if covered(c, eta):
                best, miss = eta, 0
            else:
                miss += 1
                if best > 0 and miss >= patience:
                    break
        out[f"{c[0]}|{c[1]}|{c[2]}"] = best
    return out


def ring_zone(eta: float, eta_cov: float, eps: float) -> str:
    """Generator-side zone from the summary only: inside (eta <= eta_cov), ring (eta_cov < eta <= eta_cov (1 + eps)), far."""
    if eta_cov > 0 and eta <= eta_cov * (1 + 1e-9):
        return "inside"
    if eta_cov > 0 and eta <= eta_cov * (1 + eps):
        return "ring"
    return "far"


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman rank correlation with average ranks for ties (None if undefined)."""
    def ranks(v: Sequence[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx)); sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return None if sx == 0 or sy == 0 else sxy / (sx * sy)


def auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """P(score of a random positive > score of a random negative), ties count 1/2 (None without both classes).
    For a 0/1 score this is (TPR + TNR) / 2."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    w = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return w / (len(pos) * len(neg))
