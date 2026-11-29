"""Deterministic bounded multi-start search for expensive lattice objectives.

The helper searches a box-constrained continuous design space using feasible
coordinate moves from several deterministic starts. It only evaluates the
user-supplied objective and preserves all bounds; rejected or non-finite
candidates are ignored. Use it to refine member areas or other scalar design
variables while the caller retains geometry and constraint policy.
"""
import math


def optimize_bounded(initial, lower, upper, evaluate, budget=64,
                     starts=3, step_fraction=0.25, min_step_fraction=1e-4):
    """Return the best {'x': list, 'score': float, 'calls': int} found.

    ``evaluate(x)`` must return a finite score (higher is better), or None for
    an infeasible candidate. The initial point is always evaluated. Additional
    starts are deterministic midpoint/interior points, and every move is
    clipped to the supplied bounds. Exceptions from the callback propagate.
    """
    x0, lo, hi = (list(map(float, v)) for v in (initial, lower, upper))
    n = len(x0)
    if not n or len(lo) != n or len(hi) != n:
        raise ValueError("initial, lower and upper must have equal nonzero lengths")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError("budget must be a positive integer")
    if not isinstance(starts, int) or isinstance(starts, bool) or starts < 1:
        raise ValueError("starts must be a positive integer")
    if not (0 < min_step_fraction <= step_fraction <= 1):
        raise ValueError("invalid step fractions")
    for a, a0, b in zip(x0, lo, hi):
        if not all(map(math.isfinite, (a, a0, b))) or a0 > b or not a0 <= a <= b:
            raise ValueError("all coordinates must be finite and within bounds")
    calls, cache = 0, {}

    def score(point):
        nonlocal calls
        key = tuple(point)
        if key in cache:
            return cache[key]
        if calls >= budget:
            return -math.inf
        value = evaluate(list(point))
        calls += 1
        try:
            value = float(value) if value is not None else -math.inf
        except (TypeError, ValueError):
            value = -math.inf
        cache[key] = value if math.isfinite(value) else -math.inf
        return cache[key]

    best_x, best_score = x0[:], score(x0)
    starts_list = [x0]
    for s in range(1, starts):
        fraction = s / starts
        starts_list.append([a + fraction * (b - a) for a, b in zip(lo, hi)])
    for start in starts_list:
        if calls >= budget:
            break
        current = start[:]
        current_score = score(current)
        if current_score > best_score:
            best_x, best_score = current[:], current_score
        span = max((b - a for a, b in zip(lo, hi)), default=0.0)
        step = span * step_fraction
        floor = span * min_step_fraction
        while calls < budget and step >= floor and step > 0:
            improved = False
            for i in range(n):
                for direction in (-1.0, 1.0):
                    if calls >= budget:
                        break
                    trial = current[:]
                    trial[i] = min(hi[i], max(lo[i], trial[i] + direction * step))
                    if trial[i] == current[i]:
                        continue
                    value = score(trial)
                    if value > current_score:
                        current, current_score, improved = trial, value, True
                        if value > best_score:
                            best_x, best_score = trial[:], value
            if not improved:
                step *= 0.5
    if not math.isfinite(best_score):
        raise ValueError("no feasible finite candidate was found")
    return {"x": best_x, "score": best_score, "calls": calls}


def self_test():
    result = optimize_bounded([0.1, 0.9], [0.0, 0.0], [1.0, 1.0],
                              lambda x: -((x[0] - 0.7) ** 2 + (x[1] - 0.2) ** 2),
                              budget=40, starts=2)
    assert result["calls"] <= 40 and result["score"] > -0.1
    assert all(0.0 <= v <= 1.0 for v in result["x"])
    one = optimize_bounded([0.5], [0.0], [1.0], lambda x: 1.0, budget=1)
    assert one == {"x": [0.5], "score": 1.0, "calls": 1}
