"""Budgeted local refinement of bounded allocations at fixed weighted volume.

Use areas (not radii) as x and member lengths as weights for lattice sizing.
Pass the true admitted objective through evaluate(x); return None for rejected
candidates. This helper changes allocation only, never geometry/connectivity.
It makes no assumption about the physical objective or score normalization.
"""
import math


def refine_allocation(x, weights, lower, upper, evaluate, budget=20,
                      step_fraction=0.05, min_step_fraction=1e-6):
    """Maximize a callback score using feasible pairwise volume transfers.

    Returns {'x': list, 'score': float, 'calls': int}. Budget counts every
    callback, including the initial point. Callbacks must be deterministic;
    exceptions propagate. None or nonfinite trial scores are rejected. The
    initial point must have a finite admitted score. Bounds and positive
    weights are explicit; fixed volume is preserved to floating precision.
    Stops at the budget or after a full failed sweep at the minimum step.
    A local improvement is possible, not guaranteed.
    """
    x, weights, lower, upper = [list(map(float, v))
                                for v in (x, weights, lower, upper)]
    n = len(x)
    if not n or any(len(v) != n for v in (weights, lower, upper)):
        raise ValueError('Allocation, weights and bounds need equal nonzero lengths')
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError('budget must be a positive integer')
    if not (0 < min_step_fraction <= step_fraction <= 1):
        raise ValueError('Require 0 < min_step_fraction <= step_fraction <= 1')
    for a, w, lo, hi in zip(x, weights, lower, upper):
        if not all(map(math.isfinite, (a, w, lo, hi))) or w <= 0 or not 0 <= lo <= a <= hi:
            raise ValueError('Require finite positive weights and 0 <= lower <= x <= upper')
    volume = math.fsum(a*w for a, w in zip(x, weights))
    if not math.isfinite(volume):
        raise ValueError('Weighted volume must be finite')
    calls, cache = 0, {}

    def score(point):
        nonlocal calls
        key = tuple(point)
        if key not in cache:
            value = evaluate(list(point))
            calls += 1
            value = float(value) if value is not None else -math.inf
            cache[key] = value if math.isfinite(value) else -math.inf
        return cache[key]

    best = score(x)
    if not math.isfinite(best):
        raise ValueError('Initial allocation must have a finite admitted score')
    step = volume * step_fraction
    floor = volume * min_step_fraction
    while calls < budget and step > 0:
        improved = False
        for i in range(n):
            for j in range(n):
                if i == j or calls >= budget:
                    continue
                transfer = min(step, (upper[i]-x[i])*weights[i],
                               (x[j]-lower[j])*weights[j])
                if transfer <= 0:
                    continue
                trial = x.copy()
                trial[i] += transfer / weights[i]
                trial[j] -= transfer / weights[j]
                if not (lower[i] <= trial[i] <= upper[i] and
                        lower[j] <= trial[j] <= upper[j]):
                    continue
                value = score(trial)
                if value > best:
                    x, best, improved = trial, value, True
        if not improved:
            if step <= floor:
                break
            step = max(floor, step * 0.5)
    return {'x': x, 'score': best, 'calls': calls}


def self_test():
    seen = []
    def objective(x):
        seen.append(x)
        assert all(0 <= a <= 1 for a in x)
        assert abs(2*x[0] + x[1] - 1) < 1e-12
        return -(x[0] - 0.375)**2
    result = refine_allocation([0.25, 0.5], [2, 1], [0, 0], [1, 1],
                               objective, budget=12, step_fraction=0.25)
    assert result['score'] == 0 and result['calls'] == len(seen) <= 12
    assert result['x'] == [0.375, 0.25]
    result = refine_allocation([0.5, 0.5], [1, 1], [0, 0], [1, 1],
                               lambda x: x[0], budget=1)
    assert result == {'x': [0.5, 0.5], 'score': 0.5, 'calls': 1}
    result = refine_allocation([0.5, 0.5], [1, 1], [0, 0], [1, 1],
                               lambda x: 1 if x == [0.5, 0.5] else None, budget=5)
    assert result['x'] == [0.5, 0.5] and result['score'] == 1
