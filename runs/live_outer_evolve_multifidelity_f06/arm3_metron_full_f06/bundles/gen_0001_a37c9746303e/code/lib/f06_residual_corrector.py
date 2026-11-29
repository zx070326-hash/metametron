"""Sparse paired-fidelity residual estimates for candidate screening, never admission."""
import math

# Coordinates: p05_active_lw, platen_to_active_p90_ratio; response: high/low.
# These three training pairs are calibration evidence, not independent validation.
_PAIRS = (
    (1.972446, 2.0, 0.013222656861734893 / 0.014374761299969601),
    (1.087067, 0.262738, 0.010487869988786985 / 0.03657248498420222),
    (2.071068, 2.0, 0.010568661671568794 / 0.01145139982459132),
)


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(name + ' must be finite and positive')
    return value


def estimate_high_fidelity(low_primary, descriptors, *, domain='calculix_mirage_f06'):
    """Return a local log-ratio screening estimate or abstain outside support.

    Inputs must be reference-tier norm_critical_stress and descriptors computed
    with the same active-member convention as the paired evidence. Do not apply
    to already corrected or high-fidelity scores. With only three calibration
    pairs, every result still requires an actual high-fidelity evaluation.
    No fault, stability, or admission decision is inferred from a corrected score.
    """
    low = _positive(low_primary, 'low_primary')
    result = {'estimated_high_primary': None, 'correction_factor': None,
              'requires_high_fidelity': True, 'calibration_pairs': len(_PAIRS),
              'reason': 'outside_calibration_support'}
    if domain != 'calculix_mirage_f06':
        result['reason'] = 'unsupported_domain'
        return result
    if any(k not in descriptors for k in
           ('p05_active_lw', 'platen_to_active_p90_ratio')):
        result['reason'] = 'missing_descriptors'
        return result
    x = _positive(descriptors['p05_active_lw'], 'p05_active_lw')
    y = _positive(descriptors['platen_to_active_p90_ratio'],
                  'platen_to_active_p90_ratio')
    distances = [math.hypot(x - a, y - b) for a, b, _ in _PAIRS]
    if not (min(a for a, _, _ in _PAIRS) <= x <= max(a for a, _, _ in _PAIRS)
            and min(b for _, b, _ in _PAIRS) <= y <= max(b for _, b, _ in _PAIRS)
            and min(distances) <= 0.35):
        return result
    nearest = min(range(len(distances)), key=distances.__getitem__)
    if distances[nearest] < 1e-10:
        factor = _PAIRS[nearest][2]
    else:
        weights = [1.0 / (d * d) for d in distances]
        factor = math.exp(sum(w * math.log(p[2]) for w, p in zip(weights, _PAIRS))
                          / sum(weights))
    result.update(estimated_high_primary=low * factor,
                  correction_factor=factor, reason='local_training_estimate')
    return result


def self_test():
    for x, y, factor in _PAIRS:
        r = estimate_high_fidelity(0.02, {'p05_active_lw': x,
                                     'platen_to_active_p90_ratio': y})
        assert math.isclose(r['estimated_high_primary'], 0.02 * factor, rel_tol=1e-12)
        assert r['requires_high_fidelity']
    assert estimate_high_fidelity(0.02, {})['estimated_high_primary'] is None
    assert estimate_high_fidelity(0.02, {'p05_active_lw': 10,
        'platen_to_active_p90_ratio': 2})['estimated_high_primary'] is None
    assert estimate_high_fidelity(0.02, {}, domain='other')['estimated_high_primary'] is None
    for bad in (0, -1, float('nan'), float('inf')):
        try:
            estimate_high_fidelity(bad, {})
        except ValueError:
            pass
        else:
            raise AssertionError('invalid score accepted')
    return True
