"""Physical bounds with explicit assumption sets (commons: readable by generator AND solver).

Every bound is a pure function plus an ASSUMPTIONS tuple. A design that beats a bound
without violating one of its assumptions is a verifier/physics bug, never a success.
Assumption names come from `assets/ontology.json` -> axes.assumption.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

BOUNDS: dict[str, dict] = {
    "rozanov": {
        "statement": "|∫_0^∞ ln|r(λ)| dλ| ≤ 2π² Σ_i μ_s,i d_i for a planar absorber backed by a perfect conductor",
        "assumptions": ("linear", "time_invariant", "passive", "causal", "planar_layered", "pec_backed", "normal_incidence"),
        "specialization": {"nonmagnetic": "μ_s,i = 1 for every layer, so d ≥ |∫ ln|r| dλ| / (2π²)"},
        "ref": "K. N. Rozanov, IEEE Trans. Antennas Propag. 48, 1230 (2000)",
    },
    "kirchhoff": {
        "statement": "spectral directional emissivity equals absorptivity, and both are ≤ 1",
        "assumptions": ("linear", "reciprocal", "thermal_equilibrium"),
        "ref": "Kirchhoff's law of thermal radiation",
    },
    "yablonovitch": {
        "statement": "light-trapping path-length enhancement ≤ 4 n²",
        "assumptions": ("geometric_optics", "ergodic_light_trapping", "isotropic", "weak_absorption", "time_invariant"),
        "ref": "E. Yablonovitch, J. Opt. Soc. Am. 72, 899 (1982)",
    },
}


def rozanov_integral_from_target(r_db_max: float, lam_lo: float, lam_hi: float) -> float:
    """Minimum |∫ ln|r| dλ| implied by |r| ≤ r_db_max (dB, negative) on [lam_lo, lam_hi]."""
    if r_db_max >= 0 or lam_hi <= lam_lo:
        raise ValueError("need r_db_max < 0 dB and lam_hi > lam_lo")
    return abs(r_db_max * math.log(10.0) / 20.0) * (lam_hi - lam_lo)


def rozanov_min_mu_thickness(r_db_max: float, lam_lo: float, lam_hi: float) -> float:
    """Lower bound on Σ μ_s,i d_i needed for the target (general, magnetic allowed)."""
    return rozanov_integral_from_target(r_db_max, lam_lo, lam_hi) / (2.0 * math.pi**2)


def rozanov_min_thickness_nonmagnetic(r_db_max: float, lam_lo: float, lam_hi: float) -> float:
    """Lower bound on total thickness when every layer is nonmagnetic (μ_s = 1)."""
    return rozanov_min_mu_thickness(r_db_max, lam_lo, lam_hi)


def rozanov_bound_proximity(r_db_max: float, lam_lo: float, lam_hi: float, d_allowed: float, mu_s_max: float = 1.0) -> float:
    """η = (required Σμ_s d) / (largest Σμ_s d available). η > 1: impossible under the assumptions."""
    return rozanov_min_mu_thickness(r_db_max, lam_lo, lam_hi) / (mu_s_max * d_allowed)


def rozanov_integral_numeric(r_of_lam, d_scale: float, n: int = 6000) -> float:
    """|∫_0^∞ ln|r(λ)| dλ| on a log grid spanning 1e-3..1e5 × d_scale (for invariant checks)."""
    lam = np.logspace(math.log10(1e-3 * d_scale), math.log10(1e5 * d_scale), n)
    lnr = np.log(np.clip(np.abs(r_of_lam(lam)), 1e-300, None))
    return float(abs(np.trapezoid(lnr, lam)))


def kirchhoff_ok(absorptivity: Sequence[float], emissivity: Sequence[float], tol: float = 1e-6) -> bool:
    a, e = np.asarray(absorptivity, float), np.asarray(emissivity, float)
    return bool(np.all(a <= 1 + tol) and np.all(e <= 1 + tol) and np.allclose(a, e, atol=max(tol, 1e-3)))


def yablonovitch_limit(n: float) -> float:
    return 4.0 * n * n


def self_test(seed: int = 0) -> dict[str, bool]:
    """Random passive causal PEC-backed stacks must satisfy the general Rozanov bound."""
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("_tmm", pathlib.Path(__file__).with_name("tmm_whitebox.py"))
    tmm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tmm)  # type: ignore[union-attr]
    rng = np.random.default_rng(seed)
    ok = True; worst = 0.0
    for _ in range(12):
        stack = []
        for _ in range(rng.integers(1, 4)):
            if rng.random() < 0.3:
                stack.append({"kind": "sheet", "g": float(rng.uniform(0.2, 3.0))})
            stack.append({"d": float(rng.uniform(0.5, 4.0)),
                          "eps": tmm.debye(float(rng.uniform(1, 4)), float(rng.uniform(4, 20)), float(rng.uniform(1, 30))),
                          "mu": tmm.lorentz(1.0, float(rng.uniform(1, 4)), float(rng.uniform(0.5, 10)), float(rng.uniform(0.5, 10)))})
        lhs = rozanov_integral_numeric(lambda lam: tmm.reflect(stack, lam)["r"], d_scale=1.0)
        rhs = 2 * math.pi**2 * tmm.stack_mu_static_thickness(stack)
        worst = max(worst, lhs / rhs); ok &= lhs <= rhs * (1 + 1e-3)
    return {"rozanov_holds_random_passive": bool(ok), "worst_ratio_below_1": bool(worst <= 1.001)}


if __name__ == "__main__":
    print(self_test())
