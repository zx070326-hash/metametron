"""Physical bounds with explicit assumption sets (acoustic commons).

rigid_backed: for a planar, passive, causal, linear, time-invariant absorber on a rigid wall at normal incidence,
    |∫_0^∞ ln|r(λ)| dλ|  <=  2π² Σ_i κ_s,i d_i
where κ_s is the STATIC relative compressibility of layer i (its f -> 0 value; for a porous layer the isothermal value
γφ, not the adiabatic φ). Series-impedance sheets contribute nothing. Equality when r has no zeros in the upper half
plane. This is the acoustic form of Rozanov's bound (Yang, Ma, Yang & Sheng, Mater. Horiz. 4, 673 (2017), written there
for the reflected energy with an effective bulk modulus); the constant here was re-derived from the low-frequency
expansion r ≈ 1 + 2 i k0 Σ κ_s d and is checked numerically by self_test().
"""
from __future__ import annotations

import math

import numpy as np

BOUNDS = {
    "rigid_backed": {
        "statement": "|∫_0^∞ ln|r(λ)| dλ| ≤ 2π² Σ κ_s,i d_i for a planar absorber on a rigid wall at normal incidence",
        "assumptions": ("linear", "time_invariant", "passive", "causal", "planar_layered", "rigid_backed", "normal_incidence"),
        "ref": "Yang, Ma, Yang & Sheng, Mater. Horiz. 4, 673 (2017); constant re-derived here",
    },
}


def required_integral(r_db_max: float, lam_lo: float, lam_hi: float) -> float:
    return abs(r_db_max * math.log(10.0) / 20.0) * (lam_hi - lam_lo)


def min_kappa_thickness(r_db_max: float, lam_lo: float, lam_hi: float) -> float:
    return required_integral(r_db_max, lam_lo, lam_hi) / (2.0 * math.pi ** 2)


def self_test(seed: int = 0) -> dict[str, bool]:
    import importlib.util, pathlib
    here = pathlib.Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("_ca", here / "court_adapter.py")
    ca = importlib.util.module_from_spec(spec); spec.loader.exec_module(ca)  # type: ignore[union-attr]
    rng = np.random.default_rng(seed)
    worst = 0.0
    for s, d in ca.sample(rng, {"theta_deg": 0.0, "exit": "rigid"}, 40):
        rhs = 2 * math.pi ** 2 * sum(ca.static([e])[0]["kappa_s"] * e["d"] for e in d if "mpp_r" not in e)
        worst = max(worst, ca.observable("ln_r_rel", s, d) / rhs)
    return {"rigid_backed_holds_random_passive": bool(worst <= 1.003)}


if __name__ == "__main__":
    print(self_test())
