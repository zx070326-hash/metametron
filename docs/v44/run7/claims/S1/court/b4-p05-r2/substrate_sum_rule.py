"""Substrate sum rule: Rozanov's integral for a stack on a semi-infinite (eps_e, mu_e) half-space instead of a conductor.

Normal incidence, planar passive causal stack of (eps, mu) layers (no resistive sheets) on a half-space with static
wave admittance y_s = sqrt(eps_e / mu_e) != 1 (bare reflection r_bare = (1 - y_s) / (1 + y_s)):

    ∫_0^∞ ln(|r_bare| / |r(λ)|) dλ  <=  2π² Σ_i (y_s² μ_s,i − ε_s,i) d_i / (y_s² − 1)

with equality when r has no zeros in the upper half ω-plane.

Derivation (parent L-0001, same contour argument). A thin layer over a load of impedance Z (impedance recursion with
tan δ ≈ n k0 d) gives Z -> Z − i k0 d (μ − ε Z²); summed over the stack at long wavelength, Z ≈ Z_s − i k0 Σ(μ_i − ε_i Z_s²) d_i
with Z_s = 1 / y_s. Since d ln r / dZ = 2 / (Z² − 1):  ln r(λ) = ln r_bare + i k0 A + O(k0²),
A = 2 Σ (y_s² μ_s,i − ε_s,i) d_i / (y_s² − 1).  g(ω) = ln(r / r_bare) is analytic in the upper half plane once its zeros are
divided out by a Blaschke product (|B| = 1 on the real axis), each zero lowering A by 2c Im ω_n / |ω_n|² > 0; g / ω² vanishes
on the large arc, and the indentation at ω = 0 gives ∫_0^∞ ln|r / r_bare| dλ = −π² A_eff >= −π² A.
Limits: y_s -> ∞ (PEC) gives L-0001 (2π² Σ μ_s d); y_s -> 0 (magnetic wall) gives 2π² Σ ε_s d.
A layer with ε_s > y_s² μ_s has a negative weight: a stack of such layers must on average raise the reflection.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path


def _adapter():
    for p in Path(__file__).resolve().parents:
        f = p / "public" / "scripts" / "court_adapter.py"
        if f.is_file():
            spec = importlib.util.spec_from_file_location("_claim_adapter", f)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)  # type: ignore[union-attr]
            return m
    raise FileNotFoundError("public/scripts/court_adapter.py")


A = _adapter()

CLAIM = {
    "kind": "sum_rule",
    "name": "substrate_sum_rule",
    "statement": "normal incidence, stack on a half-space (eps_e, mu_e), y_s^2 = eps_e/mu_e != 1, no sheets: "
                 "∫_0^∞ ln(|r_bare|/|r(λ)|) dλ <= 2π² Σ_i (y_s² μ_s,i − ε_s,i) d_i / (y_s² − 1); equality without upper-half-plane zeros of r",
    "observable": "ln_r_rel",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "normal_incidence"],
    "new_assumptions": {},
    "setting_space": {"theta_deg": 0.0, "pol": ["TE", "TM"], "exit": {"eps": [2.0, 30.0], "mu": 1.0}},
    "parents": ["L-0001"],
}


def _ys2(setting) -> float | None:
    ex = setting.get("exit", "pec")
    if ex == "vacuum":
        return 1.0
    if not isinstance(ex, dict):
        return None
    eps_e, mu_e = float(ex.get("eps", 1.0)), float(ex.get("mu", 1.0))
    if not (eps_e > 0 and mu_e > 0):
        return None
    return eps_e / mu_e


def applies(setting, design) -> bool:
    ys2 = _ys2(setting)
    if ys2 is None or abs(ys2 - 1.0) < 0.2:          # needs a dielectric (or magnetic) half-space that reflects at DC
        return False
    if abs(float(setting.get("theta_deg", 0.0))) > 1e-12:
        return False
    return all("sheet_g" not in e for e in design)    # a sheet changes the DC reflection (ln_r_rel would not exist)


def weight(setting, layer) -> float:
    ys2 = _ys2(setting)
    st = A.static([layer])[0]
    if st["kind"] == "sheet" or ys2 is None:
        return 0.0
    return 2.0 * math.pi ** 2 * (ys2 * st["mu_s"] - st["eps_s"]) / (ys2 - 1.0)


def rhs(setting, design) -> float:
    return sum(weight(setting, e) * float(e["d"]) for e in design if "sheet_g" not in e)
