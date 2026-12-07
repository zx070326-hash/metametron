"""Oblique-incidence Rozanov sum rule, TE and TM, PEC-backed planar passive causal stack (solver claim, v4.4 S1).

    |∫_0^∞ ln|r(λ)| dλ|  <=  2π² Σ_i w_i d_i,
        TE:  w_i = μ_s,i cos θ
        TM:  w_i = (μ_s,i − sin²θ / ε_s,i) / cos θ          (sheets contribute nothing)

Derivation (parent L-0001): at fixed angle θ the vacuum wave impedance is z0 = 1/cosθ (TE) or cosθ (TM); a PEC-backed
layer adds, to first order in k0, the series reactance Z_i ≈ −i k0 d_i (z_l kz)_i with z_l kz = μ (TE) or
kz²/ε = μ − sin²θ/ε (TM); resistive sheets enter only at O(k0²). Hence ln(−r) ≈ −2 Σ Z_i / z0 as ω → 0, and the Cauchy
integral of ln(−r(ω))/ω² over the upper half plane gives the sum rule with equality when r has no zeros there.
Hidden assumption made explicit (new term `hf_propagating`): the analytic continuation needs every layer to stay
propagating at high frequency, Re(ε∞ μ∞) > sin²θ. A layer with ε∞ μ∞ < sin²θ (split-ring μ∞ < 1, wire/ENZ ε∞ < 1) is
evanescent on the real axis at high frequency, hence propagating along the imaginary ω axis: tan(kz k0 d) then has
poles in the upper half plane and the rule can fail. At θ = 0 the rule is L-0001 exactly.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np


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
    "name": "oblique_rozanov_te_tm",
    "statement": "oblique θ, PEC-backed: |∫_0^∞ ln|r(λ)| dλ| <= 2π² Σ w_i d_i, TE: w = μ_s cosθ, TM: w = (μ_s − sin²θ/ε_s)/cosθ, "
                 "provided every layer stays propagating at high frequency (Re ε∞μ∞ > sin²θ)",
    "observable": "ln_r_rel",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "pec_backed", "hf_propagating"],
    "new_assumptions": {"hf_propagating": "every layer has Re(eps_inf * mu_inf) > sin^2(theta) at the given incidence angle: "
                                          "no layer turns evanescent at high frequency (eps_inf, mu_inf = limits as f -> infinity)"},
    "setting_space": {"theta_deg": [0.0, 85.0], "pol": ["TE", "TM"], "exit": "pec"},
    "parents": ["L-0001"],
}

_LAM_HF = np.array([1e-9])  # mm: f ~ 3e11 GHz, far above every Debye / Lorentz scale the commons models allow


def _hf(x) -> complex:
    return complex(x(_LAM_HF)[0]) if callable(x) else complex(x)


def assume_hf_propagating(setting, design) -> bool:
    s2 = math.sin(math.radians(float(setting.get("theta_deg", 0.0)))) ** 2
    for l in A.build(design):
        if l["kind"] == "sheet":
            continue
        if not (np.real(_hf(l["eps"]) * _hf(l["mu"])) > s2 + 1e-9):
            return False
    return True


def applies(setting, design):
    return True


def weight(setting, layer):
    st = A.static([layer])[0]
    if st["kind"] == "sheet":
        return 0.0
    th = math.radians(float(setting.get("theta_deg", 0.0)))
    c, s2 = math.cos(th), math.sin(th) ** 2
    if str(setting.get("pol", "TE")) == "TE":
        w = st["mu_s"] * c
    else:
        w = (st["mu_s"] - s2 / st["eps_s"]) / c
    return 2 * math.pi ** 2 * w


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "sheet_g" not in e)
