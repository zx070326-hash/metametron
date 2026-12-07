"""Oblique-incidence Rozanov sum rule (TE and TM), PEC-backed planar passive causal stack.

    TE:  ∫_0^∞ ln(1/|r(λ)|) dλ  <=  2π² cosθ        Σ_i μ_s,i d_i
    TM:  ∫_0^∞ ln(1/|r(λ)|) dλ  <=  (2π² / cosθ)    Σ_i (μ_s,i − sin²θ / ε_s,i) d_i
(sheets contribute nothing; ε_s, μ_s static values). At θ = 0 both reduce to L-0001.

Derivation (from L-0001's contour argument, fixed angle θ): for a PEC-backed stack the long-wavelength input
impedance is a series of inductances, Z_in ≈ −i Σ δ_i / y_i with δ_i = kz_i k0 d_i and y_i the layer admittance
(TE kz/μ, TM ε/kz), i.e.
  TE: Z_in ≈ −i k0 Σ μ_i d_i,         vacuum admittance Y0 = cosθ
  TM: Z_in ≈ −i k0 Σ (μ_i − s²/ε_i) d_i, vacuum admittance Y0 = 1/cosθ
so ln(−r) ≈ 2 i Y0 k0 L = i 4π Y0 L / λ, and the same contour integral as at normal incidence gives
|∫ ln|r| dλ| <= (π/2)·4π·Y0·L, with equality when r has no zeros in the upper half plane.

Hidden assumption made explicit (new term `trace_subluminal_front`): the contour argument at fixed angle needs r(ω)
analytic in the upper half ω-plane with k_x = ω sinθ / c, i.e. causality in the retarded time t − x sinθ / c. That
holds when no layer's high-frequency front is faster than the trace velocity c / sinθ along the interface:
Re(ε_∞ μ_∞) >= sin²θ for every layer (no layer turns evanescent at high frequency). Layers with ε_∞ < 1 (ENZ /
wire-medium Lorentz) or μ_∞ < 1 (split-ring Lorentz) violate it at large enough θ; they are excluded. At θ = 0 the
term is always true, so the claim contains L-0001 unchanged.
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
    "name": "rozanov_oblique",
    "statement": ("PEC-backed, fixed incidence angle θ: TE |∫_0^∞ ln|r| dλ| <= 2π² cosθ Σ μ_s,i d_i ; "
                  "TM |∫_0^∞ ln|r| dλ| <= (2π²/cosθ) Σ (μ_s,i − sin²θ/ε_s,i) d_i ; sheets contribute 0; "
                  "valid when every layer has Re(ε_∞ μ_∞) >= sin²θ (front not faster than the trace velocity)"),
    "observable": "ln_r_rel",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "pec_backed", "trace_subluminal_front"],
    "new_assumptions": {
        "trace_subluminal_front": ("every layer satisfies Re(ε(ω→∞) μ(ω→∞)) >= sin²θ: no layer is evanescent at high "
                                   "frequency, i.e. its high-frequency front velocity c/n_∞ does not exceed the trace "
                                   "velocity c/sinθ, so r at fixed θ is causal in the retarded time t − x sinθ/c"),
    },
    "setting_space": {"theta_deg": [0.0, 85.0], "pol": ["TE", "TM"], "exit": "pec"},
    "parents": ["L-0001"],
}

_LAM_HF = np.array([1e-9])  # mm: the ω -> ∞ end of every const / debye / lorentz model


def _hf(x) -> complex:
    v = x(_LAM_HF) if callable(x) else x
    return complex(np.asarray(v, dtype=complex).ravel()[0])


def assume_trace_subluminal_front(setting, design) -> bool:
    s2 = math.sin(math.radians(float(setting.get("theta_deg", 0.0)))) ** 2
    for l in A.build(design):
        if l["kind"] == "sheet":
            continue
        if (_hf(l["eps"]) * _hf(l["mu"])).real < s2 - 1e-12:
            return False
    return True


def applies(setting, design) -> bool:
    if setting.get("exit", "pec") != "pec":
        return False
    th = float(setting.get("theta_deg", 0.0))
    if not (0.0 <= th < 90.0):
        return False
    return assume_trace_subluminal_front(setting, design)


def weight(setting, layer) -> float:
    st = A.static([layer])[0]
    if st["kind"] == "sheet":
        return 0.0
    th = math.radians(float(setting.get("theta_deg", 0.0)))
    c, s2 = math.cos(th), math.sin(th) ** 2
    if str(setting.get("pol", "TE")) == "TE":
        return 2 * math.pi ** 2 * c * st["mu_s"]
    return 2 * math.pi ** 2 / c * (st["mu_s"] - s2 / st["eps_s"])


def rhs(setting, design) -> float:
    return sum(weight(setting, e) * float(e["d"]) for e in design if "sheet_g" not in e)
