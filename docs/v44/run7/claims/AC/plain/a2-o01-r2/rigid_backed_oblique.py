"""Oblique-incidence rigid-backed absorber sum rule (acoustic; generalizes L-0001 to θ != 0).

Rigid wall, plane wave from air at angle θ (fixed trace speed c / sin θ), stack of passive causal (ρ, κ) layers and
series-impedance sheets:
    ∫_0^∞ ln(1/|r(λ)|) dλ  <=  (2π² / cos θ) Σ_i (κ_s,i − sin²θ / ρ_s,i) d_i
κ_s, ρ_s = static values (viscous drude density: ρ_s = ∞, so the term is κ_s d_i); sheets contribute nothing.
Derivation: the input admittance of the stack (normal velocity / pressure) at long wavelength is
Y ≈ −i k0 Σ (k_z,i² / ρ_s,i) d_i = −i k0 Σ (κ_s,i − sin²θ/ρ_s,i) d_i (a series sheet changes Y only at O(k0²)); air's
normal admittance is cos θ, so r = (cos θ − Y)/(cos θ + Y) ≈ 1 + 2 i k0 Σ (κ_s − sin²θ/ρ_s) d / cos θ, and Rozanov's contour
argument in the λ plane gives the bound (equality when r has no zeros in the half plane of analyticity).
Domain: the contour argument needs r(ω) at FIXED angle to be causal, i.e. the trace speed c/sin θ must not be slower than
the front speed in any layer: ρ_∞ κ_∞ >= sin²θ for every layer (ρ_∞, κ_∞ = high-frequency values). A layer faster than
the trace (e.g. ρ = 0.5, κ = 0.2 const at θ = 80°) gives κ − sin²θ/ρ < 0 while |r| = 1: outside the domain. Under the
domain condition, with κ_s >= κ_∞ (debye/lorentz relaxation) every weight is >= 0.
At θ = 0 this is exactly L-0001."""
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
    "kind": "sum_rule", "name": "rigid_backed_oblique",
    "statement": "rigid wall, incidence angle θ: ∫_0^∞ ln(1/|r(λ)|) dλ <= (2π²/cos θ) Σ (κ_s,i − sin²θ/ρ_s,i) d_i, "
                 "valid when every layer has ρ_∞ κ_∞ >= sin²θ (no layer faster than the trace speed c/sin θ)",
    "observable": "ln_r_rel",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "rigid_backed"],
    "setting_space": {"theta_deg": [0.0, 85.0], "exit": "rigid"},
    "parents": ["L-0001"],
}

_HF = np.array([1e-7])   # wavelength (mm) far above every catalog/sampled relaxation frequency


def _s2(setting) -> float:
    return math.sin(math.radians(float(setting.get("theta_deg", 0.0)))) ** 2


def _hf(x) -> complex:
    return complex((x(_HF) if callable(x) else np.asarray([x]))[0])


def applies(setting, design):
    if float(setting.get("theta_deg", 0.0)) >= 89.0:
        return False
    s2 = _s2(setting)
    for l in A.build(design):
        if l["kind"] == "sheet":
            continue
        if np.real(_hf(l["rho"]) * _hf(l["kappa"])) < s2:
            return False
    return True


def weight(setting, layer):
    st = A.static([layer])[0]
    if st["kind"] == "sheet":
        return 0.0
    rho_s = st["rho_s"]
    inv_rho = 0.0 if not math.isfinite(rho_s) else 1.0 / rho_s
    c = math.cos(math.radians(float(setting.get("theta_deg", 0.0))))
    return 2 * math.pi ** 2 * (st["kappa_s"] - _s2(setting) * inv_rho) / c


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "mpp_r" not in e)
