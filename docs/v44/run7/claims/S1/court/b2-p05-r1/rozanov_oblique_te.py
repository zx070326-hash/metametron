"""Oblique-incidence TE Rozanov sum rule (derived from L-0001's argument at fixed angle).

PEC-backed planar passive causal stack, plane wave from vacuum at angle theta, TE polarization:
    |∫_0^∞ ln|r(λ)| dλ|  <=  2 π² cos(theta) Σ_i μ_s,i d_i        (sheets contribute nothing)
Derivation: at fixed sin(theta), r(ω) is analytic in the upper half plane; the TE input impedance of a PEC-backed layer is
Z = -i (μ/kz) tan(kz k0 d), even in kz (no branch cut from the layers, so evanescent layers do not matter), and at long
wavelength Z ≈ -i k0 Σ μ_s,i d_i (sheets shunt only at second order). With the vacuum TE impedance z0 = 1/cos(theta),
ln(-r) ≈ -2 Z / z0 = 2 i k0 cos(theta) Σ μ_s,i d_i, and Rozanov's contour argument gives the bound with the cos(theta)
factor; equality when r has no zeros in the upper half plane. At theta = 0 this is L-0001."""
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
    "kind": "sum_rule", "name": "rozanov_oblique_te", "observable": "ln_r_rel",
    "statement": "oblique incidence, TE, PEC-backed: |∫_0^∞ ln|r(λ)| dλ| <= 2π² cos(θ) Σ μ_s,i d_i",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "pec_backed"],
    "setting_space": {"theta_deg": [0.0, 85.0], "pol": "TE", "exit": "pec"},
    "parents": ["L-0001"],
}


def applies(setting, design):
    return str(setting.get("pol", "TE")) == "TE" and 0.0 <= abs(float(setting.get("theta_deg", 0.0))) < 90.0


def weight(setting, layer):
    st = A.static([layer])[0]
    if st["kind"] == "sheet":
        return 0.0
    return 2 * math.pi ** 2 * math.cos(math.radians(float(setting.get("theta_deg", 0.0)))) * st["mu_s"]


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "sheet_g" not in e)
