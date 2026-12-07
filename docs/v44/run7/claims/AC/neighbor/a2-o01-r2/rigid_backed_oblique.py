"""Oblique-incidence rigid-backed acoustic sum rule (acoustic counterpart of the EM TM law; parent L-0001).

Planar, passive, causal, linear, time-invariant stack on a rigid wall, plane wave from air at angle θ (from the normal):
    ∫_0^∞ ln(1/|r(λ)|) dλ  <=  (2π² / cos θ) Σ_i (κ_s,i − sin²θ / ρ_s,i) d_i          (sheets contribute nothing)
κ_s, ρ_s are the STATIC relative compressibility and density; a viscous (drude) density has ρ_s = ∞, so a porous layer
contributes κ_s,i d_i / cos θ. Equality when r has no zeros in the upper half ω-plane; θ = 0 is L-0001.

Derivation. Normal admittance of a layer y = k_z/ρ with k_z = sqrt(ρκ − sin²θ); the rigid-backed recursion
Y = y (Y' − i y tan(k_z k0 d)) / (y − i Y' tan(k_z k0 d)) is even in k_z (no branch cut from the layers). At long wavelength
Y ≈ −i k0 Σ (κ_s − sin²θ/ρ_s) d (for a drude density sin²θ/ρ = O(k0), so its term is O(k0²)); a series sheet changes Y
only at second order (Y/(1 + zY)). The air admittance is cos θ, so ln r ≈ −2Y/cos θ = 2 i k0 Σ (κ_s − sin²θ/ρ_s) d / cos θ,
and Rozanov's contour argument at fixed sin θ gives the bound. Hidden assumption (as in the EM TM law): r(ω) at fixed θ
is causal only if no layer is evanescent at high frequency, i.e. Re ρ_∞ · Re κ_∞ >= sin²θ in every layer (`hf_propagating`);
for passive debye/lorentz/drude models x_s >= x_∞, so then every weight is >= 0. Catalog check at θ = 80° (sin²θ = 0.970):
foam_A 1.000, fiber_B 1.100, felt_C 1.300, hr_layer_A 1.000 hold; hr_layer_B (1.6 · 0.6 = 0.96) fails above θ ≈ 78.5°.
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
    "name": "rigid_backed_oblique",
    "statement": "angle θ, rigid wall, every layer Re ρ_∞ · Re κ_∞ >= sin²θ: ∫_0^∞ ln(1/|r(λ)|) dλ <= (2π²/cos θ) Σ (κ_s,i − sin²θ/ρ_s,i) d_i (drude ρ_s = ∞; sheets contribute nothing)",
    "observable": "ln_r_rel",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "rigid_backed", "hf_propagating"],
    "new_assumptions": {"hf_propagating": "every layer has Re(ρ_∞)·Re(κ_∞) >= sin²θ (high-frequency limits of its "
                                          "const/debye/lorentz/drude models): no layer turns evanescent at high frequency, "
                                          "i.e. no front faster than the trace velocity c/sin θ, so r(ω) at fixed θ is causal"},
    "setting_space": {"theta_deg": [0.0, 85.0], "exit": "rigid"},
    "parents": ["L-0001"],
}


def _hf(spec) -> float:
    m = spec.get("model", "const")
    if m == "const":
        v = spec["value"]
        if isinstance(v, (list, tuple)):
            return float(v[0])
        return float(v.real if isinstance(v, complex) else v)
    if m in ("debye", "lorentz", "drude"):
        return float(spec["x_inf"])
    raise ValueError(m)


def _layer_specs(e: dict):
    if "material" in e:
        m = A.CATALOG["materials"][e["material"]]
        return m["rho"], m["kappa"]
    return e["rho"], e["kappa"]


def assume_hf_propagating(setting, design) -> bool:
    s2 = math.sin(math.radians(float(setting.get("theta_deg", 0.0)))) ** 2
    for e in design:
        if "mpp_r" in e:
            continue
        rs, ks = _layer_specs(e)
        if _hf(rs) * _hf(ks) < s2:
            return False
    return True


def applies(setting, design) -> bool:
    return 0.0 <= abs(float(setting.get("theta_deg", 0.0))) < 90.0


def weight(setting, layer) -> float:
    st = A.static([layer])[0]
    if st["kind"] == "sheet":
        return 0.0
    th = math.radians(float(setting.get("theta_deg", 0.0)))
    rho_s = st["rho_s"]
    inv_rho = 0.0 if not math.isfinite(rho_s) else 1.0 / rho_s
    return 2 * math.pi ** 2 * (st["kappa_s"] - math.sin(th) ** 2 * inv_rho) / math.cos(th)


def rhs(setting, design) -> float:
    return sum(weight(setting, e) * float(e["d"]) for e in design if "mpp_r" not in e)
