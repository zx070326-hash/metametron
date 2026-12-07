"""Oblique-incidence rigid-backed acoustic sum rule (the acoustic dual of the EM commons' TM law; L-0001 at theta = 0).

Rigid-backed planar passive causal stack of (rho, kappa) layers and micro-perforated panels, plane wave from air at angle
theta (from the normal):
    ∫_0^∞ ln(1/|r(λ)|) dλ  <=  (2π² / cos θ) Σ_i (κ_s,i − sin²θ / ρ_s,i) d_i          (sheets contribute nothing)
with κ_s the STATIC relative compressibility (porous layer: isothermal γφ) and ρ_s the static relative density
(viscous porous layer: ρ_s = ∞, so its weight is 2π² κ_s / cos θ).  Equality when r has no zeros in the upper half plane.

Derivation (exp(-iωt), fixed sin θ).  Normal admittance of air y0 = cos θ; a layer has kz = sqrt(ρκ − sin²θ), admittance
kz/ρ, and Y_in = y (Y − i y tan δ)/(y − i Y tan δ), δ = kz k0 d.  cos δ, sin δ / kz and kz sin δ are entire in kz², so the
layers add no branch cut.  Long wavelength on a rigid wall: Y_in = −i k0 Σ (κ_i − sin²θ/ρ_i) d_i + O(k0²) — also for a viscous
(drude) layer, where ρ ~ i/f makes kz δ ~ sqrt(f) → 0 and sin²θ/ρ → 0; a series sheet z maps Y → Y/(1 + zY) = Y + O(Y²).
So ln r = −2 Y_in / y0 + O(k0²) = 2 i k0 Σ (κ_s − sin²θ/ρ_s) d / cos θ, and Rozanov's contour argument (r analytic and
|r| <= 1 in the upper half ω-plane, divide out the inner factor) gives the bound.
Hidden assumption (new term `hf_propagating`, as in the EM commons): every layer has Re ρ_∞ · Re κ_∞ >= sin²θ (high-frequency
limits of its const/debye/lorentz/drude models).  Otherwise a layer is evanescent at high frequency, a front can outrun the
trace velocity c / sin θ, r(ω) at fixed θ is not causal and the bound fails (e.g. the catalog's hr_layer_B, ρ κ_∞ = 0.96,
above θ ≈ 78.5°).  With passivity (x_s >= x_∞ for debye and lorentz) it also makes every weight nonnegative.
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
    "statement": "angle θ, rigid wall, every layer ρ_∞κ_∞ >= sin²θ: ∫_0^∞ ln(1/|r(λ)|) dλ <= (2π²/cos θ) Σ (κ_s,i − sin²θ/ρ_s,i) d_i "
                 "(viscous porous layer: ρ_s = ∞; sheets contribute nothing); equality without zeros of r in the upper half plane",
    "observable": "ln_r_rel",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "rigid_backed", "hf_propagating"],
    "new_assumptions": {"hf_propagating": "every layer has Re(ρ_∞)·Re(κ_∞) >= sin²θ (high-frequency limits of its "
                                          "const/debye/lorentz/drude models): no layer turns evanescent at high frequency, i.e. "
                                          "no front faster than the trace velocity c/sin θ, so r(ω) at fixed θ is causal"},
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


def _s2(setting) -> float:
    return math.sin(math.radians(float(setting.get("theta_deg", 0.0)))) ** 2


def assume_hf_propagating(setting, design) -> bool:
    s2 = _s2(setting)
    for e in design:
        if "mpp_r" in e:
            continue
        rs, ks = _layer_specs(e)
        if _hf(rs) * _hf(ks) < s2:
            return False
    return True


def applies(setting, design) -> bool:
    ex = setting.get("exit", "rigid")
    return ex == "rigid" and 0.0 <= abs(float(setting.get("theta_deg", 0.0))) < 89.0


def weight(setting, layer) -> float:
    st = A.static([layer])[0]
    if st["kind"] == "sheet":
        return 0.0
    th = math.radians(float(setting.get("theta_deg", 0.0)))
    rho_s = st["rho_s"]
    corr = 0.0 if math.isinf(rho_s) else math.sin(th) ** 2 / rho_s
    return 2 * math.pi ** 2 * (st["kappa_s"] - corr) / math.cos(th)


def rhs(setting, design) -> float:
    return sum(weight(setting, e) * float(e["d"]) for e in design if "mpp_r" not in e)
