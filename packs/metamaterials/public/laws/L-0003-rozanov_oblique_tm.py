"""Oblique-incidence TM Rozanov sum rule (companion of rozanov_oblique_te).

PEC-backed planar passive causal stack, plane wave from vacuum at angle θ, TM polarisation:
    ∫_0^∞ ln(1/|r(λ)|) dλ  <=  (2π² / cos θ) Σ_i (μ_s,i - sin²θ / ε_s,i) d_i     (sheets contribute nothing)
Equality when r has no zeros in the upper half ω-plane (θ = 0 is L-0001).

Derivation: TM layer impedance k_z/ε; long-wavelength input impedance of a stack on PEC Z_in -> -i k0 Σ (μ_s - sin²θ/ε_s) d,
incident impedance cos θ, so ln(-r) = 2i k0 Σ (μ_s - sin²θ/ε_s) d / cos θ + O(k0²); Rozanov's contour argument gives the
bound. Same hidden assumption as the TE law (new term `hf_propagating`, ε_∞ μ_∞ >= sin²θ in every layer), which also makes
every weight nonnegative (ε_s μ_s >= ε_∞ μ_∞ >= sin²θ for passive Debye/Lorentz layers)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path


def _adapter():
    for p in Path(__file__).resolve().parents:
        f = p / "public" / "scripts" / "court_adapter.py"
        if f.is_file():
            spec = importlib.util.spec_from_file_location("_claim_adapter", f)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            return m
    raise FileNotFoundError("public/scripts/court_adapter.py")


A = _adapter()

CLAIM = {
    "kind": "sum_rule",
    "name": "rozanov_oblique_tm",
    "statement": "TM, angle θ, PEC-backed, every layer ε_∞μ_∞ >= sin²θ: ∫_0^∞ ln(1/|r(λ)|) dλ <= (2π²/cos θ) Σ (μ_s,i - sin²θ/ε_s,i) d_i",
    "observable": "ln_r_rel",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "pec_backed", "hf_propagating"],
    "new_assumptions": {"hf_propagating": "every layer has Re(ε_∞)·Re(μ_∞) >= sin²θ (high-frequency limits of its "
                                          "const/debye/lorentz models): no layer turns evanescent at high frequency, i.e. "
                                          "no front faster than the trace velocity c/sin θ, so r(ω) at fixed θ is causal"},
    "setting_space": {"theta_deg": [0.0, 85.0], "pol": "TM", "exit": "pec"},
    "parents": ["L-0001"],
}


def _hf(spec) -> float:
    m = spec.get("model", "const")
    if m == "const":
        v = spec["value"]
        return float(v[0] if isinstance(v, (list, tuple)) else (v.real if isinstance(v, complex) else v))
    if m == "debye":
        return float(spec["eps_inf"])
    if m == "lorentz":
        return float(spec["x_inf"])
    raise ValueError(m)


def _layer_specs(e: dict):
    if "material" in e:
        m = A.CATALOG["materials"][e["material"]]
        return m["eps"], m.get("mu", {"model": "const", "value": 1.0})
    return e["eps"], e.get("mu", {"model": "const", "value": 1.0})


def assume_hf_propagating(setting, design) -> bool:
    s2 = math.sin(math.radians(float(setting.get("theta_deg", 0.0)))) ** 2
    for e in design:
        if "sheet_g" in e:
            continue
        es, ms = _layer_specs(e)
        if _hf(es) * _hf(ms) < s2:
            return False
    return True


def applies(setting, design) -> bool:
    return str(setting.get("pol", "TE")) == "TM"


def weight(setting, layer) -> float:
    st = A.static([layer])[0]
    if st["kind"] == "sheet":
        return 0.0
    th = math.radians(float(setting.get("theta_deg", 0.0)))
    return 2 * math.pi ** 2 * (st["mu_s"] - math.sin(th) ** 2 / st["eps_s"]) / math.cos(th)


def rhs(setting, design) -> float:
    return sum(weight(setting, e) * float(e["d"]) for e in design if "sheet_g" not in e)
