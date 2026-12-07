"""Oblique-incidence rigid-backed absorber bound (acoustic commons claim, v4.4).

Rigid wall, plane wave from air at angle theta (s = sin theta), planar passive causal layers and series sheets:

    |∫_0^∞ ln|r(λ)| dλ|  <=  (2 π² / cos θ) Σ_i (κ_s,i − sin²θ / ρ_s,i) d_i

(κ_s, ρ_s static values; a viscous drude density has ρ_s = ∞, so a porous layer contributes κ_s d; sheets contribute
nothing). At θ = 0 this is L-0001 exactly.

Derivation. At fixed trace velocity c / sin θ each layer is a 1D line with density ρ and effective compressibility
κ_eff = κ − s²/ρ (k_z² = ρ κ_eff, z_l = ρ / k_z, which is what tmm_acoustic computes). The low-frequency surface impedance
of the rigid-backed stack is Z_s ≈ i / (k0 Σ κ_eff,s d) (sheet masses and the viscous O(1) resistance enter only at
higher order), so with z0 = 1/cos θ:  r ≈ 1 + 2 i k0 z0 Σ κ_eff,s d.  If ω ρ(ω) and ω κ_eff(ω) are Herglotz functions,
Z_s is positive-real in the upper half plane, |r| <= 1 there, and the Rozanov/Yang argument gives the bound (equality
when r has no zeros in the upper half plane).

Hidden assumption (new term `hf_layers_propagating`): ω κ_eff is Herglotz only if its linear coefficient at infinity is
nonnegative, i.e. ρ_∞ κ_∞ >= sin²θ in every layer (the layer's high-frequency sound speed does not exceed the trace speed).
Porous layers have ρ_∞ κ_∞ = tortuosity >= 1 and always satisfy it; a light/stiff resonator or fluid layer at grazing
incidence may not (then κ_eff,s can even be negative and the formula fails: e.g. a lossless layer ρ = 0.5, κ = 0.3 at
85° gives |r| = 1 but a negative right side).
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
    "name": "oblique_rigid_backed",
    "statement": "rigid wall, angle θ: |∫_0^∞ ln|r(λ)| dλ| <= (2π²/cos θ) Σ (κ_s,i − sin²θ/ρ_s,i) d_i  (ρ_s = ∞ for viscous layers); "
                 "needs ρ_∞ κ_∞ >= sin²θ in every layer",
    "observable": "ln_r_rel",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "rigid_backed", "hf_layers_propagating"],
    "new_assumptions": {
        "hf_layers_propagating": "every layer has real high-frequency limits with ρ_∞ κ_∞ >= sin²θ (its high-frequency sound "
                                 "speed does not exceed the trace speed c/sinθ), so ω(κ − sin²θ/ρ) stays Herglotz",
    },
    "setting_space": {"theta_deg": [0.0, 85.0], "exit": "rigid"},
    "parents": ["L-0001"],
}

_HF = np.array([1e-6])   # mm: the high-frequency end (same probe the adapter uses for the optical thickness)


def _s2(setting) -> float:
    return math.sin(math.radians(float(setting.get("theta_deg", 0.0)))) ** 2


def _real_consts(design) -> bool:
    for e in design:
        for key in ("rho", "kappa"):
            spec = e.get(key) if isinstance(e, dict) else None
            if isinstance(spec, dict) and spec.get("model") == "const" and not isinstance(spec.get("value"), (int, float)):
                return False
    return True


def assume_hf_layers_propagating(setting, design) -> bool:
    if not _real_consts(design):
        return False
    s2 = _s2(setting)
    for l in A.build(design):
        if l["kind"] != "layer":
            continue
        r = complex(l["rho"](_HF)[0]) if callable(l["rho"]) else complex(l["rho"])
        k = complex(l["kappa"](_HF)[0]) if callable(l["kappa"]) else complex(l["kappa"])
        if r.real <= 0 or k.real < 0 or r.real * k.real < s2:
            return False
    return True


def applies(setting, design) -> bool:
    return A._exit(setting) == "rigid" and float(setting.get("theta_deg", 0.0)) < 89.0 and assume_hf_layers_propagating(setting, design)


def weight(setting, layer) -> float:
    st = A.static([layer])[0]
    if st["kind"] == "sheet":
        return 0.0
    c = math.cos(math.radians(float(setting.get("theta_deg", 0.0))))
    rho_s = st["rho_s"]
    inv_rho = 0.0 if not math.isfinite(rho_s) else 1.0 / rho_s
    return 2 * math.pi ** 2 * (st["kappa_s"] - _s2(setting) * inv_rho) / c


def rhs(setting, design) -> float:
    return sum(weight(setting, e) * float(e["d"]) for e in design if "mpp_r" not in e)
