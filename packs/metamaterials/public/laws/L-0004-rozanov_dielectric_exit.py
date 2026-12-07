"""Rozanov sum rule generalised to a semi-infinite dielectric (or magnetodielectric) exit, normal incidence.

Derivation (exp(-i w t); r analytic and |r| <= 1 in the upper half w-plane for a passive causal stack):
  rho(w) = r(w) / r_bare,  r_bare = (1 - y_s) / (1 + y_s),  y_s = sqrt(eps_sub / mu_sub)  (bare-exit Fresnel).
  Long-wavelength expansion of the characteristic matrix, M ~ [[1, -i k sum mu_i d_i], [-i k sum eps_i d_i, 1]], gives
      rho = 1 + 2 i k D + O(k^2),   D = sum_i d_i (mu_s,i * y_s^2 - eps_s,i) / (y_s^2 - 1)
                                      = sum_i d_i (mu_s,i * eps_sub - eps_s,i * mu_sub) / (eps_sub - mu_sub).
  Integrating ln(rho)/w^2 around the upper half plane (Rozanov's contour) and dividing out the inner factor of rho
  (zeros, singular part, exp(i sigma w)), all of which only lower the integral:
      int_0^inf ln(|r_bare| / |r(lambda)|) d lambda  <=  2 pi^2 D,
  with equality when rho has no zeros (and no inner factor) in the upper half plane.
  Limits: eps_sub -> inf gives L-0001 (D -> sum mu_s,i d_i). A layer with eps_s,i > mu_s,i * eps_sub/mu_sub has a
  negative weight: it can only raise the long-wavelength-weighted reflection (e.g. a high-index film on glass).
  Resistive sheets change the DC reflection on a dielectric exit (the integrand does not vanish as lambda -> inf),
  so sheets are outside the claim.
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
    "name": "rozanov_dielectric_exit",
    "statement": "normal incidence, semi-infinite exit (eps_sub, mu_sub), no sheets: ∫_0^∞ ln(|r_bare|/|r(λ)|) dλ <= "
                 "2π² Σ d_i (μ_s,i ε_sub − ε_s,i μ_sub)/(ε_sub − μ_sub); equality without zeros of r in the upper half plane",
    "observable": "ln_r_rel",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "normal_incidence"],
    "new_assumptions": {},
    "setting_space": {"theta_deg": 0.0, "pol": ["TE", "TM"], "exit": {"eps": [1.5, 40.0], "mu": 1.0}},
    "parents": ["L-0001"],
}


def _exit(setting):
    ex = setting.get("exit", "pec")
    if ex == "vacuum":
        return {"eps": 1.0, "mu": 1.0}
    return ex


def applies(setting, design):
    ex = _exit(setting)
    if not isinstance(ex, dict):
        return False
    es, ms = float(ex.get("eps", 1.0)), float(ex.get("mu", 1.0))
    if not (es > 0 and ms > 0) or abs(es - ms) < 1e-9 * max(es, ms):   # matched exit: r_bare = 0, observable undefined
        return False
    if abs(float(setting.get("theta_deg", 0.0))) > 1e-12:
        return False
    return all("sheet_g" not in e for e in design)


def weight(setting, layer):
    if "sheet_g" in layer:
        return float("nan")
    ex = _exit(setting)
    es, ms = float(ex.get("eps", 1.0)), float(ex.get("mu", 1.0))
    st = A.static([layer])[0]
    return 2 * math.pi ** 2 * (st["mu_s"] * es - st["eps_s"] * ms) / (es - ms)


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design)
