"""Rozanov sum rule for oblique incidence (TE and TM) on a semi-infinite dielectric / magnetodielectric exit.

Unifies L-0002 / L-0003 (oblique, PEC) and L-0004 (normal, dielectric exit); neither covers an oblique transmitting exit.

Derivation (exp(-i w t); characteristic matrix of tmm_whitebox, admittances y0 = incidence, ys = exit):
  TE: y = k_z/mu,  TM: y = eps/k_z,  k_z = sqrt(eps mu - sin^2 th) (normalised), y0 = cos th (TE) or 1/cos th (TM),
      ys = sqrt(eps_e mu_e - s2)/mu_e (TE) or eps_e/sqrt(eps_e mu_e - s2) (TM).
  Long wavelength: layer matrix ~ [[1, -i k0 d p], [-i k0 d q, 1]] with
      TE: p = mu_s, q = eps_s - s2/mu_s ;  TM: p = mu_s - s2/eps_s, q = eps_s   (static values, s2 = sin^2 th).
  With P = sum p_i d_i, Q = sum q_i d_i and r = (y0 B - C)/(y0 B + C), B = 1 - i k0 P ys, C = ys - i k0 Q:
      rho = r / r_bare = 1 + 2 i k0 D + O(k0^2),   D = y0 (ys^2 P - Q) / (ys^2 - y0^2),   r_bare = (y0 - ys)/(y0 + ys).
  rho is analytic and bounded in the upper half w-plane (passive, causal at fixed trace velocity: hf_propagating; the
  layer matrices are even in k_z, so only the constant exit carries a square root), rho(0) = 1. Rozanov's contour,
  after dividing out the inner factor (zeros in the UHP, delay), which only lowers the integral, gives
      int_0^inf ln(|r_bare| / |r(lambda)|) d lambda  <=  2 pi^2 D,     equality when rho has no inner factor.
  Checks: th = 0 gives L-0004; ys -> inf (PEC) gives L-0002 (TE, cos th sum mu d) and L-0003 (TM, sum (mu - s2/eps) d / cos th).
  New content: past the TM Brewster angle (y0 > ys) the sign of the denominator flips, so on glass at grazing TM the
  high-eps layers (eps_s > roots of eps^2 - ys^2 eps + ys^2 s2 = 0) carry the positive weight, and a layer with eps_s
  between the roots (e.g. between ~1.22 and eps_e = 4 at 75 deg) has a negative weight. Sheets change the DC reflection
  on a transmitting exit (observable diverges), so they are outside the claim; |r_bare| < 0.02 (near TM Brewster, where
  D -> +-inf) is left out.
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
    "name": "rozanov_oblique_dielectric_exit",
    "statement": "angle θ, TE or TM, semi-infinite exit (ε_e, μ_e), no sheets, every layer ε_∞μ_∞ >= sin²θ: "
                 "∫_0^∞ ln(|r_bare|/|r(λ)|) dλ <= 2π² y0 Σ d_i (y_s² p_i − q_i)/(y_s² − y0²), "
                 "TE: y0 = cosθ, y_s = √(ε_eμ_e − sin²θ)/μ_e, p = μ_s, q = ε_s − sin²θ/μ_s; "
                 "TM: y0 = 1/cosθ, y_s = ε_e/√(ε_eμ_e − sin²θ), p = μ_s − sin²θ/ε_s, q = ε_s; "
                 "equality without zeros of r in the upper half plane (θ = 0: L-0004; PEC limit: L-0002/L-0003)",
    "observable": "ln_r_rel",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "hf_propagating"],
    "new_assumptions": {},
    "setting_space": {"theta_deg": [0.0, 85.0], "pol": ["TE", "TM"], "exit": {"eps": [1.5, 40.0], "mu": 1.0}},
    "parents": ["L-0002", "L-0003", "L-0004"],
}

R_BARE_MIN = 0.02


def _exit(setting):
    ex = setting.get("exit", "pec")
    if ex == "vacuum":
        return {"eps": 1.0, "mu": 1.0}
    return ex


def _adm(setting):
    """(y0, ys, s2, pol) or None when the exit is not a propagating dielectric half-space."""
    ex = _exit(setting)
    if not isinstance(ex, dict):
        return None
    ee, me = float(ex.get("eps", 1.0)), float(ex.get("mu", 1.0))
    th = math.radians(float(setting.get("theta_deg", 0.0)))
    s2, c = math.sin(th) ** 2, math.cos(th)
    pol = str(setting.get("pol", "TE"))
    if not (ee > 0 and me > 0) or ee * me - s2 <= 1e-9 or c <= 1e-9:
        return None
    kze = math.sqrt(ee * me - s2)
    if pol == "TM":
        y0, ys = 1.0 / c, ee / kze
    else:
        y0, ys = c, kze / me
    return y0, ys, s2, pol


def applies(setting, design):
    a = _adm(setting)
    if a is None:
        return False
    y0, ys, _, _ = a
    if abs(y0 - ys) / (y0 + ys) < R_BARE_MIN:
        return False
    return all("sheet_g" not in e for e in design)


def weight(setting, layer):
    if "sheet_g" in layer:
        return float("nan")
    y0, ys, s2, pol = _adm(setting)
    st = A.static([layer])[0]
    es, ms = st["eps_s"], st["mu_s"]
    if pol == "TM":
        p, q = ms - s2 / es, es
    else:
        p, q = ms, es - s2 / ms
    return 2 * math.pi ** 2 * y0 * (ys ** 2 * p - q) / (ys ** 2 - y0 ** 2)


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design)
