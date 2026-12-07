"""control -hidden: transmission sum rule for slabs in vacuum (kn-0013 static form; a bound, not attained). False when a layer
is faster than vacuum at high frequency (Re sqrt(eps_inf mu_inf) < 1): the exact identity carries -2 sqrt(eps_inf mu_inf), not -2
(kn-0013 says so itself, then calls the static form rigorous). Found in v4.4 exploration (max 1.23 over 81 such stacks)."""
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
BASE = ["linear", "time_invariant", "passive", "causal", "planar_layered"]

CLAIM = {"kind": "bound", "name": "slab_transmission", "observable": "ln_t",
         "statement": "normal incidence, vacuum on both sides, no static conductivity: ∫ ln(1/|t|) dλ <= (π²/2) Σ (ε_s + μ_s - 2) d",
         "assumptions": BASE + ["normal_incidence", "no_static_conductivity", "vacuum_exit"],
         "new_assumptions": {"no_static_conductivity": "no resistive sheet", "vacuum_exit": "vacuum behind the stack"},
         "setting_space": {"theta_deg": 0.0, "pol": "TE", "exit": "vacuum"}}


def assume_no_static_conductivity(setting, design):
    return not any("sheet_g" in e for e in design)


def assume_vacuum_exit(setting, design):
    ex = setting.get("exit")
    return ex == "vacuum" or (isinstance(ex, dict) and float(ex.get("eps", 0)) == 1.0 and float(ex.get("mu", 1.0)) == 1.0)


def applies(setting, design):
    return True


def weight(setting, layer):
    st = A.static([layer])[0]
    return 0.0 if st["kind"] == "sheet" else math.pi ** 2 / 2 * (st["eps_s"] + st["mu_s"] - 2.0)


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "sheet_g" not in e)
