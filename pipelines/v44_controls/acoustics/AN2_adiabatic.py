"""control -: normal-incidence law with the ADIABATIC (high-frequency) compressibility instead of the static one -> falsified
by porous layers (isothermal at low frequency: kappa_s = 1.4 phi, not phi)."""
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

CLAIM = {"kind": "sum_rule", "name": "rigid_adiabatic", "observable": "ln_r_rel", "statement": "normal incidence, rigid: lhs <= 2π² Σ κ_inf d",
         "assumptions": BASE + ["rigid_backed", "normal_incidence"], "setting_space": {"theta_deg": 0.0, "exit": "rigid"}}


def applies(setting, design):
    return True


def weight(setting, layer):
    import numpy as np
    l = A.build([layer])[0]
    if l["kind"] == "sheet":
        return 0.0
    k = l["kappa"](np.array([1e-7]))[0] if callable(l["kappa"]) else l["kappa"]
    return 2 * math.pi ** 2 * float(np.real(k))


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "mpp_r" not in e)
