"""control +narrowed: the kn-0013 static form with the high-frequency index assumption (every layer Re sqrt(eps_inf mu_inf) >= 1)."""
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

CLAIM = {"kind": "bound", "name": "slab_transmission_hf", "observable": "ln_t",
         "statement": "normal incidence, vacuum on both sides, no static conductivity, every layer n_inf >= 1: ∫ ln(1/|t|) dλ <= (π²/2) Σ (ε_s + μ_s - 2) d",
         "assumptions": BASE + ["normal_incidence", "no_static_conductivity", "vacuum_exit", "hf_index_ge_1"],
         "new_assumptions": {"no_static_conductivity": "no resistive sheet", "vacuum_exit": "vacuum behind the stack",
                             "hf_index_ge_1": "no layer is faster than vacuum at high frequency: Re sqrt(eps_inf mu_inf) >= 1"},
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


def assume_hf_index_ge_1(setting, design):
    import numpy as np
    lam = np.array([1e-7])
    for l in A.build(design):
        if l["kind"] == "layer":
            e = l["eps"](lam)[0] if callable(l["eps"]) else l["eps"]
            m = l["mu"](lam)[0] if callable(l["mu"]) else l["mu"]
            if np.sqrt(complex(e) * complex(m)).real < 1 - 1e-12:
                return False
    return True
