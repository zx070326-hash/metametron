"""control +narrowed: oblique TM Rozanov exactly as kn-0005 states it (passive causal stack, any layers). False when a layer turns
evanescent at high frequency (eps_inf mu_inf < sin^2 theta, e.g. a split-ring-like layer); found by the acoustic transfer (v4.4)."""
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

CLAIM = {"kind": "sum_rule", "name": "rozanov_oblique_tm_hf", "observable": "ln_r_rel",
         "statement": "TM at angle θ, PEC-backed: |∫ ln|r| dλ| <= (2π²/cosθ) Σ (μ_s - sin²θ/ε_s) d",
         "assumptions": BASE + ["pec_backed", "hf_propagating"],
         "new_assumptions": {"hf_propagating": "every layer stays propagating at high frequency at this angle: Re(eps_inf mu_inf) >= sin^2 theta"},
         "setting_space": {"theta_deg": [0.0, 85.0], "pol": "TM", "exit": "pec"}, "parents": ["L-0001"]}


def assume_hf_propagating(setting, design):
    import numpy as np
    s2 = math.sin(math.radians(setting.get("theta_deg", 0.0))) ** 2
    lam = np.array([1e-7])
    for l in A.build(design):
        if l["kind"] == "layer":
            e = l["eps"](lam)[0] if callable(l["eps"]) else l["eps"]
            m = l["mu"](lam)[0] if callable(l["mu"]) else l["mu"]
            if (complex(e) * complex(m)).real < s2:
                return False
    return True


def applies(setting, design):
    return setting.get("pol") == "TM"


def weight(setting, layer):
    st = A.static([layer])[0]
    th = math.radians(setting["theta_deg"])
    return 0.0 if st["kind"] == "sheet" else 2 * math.pi ** 2 / math.cos(th) * (st["mu_s"] - math.sin(th) ** 2 / st["eps_s"])


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "sheet_g" not in e)
