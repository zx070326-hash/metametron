"""control =: the same TE law written another way (cos from sin^2) by another author -> equivalent."""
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

CLAIM = {"kind": "sum_rule", "name": "te_angle_rule", "observable": "ln_r_rel",
         "statement": "TE: lhs <= 2π² sqrt(1 - sin²θ) Σ μ_s d",
         "assumptions": BASE + ["pec_backed"], "setting_space": {"theta_deg": [0.0, 85.0], "pol": "TE", "exit": "pec"}}


def applies(setting, design):
    return setting.get("pol") == "TE"


def weight(setting, layer):
    st = A.static([layer])[0]
    s2 = math.sin(math.radians(setting["theta_deg"])) ** 2
    return 0.0 if st["kind"] == "sheet" else 2 * math.pi ** 2 * math.sqrt(1 - s2) * st["mu_s"]


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "sheet_g" not in e)
