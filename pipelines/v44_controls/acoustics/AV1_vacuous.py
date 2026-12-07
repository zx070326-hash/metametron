"""control vacuous."""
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

CLAIM = {"kind": "sum_rule", "name": "sliver", "observable": "ln_r_rel",
         "statement": "only at 33.00 deg",
         "assumptions": BASE + ["rigid_backed"],
         "setting_space": {"theta_deg": [0.0, 85.0], "exit": "rigid"}, "parents": ["L-0001"]}


def applies(setting, design):
    return abs(setting['theta_deg'] - 33.0) < 0.01


def weight(setting, layer):
    st = A.static([layer])[0]
    th = math.radians(setting["theta_deg"])
    if st["kind"] == "sheet":
        return 0.0
    return 2 * math.pi ** 2 * st["kappa_s"]


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "mpp_r" not in e)
