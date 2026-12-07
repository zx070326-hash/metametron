"""L-0001 rigid-backed acoustic absorber bound (cited; acoustic commons since v4.4). Normal incidence, rigid wall:
    |∫_0^∞ ln|r(λ)| dλ|  <=  2 π² Σ_i κ_s,i d_i          (κ_s = static relative compressibility; sheets contribute nothing)
Ref: Yang, Ma, Yang & Sheng, Mater. Horiz. 4, 673 (2017); constant re-derived here. Same interface as any claim."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path


def _adapter():
    for p in Path(__file__).resolve().parents:
        f = p / "public" / "scripts" / "court_adapter.py"
        if f.is_file():
            spec = importlib.util.spec_from_file_location("_law_adapter", f)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)  # type: ignore[union-attr]
            return m
    raise FileNotFoundError("public/scripts/court_adapter.py")


A = _adapter()
CLAIM = {
    "kind": "sum_rule", "name": "rigid_backed", "observable": "ln_r_rel",
    "statement": "normal incidence, rigid wall: |∫_0^∞ ln|r(λ)| dλ| <= 2π² Σ κ_s,i d_i",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "rigid_backed", "normal_incidence"],
    "setting_space": {"theta_deg": 0.0, "exit": "rigid"},
    "parents": [], "ref": "Yang, Ma, Yang & Sheng, Mater. Horiz. 4, 673 (2017)",
}


def applies(setting, design):
    return True


def weight(setting, layer):
    st = A.static([layer])[0]
    return 0.0 if st["kind"] == "sheet" else 2 * math.pi ** 2 * st["kappa_s"]


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "mpp_r" not in e)
