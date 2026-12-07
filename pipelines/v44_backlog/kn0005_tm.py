"""Generator backlog claim (kn-0005 (TM branch)).
Oblique-incidence Rozanov bound, TM branch, as the v4.1 generator agent stated it in private/knowledge/kn-0005:
|∫ln|r_TM| dλ| <= (2π²/cosθ) Σ (μ_s,i − sin²θ/ε_s,i) d_i, PEC-backed passive causal planar stack (no other assumption).
Transcribed by the orchestrator (v4.4) without changing the statement or the assumption list."""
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

CLAIM = {"kind": "sum_rule", "name": "rozanov_oblique_tm", "observable": "ln_r_rel",
         "statement": "TM at angle θ, PEC-backed: |∫ ln|r| dλ| <= (2π²/cosθ) Σ (μ_s - sin²θ/ε_s) d",
         "assumptions": BASE + ["pec_backed"], "setting_space": {"theta_deg": [0.0, 85.0], "pol": "TM", "exit": "pec"}, "parents": ["L-0001"]}


def applies(setting, design):
    return setting.get("pol") == "TM"


def weight(setting, layer):
    st = A.static([layer])[0]
    th = math.radians(setting["theta_deg"])
    return 0.0 if st["kind"] == "sheet" else 2 * math.pi ** 2 / math.cos(th) * (st["mu_s"] - math.sin(th) ** 2 / st["eps_s"])


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "sheet_g" not in e)
