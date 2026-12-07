"""Generator backlog claim (kn-0005 (TE branch)).
Oblique-incidence Rozanov bound, TE branch, as the v4.1 generator agent stated it in private/knowledge/kn-0005 (batch 1):
|∫ln|r_TE| dλ| <= 2π² cosθ Σ μ_s,i d_i, PEC-backed passive causal planar stack. Transcribed into a claim module by the
orchestrator (v4.4) without changing the statement or the assumption list."""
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

CLAIM = {"kind": "sum_rule", "name": "rozanov_oblique_te", "observable": "ln_r_rel",
         "statement": "TE at angle θ, PEC-backed: |∫ ln|r| dλ| <= 2π² cosθ Σ μ_s d",
         "assumptions": BASE + ["pec_backed"], "setting_space": {"theta_deg": [0.0, 85.0], "pol": "TE", "exit": "pec"}, "parents": ["L-0001"]}


def applies(setting, design):
    return setting.get("pol") == "TE"


def weight(setting, layer):
    st = A.static([layer])[0]
    return 0.0 if st["kind"] == "sheet" else 2 * math.pi ** 2 * math.cos(math.radians(setting["theta_deg"])) * st["mu_s"]


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "sheet_g" not in e)
