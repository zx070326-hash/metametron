"""Generator backlog claim (kn-0016).
Sum rule for coatings on a dielectric half-space, as the v4.1 generator agent stated it in private/knowledge/kn-0016:
∫ln(|r0|/|r|) dλ <= 2π² Σ d_i (μ_s,i ε_sub − ε_s,i)/(ε_sub − 1), no static conductivity, lossless nondispersive half-space
ε_sub > 1, normal incidence. Transcribed by the orchestrator (v4.4)."""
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

CLAIM = {"kind": "sum_rule", "name": "substrate_sum_rule", "observable": "ln_r_rel",
         "statement": "normal incidence, lossless nondispersive half-space eps_sub > 1, no static conductivity: "
                      "∫ ln(|r0|/|r|) dλ <= 2π² Σ d (μ_s eps_sub - ε_s)/(eps_sub - 1)",
         "assumptions": BASE + ["normal_incidence", "no_static_conductivity", "lossless_nondispersive_exit"],
         "new_assumptions": {"no_static_conductivity": "no resistive sheet (no layer with nonzero DC conductance)",
                             "lossless_nondispersive_exit": "the stack ends on a semi-infinite medium with real constant eps > 1, mu = 1"},
         "setting_space": {"theta_deg": 0.0, "pol": "TE", "exit": {"eps": [2.0, 25.0], "mu": 1.0}}, "parents": ["L-0001"]}


def assume_no_static_conductivity(setting, design):
    return not any("sheet_g" in e for e in design)


def assume_lossless_nondispersive_exit(setting, design):
    ex = setting.get("exit")
    return isinstance(ex, dict) and float(ex.get("eps", 1.0)) > 1.0 and float(ex.get("mu", 1.0)) == 1.0


def applies(setting, design):
    return True


def weight(setting, layer):
    st = A.static([layer])[0]
    es = float(setting["exit"]["eps"])
    return 0.0 if st["kind"] == "sheet" else 2 * math.pi ** 2 * (st["mu_s"] * es - st["eps_s"]) / (es - 1.0)


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "sheet_g" not in e)
