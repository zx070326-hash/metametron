"""L-0001 Rozanov bound (cited; commons since v4). Normal incidence, PEC-backed planar passive causal stack:
    |∫_0^∞ ln|r(λ)| dλ|  <=  2 π² Σ_i μ_s,i d_i        (sheets contribute nothing)
Equality when r has no zeros in the upper half plane (a sum rule in practice). Ref: K. N. Rozanov, IEEE TAP 48, 1230 (2000).
Same interface as any claim (public/laws/CLAIMS.md)."""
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
    "kind": "sum_rule", "name": "rozanov", "observable": "ln_r_rel",
    "statement": "normal incidence, PEC-backed: |∫_0^∞ ln|r(λ)| dλ| <= 2π² Σ μ_s,i d_i",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "pec_backed", "normal_incidence"],
    "setting_space": {"theta_deg": 0.0, "pol": ["TE", "TM"], "exit": "pec"},
    "parents": [], "ref": "K. N. Rozanov, IEEE Trans. Antennas Propag. 48, 1230 (2000)",
}


def applies(setting, design):
    return True


def weight(setting, layer):
    st = A.static([layer])[0]
    return 0.0 if st["kind"] == "sheet" else 2 * math.pi ** 2 * st["mu_s"]


def rhs(setting, design):
    return sum(weight(setting, e) * float(e["d"]) for e in design if "sheet_g" not in e)
