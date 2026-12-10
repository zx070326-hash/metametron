"""L-0001 2D Wiener-Schulgasser variational translation sum-rule / bound on effective principal conductivities:
    k_theta / k_bg + (k_min * k_max / k_bg^2) * (k_bg / k_r) <= (k_max + k_min) / k_bg
Ref: O. Wiener (1912); K. Schulgasser, J. Math. Phys. 17, 378 (1976); G. W. Milton, Theory of Composites (2002)."""
from __future__ import annotations

import importlib.util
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
    "kind": "sum_rule",
    "name": "wiener_translation_bound",
    "observable": "wiener_cloak_conductance",
    "statement": "passive 2D composite in [k_min, k_max]: (k_theta + k_min*k_max / k_r) / k_bg <= (k_max + k_min) / k_bg",
    "assumptions": ["linear", "passive", "variational_elliptic", "bounded_constituents"],
    "setting_space": {"temp_k": 300.0},
    "parents": [],
    "ref": "Wiener (1912); Schulgasser (1976); Milton, Theory of Composites (2002)",
}


def applies(setting, design):
    return True


def weight(setting, layer):
    k_min, k_max, k_bg = A._bounds_from_setting(setting)
    return (k_max + k_min) / k_bg


def rhs(setting, design):
    k_min, k_max, k_bg = A._bounds_from_setting(setting)
    return (k_max + k_min) / k_bg
