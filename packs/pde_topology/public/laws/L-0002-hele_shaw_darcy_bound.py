"""L-0002 Kelvin-Darcy-Hele-Shaw creeping-flow variational upper bound on effective hydraulic mobility:
    kappa_eff * mu_ref / K_f <= (1 - gamma_solid)
under passive RAMP-Forchheimer flow with non-thinning / isothermal viscosity (`mu(T) >= mu_ref`).
Ref: Incropera & DeWitt (2011); Borrvall & Petersson, Int. J. Numer. Meth. Fluids 41, 77 (2003)."""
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
    "kind": "bound",
    "name": "hele_shaw_darcy_bound",
    "observable": "hele_shaw_darcy_conductance",
    "statement": "isothermal Hele-Shaw channel: kappa_eff * mu_ref / (H_z^2 / 12) <= 1 - gamma_solid + 1e-5 * gamma_solid",
    "assumptions": ["linear", "passive", "variational_elliptic", "isothermal_viscosity"],
    "setting_space": {"temp_k": 300.0},
    "parents": [],
    "ref": "Borrvall & Petersson (2003); Kelvin-Voigt hydraulic mobility bound",
}


def applies(setting, design):
    return True


def weight(setting, layer):
    return 1.0


def rhs(setting, design):
    st = A.build(design)
    g = float(st["gamma"])
    return (1.0 - g) + 1e-5 * g
