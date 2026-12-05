"""Standalone executable continuum PDE constants & analytical helpers (`pde_utils.py`).

Reads `../assets/constants.json` directly with ZERO `metron` imports so it works
identically inside Harbor `/app/domain_pack/scripts/` and Generator engines.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import pprint
from typing import Any, Sequence

ASSETS_JSON_PATH = Path(__file__).resolve().parent.parent / "assets" / "constants.json"


@lru_cache(maxsize=1)
def load_pde_payload() -> dict[str, Any]:
    """Load the raw Tier 3 `assets/constants.json` payload."""
    return json.loads(ASSETS_JSON_PATH.read_text(encoding="utf-8"))


PDE_CATALOG_VERSION: str = str(load_pde_payload().get("catalog_version", "1.0.0"))
PDE_CONVENTIONS: dict[str, Any] = dict(load_pde_payload().get("conventions") or {})
PDE_PUBLIC_CONSTANTS_CATALOG: dict[str, dict[str, Any]] = dict(load_pde_payload().get("materials") or {})


def load_pde_constants(material_id: str | None = None) -> dict[str, Any]:
    """Return one handbook material/fluid record or the full dictionary."""
    cat = PDE_PUBLIC_CONSTANTS_CATALOG
    if material_id is None:
        return dict(cat)
    if material_id not in cat:
        raise KeyError(f"Unknown PDE material {material_id!r}. Available: {sorted(cat.keys())}")
    return dict(cat[material_id])


def export_pde_public_constants_json(material_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """Export solver-facing PDE material/fluid property table JSON."""
    cat = PDE_PUBLIC_CONSTANTS_CATALOG
    if material_ids is None:
        selected = sorted(cat.keys())
    else:
        selected = []
        for mid in material_ids:
            if mid not in cat:
                raise KeyError(f"Unknown PDE material {mid!r}. Available: {sorted(cat.keys())}")
            if mid not in selected:
                selected.append(mid)
    return {
        "catalog_version": PDE_CATALOG_VERSION,
        "domain_id": "pde_topology",
        "conventions": dict(PDE_CONVENTIONS),
        "materials": {mid: cat[mid] for mid in selected},
    }


def render_pde_constants_python_literal(
    material_ids: Sequence[str] | None = None,
    *,
    var_name: str = "PUBLIC_MATERIALS",
) -> str:
    """Render pure-Python literal dict identical to `export_pde_public_constants_json(...)['materials']`."""
    if not var_name.isidentifier():
        raise ValueError(f"Invalid Python identifier for var_name: {var_name!r}")
    payload = export_pde_public_constants_json(material_ids)["materials"]
    formatted = pprint.pformat(payload, width=100, sort_dicts=True)
    return f"{var_name} = {formatted}\n"


def hele_shaw_permeability(channel_height_m: float) -> float:
    """Return parallel-plate Hele-Shaw permeability `K_f = H_z^2 / 12` (m^2)."""
    h = max(float(channel_height_m), 1e-9)
    return (h * h) / 12.0


def coolant_viscosity(fluid_id: str, temp_k: float) -> float:
    """Evaluate temperature-dependent dynamic viscosity `mu(T)` (Pa*s) for a catalog coolant."""
    props = load_pde_constants(fluid_id)["properties"]
    mu_ref = float(props["mu_Pa_s"])
    b_visc = float(props.get("visc_b", 0.0))
    dT_ref = max(float(props.get("visc_dT_ref_K", 100.0)), 1.0)
    dT = max(float(temp_k) - 300.0, -50.0)
    return mu_ref * math.exp(-b_visc * dT / (dT + dT_ref))


def plane_stress_lame(solid_id: str) -> tuple[float, float]:
    """Return 2D isotropic plane-stress Lame parameters `(lambda_Pa, mu_Pa)` for a solid alloy/ceramic."""
    props = load_pde_constants(solid_id)["properties"]
    E = float(props["E_GPa"]) * 1.0e9
    nu = float(props["nu"])
    return E * nu / (1.0 - nu * nu), E / (2.0 * (1.0 + nu))


__all__ = [
    "ASSETS_JSON_PATH",
    "PDE_CATALOG_VERSION",
    "PDE_CONVENTIONS",
    "PDE_PUBLIC_CONSTANTS_CATALOG",
    "coolant_viscosity",
    "export_pde_public_constants_json",
    "hele_shaw_permeability",
    "load_pde_constants",
    "load_pde_payload",
    "plane_stress_lame",
    "render_pde_constants_python_literal",
]
