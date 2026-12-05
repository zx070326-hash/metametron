"""Standalone executable metamaterials dispersion & catalog library (`materials_lib.py`).

Reads `../assets/materials.json` directly with ZERO `metron` imports so it works
identically inside Harbor `/app/domain_pack/scripts/` and Generator engines.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ASSETS_JSON_PATH = Path(__file__).resolve().parent.parent / "assets" / "materials.json"


@dataclass(frozen=True)
class MaterialRecord:
    """One literature-cited public metamaterial constituent record."""

    material_id: str
    category: str
    name: str
    formula: str
    citation: str
    properties: dict[str, Any]
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "material_id": self.material_id,
            "category": self.category,
            "name": self.name,
            "formula": self.formula,
            "citation": self.citation,
            "properties": self.properties,
            "notes": self.notes,
        }


@lru_cache(maxsize=1)
def load_materials_payload() -> dict[str, Any]:
    """Load the raw Tier 3 `assets/materials.json` catalog."""
    return json.loads(ASSETS_JSON_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_materials_catalog() -> dict[str, MaterialRecord]:
    """Return `{material_id: MaterialRecord}` parsed from `assets/materials.json`."""
    raw = load_materials_payload().get("materials") or {}
    out: dict[str, MaterialRecord] = {}
    for mid, rec in raw.items():
        out[str(mid)] = MaterialRecord(
            material_id=str(rec["material_id"]),
            category=str(rec["category"]),
            name=str(rec["name"]),
            formula=str(rec.get("formula", "")),
            citation=str(rec.get("citation", "")),
            properties=dict(rec.get("properties") or {}),
            notes=str(rec.get("notes", "")),
        )
    return out


CATALOG_VERSION: str = str(load_materials_payload().get("catalog_version", "3.0.0"))
DISPERSION_CONVENTIONS: dict[str, Any] = dict(load_materials_payload().get("dispersion_conventions") or {})
PUBLIC_MATERIAL_CATALOG: dict[str, MaterialRecord] = load_materials_catalog()


def list_public_materials(category: str | None = None) -> list[str]:
    """Return sorted material IDs, optionally filtered by `category`."""
    cat = load_materials_catalog()
    if category is None:
        return sorted(cat.keys())
    return sorted(mid for mid, rec in cat.items() if rec.category == category)


def get_public_material(material_id: str) -> MaterialRecord:
    """Lookup a public material record by canonical ID."""
    cat = load_materials_catalog()
    if material_id not in cat:
        raise KeyError(f"Unknown public material {material_id!r}. Available: {sorted(cat.keys())}")
    return cat[material_id]


def export_public_materials_json(material_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """Export solver-facing `public_materials.json` payload with exact literature constants."""
    cat = load_materials_catalog()
    selected = list(cat.keys()) if material_ids is None else list(dict.fromkeys(str(m) for m in material_ids))
    materials_map: dict[str, Any] = {}
    citations: list[str] = []
    for mid in selected:
        rec = get_public_material(mid)
        materials_map[mid] = rec.to_dict()
        if rec.citation and rec.citation not in citations:
            citations.append(rec.citation)
    return {
        "catalog_version": CATALOG_VERSION,
        "dispersion_conventions": dict(DISPERSION_CONVENTIONS),
        "material_ids": selected,
        "citations": citations,
        "materials": materials_map,
    }


def _format_py_literal(obj: Any, indent: int = 0) -> str:
    pad, next_pad = " " * indent, " " * (indent + 2)
    if obj is None:
        return "None"
    if isinstance(obj, bool):
        return "True" if obj else "False"
    if isinstance(obj, (int, float, str)):
        return repr(obj)
    if isinstance(obj, list):
        if not obj:
            return "[]"
        if all(isinstance(x, (int, float, str, bool, type(None))) for x in obj) and len(obj) <= 6:
            return "[" + ", ".join(_format_py_literal(x, 0) for x in obj) + "]"
        items = ",\n".join(f"{next_pad}{_format_py_literal(x, indent + 2)}" for x in obj)
        return f"[\n{items},\n{pad}]"
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        lines = [f"{next_pad}{repr(k)}: {_format_py_literal(obj[k], indent + 2)}" for k in sorted(obj.keys())]
        return "{\n" + ",\n".join(lines) + f",\n{pad}}}"
    return repr(obj)


def render_public_materials_python_literal(
    material_ids: Sequence[str] | None = None,
    *,
    var_name: str = "PUBLIC_MATERIALS",
) -> str:
    """Render an AST-safe pure-Python literal identical to `export_public_materials_json(...)['materials']`."""
    if not var_name.isidentifier():
        raise ValueError(f"Invalid Python identifier for var_name: {var_name!r}")
    payload = export_public_materials_json(material_ids)["materials"]
    return f"# Public literature material constants (catalog v{CATALOG_VERSION})\n{var_name} = {_format_py_literal(payload, indent=0)}\n"


def _eval_drude_lorentz_block(block: dict[str, Any], lam_arr: np.ndarray, *, fs_factor: float = 1.0) -> np.ndarray:
    e_ev = 1.239841984 / np.maximum(lam_arr, 1e-6)
    e_inf, wp = float(block.get("eps_inf", 1.0)), float(block.get("wp_ev", 0.0))
    gam = float(block.get("gamma_ev", 0.1)) * float(fs_factor)
    eps = np.full_like(lam_arr, complex(e_inf, 0.0), dtype=np.complex128)
    if wp > 0.0:
        eps = eps - (wp * wp) / (e_ev * e_ev + 1j * gam * e_ev)
    for osc in block.get("lorentz_oscillators", ()):
        f_j, w0, g_j = float(osc["f"]), float(osc["w0_ev"]), float(osc["g_ev"])
        eps = eps + (f_j * w0 * w0) / (w0 * w0 - e_ev * e_ev - 1j * g_j * e_ev)
    for ir in block.get("ir_oscillators", ()):
        s_ir, l0, g0 = float(ir["s"]), float(ir["lam_um"]), float(ir["gamma_um"])
        w, w0, gam_ir = 1.0 / np.maximum(lam_arr, 1e-6), 1.0 / l0, g0 / (l0 * l0)
        eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam_ir * w)
    return eps


def fuchs_sondheimer_factor(material_id: str, thickness_nm: float | None, *, enabled: bool = True) -> float:
    """Compute Fuchs-Sondheimer ultrathin-film scattering factor for metals/TCOs."""
    if not enabled or thickness_nm is None:
        return 1.0
    props = get_public_material(material_id).properties
    if props.get("model") != "drude_lorentz_metal":
        return 1.0
    mfp, p_spec = float(props.get("mfp_nm", 0.0)), float(props.get("p_spec", 0.2))
    if mfp <= 0.0:
        return 1.0
    d_eff = max(float(thickness_nm), 1.5)
    return 1.0 + 0.375 * (1.0 - p_spec) * (mfp / d_eff) + 0.18 * (mfp / d_eff) ** 1.25


def eval_optical_permittivity(
    material_id: str,
    lam_um: np.ndarray | Sequence[float] | float,
    *,
    temp_c: float = 25.0,
    ec_state: str = "bleached",
    phase_state: str = "amorphous",
    thickness_nm: float | None = None,
    use_fuchs_sondheimer: bool = True,
    lossless_dielectric: bool = False,
) -> np.ndarray:
    """Evaluate causal complex relative permittivity `eps(lam_um)` (`Im(eps) >= 0`)."""
    lam_arr = np.atleast_1d(np.asarray(lam_um, dtype=np.float64))
    props = get_public_material(material_id).properties
    model = props.get("model", "")

    if model == "drude_lorentz_metal":
        fs = fuchs_sondheimer_factor(material_id, thickness_nm, enabled=use_fuchs_sondheimer)
        return _eval_drude_lorentz_block(props, lam_arr, fs_factor=fs)

    if model == "sellmeier_phonon_dielectric":
        e_inf, uv_s, uv_l = float(props["eps_inf"]), float(props["uv_s"]), float(props["uv_lam_um"])
        n_real_sq = e_inf + uv_s / np.maximum(lam_arr * lam_arr - uv_l * uv_l, 0.025)
        if lossless_dielectric:
            return n_real_sq.astype(np.complex128)
        eps = (n_real_sq + 1j * float(props.get("k_bg", 1.0e-4))).astype(np.complex128)
        if "interband_edge_um" in props:
            edge, k_vis = float(props["interband_edge_um"]), float(props.get("interband_k_vis", 0.5))
            k_ib = k_vis / (1.0 + np.exp(-np.clip((edge - lam_arr) / (0.25 * edge), -20.0, 20.0)))
            eps = eps + 1j * (2.0 * np.sqrt(np.maximum(n_real_sq, 1.0)) * k_ib)
        for ir in props.get("ir_oscillators", ()):
            s_ir, l0, g0 = float(ir["s"]), float(ir["lam_um"]), float(ir["gamma_um"])
            w, w0, gam_ir = 1.0 / np.maximum(lam_arr, 1e-6), 1.0 / l0, g0 / (l0 * l0)
            eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam_ir * w)
        return eps

    if model == "thermochromic_mott":
        tc, wc = float(props["transition_temp_c"]), max(float(props["transition_width_c"]), 0.25)
        f_m = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, -(float(temp_c) - tc) / wc))))
        eps_c = _eval_drude_lorentz_block(props["cold_state"], lam_arr)
        eps_h = _eval_drude_lorentz_block(props["hot_state"], lam_arr)
        if f_m <= 1e-6:
            return eps_c
        if f_m >= 1.0 - 1e-6:
            return eps_h
        b = (2.0 - 3.0 * f_m) * eps_c + (3.0 * f_m - 1.0) * eps_h
        disc = np.sqrt(b * b + 8.0 * eps_c * eps_h)
        c1, c2 = 0.25 * (b + disc), 0.25 * (b - disc)
        both_real = (np.abs(np.imag(c1)) < 1e-12) & (np.abs(np.imag(c2)) < 1e-12)
        lin = (1.0 - f_m) * eps_c + f_m * eps_h
        return np.where(
            both_real,
            np.where(np.abs(c1 - lin) <= np.abs(c2 - lin), c1, c2),
            np.where(np.imag(c1) >= np.imag(c2), c1, c2),
        )

    if model == "phase_change_dual":
        key = "crystalline_state" if str(phase_state).lower().startswith("cryst") else "amorphous_state"
        return _eval_drude_lorentz_block(props[key], lam_arr)

    if model == "electrochromic_states":
        states = props["states"]
        if ec_state not in states:
            raise KeyError(f"Unknown electrochromic state {ec_state!r} for {material_id}. Available: {sorted(states.keys())}")
        return _eval_drude_lorentz_block(states[ec_state], lam_arr)

    if model == "rf_dielectric_spacer":
        er, td = float(props["eps_r_real"]), float(props["tan_delta"])
        return np.full_like(lam_arr, complex(er, er * td), dtype=np.complex128)

    raise ValueError(f"Material {material_id!r} (model={model!r}) is not an optical/RF dielectric model")


__all__ = [
    "ASSETS_JSON_PATH",
    "CATALOG_VERSION",
    "DISPERSION_CONVENTIONS",
    "PUBLIC_MATERIAL_CATALOG",
    "MaterialRecord",
    "eval_optical_permittivity",
    "export_public_materials_json",
    "fuchs_sondheimer_factor",
    "get_public_material",
    "list_public_materials",
    "load_materials_catalog",
    "load_materials_payload",
    "render_public_materials_python_literal",
]
