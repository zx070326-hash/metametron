"""a2-o01 -- grazing-incidence (80 deg) rigid-backed acoustic absorber thinner than the normal-incidence limit

Acoustic mirror of the EM b3-p05. 0.5-4 kHz, max |r|^2 <= -6 dB at 80 deg, rigid wall, total thickness <= 12 mm, porous
materials and micro-perforated panels only. The commons law (normal incidence) would say eta = 1.26 -- 'impossible' -- but it
does not apply (normal_incidence is violated: k = 1 under commons_0). A porous layer is viscous (static density infinite), so
at angle theta its weight is 2 pi^2 kappa_s / cos(theta) per mm (5.8x at 80 deg; the dual of the EM TM form with eps_s = inf):
eta = 0.22 under that law. Witness (DE): MPP(6, 20) / fiber_B 0.235 / MPP(1.138, 20) / felt_C 11.765 -> -6.49 dB.

Only numpy / stdlib; commons scripts are loaded by path from the pack's public/ directory.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np


def _find_public() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "public" / "scripts" / "tmm_acoustic.py").exists():
            return p / "public"
    raise FileNotFoundError("commons public/ not found above this module")


_PUB = _find_public()


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_a2o01_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, inv = _load("tmm_acoustic"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_KHZ
R_MIN, R_MAX = float(CATALOG["sheet"]["r_min"]), float(CATALOG["sheet"]["r_max"])
M_MIN, M_MAX = float(CATALOG["sheet"]["m_min"]), float(CATALOG["sheet"]["m_max"])
N_GRADE = 401
MAX_ELEMENTS = 16
MAX_LAYER_D = 1.0e3

PARAMS = {"f_lo": 0.5, "f_hi": 4.0, "r_db_max": -6.0, "theta_deg": 80.0, "d_allowed": 12.0, "allowed_materials": ["foam_A", "fiber_B", "felt_C"]}
_WITNESS = [{"mpp_r": 6.0, "mpp_m": 20.0}, {"material": "fiber_B", "d": 0.235}, {"mpp_r": 1.138, "mpp_m": 20.0}, {"material": "felt_C", "d": 11.765}]


def _num(x) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError("number expected")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("non-finite number")
    return v


def _parse(submission) -> list[dict]:
    if not isinstance(submission, (list, tuple)) or not (1 <= len(submission) <= MAX_ELEMENTS):
        raise ValueError("design must be a non-empty list")
    out = []
    for e in submission:
        if not isinstance(e, dict):
            raise ValueError("entry must be a dict")
        keys = set(e.keys())
        if keys == {"mpp_r", "mpp_m"}:
            r, m = _num(e["mpp_r"]), _num(e["mpp_m"])
            if not (R_MIN <= r <= R_MAX and M_MIN <= m <= M_MAX):
                raise ValueError("panel outside catalog range")
            out.append({"mpp_r": r, "mpp_m": m})
        elif keys == {"material", "d"}:
            mat = e["material"]
            if not isinstance(mat, str) or mat not in CATALOG["materials"]:
                raise ValueError("unknown material")
            d = _num(e["d"])
            if not (0.0 <= d <= MAX_LAYER_D):
                raise ValueError("thickness out of range")
            out.append({"material": mat, "d": d})
        else:
            raise ValueError("entry keys must be {material, d} or {mpp_r, mpp_m}")
    if not any("material" in e for e in out):
        raise ValueError("at least one layer required")
    return out


def make_task(params: dict) -> dict:
    p = dict(PARAMS, **(params or {}))
    task = {k: p[k] for k in ("f_lo", "f_hi", "r_db_max", "theta_deg", "d_allowed")}
    task["allowed_materials"] = list(p["allowed_materials"])
    task["_private_witness"] = [dict(e) for e in _WITNESS]
    return task


def public_spec(task: dict) -> dict:
    return {
        "task": "acoustic_absorber_design_oblique_incidence",
        "f_lo": task["f_lo"], "f_hi": task["f_hi"], "r_db_max": task["r_db_max"], "d_allowed": task["d_allowed"],
        "incidence_angle_deg": task["theta_deg"],
        "incidence_note": "plane sound wave from air, incidence angle measured from the stack normal",
        "backing": "rigid wall behind the last entry",
        "constituents": {"materials": list(task["allowed_materials"]),
                          "sheets": "micro-perforated panels {mpp_r, mpp_m} within the catalog sheet range"},
        "catalog": "public/assets/acoustic_materials.json",
        "grading": ("max |r|^2 over 401 uniformly spaced frequencies in [f_lo, f_hi] (kHz), computed with the commons "
                    "public/scripts/tmm_acoustic.reflect(stack, lam, theta_deg=incidence_angle_deg) (rigid exit), must be <= r_db_max (dB); "
                    "total layer thickness <= d_allowed (mm); passive constituents only"),
        "deliverable": "list of {material, d} | {mpp_r, mpp_m}, from the incidence side; at least one layer; at most 16 entries",
    }


def verify(task: dict, submission) -> dict:
    checks: dict[str, bool] = {"parse": False}
    try:
        design = _parse(submission)
    except Exception:  # noqa: BLE001
        return {"passed": False, "checks": checks}
    checks["parse"] = True
    try:
        with np.errstate(all="ignore"):
            stack = tmm.build_stack(design, CATALOG)
            lam = C / np.linspace(task["f_lo"], task["f_hi"], N_GRADE)
            out = tmm.reflect(stack, lam, theta_deg=task["theta_deg"])
            R = np.asarray(out["R"], float)
            finite = bool(np.all(np.isfinite(R)))
            checks["finite"] = finite
            checks["passive"] = bool(inv.materials_passive(stack, lam)[0])
            checks["thickness"] = bool(float(sum(e.get("d", 0.0) for e in design)) <= task["d_allowed"] * (1 + 1e-9))
            allowed = set(task["allowed_materials"])
            checks["constituents"] = bool(all(e["material"] in allowed for e in design if "material" in e))
            worst = float(10 * np.log10(max(float(np.max(R)), 1e-30))) if finite else float("inf")
            checks["goal"] = bool(finite and worst <= task["r_db_max"])
    except Exception:  # noqa: BLE001
        return {"passed": False, "checks": checks}
    return {"passed": all(checks.values()), "checks": checks, "worst_db": worst}
