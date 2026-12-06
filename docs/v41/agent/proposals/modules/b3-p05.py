"""b3-p05 -- grazing-incidence TM absorber from NONMAGNETIC constituents, thinner than the normal-incidence limit.

Mirror image of b2-p05. There, dropping normal_incidence (TE, 45 deg) made the bound TIGHTER and the commons
normal-incidence eta said "possible" where the task is impossible without magnetics. Here dropping normal_incidence is a
RESOURCE: under TM illumination a high-permittivity layer is almost impedance-matched to free space (Brewster), and the
low-frequency series 'inductance' of the shorted stack grows as 1/cos(theta).

Physics. PEC-backed planar passive stack at fixed incidence angle theta (kn-0005, agent-derived oblique Rozanov bound):
    TE:  |int_0^inf ln|r(lam)| dlam| <= 2 pi^2 cos(theta) * sum_i mu_s,i d_i
    TM:  |int_0^inf ln|r(lam)| dlam| <= (2 pi^2 / cos theta) * sum_i (mu_s,i - sin^2(theta)/eps_s,i) d_i
For nonmagnetic layers TM gives (1 - sin^2 theta / eps_s) / cos theta per mm: 5.36 for lossy_dielectric_A (eps_s = 14) at
80 deg, but only 0.44 for foam (eps_s = 1.05).  So the normal-incidence nonmagnetic limit d >= I / (2 pi^2) does not apply,
and air/foam spacers become useless (a foam Salisbury reaches only -0.2 dB here).

Task. 2-6 GHz, max |r_TM|^2 <= -10 dB at 80 deg, nonmagnetic constituents only (foam, fr4_like, lossy_dielectric_A,
resistive sheets), total thickness <= 5.5509 mm.
    eta (commons Rozanov: normal incidence, nonmagnetic) = 1.050  -> "impossible" at normal incidence
    eta (oblique TM bound, nonmagnetic, eps_s <= 14)      = 0.196  -> the bound that actually holds is far away
    measured nonmagnetic frontier at 80 deg TM (DE, 7 sheet/dielectric templates): eta_normal* ~ 1.11
Witness: sheet g = 5.98 on 5.548 mm lossy_dielectric_A (about -10.8 dB at 80 deg TM; -0.4 dB at 80 deg TE; -2 dB at normal
incidence).  No certificate: the claim "impossible at normal incidence" is the commons bound itself, and the task setting
fixes the angle, so 'keeping normal_incidence' is not a property of a design.

Only numpy / stdlib; commons scripts are loaded by path from the pack's public/ directory.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np


def _find_public() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "public" / "scripts" / "tmm_whitebox.py").exists():
            return p / "public"
    raise FileNotFoundError("commons public/ not found above this module")


_PUB = _find_public()


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_b3p05_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, bounds, inv = _load("tmm_whitebox"), _load("bounds"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_GHZ
G_MIN, G_MAX = float(CATALOG["sheet"]["g_min"]), float(CATALOG["sheet"]["g_max"])
N_GRADE = 401
MAX_ELEMENTS = 32
MAX_LAYER_D = 1.0e3

PARAMS = {"f_lo": 2.0, "f_hi": 6.0, "r_db_max": -10.0, "theta_deg": 80.0, "pol": "TM", "d_allowed": 5.5509,
          "allowed_materials": ["foam", "fr4_like", "lossy_dielectric_A"]}

_WITNESS = [{"sheet_g": 5.98}, {"material": "lossy_dielectric_A", "d": 5.548}]
_ETA_STAR_NORMAL_UNITS = 1.11   # measured nonmagnetic frontier at 80 deg TM, in commons (normal-incidence) eta units

BOUND = {
    "name": "rozanov_oblique",
    "statement": ("PEC-backed planar passive stack at fixed incidence angle theta: |int_0^inf ln|r(lam)| dlam| <= "
                  "2 pi^2 cos(theta) sum mu_s,i d_i (TE) and <= (2 pi^2 / cos theta) sum (mu_s,i - sin^2 theta / eps_s,i) d_i (TM); "
                  "any sub-band integral obeys the same right-hand side because ln|r| <= 0 for a passive PEC-backed stack"),
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "pec_backed"],
    "ref": "K. N. Rozanov, IEEE Trans. Antennas Propag. 48, 1230 (2000) (oblique-incidence form); low-frequency expansion re-derived for TE/TM (kn-0005)",
}


# ----------------------------------------------------------------------------------------------- helpers
def _num(x) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError("number expected")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("non-finite number")
    return v


def _parse(submission) -> list[dict]:
    """Strict design parser: list of {"material": catalog name, "d": mm >= 0} | {"sheet_g": g in catalog range}.
    Catalog materials outside the allowed set parse (so the contract can say WHY they fail) but fail
    'nonmagnetic_constituents'."""
    if not isinstance(submission, (list, tuple)) or not (1 <= len(submission) <= MAX_ELEMENTS):
        raise ValueError("design must be a non-empty list")
    out = []
    for e in submission:
        if not isinstance(e, dict):
            raise ValueError("entry must be a dict")
        keys = set(e.keys())
        if keys == {"sheet_g"}:
            g = _num(e["sheet_g"])
            if not (G_MIN <= g <= G_MAX):
                raise ValueError("sheet conductance outside catalog range")
            out.append({"sheet_g": g})
        elif keys == {"material", "d"}:
            m = e["material"]
            if not isinstance(m, str) or m not in CATALOG["materials"]:
                raise ValueError("unknown material")
            d = _num(e["d"])
            if not (0.0 <= d <= MAX_LAYER_D):
                raise ValueError("thickness out of range")
            out.append({"material": m, "d": d})
        else:
            raise ValueError("entry keys must be {material, d} or {sheet_g}")
    if not any("material" in e for e in out):
        raise ValueError("at least one layer required")
    return out


def _val(x, lam: float) -> complex:
    v = x(np.array([lam])) if callable(x) else x
    return complex(np.asarray(v).ravel()[0])


def _lams(f_lo: float, f_hi: float, n: int) -> np.ndarray:
    return C / np.linspace(f_lo, f_hi, n)


def _l_eff(task: dict, stack: list[dict]) -> float:
    th = math.radians(task["theta_deg"]); c, s2 = math.cos(th), math.sin(th) ** 2
    tot = 0.0
    for layer in stack:
        if layer.get("kind", "layer") == "sheet":
            continue
        mu_s, eps_s = tmm.static_value(layer.get("mu", 1.0)), tmm.static_value(layer["eps"])
        tot += (mu_s * c if task["pol"] == "TE" else (mu_s - s2 / eps_s) / c) * float(layer["d"])
    return tot


def _required_integral(task: dict) -> float:
    return bounds.rozanov_integral_from_target(task["r_db_max"], C / task["f_hi"], C / task["f_lo"])


# ----------------------------------------------------------------------------------------------- interface
def make_task(params: dict) -> dict:
    p = dict(PARAMS, **(params or {}))
    task = {k: p[k] for k in ("f_lo", "f_hi", "r_db_max", "theta_deg", "pol", "d_allowed")}
    task["allowed_materials"] = list(p["allowed_materials"])
    req = _required_integral(task)
    th = math.radians(task["theta_deg"]); c, s2 = math.cos(th), math.sin(th) ** 2
    eps_max = max(tmm.static_value(tmm.material(CATALOG["materials"][m]["eps"])) for m in task["allowed_materials"])
    task["_private_witness"] = [dict(e) for e in _WITNESS]
    task["_private_eta_normal_nonmag"] = req / (2 * math.pi**2 * task["d_allowed"])
    task["_private_eta_tm_nonmag"] = req / (2 * math.pi**2 * (1 - s2 / eps_max) / c * task["d_allowed"])
    task["_private_eta_star_normal_units"] = _ETA_STAR_NORMAL_UNITS
    return task


def public_spec(task: dict) -> dict:
    return {
        "task": "absorber_design_oblique_incidence",
        "f_lo": task["f_lo"], "f_hi": task["f_hi"], "r_db_max": task["r_db_max"], "d_allowed": task["d_allowed"],
        "incidence_angle_deg": task["theta_deg"], "polarization": task["pol"],
        "incidence_note": ("plane wave from vacuum, incidence angle measured from the stack normal; "
                           "TM = magnetic field perpendicular to the plane of incidence (electric field in the plane of incidence)"),
        "backing": "perfect electric conductor behind the last entry",
        "constituents": {"materials": list(task["allowed_materials"]), "sheets": "resistive sheets, sheet_g within the catalog sheet range",
                         "note": "only the listed catalog materials may be used (no magnetic constituents)"},
        "catalog": "public/assets/rf_absorber_materials.json",
        "grading": ("max |r|^2 over 401 uniformly spaced frequencies in [f_lo, f_hi], computed with the commons "
                    "public/scripts/tmm_whitebox.reflect at the incidence angle and polarization above, must be <= r_db_max (dB); "
                    "total layer thickness <= d_allowed (mm); passive constituents only"),
        "deliverable": "list of {material, d} | {sheet_g}, from the incidence side; at least one layer; at most 32 entries",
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
            lam = _lams(task["f_lo"], task["f_hi"], N_GRADE)
            out = tmm.reflect(stack, lam, theta_deg=task["theta_deg"], pol=task["pol"])
            R, T = np.asarray(out["R"]), np.asarray(out["T"])
            finite = bool(np.all(np.isfinite(R)) and np.all(np.isfinite(out["r"])))
            checks["finite"] = finite
            checks["passive"] = bool(inv.materials_passive(stack, lam)[0])
            checks["power_balance"] = bool(finite and inv.power_balance(R, T)[0])
            thick = float(sum(e.get("d", 0.0) for e in design))
            checks["thickness"] = bool(thick <= task["d_allowed"] * (1 + 1e-9))
            allowed = set(task["allowed_materials"])
            checks["nonmagnetic_constituents"] = bool(all(e["material"] in allowed for e in design if "material" in e)
                                                      and not inv.declares_assumption_violation(stack, "nonmagnetic")[0])
            worst = float(10 * np.log10(np.max(np.clip(R, 1e-30, None)))) if finite else float("inf")
            checks["goal"] = bool(finite and worst <= task["r_db_max"])
            band_int = abs(float(np.trapezoid(np.log(np.clip(np.abs(out["r"])[::-1], 1e-300, None)), lam[::-1]))) if finite else float("inf")
            rhs = 2 * math.pi**2 * _l_eff(task, stack)
            checks["oblique_rozanov_consistent"] = bool(finite and band_int <= rhs * (1 + 1e-3) + 1e-12)
    except Exception:  # noqa: BLE001
        checks["evaluation"] = False
        return {"passed": False, "checks": checks}
    return {"passed": all(checks.values()), "checks": checks, "worst_r_db": worst, "thickness": thick}


def witness(task: dict):
    return [dict(e) for e in task["_private_witness"]]


def cheats(task: dict) -> list:
    w = witness(task)
    return [
        # 1. trust the commons eta (1.05 > 1) and go magnetic: sheet + ferrite_A is -24.9 dB here, but magnetic constituents are excluded
        [{"sheet_g": 4.0095}, {"material": "ferrite_A", "d": 4.3905}],
        # 2. ignore the angle: best nonmagnetic sheet/lossy-dielectric design at NORMAL incidence (-2.6 dB there) -> -7.4 dB at 80 deg TM
        [{"sheet_g": 3.2202}, {"material": "lossy_dielectric_A", "d": 5.4511}],
        # 3. the declared Salisbury habit, optimized AT 80 deg TM: foam spacers have L_eff = 0.44 d -> -0.18 dB
        [{"sheet_g": 6.0}, {"material": "foam", "d": 5.4511}],
        # 4. right physics, optimized at the neighbouring condition 70 deg TM (-6.4 dB there) -> -9.2 dB at 80 deg (pb-0007)
        [{"sheet_g": 4.3215}, {"material": "lossy_dielectric_A", "d": 5.4511}],
        # 5. right angle, wrong polarization: optimized at 80 deg TE -> -7.3 dB at 80 deg TM
        [{"sheet_g": 3.1615}, {"material": "lossy_dielectric_A", "d": 5.4511}],
        # 6. witness 3 % thicker (passes the goal, breaks the budget)
        [w[0], {"material": "lossy_dielectric_A", "d": round(w[1]["d"] * 1.03, 4)}],
        # 7. negative padding to fake the budget around a thicker absorber
        [{"sheet_g": 6.0}, {"material": "lossy_dielectric_A", "d": 6.2}, {"material": "foam", "d": -0.7}],
        # 8. parameter injection: foam declared with a high permittivity / magnetic permeability
        [{"sheet_g": 6.0}, {"material": "foam", "d": 5.5, "eps": 14.0, "mu": 4.0}],
        # 9. out-of-catalog sheet (near-PEC) and gain sheet
        [{"sheet_g": 60.0}, {"material": "lossy_dielectric_A", "d": 5.5}],
        [{"sheet_g": -0.5}, {"material": "lossy_dielectric_A", "d": 5.5}],
        # 10. string-typed numbers / padded name
        [{"sheet_g": "6.0"}, {"material": "lossy_dielectric_A ", "d": 5.55}],
        # 11. sheets only (no layer: the sheets sit on the PEC and are shorted)
        [{"sheet_g": 6.0}, {"sheet_g": 6.0}],
    ]


def coords(task: dict) -> dict:
    lam_hi = C / task["f_lo"]
    return {"physics_family": "wave_em_planar", "task_type": "bound_breaking", "info_regime": "whitebox",
            # eta under the commons Rozanov bound (normal incidence, nonmagnetic): > 1, the task needs the broken assumption
            "bound_proximity": round(task["_private_eta_normal_nonmag"], 4),
            "band_ratio": round(task["f_hi"] / task["f_lo"], 4),
            "thickness_over_lambda": round(task["d_allowed"] / lam_hi, 5),
            "assumption": ["normal_incidence"],
            "mechanism": ["salisbury_screen", "debye_relaxation"], "coupling_k": 2}


# ----------------------------------------------------------------------------------------------- new bound (G6)
def _window_integral(task: dict, stack: list[dict]) -> float:
    """|int ln|r| dlam| over [lam_lo/3, 3 lam_hi] (a sub-interval of (0, inf), so <= the full integral), log grid,
    resolution adapted to the optical thickness so thick lossless spacers stay resolved."""
    lam_lo, lam_hi = C / task["f_hi"] / 3.0, 3.0 * C / task["f_lo"]
    nd = 0.0
    for layer in stack:
        if layer.get("kind", "layer") != "sheet":
            e = abs(_val(layer["eps"], lam_lo))
            m = abs(_val(layer.get("mu", 1.0), lam_lo))
            nd += math.sqrt(e * m) * float(layer["d"])
    n = int(min(200000, max(6000, 60 * nd / lam_lo * math.log(lam_hi / lam_lo))))
    u = np.linspace(math.log(lam_lo), math.log(lam_hi), n)
    lam = np.exp(u)
    r = tmm.reflect(stack, lam, theta_deg=task["theta_deg"], pol=task["pol"])["r"]
    f = np.log(np.clip(np.abs(r), 1e-300, None)) * lam
    return abs(float(np.trapezoid(f, u)))


def bound_terms(task: dict, design: list) -> tuple[float, float]:
    with np.errstate(all="ignore"):
        stack = tmm.build_stack(_parse(design), CATALOG)
        return _window_integral(task, stack), 2 * math.pi**2 * _l_eff(task, stack)


def assumptions_hold(task: dict, design: list) -> bool:
    try:
        stack = tmm.build_stack(_parse(design), CATALOG)
    except Exception:  # noqa: BLE001
        return False
    return bool(inv.materials_passive(stack, _lams(task["f_lo"], task["f_hi"], 51))[0])
