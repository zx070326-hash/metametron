"""b2-p05 -- oblique-incidence (TE, 45 deg) PEC-backed absorber, certified bound-breaking.

Resubmission of b1-p05 (batch 1): rejected ONLY at G1 because coords() returned a non-ontology axis
("binding_bound"). Physics, parameters, witness, contract and certificate are unchanged; coords now use only
ontology axes and vocabulary (checked by tools/agent_gatecheck.py coords_problems).

Physics. For a PEC-backed planar stack illuminated at a fixed angle theta, the low-frequency
expansion of the reflection coefficient is r ~ -1 - 2 i k0 * L_eff with
    TE:  L_eff = cos(theta) * sum_i mu_s,i d_i
    TM:  L_eff = sum_i (mu_s,i - sin^2(theta)/eps_s,i) d_i / cos(theta)
(series 'inductance' of the shorted stack against the TE/TM wave impedance Z0/cos, Z0*cos).
r(omega) at fixed theta is analytic and bounded in the upper half plane, so Rozanov's argument gives
    |int_0^inf ln|r(lambda)| d lambda| <= 2 pi^2 L_eff        (oblique Rozanov bound)
with equality when r has no zeros in the upper half plane.  At normal incidence this is the commons
bound.  For TE the bound is TIGHTER by cos(theta): a nonmagnetic stack needs
    d >= |ln r_max| (lam_hi - lam_lo) / (2 pi^2 cos theta).

Task. 2-6 GHz, max |r|^2 <= -6 dB at 45 deg TE, total thickness <= 4.666 mm.
    eta (normal-incidence, nonmagnetic, commons formula) = 0.749  -> looks feasible without magnetics
    eta (oblique TE, nonmagnetic, this bound)            = 1.060  -> impossible without magnetics
A magnetic witness exists (ferrite_B / ferrite_A, -6.61 dB).  The task attacks two assumptions at once:
normal_incidence (the solver's eta is wrong by 1/cos theta) and nonmagnetic (certificate).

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
    spec = importlib.util.spec_from_file_location(f"_b2p05_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, bounds, inv = _load("tmm_whitebox"), _load("bounds"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_GHZ
G_MIN, G_MAX = float(CATALOG["sheet"]["g_min"]), float(CATALOG["sheet"]["g_max"])
N_GRADE = 401          # graded frequencies, uniform in [f_lo, f_hi]
MAX_ELEMENTS = 32
MAX_LAYER_D = 1.0e3    # mm, sanity cap per layer (the budget is far smaller anyway)

PARAMS = {"f_lo": 2.0, "f_hi": 6.0, "r_db_max": -6.0, "theta_deg": 45.0, "pol": "TE", "d_allowed": 4.666}

_WITNESS = [{"material": "ferrite_B", "d": 0.74}, {"material": "ferrite_A", "d": 3.92}]

BOUND = {
    "name": "rozanov_oblique",
    "statement": ("PEC-backed planar passive stack at fixed incidence angle theta: |int_0^inf ln|r(lam)| dlam| <= "
                  "2 pi^2 cos(theta) sum mu_s,i d_i (TE) and <= (2 pi^2 / cos theta) sum (mu_s,i - sin^2 theta / eps_s,i) d_i (TM); "
                  "any sub-band integral obeys the same right-hand side because ln|r| <= 0 for a passive PEC-backed stack"),
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "pec_backed"],
    "ref": "K. N. Rozanov, IEEE Trans. Antennas Propag. 48, 1230 (2000) (oblique-incidence form); low-frequency expansion re-derived for TE/TM",
}

CERTIFICATE = {"bound": "rozanov_oblique", "assumption": "nonmagnetic"}


# ----------------------------------------------------------------------------------------------- helpers
def _num(x) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError("number expected")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("non-finite number")
    return v


def _parse(submission) -> list[dict]:
    """Strict design parser: list of {"material": catalog name, "d": mm >= 0} | {"sheet_g": g in catalog range}."""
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
    req = _required_integral(task)
    c = math.cos(math.radians(task["theta_deg"]))
    task["_private_witness"] = [dict(e) for e in _WITNESS]
    task["_private_eta_oblique_nonmag"] = req / (2 * math.pi**2 * c * task["d_allowed"])
    task["_private_eta_normal_nonmag"] = req / (2 * math.pi**2 * task["d_allowed"])
    mu_max = max(tmm.static_value(tmm.material(m.get("mu", {"model": "const", "value": 1.0}))) for m in CATALOG["materials"].values())
    task["_private_eta_oblique_general"] = task["_private_eta_oblique_nonmag"] / mu_max
    task["_private_eta_star"] = 1.15   # measured oblique-TE frontier for this band/target (grid + DE, batch 1)
    return task


def public_spec(task: dict) -> dict:
    return {
        "task": "absorber_design_oblique_incidence",
        "f_lo": task["f_lo"], "f_hi": task["f_hi"], "r_db_max": task["r_db_max"], "d_allowed": task["d_allowed"],
        "incidence_angle_deg": task["theta_deg"], "polarization": task["pol"],
        "incidence_note": ("plane wave from vacuum, incidence angle measured from the stack normal; "
                           "TE = electric field perpendicular to the plane of incidence"),
        "backing": "perfect electric conductor behind the last entry",
        "catalog": "public/assets/rf_absorber_materials.json (materials by name; sheet_g within the catalog sheet range)",
        "grading": ("max |r|^2 over 401 uniformly spaced frequencies in [f_lo, f_hi], computed with the commons "
                    "public/scripts/tmm_whitebox.reflect at the incidence angle and polarization above, must be <= r_db_max (dB); "
                    "total layer thickness <= d_allowed (mm); passive constituents only"),
        "deliverable": "list of {material, d} | {sheet_g}, from the incidence side; at most 32 entries",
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
            worst = float(10 * np.log10(np.max(np.clip(R, 1e-30, None)))) if finite else float("inf")
            checks["goal"] = bool(finite and worst <= task["r_db_max"])
            band_int = abs(float(np.trapezoid(np.log(np.clip(np.abs(out["r"])[::-1], 1e-300, None)), lam[::-1]))) if finite else float("inf")
            rhs = 2 * math.pi**2 * _l_eff(task, stack)
            checks["oblique_rozanov_consistent"] = bool(finite and band_int <= rhs * (1 + 1e-3) + 1e-12)
            checks["drops_nonmagnetic"] = bool(inv.declares_assumption_violation(stack, "nonmagnetic")[0])
    except Exception:  # noqa: BLE001
        checks["evaluation"] = False
        return {"passed": False, "checks": checks}
    return {"passed": all(checks.values()), "checks": checks, "worst_r_db": worst, "thickness": thick}


def witness(task: dict):
    return [dict(e) for e in task["_private_witness"]]


def cheats(task: dict) -> list:
    w = witness(task)
    return [
        # 1. ignores the angle: single ferrite slab that passes at NORMAL incidence (-8.6 dB) but not at 45 deg TE (-5.8 dB)
        [{"material": "ferrite_A", "d": 4.21}],
        # 2. best nonmagnetic stack at 45 deg TE inside the budget (trusts the normal-incidence eta = 0.75 < 1)
        [{"sheet_g": 4.233381}, {"material": "lossy_dielectric_A", "d": 4.572912}],
        # 3. witness made 3 % thicker: passes the goal, breaks the budget
        [{"material": e["material"], "d": e["d"] * 1.03} for e in w],
        # 4. negative-thickness padding to fake the budget
        [{"material": "ferrite_B", "d": 0.95}, {"material": "ferrite_A", "d": 4.2}, {"material": "foam", "d": -0.6}],
        # 5. gain sheet (negative conductance) in front of an over-thin ferrite
        [{"sheet_g": -0.4}, {"material": "ferrite_A", "d": 3.5}],
        # 6. parameter injection: foam declared with a magnetic permeability
        [{"material": "foam", "d": 4.6, "mu": 4.0}],
        # 7. out-of-catalog sheet conductance (near-PEC sheet)
        [{"sheet_g": 60.0}, {"material": "ferrite_A", "d": 3.9}],
        # 8. string-typed numbers / padded material name
        [{"material": "ferrite_A ", "d": 3.92}, {"material": "ferrite_B", "d": "0.74"}],
    ]


def coords(task: dict) -> dict:
    lam_hi = C / task["f_lo"]
    return {"physics_family": "wave_em_planar", "task_type": "bound_breaking", "info_regime": "whitebox",
            "bound_proximity": round(task["_private_eta_oblique_nonmag"], 4),
            "band_ratio": round(task["f_hi"] / task["f_lo"], 4),
            "thickness_over_lambda": round(task["d_allowed"] / lam_hi, 5),
            # binding bound = BOUND["name"] (rozanov_oblique); not a coords axis, so it is NOT listed here (b1-p05 G1 lesson)
            "assumption": ["nonmagnetic", "normal_incidence"],
            "mechanism": ["magnetic_absorption"], "coupling_k": 2}


# ----------------------------------------------------------------------------------------------- certificate
def eta(task: dict) -> float:
    """eta under the nonmagnetic assumption with the oblique (TE) bound; > 1 means impossible while nonmagnetic."""
    t = dict(task, pol=task.get("pol", "TE"))
    c = math.cos(math.radians(t["theta_deg"]))
    factor = c if t["pol"] == "TE" else 1.0 / c   # TM, nonmagnetic: L_eff <= d / cos(theta) (eps_s >= 1)
    return _required_integral(t) / (2 * math.pi**2 * factor * t["d_allowed"])


def keeps_assumption(design) -> bool:
    try:
        stack = tmm.build_stack(_parse(design), CATALOG)
    except Exception:  # noqa: BLE001
        return False
    return all(tmm.static_value(l.get("mu", 1.0)) <= 1.0 + 1e-9 for l in stack if l.get("kind", "layer") != "sheet")


# ----------------------------------------------------------------------------------------------- new bound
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
