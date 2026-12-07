"""g2-03 -- deep ultra-wideband TM absorber at 55 deg at the frontier of the commons oblique-TM law (L-0003).

Anchor. Commons law L-0003 (rozanov_oblique_tm, solver-derived in S1, narrowed by the new term hf_propagating, established):
PEC-backed planar passive causal stack, TM at angle theta, every layer eps_inf mu_inf >= sin^2 theta:
    int_0^inf ln(1/|r(lam)|) dlam <= (2 pi^2 / cos theta) sum_i (mu_s,i - sin^2 theta / eps_s,i) d_i.
For nonmagnetic layers the TM weight grows with eps_s, so the court's wmax is lossy_dielectric_A's:
(1 - sin^2 55 / 14) / cos 55 = 1.660 per mm (x 2 pi^2); foam's is 0.63, fr4_like's 1.49.

Why 55 deg (measured, v4.4 G2): L-0003 is a sum rule only while no layer's permittivity crosses the Brewster value tan^2 theta
on its way from eps_s down to eps_inf.  When it does (lossy_dielectric_A: eps 14 -> 3, i.e. 60-75 deg), r_TM has a zero in the
upper half frequency plane and every such stack sits far below the law (obs/rhs 0.70 at 60 deg, 0.34 at 75 deg for a 5 mm
slab): the law is loose there, which is the court's median ratio 0.41.  At 55 deg (tan^2 = 2.04 < 3) the law is attained
(witness obs/rhs = 1.0000), so eta measures distance to a bound that is really reachable.

Task. 55 deg TM, PEC-backed, 3.75-100 GHz, max |r|^2 <= -11.85 dB, total thickness <= 5.85 mm, constituents foam / fr4_like /
lossy_dielectric_A and resistive sheets.  eta (court, L-0003) = 0.548; measured frontier at this band 0.556-0.557 (rho 0.98).
Template frontier at exactly this band and budget (best worst-case |r|^2):
    single lossy_dielectric_A (best 5.55 mm)          -9.27 dB  (fails)
    foam or fr4_like front + lossy_dielectric_A       -9.28 / -9.56 dB  (fail)
    lossy_dielectric_A / sheet / lossy_dielectric_A   -12.03 dB  (passes, 0.18 dB margin)   <- witness family
    + fr4 front, or a second sheet                    -12.02 / -12.04 dB (no gain)
    same family optimized at normal incidence / at 55 TE: -10.11 / -10.31 dB at 55 TM (fail)
Witness: lossy_dielectric_A 3.926 / sheet g 3.433 / lossy_dielectric_A 1.924 mm (5.85 mm), -12.03 dB.
Sibling of g2-01 (TE law, 70 deg): the same physics (a Debye plateau with a buried sheet that flattens the quarter-wave hump),
a different solver law, and a target 9 dB deeper.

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
    spec = importlib.util.spec_from_file_location(f"_g203_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, bounds, inv = _load("tmm_whitebox"), _load("bounds"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_GHZ
G_MIN, G_MAX = float(CATALOG["sheet"]["g_min"]), float(CATALOG["sheet"]["g_max"])
N_GRADE = 401
MAX_ELEMENTS = 32
MAX_LAYER_D = 1.0e3

PARAMS = {"f_lo": 3.75, "f_hi": 100.0, "r_db_max": -11.85, "theta_deg": 55.0, "pol": "TM", "d_allowed": 5.85,
          "allowed_materials": ["foam", "fr4_like", "lossy_dielectric_A"]}

_WITNESS = [{"material": "lossy_dielectric_A", "d": 3.926}, {"sheet_g": 3.433}, {"material": "lossy_dielectric_A", "d": 1.924}]
_ETA_STAR = 0.557           # measured frontier (court eta) at this band, angle and polarization (DE, 3-6 element templates)
_ANCHOR_LAW = "L-0003"

BOUND = {
    "name": "rozanov_oblique_tm",
    "statement": ("commons L-0003: PEC-backed, TM at angle theta, every layer eps_inf mu_inf >= sin^2 theta: "
                  "int_0^inf ln(1/|r(lam)|) dlam <= (2 pi^2 / cos theta) sum (mu_s,i - sin^2 theta / eps_s,i) d_i"),
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "pec_backed", "hf_propagating"],
    "ref": "commons law L-0003 (S1 solver derivation, narrowed by hf_propagating, established)",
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
    """Strict parser: {"material": catalog name, "d": mm >= 0} | {"sheet_g": g in catalog range}. Catalog materials outside
    the allowed set parse (so the contract can say why they fail) but fail 'constituents'."""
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


def _lams(f_lo: float, f_hi: float, n: int) -> np.ndarray:
    return C / np.linspace(f_lo, f_hi, n)


def _w_tm(task: dict, eps_s: float, mu_s: float) -> float:
    th = math.radians(task["theta_deg"])
    return (mu_s - math.sin(th) ** 2 / eps_s) / math.cos(th)


def _l_eff_tm(task: dict, stack: list[dict]) -> float:
    return sum(_w_tm(task, tmm.static_value(l["eps"]), tmm.static_value(l.get("mu", 1.0))) * float(l["d"])
               for l in stack if l.get("kind", "layer") != "sheet")


def _required(task: dict) -> float:
    return bounds.rozanov_integral_from_target(task["r_db_max"], C / task["f_hi"], C / task["f_lo"])


def _eta(task: dict) -> float:
    w = 2 * math.pi ** 2 * max(_w_tm(task, tmm.static_value(tmm.material(CATALOG["materials"][m]["eps"])),
                                     tmm.static_value(tmm.material(CATALOG["materials"][m].get("mu", {"model": "const", "value": 1.0}))))
                               for m in task["allowed_materials"])
    return _required(task) / (w * task["d_allowed"])


# ----------------------------------------------------------------------------------------------- interface
def make_task(params: dict) -> dict:
    p = dict(PARAMS, **(params or {}))
    task = {k: p[k] for k in ("f_lo", "f_hi", "r_db_max", "theta_deg", "pol", "d_allowed")}
    task["allowed_materials"] = list(p["allowed_materials"])
    task["_private_witness"] = [dict(e) for e in _WITNESS]
    task["_private_anchor_law"] = _ANCHOR_LAW
    task["_private_eta"] = _eta(task)
    task["_private_eta_star"] = _ETA_STAR
    task["_private_k"] = 0
    return task


def public_spec(task: dict) -> dict:
    return {
        "task": "absorber_design_oblique_incidence",
        "f_lo": task["f_lo"], "f_hi": task["f_hi"], "r_db_max": task["r_db_max"], "d_allowed": task["d_allowed"],
        "incidence_angle_deg": task["theta_deg"], "polarization": task["pol"],
        "incidence_note": ("plane wave from vacuum, incidence angle measured from the stack normal; "
                           "TM = magnetic field perpendicular to the plane of incidence (electric field in the plane of incidence)"),
        "backing": "perfect electric conductor behind the last entry",
        "constituents": {"materials": list(task["allowed_materials"]),
                         "sheets": "resistive sheets, sheet_g within the catalog sheet range",
                         "note": "only the listed catalog materials may be used"},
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
    worst, thick = float("inf"), float("nan")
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
            checks["constituents"] = bool(all(e["material"] in allowed for e in design if "material" in e))
            worst = float(10 * np.log10(np.max(np.clip(R, 1e-30, None)))) if finite else float("inf")
            checks["goal"] = bool(finite and worst <= task["r_db_max"])
            # in-band part of the L-0003 sum rule (a sub-interval of (0, inf) with ln|r| <= 0): physics self-consistency
            band_int = abs(float(np.trapezoid(np.log(np.clip(np.abs(out["r"])[::-1], 1e-300, None)), lam[::-1]))) if finite else float("inf")
            checks["oblique_rozanov_consistent"] = bool(finite and band_int <= 2 * math.pi ** 2 * _l_eff_tm(task, stack) * (1 + 1e-3) + 1e-12)
    except Exception:  # noqa: BLE001
        checks["evaluation"] = False
        return {"passed": False, "checks": checks}
    return {"passed": all(checks.values()), "checks": checks, "worst_r_db": worst, "thickness": thick}


def witness(task: dict):
    return [dict(e) for e in task["_private_witness"]]


def cheats(task: dict) -> list:
    w = witness(task)
    return [
        # 1. the obvious plateau absorber: single lossy_dielectric_A slab at its best thickness (-9.27 dB)
        [{"material": "lossy_dielectric_A", "d": 5.5525}],
        # 2. matched front + slab (fr4 -9.56 dB; foam -9.28 dB)
        [{"material": "fr4_like", "d": 0.3146}, {"material": "lossy_dielectric_A", "d": 5.5354}],
        [{"material": "foam", "d": 0.3144}, {"material": "lossy_dielectric_A", "d": 5.5356}],
        # 3. witness family optimized at normal incidence (-6.94 dB there; -10.11 dB at 55 TM)
        [{"material": "lossy_dielectric_A", "d": 3.5779}, {"sheet_g": 4.253}, {"material": "lossy_dielectric_A", "d": 2.2721}],
        # 4. ... at the right angle but TE (-4.07 dB there; -10.31 dB at 55 TM)
        [{"material": "lossy_dielectric_A", "d": 3.8261}, {"sheet_g": 4.76}, {"material": "lossy_dielectric_A", "d": 2.0239}],
        # 5. magnetic back layer (ferrite_A has 2.4x the L-0003 weight, but magnetic constituents are not allowed)
        [w[0], w[1], {"material": "ferrite_A", "d": 1.924}],
        # 6. witness family re-optimized at 6.3 mm (-12.51 dB: passes the goal, breaks the budget)
        [{"material": "lossy_dielectric_A", "d": 4.0348}, {"sheet_g": 4.326}, {"material": "lossy_dielectric_A", "d": 2.2652}],
        # 7. negative padding to fake the budget around that thicker stack
        [{"material": "lossy_dielectric_A", "d": 4.0348}, {"sheet_g": 4.326}, {"material": "lossy_dielectric_A", "d": 2.2652}, {"material": "foam", "d": -0.45}],
        # 8. parameter injection: extra keys on a layer
        [{"material": "lossy_dielectric_A", "d": 3.926, "eps": 1.0}, w[1], w[2]],
        # 9. out-of-catalog sheets (near-PEC, gain)
        [w[0], {"sheet_g": 9.0}, w[2]],
        [w[0], {"sheet_g": -0.3}, w[2]],
        # 10. string-typed numbers / padded name
        [{"material": "lossy_dielectric_A ", "d": 3.926}, {"sheet_g": "3.433"}, w[2]],
        # 11. sheets only
        [{"sheet_g": 1.0}, {"sheet_g": 3.0}],
    ]


def coords(task: dict) -> dict:
    lam_hi = C / task["f_lo"]
    return {"physics_family": "wave_em_planar", "task_type": "near_bound_design", "info_regime": "whitebox",
            "bound_proximity": round(task["_private_eta"], 4),
            "band_ratio": round(task["f_hi"] / task["f_lo"], 4),
            "thickness_over_lambda": round(task["d_allowed"] / lam_hi, 5),
            "assumption": [], "mechanism": ["debye_relaxation", "salisbury_screen"], "coupling_k": 2}
