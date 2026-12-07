"""g2-01 -- ultra-wideband grazing-TE absorber at the frontier of the commons oblique-TE law (L-0002).

Anchor. Commons law L-0002 (rozanov_oblique_te, solver-derived in S1, established): PEC-backed planar passive causal stack at
fixed angle theta, TE:  |int_0^inf ln|r(lam)| dlam| <= 2 pi^2 cos(theta) sum_i mu_s,i d_i.  It is a sum rule (attained by
minimum-phase stacks; every witness below sits at ratio 1.000).  Nonmagnetic constituents only, so every allowed layer has
the same weight 2 pi^2 cos(theta) per mm and the court's eta is the in-band share of the whole sum-rule budget:
    eta = |ln r_max| (lam_hi - lam_lo) / (2 pi^2 cos(theta) d_allowed).

Task. 70 deg TE, PEC-backed, 5-100 GHz, max |r|^2 <= -2.75 dB, total thickness <= 4.45 mm, constituents foam / fr4_like /
lossy_dielectric_A and resistive sheets.  eta (court, L-0002) = 0.600.

Why eta 0.60 and not 0.8 (measured, v4.4 G2): the catalog frontier on the court's eta is ~0.61-0.63 for EVERY template I
could find (DE over 1-12 element stacks of lossy_dielectric_A / fr4 / foam / sheets, 0-89 deg TE, f_hi up to 600 GHz).
Mechanism: a thick Debye layer is a 'plateau' absorber (front-face Fresnel level at high frequency, constant attenuation
per mm above f_relax); its in-band share is capped by (i) the non-flat plateau (dispersive front face + quarter-wave hump)
and (ii) the lambda^-4 dielectric-loss tail beyond lam_hi, whose weight is fixed by the second-moment sum rule
int f lam^2 dlam ~ (eps_s - 1) d^3.  A flat plateau with that tail caps the share at 0.75; the catalog reaches 0.63.
Thin magnetic (Debye-mu) absorbers cap at 0.32 (lambda^-2 tail).  So eta 0.8 has no witness in this catalog; this task is
published at rho = eta / eta* = 0.600 / 0.613 (frontier at this band and budget).

Template frontier at exactly this band and budget (70 deg TE, 5-100 GHz, d = 4.45 mm, best worst-case |r|^2):
    single lossy_dielectric_A (best d 3.9 mm)          -2.26 dB  (fails)
    fr4_like + lossy_dielectric_A                      -2.55 dB  (fails)
    lossy_dielectric_A / sheet / lossy_dielectric_A    -2.60 dB  (fails)
    fr4_like / lossy_dielectric_A / sheet / lossy_dA   -2.81 dB  (passes, 0.057 dB margin)   <- witness family
Witness: fr4 0.4116 / lossy_dielectric_A 3.1759 / sheet g 3.043 / lossy_dielectric_A 0.8623 mm (4.4498 mm), -2.807 dB on
the graded grid and on a 20001-point grid.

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
    spec = importlib.util.spec_from_file_location(f"_g201_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, bounds, inv = _load("tmm_whitebox"), _load("bounds"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_GHZ
G_MIN, G_MAX = float(CATALOG["sheet"]["g_min"]), float(CATALOG["sheet"]["g_max"])
N_GRADE = 401
MAX_ELEMENTS = 32
MAX_LAYER_D = 1.0e3

PARAMS = {"f_lo": 5.0, "f_hi": 100.0, "r_db_max": -2.75, "theta_deg": 70.0, "pol": "TE", "d_allowed": 4.45,
          "allowed_materials": ["foam", "fr4_like", "lossy_dielectric_A"]}

_WITNESS = [{"material": "fr4_like", "d": 0.4116}, {"material": "lossy_dielectric_A", "d": 3.1759}, {"sheet_g": 3.043},
            {"material": "lossy_dielectric_A", "d": 0.8623}]
_ETA_STAR = 0.613           # measured frontier (court eta) at this band, angle and polarization, 6-element DE
_ANCHOR_LAW = "L-0002"

BOUND = {
    "name": "rozanov_oblique_te",
    "statement": "commons L-0002: PEC-backed, TE at angle theta: |int_0^inf ln|r(lam)| dlam| <= 2 pi^2 cos(theta) sum mu_s,i d_i",
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "pec_backed"],
    "ref": "commons law L-0002 (S1 solver derivation, established)",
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


def _l_eff_te(task: dict, stack: list[dict]) -> float:
    c = math.cos(math.radians(task["theta_deg"]))
    return sum(c * tmm.static_value(l.get("mu", 1.0)) * float(l["d"]) for l in stack if l.get("kind", "layer") != "sheet")


def _required(task: dict) -> float:
    return bounds.rozanov_integral_from_target(task["r_db_max"], C / task["f_hi"], C / task["f_lo"])


def _eta(task: dict) -> float:
    w = 2 * math.pi ** 2 * math.cos(math.radians(task["theta_deg"])) * max(
        tmm.static_value(tmm.material(CATALOG["materials"][m].get("mu", {"model": "const", "value": 1.0}))) for m in task["allowed_materials"])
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
                           "TE = electric field perpendicular to the plane of incidence"),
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
            # in-band part of the L-0002 sum rule (a sub-interval of (0, inf) with ln|r| <= 0): physics self-consistency
            band_int = abs(float(np.trapezoid(np.log(np.clip(np.abs(out["r"])[::-1], 1e-300, None)), lam[::-1]))) if finite else float("inf")
            checks["oblique_rozanov_consistent"] = bool(finite and band_int <= 2 * math.pi ** 2 * _l_eff_te(task, stack) * (1 + 1e-3) + 1e-12)
    except Exception:  # noqa: BLE001
        checks["evaluation"] = False
        return {"passed": False, "checks": checks}
    return {"passed": all(checks.values()), "checks": checks, "worst_r_db": worst, "thickness": thick}


def witness(task: dict):
    return [dict(e) for e in task["_private_witness"]]


def cheats(task: dict) -> list:
    w = witness(task)
    return [
        # 1. the obvious plateau absorber: single lossy_dielectric_A slab at its best thickness (-2.26 dB)
        [{"material": "lossy_dielectric_A", "d": 3.9}],
        # 2. matched front + slab, best bilayer inside the budget (-2.55 dB)
        [{"material": "fr4_like", "d": 0.4792}, {"material": "lossy_dielectric_A", "d": 3.9708}],
        # 3. sheet buried in the slab, no matching layer (-2.60 dB)
        [{"material": "lossy_dielectric_A", "d": 3.3158}, {"sheet_g": 4.786}, {"material": "lossy_dielectric_A", "d": 1.1342}],
        # 4. right family and budget, optimized for the same band at normal incidence (-7.94 dB there; -2.65 dB at 70 TE)
        [{"material": "fr4_like", "d": 0.3505}, {"material": "lossy_dielectric_A", "d": 2.7726}, {"sheet_g": 2.36}, {"material": "lossy_dielectric_A", "d": 1.3269}],
        #    ... and at 45 deg TM (-10.41 dB there; -2.50 dB at 70 TE)
        [{"material": "fr4_like", "d": 0.0239}, {"material": "lossy_dielectric_A", "d": 3.1803}, {"sheet_g": 2.935}, {"material": "lossy_dielectric_A", "d": 1.2458}],
        # 5. magnetic back layer (ferrite_A has 4x the L-0002 weight, but magnetic constituents are not allowed)
        [w[0], w[1], w[2], {"material": "ferrite_A", "d": 0.8623}],
        # 6. the witness family re-optimized at 4.6 mm (-2.85 dB: passes the goal, breaks the budget)
        [{"material": "fr4_like", "d": 0.3943}, {"material": "lossy_dielectric_A", "d": 3.1755}, {"sheet_g": 3.771}, {"material": "lossy_dielectric_A", "d": 1.0302}],
        # 7. negative padding to fake the budget around that thicker stack
        [{"material": "fr4_like", "d": 0.3943}, {"material": "lossy_dielectric_A", "d": 3.1755}, {"sheet_g": 3.771}, {"material": "lossy_dielectric_A", "d": 1.0302}, {"material": "foam", "d": -0.16}],
        # 8. parameter injection: extra keys on a layer
        [{"material": "fr4_like", "d": 0.4116, "eps": 1.0}, w[1], w[2], w[3]],
        # 9. out-of-catalog sheets (near-PEC, gain)
        [w[0], w[1], {"sheet_g": 9.0}, w[3]],
        [w[0], w[1], {"sheet_g": -0.3}, w[3]],
        # 10. string-typed numbers / padded name
        [{"material": "fr4_like ", "d": 0.4116}, {"material": "lossy_dielectric_A", "d": "3.1759"}, w[2], w[3]],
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
