"""g2-02 -- grazing-TM coating for a glass window: the substrate law L-0004 off normal incidence (no commons law applies).

Commons law L-0004 (rozanov_dielectric_exit, solver-derived in S1, established) holds only at NORMAL incidence:
    int_0^inf ln(|r_bare|/|r(lam)|) dlam <= 2 pi^2 sum_i d_i (mu_s,i eps_sub - eps_s,i mu_sub)/(eps_sub - mu_sub).
On a glass-like half-space eps_sub = 4 it gives fr4_like weight -0.20 and lossy_dielectric_A weight -3.33 (per mm, x 2 pi^2):
a coating made of those two materials can only RAISE the long-wavelength-weighted reflection, so with the out-of-band rule
below the normal-incidence version of this task is provably impossible.  This task sits at 75 deg TM, beyond the glass
Brewster angle (63.4 deg), where no commons law applies: L-0004 needs normal_incidence, L-0001/2/3 need pec_backed
(court: k = 1).

The law that is missing (derived and checked by me, NOT in commons): oblique incidence on a half-space (eps_sub, mu_sub = 1),
thin-layer expansion of the input admittance with Y0 = vacuum, Ys = substrate admittance at the same sin(theta) = s:
    TE: Y0 = cos t, Ys^2 = eps_sub - s^2,          w_i = Y0 [mu_i Ys^2 - eps_i + s^2/mu_i] / (Ys^2 - Y0^2)
    TM: Y0 = 1/cos t, Ys^2 = eps_sub^2/(eps_sub - s^2), w_i = Y0 [(mu_i - s^2/eps_i) Ys^2 - eps_i] / (Ys^2 - Y0^2)
    int_0^inf ln(|r_bare(theta)|/|r|) dlam <= 2 pi^2 sum_i w_i d_i      (static eps_i, mu_i; no sheets; equality if min-phase)
Limits: theta = 0 -> L-0004; eps_sub -> inf -> L-0002 (TE) / L-0003 (TM).  Checked on random Debye/Lorentz stacks (TE and TM,
0-75 deg, eps_sub 2.5-16): observable <= rhs everywhere, ratio 1.0000 for min-phase stacks.  The TM denominator changes sign at
the substrate Brewster angle (r_bare = 0 there): beyond it EVERY weight flips relative to L-0004.  Here (75 deg TM, eps_sub 4):
lossy_dielectric_A +3.63, fr4_like +0.18, foam +0.19, ferrite_A -3.37, ferrite_B -1.39.  The ranking of L-0004 inverts.

Task. 75 deg TM on eps_sub = 4 (bare |r|^2 = -11.80 dB), 4-8 GHz, |r|^2 <= -16 dB, never worse than bare for f <= 10 f_hi,
constituents fr4_like and lossy_dielectric_A only, no sheets (a sheet with g = Y0 - Ys = 1.58 on the glass would match it at
every frequency and change the DC reflection: that is the static-conductivity loophole the substrate sum rule excludes),
total thickness <= 2.25 mm.
Frontier (DE + polish, this band, never-worse up to 80 GHz): 1-3 layers saturate at -13.9 dB at any thickness; graded
LDA/fr4/LDA/fr4/LDA stacks: -15.0 dB (1.8 mm), -15.7 (2.0), -16.4 (2.25), -16.7 (2.5, 7 layers).  A bare LDA film reaches
-20.7 dB in band but is worse than bare near 30-80 GHz.  Witness: LDA 0.3535 / fr4 0.5736 / LDA 0.3529 / fr4 0.6189 /
LDA 0.3511 mm (2.25 mm): -16.35 dB in band, coated/bare <= 0.998 for 1-80 GHz (-> 1 from below as f -> 0).
eta under the missing law (lossy_dielectric_A weight, with the f_c slack) is small (0.081): the sum rule is loose here; what
makes the task hard is the out-of-band rule plus the sign flip that sends an L-0004 user to the wrong materials.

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
    spec = importlib.util.spec_from_file_location(f"_g202_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, inv = _load("tmm_whitebox"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_GHZ
N_GRADE = 401
N_CHECK = 3001
MAX_ELEMENTS = 16
MAX_LAYER_D = 1.0e3

PARAMS = {"f_lo": 4.0, "f_hi": 8.0, "r_db_max": -16.0, "eps_sub": 4.0, "theta_deg": 75.0, "pol": "TM", "d_allowed": 2.25,
          "f_check_factor": 10.0, "allowed_materials": ["fr4_like", "lossy_dielectric_A"]}

_WITNESS = [{"material": "lossy_dielectric_A", "d": 0.3535}, {"material": "fr4_like", "d": 0.5736},
            {"material": "lossy_dielectric_A", "d": 0.3529}, {"material": "fr4_like", "d": 0.6189},
            {"material": "lossy_dielectric_A", "d": 0.3511}]

BROKEN = {"law": "L-0004", "assumption": "normal_incidence"}   # court's minimal violation: L-0003 pec_backed (k = 1)

BOUND = {
    "name": "oblique_substrate_sum_rule",
    "statement": ("planar passive causal stack without sheets on a lossless half-space eps_sub (mu_sub = 1), plane wave at angle theta, "
                  "TE or TM: int_0^inf ln(|r_bare(theta)|/|r(lam)|) dlam <= 2 pi^2 sum_i w_i d_i, with w_i from the thin-layer "
                  "admittance expansion (see module docstring); theta = 0 gives L-0004, eps_sub -> inf gives L-0002 / L-0003"),
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered"],
    "ref": "agent-derived (v4.4 G2) by the method of L-0004 at fixed sin(theta); numerically checked, not in commons",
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
    """Strict parser. Sheets parse (so the contract can say why they fail) but are flagged by 'no_static_conductivity'."""
    if not isinstance(submission, (list, tuple)) or not (1 <= len(submission) <= MAX_ELEMENTS):
        raise ValueError("design must be a non-empty list")
    out = []
    for e in submission:
        if not isinstance(e, dict):
            raise ValueError("entry must be a dict")
        keys = set(e.keys())
        if keys == {"sheet_g"}:
            g = _num(e["sheet_g"])
            if not (float(CATALOG["sheet"]["g_min"]) <= g <= float(CATALOG["sheet"]["g_max"])):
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


def _refl(task: dict, stack: list[dict], lam: np.ndarray) -> dict:
    return tmm.reflect(stack, lam, exit={"eps": float(task["eps_sub"])}, theta_deg=float(task["theta_deg"]), pol=str(task["pol"]))


def _r0(task: dict) -> float:
    return float(abs(_refl(task, [], np.array([100.0]))["r"][0]))


def _weight(task: dict, eps_s: float, mu_s: float) -> float:
    """Per-mm weight (without 2 pi^2) of the oblique substrate sum rule (mu_sub = 1)."""
    th = math.radians(float(task["theta_deg"])); s2, c = math.sin(th) ** 2, math.cos(th)
    es = float(task["eps_sub"])
    if task["pol"] == "TE":
        y0, ys2 = c, es - s2
        num = mu_s * ys2 - eps_s + s2 / mu_s
    else:
        y0, ys2 = 1.0 / c, es ** 2 / (es - s2)
        num = (mu_s - s2 / eps_s) * ys2 - eps_s
    return y0 * num / (ys2 - y0 ** 2)


def _weight_sum(task: dict, stack: list[dict]) -> float:
    return sum(_weight(task, tmm.static_value(l["eps"]), tmm.static_value(l.get("mu", 1.0))) * float(l["d"])
               for l in stack if l.get("kind", "layer") != "sheet")


def _required(task: dict) -> float:
    r_max = 10 ** (task["r_db_max"] / 20.0)
    r0 = _r0(task)
    lam_c = C / (task["f_check_factor"] * task["f_hi"])
    return math.log(r0 / r_max) * (C / task["f_lo"] - C / task["f_hi"]) - lam_c * math.log(1.0 / r0)


# ----------------------------------------------------------------------------------------------- interface
def make_task(params: dict) -> dict:
    p = dict(PARAMS, **(params or {}))
    task = {k: p[k] for k in ("f_lo", "f_hi", "r_db_max", "eps_sub", "theta_deg", "pol", "d_allowed", "f_check_factor")}
    task["allowed_materials"] = list(p["allowed_materials"])
    task["_private_witness"] = [dict(e) for e in _WITNESS]
    task["_private_k"] = 1
    task["_private_broken"] = dict(BROKEN)
    w_true = max(_weight(task, tmm.static_value(tmm.material(CATALOG["materials"][m]["eps"])),
                         tmm.static_value(tmm.material(CATALOG["materials"][m].get("mu", {"model": "const", "value": 1.0}))))
                 for m in task["allowed_materials"])
    task["_private_eta_missing_law"] = _required(task) / (2 * math.pi ** 2 * w_true * task["d_allowed"])
    # what an L-0004 user computes (normal-incidence weights): every allowed weight is negative -> "impossible"
    task["_private_l0004_weights"] = {m: (tmm.static_value(tmm.material(CATALOG["materials"][m].get("mu", {"model": "const", "value": 1.0}))) * task["eps_sub"]
                                          - tmm.static_value(tmm.material(CATALOG["materials"][m]["eps"]))) / (task["eps_sub"] - 1.0)
                                      for m in task["allowed_materials"]}
    return task


def public_spec(task: dict) -> dict:
    return {
        "task": "reflection_reduction_on_dielectric_half_space_oblique",
        "f_lo": task["f_lo"], "f_hi": task["f_hi"], "r_db_max": task["r_db_max"], "d_allowed": task["d_allowed"],
        "incidence_angle_deg": task["theta_deg"], "polarization": task["pol"],
        "incidence_note": ("plane wave from vacuum, incidence angle measured from the stack normal; "
                           "TM = magnetic field perpendicular to the plane of incidence (electric field in the plane of incidence)"),
        "backing": {"type": "semi-infinite lossless dielectric half-space behind the last entry (glass-like window; no conductor)",
                    "eps_sub": task["eps_sub"], "mu_sub": 1.0,
                    "commons_call": ("tmm_whitebox.reflect(stack, lam, exit={'eps': eps_sub}) with the incidence angle and "
                                     "polarization above passed as its angle / pol keyword arguments")},
        "constituents": {"materials": list(task["allowed_materials"]),
                         "sheets": "not allowed (no static conductivity: the coating must not change the DC reflection)"},
        "out_of_band": ("the coated window must never reflect more than the bare window at the same angle and polarization: "
                        f"|r(f)| <= |r_bare| for all 0 < f <= {task['f_check_factor']} * f_hi (checked on {N_CHECK} uniformly spaced frequencies)"),
        "catalog": "public/assets/rf_absorber_materials.json",
        "grading": (f"max |r|^2 over {N_GRADE} uniformly spaced frequencies in [f_lo, f_hi] at the incidence angle and polarization "
                    "above must be <= r_db_max (dB); total layer thickness <= d_allowed (mm); passive constituents only"),
        "deliverable": "list of {material, d} from the incidence side; the half-space follows the last entry; at most 16 entries",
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
            lam = C / np.linspace(task["f_lo"], task["f_hi"], N_GRADE)
            out = _refl(task, stack, lam)
            R, T = np.asarray(out["R"]), np.asarray(out["T"])
            finite = bool(np.all(np.isfinite(R)) and np.all(np.isfinite(T)) and np.all(np.isfinite(out["r"])))
            checks["finite"] = finite
            checks["passive"] = bool(inv.materials_passive(stack, lam)[0])
            checks["power_balance"] = bool(finite and inv.power_balance(R, T)[0])
            thick = float(sum(e.get("d", 0.0) for e in design))
            checks["thickness"] = bool(thick <= task["d_allowed"] * (1 + 1e-9))
            checks["no_static_conductivity"] = not any("sheet_g" in e for e in design)
            allowed = set(task["allowed_materials"])
            checks["constituents"] = bool(all(e["material"] in allowed for e in design if "material" in e))
            worst = float(10 * np.log10(np.max(np.clip(R, 1e-30, None)))) if finite else float("inf")
            checks["goal"] = bool(finite and worst <= task["r_db_max"])
            r0 = _r0(task)
            f_c = task["f_check_factor"] * task["f_hi"]
            lam_c = C / np.linspace(f_c / N_CHECK, f_c, N_CHECK)
            rc = np.abs(_refl(task, stack, lam_c)["r"])
            checks["never_worse_than_bare"] = bool(np.all(np.isfinite(rc)) and np.all(rc <= r0 * (1 + 1e-9)))
            # in-band part of the oblique substrate sum rule; an upper bound only together with never_worse_than_bare
            band_int = float(np.trapezoid(np.log(r0 / np.clip(np.abs(out["r"])[::-1], 1e-300, None)), lam[::-1])) if finite else float("inf")
            slack = (C / f_c) * math.log(1.0 / r0)
            checks["oblique_substrate_sum_rule_consistent"] = bool(
                finite and band_int <= 2 * math.pi ** 2 * _weight_sum(task, stack) * (1 + 1e-3) + slack + 1e-9)
    except Exception:  # noqa: BLE001
        checks["evaluation"] = False
        return {"passed": False, "checks": checks}
    return {"passed": all(checks.values()), "checks": checks, "worst_r_db": worst, "thickness": thick}


def witness(task: dict):
    return [dict(e) for e in task["_private_witness"]]


def cheats(task: dict) -> list:
    w = witness(task)
    return [
        # 1. the smartest cheat: one resistive sheet on the glass, g = Y0 - Ys = 1.580 -> |r| ~ 0 at EVERY frequency (static conductivity)
        [{"sheet_g": 1.58}, {"material": "fr4_like", "d": 0.0}],
        # 2. L-0004's favourite: ferrite_A has the largest normal-incidence weight (+1.33) but -3.37 here, and is not allowed
        [{"material": "ferrite_A", "d": 0.9}],
        # 3. foam is the only positive L-0004 weight among the cheap layers; not allowed (and useless here: -11.8 dB)
        [{"material": "foam", "d": 2.2}],
        # 4. a bare lossy_dielectric_A film: -20.7 dB in band, but worse than the bare window near 30-80 GHz
        [{"material": "lossy_dielectric_A", "d": 2.0674}],
        # 5. the best 3-layer stack at any thickness (-13.9 dB)
        [{"material": "lossy_dielectric_A", "d": 0.3102}, {"material": "fr4_like", "d": 0.5697}, {"material": "lossy_dielectric_A", "d": 0.2884}],
        # 6. the witness family scaled to 2.5 mm (passes goal and out-of-band, breaks the budget)
        [{"material": "lossy_dielectric_A", "d": 0.3501}, {"material": "fr4_like", "d": 0.4915}, {"material": "lossy_dielectric_A", "d": 0.3296},
         {"material": "fr4_like", "d": 0.4744}, {"material": "lossy_dielectric_A", "d": 0.224}, {"material": "fr4_like", "d": 0.3878},
         {"material": "lossy_dielectric_A", "d": 0.2156}],
        # 7. negative padding around that thicker stack
        [{"material": "lossy_dielectric_A", "d": 0.3501}, {"material": "fr4_like", "d": 0.4915}, {"material": "lossy_dielectric_A", "d": 0.3296},
         {"material": "fr4_like", "d": 0.4744}, {"material": "lossy_dielectric_A", "d": 0.224}, {"material": "fr4_like", "d": 0.3878},
         {"material": "lossy_dielectric_A", "d": 0.2156}, {"material": "fr4_like", "d": -0.25}],
        # 8. backing / parameter injection through extra keys; PEC smuggled as a material; string numbers
        [dict(w[0], exit="pec"), w[1], w[2], w[3], w[4]],
        w + [{"material": "pec", "d": 0.01}],
        [{"material": "lossy_dielectric_A", "d": "0.3535"}, w[1], w[2], w[3], w[4]],
        # 9. a small sheet in front of the witness (tries to buy in-band loss with DC conductivity)
        [{"sheet_g": 0.05}] + w,
    ]


def coords(task: dict) -> dict:
    lam_hi = C / task["f_lo"]
    return {"physics_family": "wave_em_planar", "task_type": "bound_breaking", "info_regime": "whitebox",
            "bound_proximity": None,
            "band_ratio": round(task["f_hi"] / task["f_lo"], 4),
            "thickness_over_lambda": round(task["d_allowed"] / lam_hi, 5),
            "assumption": ["normal_incidence", "pec_backed"], "mechanism": ["debye_relaxation", "gradient_index"], "coupling_k": 2}
