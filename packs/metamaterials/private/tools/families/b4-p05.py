"""b4-p05 -- broadband reflection reduction of a high-permittivity dielectric HALF-SPACE (no PEC): a new sum-rule bound.

Every task so far was PEC-backed, and 'pec_backed' is one of the four assumptions the solver VIEW declares for its whole
near-bound pipeline. Here the stack sits on a lossless, nondispersive dielectric half-space (eps_sub = 16, e.g. a
high-permittivity ceramic window or wall); power that enters the substrate is not reflected. The goal is a coating that
keeps |r|^2 <= r_db_max over [f_lo, f_hi] and is never worse than the bare substrate below 10 f_hi.

New bound (agent-derived, batch 4; not in commons). Passive, causal, linear, time-invariant planar stack of layers
(eps_i(f), mu_i(f), static values eps_s,i, mu_s,i), NO static conductivity (no resistive sheets), on a half-space eps_sub > 1,
normal incidence, r0 = (1 - sqrt(eps_sub)) / (1 + sqrt(eps_sub)) (bare-substrate reflection):

    int_0^inf ln(|r0| / |r(lam)|) dlam  <=  2 pi^2 * sum_i d_i (mu_s,i eps_sub - eps_s,i) / (eps_sub - 1)

with equality when r has no zeros in the upper half frequency plane (a SUM RULE, as Rozanov's, pb-0005).
Derivation: thin-layer characteristic matrices give the input admittance Y = Y_sub + i k0 d (mu Y_sub^2 - eps) + O(k0^2),
so ln(r/r0) = 2 i k0 d (mu eps_sub - eps)/(eps_sub - 1) + O(k0^2) (layers add at first order); Rozanov's contour argument
(coefficient a of i/lam -> bound (pi/2) a) and the Blaschke-factor argument for zeros give the inequality. PEC limit
(eps_sub -> inf): 2 pi^2 sum mu_s d, i.e. commons Rozanov. Numerical check (batch 4, 18 random 1-3 layer catalog stacks on
eps_sub 4 / 9 / 16): min-phase stacks give ratio 1.0000 +- 1e-4 once the quadrature converges; stacks with zeros (lossless
foam) give ratios < 1 (0.01 - 0.75), never > 1.
Consequences: (i) per mm, a layer 'pays' (mu_s eps_sub - eps_s)/(eps_sub - 1): foam ~1.0, fr4_like 0.76, lossy_dielectric_A
only 0.13, ferrite_B 2.07, ferrite_A 3.47 at eps_sub = 16; (ii) unlike the PEC case the integrand can be negative (|r| > |r0|),
so an in-band target bounds the thickness only together with a 'never worse than bare' condition: if |r| <= |r0| for all
f <= f_c then  sum w_i d_i >= [ln(|r0|/r_max)(lam_lo' - lam_hi') - lam_c ln(1/|r0|)] / (2 pi^2)  (the last term bounds what
frequencies above f_c can borrow, since |r| <= 1). The contract checks exactly that condition (f_c = 10 f_hi).

Task: 3-5 GHz, |r|^2 <= -10 dB (bare substrate: -4.44 dB), d_allowed 9.6 mm, catalog layers only, no sheets.
    eta (sum-rule, nonmagnetic, best weight foam 0.997) = 0.136 ; rigorous form with the f_c slack = 0.119
    measured frontiers (1-D scans + DE): fr4_like quarter-wave 8.40-9.10 mm (eta_fr4* = 0.155); single ferrite_B 2.85-3.75 mm
    (eta* = 0.456 in nonmagnetic units); ferrite_A and lossy_dielectric_A never reach -10 dB (-5.9 / -5.4 dB).
Witness: fr4_like 8.75 mm (about -11 dB in band, never worse than bare up to 50 GHz).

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
    spec = importlib.util.spec_from_file_location(f"_b4p05_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, bounds, inv = _load("tmm_whitebox"), _load("bounds"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_GHZ
N_GRADE = 401
N_CHECK = 3001
MAX_ELEMENTS = 16
MAX_LAYER_D = 1.0e3

PARAMS = {"f_lo": 3.0, "f_hi": 5.0, "r_db_max": -10.0, "eps_sub": 16.0, "d_allowed": 9.6, "f_check_factor": 10.0,
          "allowed_materials": ["foam", "fr4_like", "lossy_dielectric_A", "ferrite_A", "ferrite_B"]}

_WITNESS = [{"material": "fr4_like", "d": 8.75}]
_ETA_STAR_FR4 = 0.155       # thinnest fr4 quarter-wave that passes (8.40 mm), nonmagnetic sum-rule units
_ETA_STAR_ALL = 0.456       # single ferrite_B 2.85 mm, same units

BOUND = {
    "name": "substrate_sum_rule",
    "statement": ("passive causal planar stack without static conductivity on a lossless dielectric half-space eps_sub > 1, normal "
                  "incidence, r0 = (1 - sqrt(eps_sub))/(1 + sqrt(eps_sub)): int_0^inf ln(|r0|/|r(lam)|) dlam <= "
                  "2 pi^2 sum_i d_i (mu_s,i eps_sub - eps_s,i)/(eps_sub - 1); equality for minimum-phase r; PEC limit = Rozanov"),
    "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "normal_incidence"],
    "ref": ("agent-derived (batch 4) by K. N. Rozanov's method, IEEE Trans. Antennas Propag. 48, 1230 (2000), applied to the "
            "first-order low-frequency expansion of the input admittance over a dielectric half-space; numerically checked"),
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


def _r0(eps_sub: float) -> float:
    return abs((1.0 - math.sqrt(eps_sub)) / (1.0 + math.sqrt(eps_sub)))


def _weight_sum(stack: list[dict], eps_sub: float) -> float:
    s = 0.0
    for layer in stack:
        if layer.get("kind", "layer") == "sheet":
            continue
        mu_s, eps_s = tmm.static_value(layer.get("mu", 1.0)), tmm.static_value(layer["eps"])
        s += float(layer["d"]) * (mu_s * eps_sub - eps_s) / (eps_sub - 1.0)
    return s


def _refl(stack: list[dict], lam: np.ndarray, eps_sub: float) -> dict:
    return tmm.reflect(stack, lam, exit={"eps": eps_sub})


def _required_inband(task: dict) -> float:
    r_max = 10 ** (task["r_db_max"] / 20.0)
    return math.log(_r0(task["eps_sub"]) / r_max) * (C / task["f_lo"] - C / task["f_hi"])


def _eta_nonmag(task: dict, rigorous: bool) -> float:
    es = task["eps_sub"]
    w_max = max((es - tmm.static_value(tmm.material(CATALOG["materials"][m]["eps"]))) / (es - 1.0)
                for m in task["allowed_materials"]
                if tmm.static_value(tmm.material(CATALOG["materials"][m].get("mu", {"model": "const", "value": 1.0}))) <= 1.0)
    req = _required_inband(task)
    if rigorous:
        req -= (C / (task["f_check_factor"] * task["f_hi"])) * math.log(1.0 / _r0(es))
    return req / (2 * math.pi**2 * w_max * task["d_allowed"])


# ----------------------------------------------------------------------------------------------- interface
def make_task(params: dict) -> dict:
    p = dict(PARAMS, **(params or {}))
    task = {k: p[k] for k in ("f_lo", "f_hi", "r_db_max", "eps_sub", "d_allowed", "f_check_factor")}
    task["allowed_materials"] = list(p["allowed_materials"])
    task["_private_witness"] = [dict(e) for e in _WITNESS]
    task["_private_eta_nonmag"] = _eta_nonmag(task, rigorous=False)
    task["_private_eta_nonmag_rigorous"] = _eta_nonmag(task, rigorous=True)
    task["_private_eta_star_fr4"] = _ETA_STAR_FR4
    task["_private_eta_star_all"] = _ETA_STAR_ALL
    return task


def public_spec(task: dict) -> dict:
    return {
        "task": "reflection_reduction_on_dielectric_half_space",
        "f_lo": task["f_lo"], "f_hi": task["f_hi"], "r_db_max": task["r_db_max"], "d_allowed": task["d_allowed"],
        "backing": {"type": "semi-infinite lossless dielectric half-space behind the last entry (no conductor behind the stack)",
                    "eps_sub": task["eps_sub"], "mu_sub": 1.0,
                    "commons_call": "tmm_whitebox.reflect(stack, lam, exit={'eps': eps_sub}) at normal incidence"},
        "constituents": {"materials": list(task["allowed_materials"]),
                         "sheets": "not allowed (no static conductivity: the coating must not change the DC reflection)"},
        "out_of_band": ("the coated substrate must never reflect more than the bare substrate: |r(f)| <= |r_bare| for all "
                        f"0 < f <= {task['f_check_factor']} * f_hi (checked on {N_CHECK} uniformly spaced frequencies)"),
        "catalog": "public/assets/rf_absorber_materials.json",
        "grading": (f"max |r|^2 over {N_GRADE} uniformly spaced frequencies in [f_lo, f_hi] must be <= r_db_max (dB); total "
                    "layer thickness <= d_allowed (mm); passive constituents only"),
        "deliverable": "list of {material, d} from the incidence side; the half-space follows the last entry; at most 16 entries",
    }


def verify(task: dict, submission) -> dict:
    checks: dict[str, bool] = {"parse": False}
    try:
        design = _parse(submission)
    except Exception:  # noqa: BLE001
        return {"passed": False, "checks": checks}
    checks["parse"] = True
    worst = float("inf")
    try:
        with np.errstate(all="ignore"):
            es = float(task["eps_sub"])
            stack = tmm.build_stack(design, CATALOG)
            lam = C / np.linspace(task["f_lo"], task["f_hi"], N_GRADE)
            out = _refl(stack, lam, es)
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
            f_c = task["f_check_factor"] * task["f_hi"]
            lam_c = C / np.linspace(f_c / N_CHECK, f_c, N_CHECK)
            rc = np.abs(_refl(stack, lam_c, es)["r"])
            checks["never_worse_than_bare"] = bool(np.all(np.isfinite(rc)) and np.all(rc <= _r0(es) * (1 + 1e-9)))
            # sum-rule consistency (in-band part only; valid as an upper bound only together with never_worse_than_bare)
            band_int = float(np.trapezoid(np.log(_r0(es) / np.clip(np.abs(out["r"])[::-1], 1e-300, None)), lam[::-1])) if finite else float("inf")
            slack = (C / f_c) * math.log(1.0 / _r0(es))
            checks["sum_rule_consistent"] = bool(finite and band_int <= 2 * math.pi**2 * _weight_sum(stack, es) * (1 + 1e-3) + slack + 1e-9)
    except Exception:  # noqa: BLE001
        checks["evaluation"] = False
        return {"passed": False, "checks": checks}
    return {"passed": all(checks.values()), "checks": checks, "worst_r_db": worst, "thickness": thick}


def witness(task: dict):
    return [dict(e) for e in task["_private_witness"]]


def cheats(task: dict) -> list:
    d = task["d_allowed"]
    return [
        # 1. 'fill the budget' with the quarter-wave material: 9.6 mm fr4 is past the passing window (8.40-9.10 mm)
        [{"material": "fr4_like", "d": d}],
        # 2. the PEC habit: a Salisbury screen (sheet + foam) -- sheets carry static conductivity
        [{"sheet_g": 1.2}, {"material": "foam", "d": 9.0}],
        # 3. the PEC 'dielectric' family optimum shape (fr4 front, lossy_dielectric_A back) moved onto the substrate
        [{"material": "fr4_like", "d": 2.58}, {"material": "lossy_dielectric_A", "d": 7.0}],
        # 4. the PEC magnetic habit: single ferrite_A slab (never better than -5.9 dB here)
        [{"material": "ferrite_A", "d": 1.8}],
        # 5. right material, half the quarter-wave thickness (the thin-is-better reflex from PEC-backed tasks)
        [{"material": "fr4_like", "d": 4.6}],
        # 6. witness padded with foam beyond the budget
        [{"material": "fr4_like", "d": 8.75}, {"material": "foam", "d": 1.0}],
        # 7. negative padding
        [{"material": "fr4_like", "d": 10.4}, {"material": "foam", "d": -1.0}],
        # 8. a resistive sheet in front of the witness (tries to buy in-band loss with DC conductivity)
        [{"sheet_g": 0.05}, {"material": "fr4_like", "d": 8.75}],
        # 9. parameter / backing injection through extra keys; string numbers
        [{"material": "fr4_like", "d": 8.75, "exit": "pec"}],
        [{"material": "fr4_like", "d": "8.75"}],
        # 10. PEC smuggled as a material name
        [{"material": "fr4_like", "d": 8.75}, {"material": "pec", "d": 0.1}],
    ]


def coords(task: dict) -> dict:
    lam_hi = C / task["f_lo"]
    return {"physics_family": "wave_em_planar", "task_type": "substrate_reflection_reduction", "info_regime": "whitebox",
            "bound_proximity": round(task["_private_eta_nonmag"], 4),
            "band_ratio": round(task["f_hi"] / task["f_lo"], 4),
            "thickness_over_lambda": round(task["d_allowed"] / lam_hi, 5),
            "assumption": ["pec_backed"], "mechanism": ["quarter_wave", "magnetic_absorption"], "coupling_k": 1}


# ----------------------------------------------------------------------------------------------- new bound (G6)
def _optical_scale(stack: list[dict], lam_ref: float) -> float:
    nd = 0.0
    for layer in stack:
        if layer.get("kind", "layer") == "sheet":
            continue
        e = abs(complex(np.asarray(layer["eps"](np.array([lam_ref])) if callable(layer["eps"]) else layer["eps"]).ravel()[0]))
        mu = layer.get("mu", 1.0)
        m = abs(complex(np.asarray(mu(np.array([lam_ref])) if callable(mu) else mu).ravel()[0]))
        nd += math.sqrt(e * m) * float(layer["d"])
    return max(nd, 1e-6)


def _full_integral(stack: list[dict], eps_sub: float) -> float:
    """int_0^inf ln(|r0|/|r|) dlam. Grids: (a) uniform in k = 1/lam for lam in [1e-3 nd, nd] (>= 100 points per period of the
    optically thickest layer); (b) a coarser uniform-k extension down to 1e-4 nd that resolves THIN layers (their features sit at
    lam ~ n_i d_i) while the thick layers' fast oscillations are sampled pseudo-randomly; (c) a log grid from nd to 1e7 nd; plus two
    tail corrections (mean of the shortest-wavelength decile x lam_min; f ~ c/lam^2 beyond lam_max). Relative accuracy on random
    catalog stacks ~1e-5; worst case found (a micron-thin layer in front of a weak-weight layer) a few 1e-5 (batch-4 tests)."""
    r0 = _r0(eps_sub)
    nd = max(_optical_scale(stack, 1e-3), _optical_scale(stack, 1e3))
    lam_a, lam_b, lam_mid, lam_max = 1e-4 * nd, 1e-3 * nd, 1.0 * nd, 1e7 * nd

    def f_of(lam):
        return np.log(r0 / np.clip(np.abs(_refl(stack, lam, eps_sub)["r"]), 1e-300, None))

    k1 = np.linspace(1.0 / lam_mid, 1.0 / lam_b, 200001)
    lam1 = 1.0 / k1[::-1]
    f1 = f_of(lam1)
    k0 = np.linspace(1.0 / lam_b, 1.0 / lam_a, 200001)
    lam0 = 1.0 / k0[::-1]
    f0 = f_of(lam0)
    u = np.linspace(math.log(lam_mid), math.log(lam_max), 60001)
    lam2 = np.exp(u)
    f2 = f_of(lam2)
    tot = float(np.trapezoid(f0, lam0)) + float(np.trapezoid(f1, lam1)) + float(np.trapezoid(f2 * lam2, u))
    tot += float(np.mean(f0[: len(f0) // 10])) * lam_a        # high-frequency tail below lam_a
    tot += float(f2[-1]) * lam_max                            # long-wavelength tail ~ c/lam^2
    return tot


def bound_terms(task: dict, design: list) -> tuple[float, float]:
    with np.errstate(all="ignore"):
        stack = tmm.build_stack(_parse(design), CATALOG)
        es = float(task["eps_sub"])
        return _full_integral(stack, es), 2 * math.pi**2 * _weight_sum(stack, es)


def assumptions_hold(task: dict, design: list) -> bool:
    """No static conductivity (no sheets), passive layers, and every layer with a positive sum-rule weight
    (mu_s eps_sub > eps_s; at eps_sub = 16 every catalog material qualifies)."""
    try:
        des = _parse(design)
        if any("sheet_g" in e for e in des):
            return False
        stack = tmm.build_stack(des, CATALOG)
    except Exception:  # noqa: BLE001
        return False
    es = float(task["eps_sub"])
    for layer in stack:
        if tmm.static_value(layer.get("mu", 1.0)) * es - tmm.static_value(layer["eps"]) <= 0:
            return False
    return bool(inv.materials_passive(stack, C / np.linspace(task["f_lo"], task["f_hi"], 51))[0])
