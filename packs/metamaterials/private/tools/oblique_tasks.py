"""Generator-only tool (v4.3): near-bound absorber tasks at a FIXED oblique slice (45 deg TE), the family the v4.1
generator agent opened with b2-p05 (trial). Used to test whether the coverage law holds on a second family.

Partial order (written before any skill or task, v4.3 rule "order first"). Fix the slice s = (theta, pol). A design D
verified on s over [f_lo, f_hi] with measured worst |r|^2 = w (dB) and thickness t covers every task of the same slice
with [f_lo', f_hi'] inside [f_lo, f_hi], target r' >= w and budget d' >= t: the max of |r|^2 over a sub-band cannot
exceed the max over the band, and the budget is an upper limit. Nothing crosses slices: R(theta) is not monotone in
theta for a fixed design, so a 45 deg TE witness says nothing about 50 deg or TM. Electric-length rescaling (all
thicknesses x s) maps the response of nondispersive layers at fixed angle to f/s exactly; with the catalog's dispersive
layers it is only a guess, which is why the solver re-checks every rescaled design in commons (a probe, not a proof).

Physical difficulty: eta_obl = d_nm_obl / d_allowed with d_nm_obl = I / (2 pi^2 cos theta), the oblique-TE Rozanov bound
for nonmagnetic stacks (kn-0005, b2-p05: L_eff = cos theta * sum mu_s d). Tasks are published at rho = eta_obl / eta*
in [0.85, 1] of the frontier measured here at the slice (the A1-A3 recipe), witnessed.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np

_PUB = Path(__file__).resolve().parents[2] / "public"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_obl_commons_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, bounds, inv = _load("tmm_whitebox"), _load("bounds"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_GHZ
THETA, POL = 45.0, "TE"
N_GRADE = 201
STRATEGIES = {  # same five scripted families as absorber_tasks (the solver's built-in table, evaluated at the slice)
    "salisbury": [{"sheet": 1}, {"m": "foam"}],
    "jaumann2": [{"sheet": 1}, {"m": "foam"}, {"sheet": 1}, {"m": "foam"}],
    "dielectric": [{"m": "fr4_like"}, {"m": "lossy_dielectric_A"}],
    "magnetic": [{"m": "lossy_dielectric_A"}, {"m": "ferrite_A"}],
    "magnetic_sheet": [{"sheet": 1}, {"m": "foam"}, {"m": "ferrite_A"}],
}
LADDER = (0.06, 0.09, 0.12, 0.16, 0.22, 0.3, 0.4, 0.55, 0.75, 0.95)
COMBOS = [(f, r, d) for f in (2.0, 4.0) for r in (1.5, 2.0, 3.0, 4.0) for d in (-10.0, -15.0)]


def d_nm_obl(r_db: float, f_lo: float, f_hi: float, theta: float = THETA) -> float:
    return bounds.rozanov_min_thickness_nonmagnetic(r_db, C / f_hi, C / f_lo) / math.cos(math.radians(theta))


def worst_db(design: list[dict], f_lo: float, f_hi: float, n: int = N_GRADE) -> float:
    lam = C / np.linspace(f_lo, f_hi, n)
    R = tmm.reflect(tmm.build_stack(design, CATALOG), lam, theta_deg=THETA, pol=POL)["R"]
    return float(10 * np.log10(max(float(np.max(R)), 1e-30)))


def decode(strategy: str, x: np.ndarray, d_allowed: float) -> list[dict]:
    tmpl = STRATEGIES[strategy]
    nd = sum("m" in t for t in tmpl)
    total = d_allowed / (1.0 + math.exp(-x[0]))
    w = np.exp(x[1:1 + nd] - np.max(x[1:1 + nd])); w = w / w.sum()
    gs = iter(np.clip(np.exp(x[1 + nd:]), CATALOG["sheet"]["g_min"], CATALOG["sheet"]["g_max"]))
    ws = iter(w)
    return [{"sheet_g": float(next(gs))} if "sheet" in t else {"material": t["m"], "d": float(total * next(ws))} for t in tmpl]


def witness(strategy: str, f_lo: float, f_hi: float, d: float, seed: int, maxiter: int = 40) -> tuple[list[dict], float]:
    """Generator-side DE at the slice (stronger than any scripted solver budget)."""
    from scipy.optimize import differential_evolution
    tmpl = STRATEGIES[strategy]
    dim = 1 + sum("m" in t for t in tmpl) + sum("sheet" in t for t in tmpl)
    res = differential_evolution(lambda x: worst_db(decode(strategy, x, d), f_lo, f_hi, 40), [(-4, 4)] * dim,
                                 maxiter=maxiter, popsize=10, seed=seed, tol=1e-3, polish=False)
    des = decode(strategy, res.x, d)
    return des, worst_db(des, f_lo, f_hi)


def family_frontier(strategy: str, f_lo: float, f_hi: float, r_db: float, seeds: tuple[int, ...] = (11, 23)) -> tuple[float, dict | None]:
    d0 = d_nm_obl(r_db, f_lo, f_hi)
    best: tuple[float, dict | None] = (0.0, None)
    for eta in LADDER:
        hit = None
        for sd in seeds:
            des, v = witness(strategy, f_lo, f_hi, d0 / eta, sd)
            if v <= r_db and sum(e.get("d", 0.0) for e in des) <= d0 / eta * (1 + 1e-9):
                hit = {"strategy": strategy, "design": des, "max_r_db": v, "eta": eta}
                break
        if hit is None:
            break
        best = (eta, hit)
    return best


def calibrate_combo(c: tuple[float, float, float]) -> tuple[str, dict]:
    f_lo, ratio, r_db = c
    by, wits = {}, {}
    for s in STRATEGIES:
        e, w = family_frontier(s, f_lo, f_lo * ratio, r_db)
        by[s] = e
        if w:
            wits[s] = w
    best = max(by, key=by.get)
    rec = {"eta_star_by_family": by, "witness_by_family": wits, "slice": [THETA, POL]}
    if by[best] > 0:
        rec.update(eta_star=by[best], witness=wits[best])
    return f"{f_lo}|{ratio}|{r_db}|oblique_near_bound", rec


# ------------------------------------------------ contract ------------------------------------------------
def _l_eff_te(stack: list[dict]) -> float:
    c = math.cos(math.radians(THETA))
    return sum(tmm.static_value(l.get("mu", 1.0)) * c * float(l["d"]) for l in stack if l.get("kind", "layer") != "sheet")


def verify(task: dict, design) -> dict[str, Any]:
    """Every primitive must pass; typed diagnosis like absorber_tasks.verify (margins, counterexample)."""
    try:
        if not isinstance(design, list) or not design or not all(isinstance(e, dict) for e in design):
            raise ValueError("design must be a non-empty list of dicts")
        for e in design:
            if set(e) not in ({"sheet_g"}, {"material", "d"}):
                raise ValueError("entry keys must be {material, d} or {sheet_g}")
            if "d" in e and not (isinstance(e["d"], (int, float)) and math.isfinite(e["d"]) and 0 <= e["d"] <= 1e3):
                raise ValueError("bad thickness")
            if "sheet_g" in e and not (isinstance(e["sheet_g"], (int, float)) and CATALOG["sheet"]["g_min"] <= e["sheet_g"] <= CATALOG["sheet"]["g_max"]):
                raise ValueError("sheet outside catalog range")
        stack = tmm.build_stack(design, CATALOG)
    except Exception as e:  # noqa: BLE001
        chk = {"parse": f"invalid design: {e}"}
        return {"passed": False, "checks": chk, "diagnosis": {"failure": "parse", "margins": {}}}
    lam = C / np.linspace(task["f_lo"], task["f_hi"], N_GRADE)
    with np.errstate(all="ignore"):
        out = tmm.reflect(stack, lam, theta_deg=THETA, pol=POL)
    R = np.asarray(out["R"])
    checks: dict[str, Any] = {"finite": bool(np.all(np.isfinite(R)))}
    checks["passive"] = inv.materials_passive(stack, lam)[0]
    checks["power_balance"] = bool(checks["finite"] and inv.power_balance(R, out["T"])[0])
    thick = sum(e.get("d", 0.0) for e in design)
    checks["thickness"] = thick <= task["d_allowed"] * (1 + 1e-9)
    worst = float(10 * np.log10(max(float(np.max(R)), 1e-30))) if checks["finite"] else math.inf
    checks["goal"] = worst <= task["r_db_max"]
    band = abs(float(np.trapezoid(np.log(np.clip(np.abs(out["r"])[::-1], 1e-300, None)), lam[::-1]))) if checks["finite"] else math.inf
    checks["oblique_rozanov_consistent"] = band <= 2 * math.pi ** 2 * _l_eff_te(stack) * (1 + 1e-3) + 1e-12
    fail = next((k for k, v in checks.items() if not v), None)
    return {"passed": all(bool(v) for v in checks.values()), "checks": checks, "worst_r_db": worst, "thickness": thick,
            "diagnosis": {"failure": fail, "margins": {"goal_db": round(worst - task["r_db_max"], 3), "thickness_mm": round(thick - task["d_allowed"], 4)}}}


def public_spec(task: dict) -> dict[str, Any]:
    return {"task_type": "absorber_design", "f_lo": task["f_lo"], "f_hi": task["f_hi"], "r_db_max": task["r_db_max"],
            "d_allowed": task["d_allowed"], "incidence_angle_deg": THETA, "polarization": POL,
            "catalog": "public/assets/rf_absorber_materials.json",
            "deliverable": "list of {material, d} | {sheet_g}, from incidence side, PEC behind the last entry; graded at the given angle and polarization"}


def make_task(key: str, rec: dict, rho: float) -> dict:
    f_lo, ratio, r_db = (float(x) for x in key.split("|")[:3])
    f_hi = f_lo * ratio
    eta = rho * rec["eta_star"]
    t = {"task_type": "oblique_near_bound", "f_lo": f_lo, "f_hi": f_hi, "r_db_max": r_db, "d_allowed": d_nm_obl(r_db, f_lo, f_hi) / eta,
         "eta_obl": eta, "eta_star": rec["eta_star"], "rho": rho, "combo": key, "_private_witness": rec["witness"]}
    if not verify(t, rec["witness"]["design"])["passed"]:
        raise AssertionError(f"witness invalid for {key} at rho={rho}")
    return t


def self_test() -> dict[str, bool]:
    t = {"f_lo": 2.0, "f_hi": 6.0, "r_db_max": -6.0, "d_allowed": 4.666}
    wit = [{"material": "ferrite_B", "d": 0.74}, {"material": "ferrite_A", "d": 3.92}]  # b2-p05's witness, same slice
    v = verify(t, wit)
    return {"b2p05_witness_passes": bool(v["passed"]), "garbage_fails": not verify(t, [{"material": "foam", "d": -1}])["passed"],
            "eta_obl_matches_b2p05": abs(d_nm_obl(-6.0, 2.0, 6.0) / 4.666 - 1.060) < 0.01}


def calibrate_all(out: Path, workers: int = 16) -> dict:
    """Measure per-family frontiers at the slice for every combo (parallel); generator meta state."""
    import json
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        cal = dict(ex.map(calibrate_combo, COMBOS))
    out.write_text(json.dumps(cal, indent=1, sort_keys=True), encoding="utf-8")
    return cal


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "calibrate":
        c = calibrate_all(Path(sys.argv[2]))
        print({k: (v.get("eta_star"), v["eta_star_by_family"]) for k, v in c.items()})
    else:
        print(self_test())
