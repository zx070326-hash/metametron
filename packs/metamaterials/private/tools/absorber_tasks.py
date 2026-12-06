"""Generator-only tool: PEC-backed planar absorber task family (wave_em_planar).

Realizes intents into tasks whose difficulty is anchored to the Rozanov bound, writes the
verifier contract for three task types, and keeps reference witnesses private.

  near_bound_design   eta_nonmag in (0.3, 0.95): feasible under the nonmagnetic assumption, witness required
  bound_breaking      eta_nonmag > 1 (provably impossible while every layer is nonmagnetic) but
                      eta_general <= 0.85 with the catalog's best mu_s: the task is essential by the
                      bound, and the contract checks the design really drops the assumption
  mechanism_identification  name the element that produces the absorption; checked by counterfactual
                      ablation (element removed / made lossless -> absorption must collapse)
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np

_PUB = Path(__file__).resolve().parents[2] / "public"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_commons_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, bounds, inv = _load("tmm_whitebox"), _load("bounds"), _load("invariants")
CATALOG = tmm.load_catalog()
MU_S_MAX = max(tmm.static_value(tmm.material(m.get("mu", {"model": "const", "value": 1.0}))) for m in CATALOG["materials"].values())

# strategy families: name -> (template of layers from incidence side, mechanisms, assumptions it relies on)
STRATEGIES: dict[str, tuple[list[dict], list[str], list[str]]] = {
    "salisbury": ([{"sheet": 1}, {"m": "foam"}], ["salisbury_screen"], ["nonmagnetic", "normal_incidence", "planar_layered", "pec_backed", "time_invariant"]),
    "jaumann2": ([{"sheet": 1}, {"m": "foam"}, {"sheet": 1}, {"m": "foam"}], ["jaumann_multisheet"], ["nonmagnetic", "normal_incidence", "planar_layered", "pec_backed", "time_invariant"]),
    "dielectric": ([{"m": "fr4_like"}, {"m": "lossy_dielectric_A"}], ["debye_relaxation", "quarter_wave"], ["nonmagnetic", "normal_incidence", "planar_layered", "pec_backed", "time_invariant"]),
    "magnetic": ([{"m": "lossy_dielectric_A"}, {"m": "ferrite_A"}], ["magnetic_absorption", "debye_relaxation"], ["normal_incidence", "planar_layered", "pec_backed", "time_invariant"]),
    "magnetic_sheet": ([{"sheet": 1}, {"m": "foam"}, {"m": "ferrite_A"}], ["magnetic_absorption", "salisbury_screen"], ["normal_incidence", "planar_layered", "pec_backed", "time_invariant"]),
}


def band_lams(f_lo: float, f_hi: float, n: int) -> np.ndarray:
    return tmm.C_MM_GHZ / np.linspace(f_lo, f_hi, n)


def max_r_db(design: list[dict], f_lo: float, f_hi: float, n: int = 201) -> float:
    r = tmm.reflect(tmm.build_stack(design, CATALOG), band_lams(f_lo, f_hi, n))["R"]
    return float(10 * np.log10(np.max(np.clip(r, 1e-30, None))))


def decode(strategy: str, x: np.ndarray, d_allowed: float) -> list[dict]:
    tmpl = STRATEGIES[strategy][0]
    nd = sum(1 for t in tmpl if "m" in t)
    total = d_allowed / (1.0 + math.exp(-x[0]))
    w = np.exp(x[1:1 + nd] - np.max(x[1:1 + nd])); w = w / w.sum()
    gs = iter(np.clip(np.exp(x[1 + nd:]), CATALOG["sheet"]["g_min"], CATALOG["sheet"]["g_max"]))
    ws = iter(w)
    return [{"sheet_g": float(next(gs))} if "sheet" in t else {"material": t["m"], "d": float(total * next(ws))} for t in tmpl]


def coords(task: dict) -> dict[str, Any]:
    lam_hi = tmm.C_MM_GHZ / task["f_lo"]
    return {"physics_family": "wave_em_planar", "task_type": task["task_type"],
            "bound_proximity": round(task["eta_nonmag"], 4), "band_ratio": round(task["f_hi"] / task["f_lo"], 4),
            "thickness_over_lambda": round(task["d_allowed"] / lam_hi, 5), "info_regime": "whitebox"}


def _bin_pick(lo_hi: str, default: tuple[float, float]) -> tuple[float, float]:
    try:
        lo, hi = lo_hi.strip("[)").split(",")
        return float(lo), (float(hi) if hi != "inf" else float(lo) * 2)
    except Exception:
        return default


def witness(strategy: str, f_lo: float, f_hi: float, d: float, seed: int, maxiter: int = 40) -> tuple[list[dict], float]:
    """Generator-side reference search (differential evolution; stronger than any solver budget)."""
    from scipy.optimize import differential_evolution
    tmpl = STRATEGIES[strategy][0]
    dim = 1 + sum(1 for t in tmpl if "m" in t) + sum(1 for t in tmpl if "sheet" in t)
    lams = band_lams(f_lo, f_hi, 40)

    def obj(x: np.ndarray) -> float:
        r = tmm.reflect(tmm.build_stack(decode(strategy, x, d), CATALOG), lams)["R"]
        return float(10 * np.log10(max(float(r.max()), 1e-12)))

    res = differential_evolution(obj, [(-4, 4)] * dim, maxiter=maxiter, popsize=10, seed=seed, tol=1e-3, polish=False)
    design = decode(strategy, res.x, d)
    return design, max_r_db(design, f_lo, f_hi)


NONMAG = ("salisbury", "jaumann2", "dielectric")
MAG = ("magnetic", "magnetic_sheet")
NB_LADDER = (0.06, 0.09, 0.12, 0.16, 0.22, 0.3, 0.4, 0.55, 0.75, 0.95)
BB_LADDER = (1.05, 1.2, 1.4, 1.7, 2.0)


CAL_MAX_FAILS = 2      # a (band, target) combo is written off only after two independent failed searches
CAL_EXPLOIT_P = 0.5    # share of realizations drawn from combos already known to be feasible
BREAKABLE = {"nonmagnetic": "rozanov"}  # assumptions this family can realize as bound-breaking tasks


def _key(c: tuple, ttype: str) -> str:
    return f"{c[0]}|{c[1]}|{c[2]}|{ttype}"


def _cal_get(cal: dict, key: str) -> dict:
    v = cal.get(key)
    if v is None:
        return {}
    return v if isinstance(v, dict) else {"eta_star": v}


def feasibility_frontier(f_lo: float, f_hi: float, r_db: float, ladder: tuple[float, ...], families: tuple[str, ...],
                         seed: int) -> tuple[float, dict] | None:
    """Largest eta on the ladder for which some family reaches the target (with its witness)."""
    d_nm = bounds.rozanov_min_thickness_nonmagnetic(r_db, tmm.C_MM_GHZ / f_hi, tmm.C_MM_GHZ / f_lo)
    best = None
    for eta in ladder:
        hit = None
        for s in families:
            design, v = witness(s, f_lo, f_hi, d_nm / eta, seed)
            if v <= r_db and sum(e.get("d", 0.0) for e in design) <= d_nm / eta * (1 + 1e-9):
                hit = {"strategy": s, "design": design, "max_r_db": v, "eta": eta}
                break
        if hit is None:
            break
        best = (eta, hit)
    return best


def sweep_feasibility(ttype: str, calibration: dict, seeds: tuple[int, ...] = (11, 23)) -> dict:
    """Map the whole combo grid of a task type into the calibration table (generator meta layer).
    Exploration, not a test: each combo gets up to len(seeds) independent frontier searches."""
    combos = ([(f, r, d) for f in (1.0, 2.0) for r in (2.5, 3.0, 4.0) for d in (-5.0, -6.0, -8.0)] if ttype == "bound_breaking"
              else [(f, r, d) for f in (1.0, 2.0, 4.0) for r in (1.5, 2.0, 3.0, 4.0, 6.0, 9.0) for d in (-10.0, -15.0, -20.0)])
    ladder, fams = (BB_LADDER, MAG) if ttype == "bound_breaking" else (NB_LADDER, NONMAG + MAG)
    for c in combos:
        key, rec = _key(c, ttype), _cal_get(calibration, _key(c, ttype))
        if rec.get("eta_star"):
            continue
        for sd in seeds:
            front = feasibility_frontier(c[0], c[0] * c[1], c[2], ladder, fams, seed=sd)
            if front is not None:
                calibration[key] = {"eta_star": front[0], "witness": front[1], "fails": rec.get("fails", 0)}
                break
            rec["fails"] = rec.get("fails", 0) + 1
            calibration[key] = rec
    return calibration


NB_COMBOS = [(f, r, d) for f in (1.0, 2.0, 4.0) for r in (1.5, 2.0, 3.0, 4.0, 6.0, 9.0) for d in (-10.0, -15.0, -20.0)]


def family_frontier(strategy: str, f_lo: float, f_hi: float, r_db: float, ladder: tuple[float, ...] = NB_LADDER,
                    seeds: tuple[int, ...] = (11, 23)) -> tuple[float, dict | None]:
    """v4.1: frontier of ONE strategy family: the largest ladder eta it reaches (a rung counts as failed only after
    every seed fails). Gives eta*_F per family, so the generator can measure distance to the frontier reachable
    with a given set of mechanisms (e.g. the ones a solver declares in its VIEW). 0.0 = not even the first rung."""
    d_nm = bounds.rozanov_min_thickness_nonmagnetic(r_db, tmm.C_MM_GHZ / f_hi, tmm.C_MM_GHZ / f_lo)
    best: tuple[float, dict | None] = (0.0, None)
    for eta in ladder:
        hit = None
        for sd in seeds:
            design, v = witness(strategy, f_lo, f_hi, d_nm / eta, sd)
            if v <= r_db and sum(e.get("d", 0.0) for e in design) <= d_nm / eta * (1 + 1e-9):
                hit = {"strategy": strategy, "design": design, "max_r_db": v, "eta": eta}
                break
        if hit is None:
            break
        best = (eta, hit)
    return best


def sweep_family_frontiers(calibration: dict, combos: list[tuple] | None = None) -> dict:
    """Add eta_star_by_family (and the all-family eta_star = max over families) to near-bound calibration entries."""
    for c in combos or NB_COMBOS:
        key = _key(c, "near_bound_design")
        rec = _cal_get(calibration, key)
        if rec.get("eta_star_by_family"):
            continue
        by_fam, wits = {}, {}
        for s in NONMAG + MAG:
            eta_s, wit = family_frontier(s, c[0], c[0] * c[1], c[2])
            by_fam[s] = eta_s
            if wit:
                wits[s] = wit
        best = max(by_fam, key=lambda s: by_fam[s])
        rec = dict(rec, eta_star_by_family=by_fam, witness_by_family=wits, fails=rec.get("fails", 0))
        if by_fam[best] > 0:
            rec.update(eta_star=by_fam[best], witness=wits[best])
        calibration[key] = rec
    return calibration


def realize(intent: dict, rng: np.random.Generator, calibration: dict | None = None) -> dict | None:
    """Intent -> task with a private witness, published just inside the measured feasibility frontier.

    `calibration` is the generator's meta-layer table {"f_lo|ratio|r_db|type": {eta_star, witness, fails}}:
    known-feasible combos are reused (witness cached, no new search) with prob CAL_EXPLOIT_P, and a combo
    is written off only after CAL_MAX_FAILS independent failed searches (generator-side RSI)."""
    base = intent.get("base", {})
    ttype = "bound_breaking" if (intent.get("task_type") == "bound_breaking" or intent.get("source") == "assumption") else intent.get("task_type", "near_bound_design")
    if ttype == "mechanism_identification":
        return realize_mechanism_id(rng)
    br_lo, br_hi = _bin_pick(base.get("band_ratio", "*"), (1.5, 9.0))
    cal = calibration if calibration is not None else {}
    if ttype == "bound_breaking":
        combos = [(f, r, d) for f in (1.0, 2.0) for r in (2.5, 3.0, 4.0) for d in (-5.0, -6.0, -8.0)]
        ladder, fams = BB_LADDER, MAG
    else:
        ratios = [r for r in (1.5, 2.0, 3.0, 4.0, 6.0, 9.0) if br_lo <= r < max(br_hi, br_lo + 1e-9)] or [1.5, 2.0, 3.0, 4.0, 6.0]
        combos = [(f, r, d) for f in (1.0, 2.0, 4.0) for r in ratios for d in (-10.0, -15.0, -20.0)]
        ladder, fams = NB_LADDER, NONMAG + MAG
    known = [c for c in combos if _cal_get(cal, _key(c, ttype)).get("eta_star")]
    alive = [c for c in combos if _cal_get(cal, _key(c, ttype)).get("fails", 0) < CAL_MAX_FAILS]
    pool = known if (known and rng.random() < CAL_EXPLOIT_P) else (alive or combos)
    f_lo, ratio, r_db = pool[int(rng.integers(len(pool)))]
    f_hi = f_lo * ratio
    key = _key((f_lo, ratio, r_db), ttype)
    rec = _cal_get(cal, key)
    if rec.get("eta_star") and rec.get("witness"):
        eta_star, wit = rec["eta_star"], rec["witness"]
    else:
        front = feasibility_frontier(f_lo, f_hi, r_db, ladder, fams, seed=int(rng.integers(1 << 30)))
        if front is None:
            rec["fails"] = rec.get("fails", 0) + 1  # one stochastic miss is not proof of infeasibility
            cal[key] = rec
            return None
        eta_star, wit = front
        cal[key] = {"eta_star": eta_star, "witness": wit, "fails": rec.get("fails", 0)}
    lo, hi = _bin_pick(base.get("bound_proximity", "*"), (0.0, 9.0))
    eta = eta_star * float(rng.uniform(0.85, 1.0)) if ttype != "bound_breaking" else max(1.01, eta_star * float(rng.uniform(0.9, 1.0)))
    if not (lo <= eta < hi) and (intent.get("source") == "gap" or intent.get("zpd")):
        if lo > eta_star:
            return None  # the requested cell lies beyond what the generator can witness today
        eta = float(rng.uniform(max(lo, 1e-3), min(hi, eta_star)))  # thicker than the witness -> witness stays valid
    d_nm = bounds.rozanov_min_thickness_nonmagnetic(r_db, tmm.C_MM_GHZ / f_hi, tmm.C_MM_GHZ / f_lo)
    task = {"task_type": ttype, "f_lo": f_lo, "f_hi": f_hi, "r_db_max": r_db, "d_allowed": d_nm / eta,
            "eta_nonmag": eta, "eta_star": eta_star,
            "eta_general": bounds.rozanov_min_mu_thickness(r_db, tmm.C_MM_GHZ / f_hi, tmm.C_MM_GHZ / f_lo) * eta / (MU_S_MAX * d_nm),
            "intent": intent, "_private_witness": wit}
    task["coords"] = coords(task)
    if not verify(task, wit["design"])["passed"]:
        return None
    return task


def verify(task: dict, design: list[dict]) -> dict[str, Any]:
    """Verifier contract: every primitive must pass. Physics-consistency failures are flagged separately."""
    if task["task_type"] == "mechanism_identification":
        return verify_mechanism(task, design)  # type: ignore[arg-type]
    checks: dict[str, Any] = {}
    try:
        stack = tmm.build_stack(design, CATALOG)
    except Exception as e:  # noqa: BLE001
        chk = {"parse": f"invalid design: {e}"}
        return {"passed": False, "checks": chk, "physics_flag": False, "diagnosis": diagnose(chk)}
    lams = band_lams(task["f_lo"], task["f_hi"], 201)
    out = tmm.reflect(stack, lams)
    checks["passive"] = inv.materials_passive(stack, lams)[0]
    checks["power_balance"] = inv.power_balance(out["R"], out["T"])[0]
    thick = sum(e.get("d", 0.0) for e in design)
    checks["thickness"] = thick <= task["d_allowed"] * (1 + 1e-9)
    worst = float(10 * np.log10(np.max(np.clip(out["R"], 1e-30, None))))
    checks["goal"] = worst <= task["r_db_max"]
    band_int = abs(float(np.trapezoid(np.log(np.clip(np.abs(out["r"])[::-1], 1e-300, None)), lams[::-1])))
    rhs = 2 * math.pi**2 * tmm.stack_mu_static_thickness(stack)
    physics_flag = band_int > rhs * (1 + 1e-3)  # beating the general bound = solver/physics bug, never success
    checks["rozanov_consistent"] = not physics_flag
    if task["task_type"] == "bound_breaking":
        checks["drops_nonmagnetic"] = inv.declares_assumption_violation(stack, "nonmagnetic")[0]
    k = int(np.argmax(out["R"]))
    f_worst = float(tmm.C_MM_GHZ / lams[k])
    diag = diagnose(checks, {"goal_db": round(worst - task["r_db_max"], 3), "thickness_mm": round(thick - task["d_allowed"], 4)},
                    {"f_ghz": round(f_worst, 4), "r_db": round(worst, 3),
                     "band_pos": round((f_worst - task["f_lo"]) / max(task["f_hi"] - task["f_lo"], 1e-12), 3)})
    return {"passed": all(bool(v) for v in checks.values()), "checks": checks, "worst_r_db": worst,
            "thickness": thick, "physics_flag": physics_flag, "diagnosis": diag}


# v4.2: typed verdict. The checks form a veto graph evaluated in this order; the diagnosis names the first failing node,
# carries continuous margins (dB above target, mm over budget; <= 0 = satisfied) and, for design tasks, the counterexample
# frequency where |r|^2 is worst. Additive: `passed` and `checks` are unchanged, so every v4.1 consumer reads the same values.
VETO_ORDER = ("parse", "element_in_range", "passive", "power_balance", "thickness", "drops_nonmagnetic", "goal",
              "largest_counterfactual_drop", "mechanism_consistent", "rozanov_consistent")


def diagnose(checks: dict, margins: dict | None = None, counterexample: dict | None = None) -> dict:
    bad = lambda v: isinstance(v, str) or not bool(v)  # noqa: E731  (a string is an error message)
    failing = [c for c in VETO_ORDER if c in checks and bad(checks[c])] + [c for c, v in checks.items() if c not in VETO_ORDER and bad(v)]
    return {"failure": failing[0] if failing else None, "all_failing": failing, "margins": margins or {},
            "counterexample": counterexample if failing else None}


def _ablate(design: list[dict], i: int) -> list[dict]:
    d = [dict(e) for e in design]
    if "sheet_g" in d[i]:
        d.pop(i)
    else:
        d[i]["material"] = "foam" if d[i]["material"] != "foam" else "fr4_like"
    return d


def _band_absorption(design: list[dict], f_lo: float, f_hi: float) -> float:
    return float(np.mean(tmm.reflect(tmm.build_stack(design, CATALOG), band_lams(f_lo, f_hi, 101))["A"]))


MECH_OF = {"sheet": {"salisbury_screen", "jaumann_multisheet"}, "ferrite_A": {"magnetic_absorption"}, "ferrite_B": {"magnetic_absorption"},
           "lossy_dielectric_A": {"debye_relaxation"}, "fr4_like": {"debye_relaxation", "quarter_wave"}, "foam": set()}


def realize_mechanism_id(rng: np.random.Generator) -> dict | None:
    s = str(rng.choice(["jaumann2", "magnetic_sheet", "dielectric"]))
    f_lo = float(rng.choice([2.0, 4.0])); f_hi = f_lo * 2.0
    design, _ = witness(s, f_lo, f_hi, 0.12 * tmm.C_MM_GHZ / f_lo, seed=int(rng.integers(1 << 30)), maxiter=25)
    a0 = _band_absorption(design, f_lo, f_hi)
    drops = [a0 - _band_absorption(_ablate(design, i), f_lo, f_hi) for i in range(len(design))]
    order = np.argsort(drops)[::-1]
    if drops[order[0]] < 0.25 or drops[order[0]] - drops[order[1]] < 0.1:
        return None  # answer would not be unique -> not a well-posed identification task
    task = {"task_type": "mechanism_identification", "f_lo": f_lo, "f_hi": f_hi, "design": design, "eta_nonmag": 0.0,
            "d_allowed": sum(e.get("d", 0) for e in design), "_private_answer": int(order[0]), "drops": drops}
    task["coords"] = coords(task)
    return task


def verify_mechanism(task: dict, answer: dict) -> dict[str, Any]:
    """answer = {"element": index, "mechanism": tag}. Counterfactual ablation decides; no answer key needed.
    v4.2: any non-dict answer or non-integer element fails (v4.1 crashed on these; known gap, prereg A5)."""
    try:
        i, tag = int(answer.get("element", -1)), str(answer.get("mechanism", ""))  # type: ignore[union-attr]
    except Exception as e:  # noqa: BLE001
        chk = {"parse": f"invalid answer: {type(e).__name__}"}
        return {"passed": False, "checks": chk, "physics_flag": False, "diagnosis": diagnose(chk)}
    d = task["design"]
    if not 0 <= i < len(d):
        chk = {"element_in_range": False}
        return {"passed": False, "checks": chk, "physics_flag": False, "diagnosis": diagnose(chk)}
    a0 = _band_absorption(d, task["f_lo"], task["f_hi"])
    drops = [a0 - _band_absorption(_ablate(d, j), task["f_lo"], task["f_hi"]) for j in range(len(d))]
    kind = "sheet" if "sheet_g" in d[i] else d[i]["material"]
    checks = {"largest_counterfactual_drop": drops[i] == max(drops) and drops[i] >= 0.25,
              "mechanism_consistent": tag in MECH_OF.get(kind, set())}
    return {"passed": all(checks.values()), "checks": checks, "drops": drops, "physics_flag": False,
            "diagnosis": diagnose(checks, {"drop_gap": round(drops[i] - max(drops), 4)})}


def public_spec(task: dict) -> dict[str, Any]:
    """What the solver sees. No witness, no answer, no eta (the solver can compute eta from commons bounds)."""
    if task["task_type"] == "mechanism_identification":
        return {"task_type": task["task_type"], "f_lo": task["f_lo"], "f_hi": task["f_hi"], "design": task["design"],
                "deliverable": "{element: index, mechanism: ontology tag}", "coords_public": {k: task["coords"][k] for k in ("physics_family", "task_type")}}
    return {"task_type": "absorber_design", "f_lo": task["f_lo"], "f_hi": task["f_hi"], "r_db_max": task["r_db_max"],
            "d_allowed": task["d_allowed"], "catalog": "public/assets/rf_absorber_materials.json",
            "deliverable": "list of {material, d} | {sheet_g}, from incidence side, PEC behind the last entry"}


def self_test(seed: int = 3) -> dict[str, bool]:
    rng = np.random.default_rng(seed)
    cal: dict = {}
    t = next((x for x in (realize({"source": "own", "task_type": "near_bound_design"}, rng, cal) for _ in range(6)) if x), None)
    b = next((x for x in (realize({"source": "assumption", "break": "nonmagnetic"}, rng, cal) for _ in range(10)) if x), None)
    out = {"near_bound_realized": t is not None, "bound_breaking_realized": b is not None}
    if b is not None:
        out["nonmag_cannot_pass_breaking"] = not any(verify(b, witness(s, b["f_lo"], b["f_hi"], b["d_allowed"], seed=1)[0])["passed"] for s in NONMAG)
        out["eta_nonmag_above_1"] = b["eta_nonmag"] > 1.0
    return out


if __name__ == "__main__":
    print(self_test())
