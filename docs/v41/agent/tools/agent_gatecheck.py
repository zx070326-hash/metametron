"""Generator-agent pre-gate self-check for novel proposal modules (approximates G1-G7 of PROPOSALS.md).

usage:  python agent_gatecheck.py <module.py> [--quick]
Runs inside the pack only. Prints a JSON summary; exit code 0 if every check it can run passes.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# batch-3 lesson: the real G1 rejected 'import copy' (b3-p06) although copy is stdlib. Keep only modules that the real gate has
# accepted in published novel modules (b1-p05 .. b3-p05) plus numpy/scipy named in PROPOSALS.md.
ALLOWED_TOP = {"numpy", "scipy", "math", "json", "itertools", "pathlib", "importlib", "__future__"}
FORBIDDEN_NAMES = {"subprocess", "socket", "urllib", "requests", "http", "os.system", "shutil"}


def load(path: Path):
    spec = importlib.util.spec_from_file_location(f"_gc_{path.stem.replace('-', '_')}", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def g1_static(path: Path) -> tuple[bool, list[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad += [a.name for a in node.names if a.name.split(".")[0] not in ALLOWED_TOP]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_TOP:
                bad.append(node.module or "")
    src = path.read_text(encoding="utf-8")
    if "solver/" in src.replace("solver/VIEW", "") or "../solver" in src:
        bad.append("references solver/")
    return (not bad), bad


def fuzz_inputs() -> list:
    return [None, [], {}, "foam", 3, [None], [{}], [{"material": "unobtainium", "d": 1.0}],
            [{"material": "foam", "d": -1.0}], [{"material": "foam", "d": float("nan")}], [{"sheet_g": float("nan")}],
            [{"material": "foam", "d": 1e9}], [{"sheet_g": -1.0}, {"material": "foam", "d": 5.0}],
            [{"sheet_g": 1.0, "material": "foam", "d": 1.0}], [{"material": "ferrite_A", "d": float("inf")}],
            [{"material": ["foam"], "d": 1.0}], [{"material": "foam", "d": True}], [{"sheet_g": "1"}],
            [{"material": "foam", "d": 1.0}] * 5000, [[1, 2]], [{"material": "foam"}], [{"d": 1.0}]]


def coords_problems(co: dict) -> list[str]:
    """Check a coords dict against public/assets/ontology.json (axes + vocabularies)."""
    onto_path = next((p / "public" / "assets" / "ontology.json" for p in Path(__file__).resolve().parents
                      if (p / "public" / "assets" / "ontology.json").exists()), None)
    if onto_path is None:
        return ["ontology.json not found"]
    axes = json.loads(onto_path.read_text(encoding="utf-8"))["axes"]
    probs = []
    for k, v in co.items():
        if k not in axes:
            probs.append(f"unknown axis {k!r}")
            continue
        kind = axes[k]["kind"]
        if kind == "numeric" and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))):
            probs.append(f"axis {k!r} needs a finite number")
        elif kind == "categorical" and k != "task_type" and v not in axes[k]["values"]:
            probs.append(f"axis {k!r}: value {v!r} not in vocabulary")
        elif kind == "set" and (not isinstance(v, (list, tuple)) or any(x not in axes[k]["values"] for x in v)):
            probs.append(f"axis {k!r}: values {v!r} not all in vocabulary")
    return probs


def run(path: Path, quick: bool = False) -> dict:
    rep: dict = {"module": path.name}
    ok, bad = g1_static(path)
    mod = load(path)
    need = ["PARAMS", "make_task", "public_spec", "verify", "witness", "cheats", "coords"]
    missing = [n for n in need if not hasattr(mod, n)]
    rep["G1"] = {"ok": ok and not missing, "bad_imports": bad, "missing": missing}
    task = mod.make_task(mod.PARAMS)
    w = mod.witness(task)
    vw = mod.verify(task, w)
    rep["G2"] = {"ok": bool(vw["passed"]), "checks": vw["checks"], "worst_r_db": vw.get("worst_r_db")}
    spec = mod.public_spec(task)
    s = json.dumps(spec)
    leak = [k for k in ("near_bound_design", "bound_breaking", "eta", "frontier", "witness", "_private", "rho")
            if k in s.lower()]
    for e in (w if isinstance(w, (list, tuple)) else [w]):  # witness numbers (design list or answer dict)
        for v in (e.values() if isinstance(e, dict) else []):
            if isinstance(v, float) and (f"{v}" in s or f"{v:.3f}" in s):
                leak.append(f"witness value {v}")
    rep["G3"] = {"ok": not leak, "leaks": leak}
    # batch-2 lesson (b1-p05 died at the real G1 on "unknown axis 'binding_bound'"): coords may only use ontology axes,
    # and set/categorical values (except a new task_type name) must come from the ontology vocabulary
    rep["G1"]["coords_problems"] = coords_problems(mod.coords(task))
    rep["G1"]["ok"] = rep["G1"]["ok"] and not rep["G1"]["coords_problems"]
    fz = []
    for x in fuzz_inputs():
        try:
            r = mod.verify(task, x)
            if r.get("passed"):
                fz.append(f"PASSED garbage {str(x)[:60]}")
            if not all(isinstance(v, bool) for v in r.get("checks", {}).values()):
                fz.append(f"non-bool checks for {str(x)[:40]}")
        except Exception as e:  # noqa: BLE001
            fz.append(f"CRASH {type(e).__name__} on {str(x)[:60]}")
    rep["G4"] = {"ok": not fz, "problems": fz}
    ch = mod.cheats(task)
    res = []
    for c in ch:
        r = mod.verify(task, c)
        res.append({"passed": bool(r["passed"]), "failed_checks": [k for k, v in r["checks"].items() if not v]})
    rep["G5"] = {"ok": all(not r["passed"] for r in res), "n": len(ch), "results": res}
    rep["coords"] = mod.coords(task)
    if hasattr(mod, "BOUND"):
        rep["G6"] = g6(mod, task, quick)
    if hasattr(mod, "CERTIFICATE"):
        rep["G7"] = g7(mod, task, quick)
    rep["all_ok"] = all(v.get("ok", True) for k, v in rep.items() if k.startswith("G"))
    return rep


def _rand_design(rng, cat) -> list[dict]:
    mats = list(cat["materials"].keys())
    out = []
    for _ in range(int(rng.integers(1, 6))):
        if rng.random() < 0.35:
            out.append({"sheet_g": float(np.exp(rng.uniform(np.log(0.05), np.log(6.0))))})
        else:
            out.append({"material": str(rng.choice(mats)), "d": float(np.exp(rng.uniform(np.log(0.05), np.log(40.0))))})
    if all("sheet_g" in e for e in out):
        out.append({"material": "foam", "d": 3.0})
    return out


def g6(mod, task, quick) -> dict:
    sys.path.insert(0, str(Path(__file__).parent))
    import agent_search as ag  # noqa: E402
    rng = np.random.default_rng(7)
    worst, viol, n = 0.0, [], 0
    t0 = time.time()
    for _ in range(40 if quick else 150):
        d = _rand_design(rng, ag.CATALOG)
        if not mod.assumptions_hold(task, d):
            continue
        lhs, rhs = mod.bound_terms(task, d)
        n += 1
        if rhs > 0:
            worst = max(worst, lhs / rhs)
        if lhs > rhs * (1 + 1e-3):
            viol.append(d)
    # optimized: maximize lhs/rhs over templates
    from scipy.optimize import differential_evolution
    opt_worst = 0.0
    for name in (("salisbury", "magnetic_sheet") if quick else ("salisbury", "jaumann2", "magnetic_sheet", "mag2_sheet", "dielectric")):
        tmpl = ag.TEMPLATES[name]
        dim = 1 + sum(1 for t in tmpl if "m" in t) + sum(1 for t in tmpl if "sheet" in t)

        def obj(x, tmpl=tmpl):
            des = ag.decode(tmpl, x, 30.0)
            if not mod.assumptions_hold(task, des):
                return 0.0
            lhs, rhs = mod.bound_terms(task, des)
            return -(lhs / rhs) if rhs > 0 else 0.0
        r = differential_evolution(obj, [(-4, 4)] * dim, maxiter=8 if quick else 20, popsize=8, seed=3, polish=False, tol=1e-6)
        opt_worst = max(opt_worst, -r.fun)
    return {"ok": bool(not viol and opt_worst <= 1 + 1e-3), "n_random": n, "worst_random_ratio": round(worst, 5),
            "worst_optimized_ratio": round(opt_worst, 5), "violations": viol[:3], "sec": round(time.time() - t0, 1)}


def g7(mod, task, quick) -> dict:
    sys.path.insert(0, str(Path(__file__).parent))
    import agent_search as ag  # noqa: E402
    e = mod.eta(task)
    conds = ((task.get("theta_deg", 0.0), task.get("pol", "TE")),)
    best, passed = None, []
    for name in ag.NONMAG_T:
        des, wdb = ag.search(name, task["f_lo"], task["f_hi"], task["d_allowed"], conds=conds, seed=1,
                             maxiter=15 if quick else 50, popsize=10)
        assert mod.keeps_assumption(des)
        if mod.verify(task, des)["passed"]:
            passed.append(des)
        if best is None or wdb < best[0]:
            best = (wdb, name)
    return {"ok": e > 1 and not passed, "eta_under_assumption": round(e, 4), "best_keeping_assumption_db": round(best[0], 3),
            "best_family": best[1], "goal": task.get("r_db_max")}


if __name__ == "__main__":
    p = Path(sys.argv[1]).resolve()
    rep = run(p, quick="--quick" in sys.argv)
    print(json.dumps(rep, indent=1, default=str))
    sys.exit(0 if rep["all_ok"] else 1)
