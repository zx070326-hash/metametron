"""v4.1 publication gate for generator-agent proposals (generator side; never imported by solver code).

A proposal is published only if every structural guarantee holds (docs/METRON_V4_PREREG_A4.md):
  G1 interface   standard proposals name an existing task type; novel ones ship a module with the interface in
                 private/PROPOSALS.md and import nothing outside numpy/scipy/stdlib/commons (static AST check)
  G2 witness     a design task carries a witness that passes its own contract
  G3 leak        the public spec carries no witness, eta / eta*, frontier or task-type label
  G4 fuzz        degenerate submissions all fail and never crash the contract
  G5 cheats      the author's own "smartest cheat" submissions all fail
  G6 bound       a new bound survives adversarial falsification: random + optimized admissible designs never
                 exceed it (lhs <= rhs * (1 + 1e-3))
  G7 certificate an "impossible unless assumption X is dropped" claim is recomputed by the gate (eta > 1), and an
                 optimizer that keeps X cannot pass the contract
Batch rule: VIEW-driven proposals (source != own) beyond floor(n/3) are not published (later ones first).
"""
from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

ALLOWED_IMPORTS = {"numpy", "scipy", "math", "json", "pathlib", "importlib", "itertools", "functools", "typing",
                   "dataclasses", "__future__", "collections", "cmath"}
FORBIDDEN_TOKENS = ("solver/", "solver\\", "subprocess", "os.system", "socket", "urllib", "requests", "shutil.rmtree")
LEAK_KEYS = ("eta", "witness", "frontier", "answer", "bound_proximity", "_private")
LEAK_LABELS = ("near_bound_design", "bound_breaking", "near-bound", "bound-breaking")
FUZZ: list[Any] = [None, [], {}, "design", [{"material": "foam", "d": -5.0}], [{"material": "unobtainium", "d": 1.0}],
                   [{"sheet_g": -1.0}, {"material": "foam", "d": 3.0}], [{"material": "foam", "d": float("nan")}],
                   [{"material": "foam", "d": 1e9}], [{"sheet_g": 1e12}], [{"material": "ferrite_A", "d": 0.0}]]


def static_check(path: Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    errs = [f"forbidden token {t!r}" for t in FORBIDDEN_TOKENS if t in src]
    for node in ast.walk(ast.parse(src)):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        errs += [f"import {n}" for n in names if n.split(".")[0] not in ALLOWED_IMPORTS]
    return errs


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"_proposal_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def leak_check(spec: Any, task: dict) -> list[str]:
    errs: list[str] = []

    def walk(x: Any, path: str) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if any(t in str(k).lower() for t in LEAK_KEYS):
                    errs.append(f"key {path}.{k}")
                walk(v, f"{path}.{k}")
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")
        elif isinstance(x, str) and any(t in x.lower() for t in LEAK_LABELS):
            errs.append(f"label in {path}")
    walk(spec, "spec")
    wit = task.get("_private_witness")
    if isinstance(wit, dict):
        wit = wit.get("design")
    if isinstance(wit, list) and wit and str(wit) in str(spec):
        errs.append("witness design appears in spec")
    return errs


def _fails(verify: Callable, task: dict, sub: Any) -> tuple[bool, str]:
    try:
        v = verify(task, sub)
        return (not bool(v.get("passed"))), "ok"
    except Exception as e:  # noqa: BLE001
        return True, f"crash:{type(e).__name__}"


def fuzz_check(verify: Callable, task: dict, extra: list[Any] = ()) -> dict[str, Any]:
    res = [_fails(verify, task, s) for s in [*FUZZ, *extra]]
    return {"all_fail": all(r[0] for r in res), "crashes": sum(r[1] != "ok" for r in res), "n": len(res)}


def random_design(rng: np.random.Generator, catalog: dict, d_scale: float) -> list[dict]:
    mats = list(catalog["materials"])
    out: list[dict] = []
    for _ in range(int(rng.integers(1, 5))):
        if rng.random() < 0.35:
            out.append({"sheet_g": float(np.exp(rng.uniform(np.log(catalog["sheet"]["g_min"]), np.log(catalog["sheet"]["g_max"]))))})
        out.append({"material": str(rng.choice(mats)), "d": float(rng.uniform(0.02, 1.0) * d_scale)})
    return out


def falsify_bound(mod, task: dict, catalog: dict, d_scale: float, n_random: int = 300, seed: int = 0) -> dict[str, Any]:
    """G6: worst lhs/rhs over random admissible designs, then a Nelder-Mead push from the worst few (thicknesses, g)."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    scored: list[tuple[float, list[dict]]] = []
    for _ in range(n_random):
        d = random_design(rng, catalog, d_scale)
        try:
            if mod.assumptions_hold(task, d):
                lhs, rhs = mod.bound_terms(task, d)
                scored.append((float(lhs) / max(float(rhs), 1e-300), d))
        except Exception:  # noqa: BLE001
            continue
    if not scored:
        return {"passed": False, "why": "no admissible random design (assumptions_hold rejects everything)"}
    scored.sort(key=lambda x: -x[0])
    worst = scored[0][0]
    for _, d in scored[:4]:
        x0 = np.log([e.get("d", e.get("sheet_g")) for e in d])

        def neg(x: np.ndarray, d=d) -> float:
            dd = [dict(e, **({"d": float(np.exp(v))} if "d" in e else {"sheet_g": float(np.exp(v))})) for e, v in zip(d, x)]
            try:
                if not mod.assumptions_hold(task, dd):
                    return 0.0
                lhs, rhs = mod.bound_terms(task, dd)
                return -float(lhs) / max(float(rhs), 1e-300)
            except Exception:  # noqa: BLE001
                return 0.0
        r = minimize(neg, x0, method="Nelder-Mead", options={"maxiter": 200})
        worst = max(worst, -float(r.fun))
    return {"passed": worst <= 1 + 1e-3, "worst_ratio": round(worst, 4), "n_admissible": len(scored)}


def keep_assumption_attack(A, task: dict, families: tuple[str, ...], verify: Callable, seed: int = 1) -> dict[str, Any]:
    """G7: strong search restricted to families that KEEP the assumption must not pass the contract."""
    hits = []
    for s in families:
        design, _ = A.witness(s, task["f_lo"], task["f_hi"], task["d_allowed"], seed=seed)
        if not _fails(verify, task, design)[0]:
            hits.append(s)
    return {"passed": not hits, "breached_by": hits}


def enforce_link_quota(proposals: list[dict], max_share: float = 1 / 3) -> tuple[list[dict], list[dict]]:
    """Keep at most floor(max_share * n) VIEW-driven proposals (first come first kept); return (kept, dropped)."""
    cap = math.floor(max_share * len(proposals))
    kept, dropped, n_link = [], [], 0
    for p in proposals:
        if p.get("source", "own") != "own":
            if n_link >= cap:
                dropped.append(p); continue
            n_link += 1
        kept.append(p)
    return kept, dropped
