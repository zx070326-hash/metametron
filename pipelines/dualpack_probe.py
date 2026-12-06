"""v4.1 Q2 probe: physical difficulty eta vs cognitive difficulty rho = eta/eta* on a FROZEN solver panel.

Fixed ruler: the panel (pipelines/dualpack_solvers.PANEL) never learns. Task set: every near-bound combo with a
witnessed frontier eta* (generator calibration) x rho levels; eta = rho * eta*, so the witness (at eta*) stays valid.
Split-sample: the witnessed combos are split once (SPLIT_SEED) into an exploration half, which may be inspected
before prereg A4 is sealed, and a confirmation half, which is run only after sealing.

rho_view (secondary axis): eta / eta*_V, where eta*_V is the generator's frontier restricted to the strategy families
whose mechanisms the member DECLARES (VIEW-level "what it can do"); inf when none of them reaches the first rung.

Usage: python pipelines/dualpack_probe.py --half explore|confirm --cal <calibration.json> --out <json>
       (confirm half also runs the pre-registered ZPD-steering check, zpd_steer)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from pipelines.dualpack_axes import full_report  # noqa: E402
from pipelines.dualpack_solvers import declared_methods, make_panel  # noqa: E402

PACK = ROOT / "packs" / "metamaterials"
RHO_LEVELS = (0.3, 0.5, 0.7, 0.85, 1.0)
SPLIT_SEED = 41
ZPD_MEMBER = "habit2"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


A = _load(PACK / "private" / "tools" / "absorber_tasks.py", "_probe_absorber")  # generator side


def split_combos(cal: dict) -> tuple[list[str], list[str]]:
    keys = sorted(k for k, v in cal.items() if k.endswith("near_bound_design") and isinstance(v, dict) and v.get("eta_star", 0) > 0)
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(keys))
    half = len(keys) // 2
    return [keys[i] for i in perm[:half]], [keys[i] for i in perm[half:]]


def view_reach(rec: dict, member) -> float:
    declared = {mech for m in declared_methods(member) for mech in m["mechanisms"]} | {"quarter_wave"}
    fams = [f for f, (_, mechs, _) in A.STRATEGIES.items() if set(mechs) <= declared]
    return max([rec.get("eta_star_by_family", {}).get(f, 0.0) for f in fams] or [0.0])


def make_task(key: str, rec: dict, rho: float) -> dict:
    f_lo, ratio, r_db = (float(x) for x in key.split("|")[:3])
    f_hi, eta_star = f_lo * ratio, rec["eta_star"]
    d_nm = A.bounds.rozanov_min_thickness_nonmagnetic(r_db, A.tmm.C_MM_GHZ / f_hi, A.tmm.C_MM_GHZ / f_lo)
    task = {"task_type": "near_bound_design", "f_lo": f_lo, "f_hi": f_hi, "r_db_max": r_db, "d_allowed": d_nm / (rho * eta_star),
            "eta_nonmag": rho * eta_star, "eta_star": eta_star}
    task["coords"] = A.coords(task)
    assert A.verify(task, rec["witness"]["design"])["passed"], f"witness invalid for {key} at rho={rho}"
    return task


def run(keys: list[str], cal: dict, seed: int) -> list[dict]:
    panel = make_panel(PACK / "public")
    rows: list[dict] = []
    for ti, (key, rho) in enumerate((k, r) for k in keys for r in RHO_LEVELS):
        rec = cal[key]
        task = make_task(key, rec, rho)
        spec = A.public_spec(task)  # the panel sees only this
        for mi, (name, member) in enumerate(panel.items()):
            design, info = member.solve(spec, np.random.default_rng([seed, ti, mi]), np.random.default_rng([seed, ti, mi, 99]))
            v = A.verify(task, design) if design is not None else {"passed": False}
            ev = view_reach(rec, member)
            rows.append({"task": ti, "combo": key, "member": name, "rho": rho, "eta": task["eta_nonmag"], "eta_star": rec["eta_star"],
                         "eta_star_view": ev, "rho_view": task["eta_nonmag"] / ev if ev > 0 else math.inf,
                         "success": int(bool(v["passed"])), "approach": info.get("approach"),
                         "worst_db": round(float(v.get("worst_r_db", info.get("self_check_db", 0.0))), 2)})
        print(json.dumps({k: rows[-1][k] for k in ("task", "combo", "rho")}), [r["success"] for r in rows[-len(panel):]], flush=True)
    return rows


ZPD_TARGETS = {"eta": (0.03, 0.1), "rho": (0.4, 0.6), "rho_view": 1.19}  # frozen in prereg A4 from the exploration half
N_STEER = 20


def zpd_steer(keys: list[str], cal: dict, seed: int) -> dict:
    """Pre-registered (A4): steer N_STEER tasks per axis to that axis's ZPD target for ZPD_MEMBER (fit on the exploration
    half), on confirmation-half combos only; report ZPD_MEMBER success. eta/rho: targets are the bins closest to p = 0.5
    (the fitted p never reaches 0.5 inside the data); rho_view: the fitted p = 0.5 crossing, capped at the witness (eta <= eta*)."""
    member = make_panel(PACK / "public", (ZPD_MEMBER,))[ZPD_MEMBER]
    rng = np.random.default_rng([seed, 5])
    out = {}
    for ai, axis in enumerate(("eta", "rho", "rho_view")):
        succ, tries, picked = [], 0, []
        while len(succ) < N_STEER and tries < 2000:
            tries += 1
            key = keys[int(rng.integers(len(keys)))]
            rec = cal[key]
            if axis == "eta":
                eta = float(rng.uniform(*ZPD_TARGETS["eta"]))
                if eta > rec["eta_star"]:
                    continue
                rho = eta / rec["eta_star"]
            elif axis == "rho":
                rho = float(rng.uniform(*ZPD_TARGETS["rho"]))
            else:
                ev = view_reach(rec, member)
                if ev <= 0:
                    continue
                rho = min(ZPD_TARGETS["rho_view"] * ev, rec["eta_star"]) / rec["eta_star"]
            task = make_task(key, rec, rho)
            j = len(succ)
            design, _ = member.solve(A.public_spec(task), np.random.default_rng([seed, 900 + ai, j]), np.random.default_rng([seed, 900 + ai, j, 99]))
            succ.append(int(design is not None and bool(A.verify(task, design)["passed"])))
            picked.append({"combo": key, "rho": round(rho, 3), "eta": round(task["eta_nonmag"], 4), "success": succ[-1]})
        p = float(np.mean(succ)) if succ else None
        out[axis] = {"target": ZPD_TARGETS[axis], "n": len(succ), "p": None if p is None else round(p, 3),
                     "in_zpd": p is not None and 0.25 <= p <= 0.75, "tasks": picked}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", choices=("explore", "confirm"), required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261209)
    a = ap.parse_args()
    cal = json.loads(Path(a.cal).read_text(encoding="utf-8"))
    explore, confirm = split_combos(cal)
    keys = explore if a.half == "explore" else confirm
    t0 = time.time()
    rows = run(keys, cal, a.seed)
    out = {"half": a.half, "seed": a.seed, "split_seed": SPLIT_SEED, "combos": keys, "rho_levels": RHO_LEVELS,
           "panel": sorted({r["member"] for r in rows}), "seconds": round(time.time() - t0, 1), "report": full_report(rows), "rows": rows}
    if a.half == "confirm":
        out["zpd_steer"] = zpd_steer(keys, cal, a.seed)
    Path(a.out).write_text(json.dumps(out, indent=1, default=lambda x: None if x != x else x), encoding="utf-8")
    print(json.dumps({k: out["report"]["pooled"][k] for k in ("eta", "rho", "rho_view")}, indent=1))


if __name__ == "__main__":
    main()
