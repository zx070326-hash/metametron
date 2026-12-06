"""v4.2 exploration (NOT confirmatory): how often is a later task already solved by re-verifying, in commons, a design the
same solver produced on an earlier task? ("Span" of a witness memory under the physical partial order: a design that
meets R <= r_db over [f_lo, f_hi] within thickness t also meets every task with a sub-band, a looser target and
d_allowed >= t.)

Data: run-4 frozen task streams (docs/v41/run4/backoff_tasks_{sparse,zpd}.json), frozen arm = habit2, solver seeds 1-5,
the same per-task rngs as pipelines/dualpack_backoff.py. Run-4 is finished and published, so these streams are
exploration data for A5. Output: docs/v42/exploration/span_reuse.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from pipelines.dualpack_solvers import ScriptedSolver  # noqa: E402

PACK = ROOT / "packs" / "metamaterials"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def main() -> None:
    A = _load(PACK / "private" / "tools" / "absorber_tasks.py", "_x_abs")
    out = {}
    for stream in ("sparse", "zpd"):
        tasks = json.loads((ROOT / "docs" / "v41" / "run4" / f"backoff_tasks_{stream}.json").read_text(encoding="utf-8"))["S"]
        per_seed = {}
        for seed in (1, 2, 3, 4, 5):
            solver = ScriptedSolver(PACK / "public", None)
            mem: list[tuple[int, list]] = []
            rows = []
            for i, t in enumerate(tasks):
                spec = A.public_spec(t)
                sub, info = solver.solve(spec, np.random.default_rng([seed, i]), np.random.default_rng([seed, i, 99]))
                ok = bool(A.verify(t, sub)["passed"]) if sub is not None else False
                hit_from = None
                if t["task_type"] != "mechanism_identification":
                    for j, d in mem:
                        if A.verify(t, d)["passed"]:
                            hit_from = j; break
                rows.append({"i": i, "round": t["round"], "combo": t.get("combo"), "frozen": int(ok), "mem_hit": hit_from is not None,
                             "hit_from": hit_from, "same_combo": hit_from is not None and tasks[hit_from].get("combo") == t.get("combo")})
                if ok and t["task_type"] != "mechanism_identification":
                    mem.append((i, sub))
            late = [r for r in rows if r["round"] >= 4]
            per_seed[seed] = {
                "frozen": round(float(np.mean([r["frozen"] for r in rows])), 3),
                "with_memory": round(float(np.mean([r["frozen"] or r["mem_hit"] for r in rows])), 3),
                "late_frozen": round(float(np.mean([r["frozen"] for r in late])), 3),
                "late_with_memory": round(float(np.mean([r["frozen"] or r["mem_hit"] for r in late])), 3),
                "hits": sum(r["mem_hit"] for r in rows), "hits_on_frozen_failures": sum(r["mem_hit"] and not r["frozen"] for r in rows),
                "cross_combo_hits": sum(r["mem_hit"] and not r["same_combo"] for r in rows), "rows": rows}
            print(stream, seed, {k: v for k, v in per_seed[seed].items() if k != "rows"}, flush=True)
        out[stream] = per_seed
    (ROOT / "docs" / "v42" / "exploration" / "span_reuse.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
