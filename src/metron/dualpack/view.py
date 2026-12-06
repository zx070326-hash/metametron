"""Solver-side export of the qualitative VIEW that the generator is allowed to read.

The VIEW carries coordinates, counts, self-model estimates, declared applicability
assumptions and failure-mode tallies. It never carries item bodies, code, playbook text,
or episode content, so the generator can find gaps and method assumptions to attack
without being able to target quirks of one particular skill implementation.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from metron.dualpack.capability import CapabilityMap
from metron.dualpack.store import LayeredStore

VIEW_FIELDS = ("n", "p_success", "converged", "skills", "assumptions", "mechanisms", "failure_modes")


def export_view(store: LayeredStore, cap: CapabilityMap, converge_k: int = 5) -> dict[str, Any]:
    cells: dict[str, dict[str, Any]] = {}
    by_cell = defaultdict(list)
    for it in store.items(("provisional", "established")):
        by_cell[it.cell].append(it)
    fails = defaultdict(Counter)
    for case in store.read_jsonl("episodes/cases.jsonl"):
        if not case["success"] and case.get("failure_mode"):
            fails[case["cell"]][str(case["failure_mode"])] += 1
    for cell in sorted(set(cap.leaf_cells()) | set(by_cell)):
        rec = cap.cells.get(cell, {"s": 0, "f": 0})
        its = by_cell.get(cell, [])
        cells[cell] = {
            "n": rec["s"] + rec["f"],
            "p_success": round(cap.predict(cell), 3),
            "converged": cap.converged(cell, converge_k),
            "skills": dict(Counter(it.status for it in its if it.layer == "skills")),
            "assumptions": sorted({a for it in its for a in it.applicability.get("assumptions", [])}),
            "mechanisms": sorted({m for it in its for m in it.applicability.get("mechanisms", [])}),
            "failure_modes": dict(fails.get(cell, {})),
        }
    stats_p = store.root / "meta" / "playbook_stats.json"
    tags = Counter(t for v in (json.loads(stats_p.read_text(encoding="utf-8") or "{}").values() if stats_p.is_file() else []) for t in v.get("tags", []))
    return {"schema": "metron.dualpack.view/v1", "cells": cells, "strategy_tags": dict(tags),
            "convergence_fraction": round(cap.convergence_fraction(converge_k), 3)}


def write_view(store: LayeredStore, cap: CapabilityMap, converge_k: int = 5) -> Path:
    view = export_view(store, cap, converge_k)
    p = store.root / "VIEW.json"
    p.write_text(json.dumps(view, indent=1, sort_keys=True), encoding="utf-8")
    return p
