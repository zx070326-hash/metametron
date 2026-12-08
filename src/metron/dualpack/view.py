"""Solver-side export of the qualitative VIEW that the generator is allowed to read.

The VIEW carries coordinates, counts, self-model estimates, declared applicability
assumptions and failure-mode tallies. It never carries item bodies, code, playbook text,
or episode content, so the generator can find gaps and method assumptions to attack
without being able to target quirks of one particular skill implementation.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from metron.dualpack.capability import CapabilityMap
from metron.dualpack.store import LayeredStore

VIEW_FIELDS = ("n", "p_success", "converged", "skills", "assumptions", "mechanisms", "failure_modes")


def _clean_coverage_boundary(coverage_boundary: Mapping[str, float] | None) -> dict[str, float]:
    if not coverage_boundary:
        return {}
    return {
        str(k): round(float(v), 6)
        for k, v in sorted(coverage_boundary.items(), key=lambda kv: str(kv[0]))
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    }


def export_view(
    store: LayeredStore,
    cap: CapabilityMap,
    converge_k: int = 5,
    coverage_boundary: Mapping[str, float] | None = None,
    slice_boundary: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    cells: dict[str, dict[str, Any]] = {}
    by_cell = defaultdict(list)
    for it in store.items(("provisional", "established")):
        by_cell[it.cell].append(it)
    cases = store.read_jsonl("episodes/cases.jsonl")
    fails = defaultdict(Counter)
    case_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"s": 0, "f": 0})
    for case in cases:
        c_key = str(case.get("cell") or "")
        if c_key:
            case_counts[c_key]["s" if case.get("success") else "f"] += 1
        if not case.get("success") and case.get("failure_mode") and c_key:
            fails[c_key][str(case["failure_mode"])] += 1
    case_leaves = {c for c in case_counts if "=*" not in c}
    for cell in sorted(set(cap.leaf_cells()) | set(by_cell) | case_leaves):
        rec = cap.cells.get(cell) or case_counts.get(cell, {"s": 0, "f": 0})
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
    for case in cases:
        if ap := str(case.get("approach") or "").strip():
            if "/" not in ap and "\\" not in ap and len(ap) <= 40:
                tags[ap] += 1
    out: dict[str, Any] = {
        "schema": "metron.dualpack.view/v1",
        "cells": cells,
        "strategy_tags": dict(tags),
        "convergence_fraction": round(cap.convergence_fraction(converge_k), 3),
        "coverage_boundary": _clean_coverage_boundary(coverage_boundary),
    }
    if slice_boundary is not None:
        out["slice_boundary"] = _clean_coverage_boundary(slice_boundary)
    return out


def write_view(
    store: LayeredStore,
    cap: CapabilityMap,
    converge_k: int = 5,
    coverage_boundary: Mapping[str, float] | None = None,
    slice_boundary: Mapping[str, float] | None = None,
) -> Path:
    view = export_view(store, cap, converge_k, coverage_boundary=coverage_boundary, slice_boundary=slice_boundary)
    p = store.root / "VIEW.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(view, indent=1, sort_keys=True), encoding="utf-8")
    return p
