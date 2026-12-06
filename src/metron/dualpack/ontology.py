"""Shared coordinate vocabulary (commons `assets/ontology.json`) and cell keys."""
from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Ontology:
    axes: dict[str, dict]
    cell_axes: tuple[str, ...]
    bounds: tuple[str, ...] = ()

    @classmethod
    def load(cls, commons_dir: str | Path) -> "Ontology":
        raw = json.loads((Path(commons_dir) / "assets" / "ontology.json").read_text(encoding="utf-8"))
        return cls(raw["axes"], tuple(raw["cell_axes"]), tuple(raw.get("bounds", ())))

    def validate(self, coords: dict[str, Any]) -> list[str]:
        errs: list[str] = []
        for k, v in coords.items():
            ax = self.axes.get(k)
            if ax is None:
                errs.append(f"unknown axis {k!r}")
            elif ax["kind"] == "categorical" and v not in ax["values"]:
                errs.append(f"{k}={v!r} not in vocabulary")
            elif ax["kind"] == "set" and any(x not in ax["values"] for x in (v or [])):
                errs.append(f"{k} has unknown members {[x for x in v if x not in ax['values']]}")
            elif ax["kind"] == "numeric" and not isinstance(v, (int, float)):
                errs.append(f"{k} must be numeric")
        return errs

    def bin_index(self, axis: str, value: float) -> int:
        return max(0, bisect_right(self.axes[axis]["bins"], float(value)) - 1)

    def _label(self, axis: str, value: Any) -> str:
        if value is None:
            return "*"
        if self.axes[axis]["kind"] == "numeric":
            bins = self.axes[axis]["bins"]
            i = self.bin_index(axis, value)
            hi = bins[i + 1] if i + 1 < len(bins) else "inf"
            return f"[{bins[i]},{hi})"
        return str(value)

    def cell(self, coords: dict[str, Any]) -> str:
        return "|".join(f"{a}={self._label(a, coords.get(a))}" for a in self.cell_axes)

    def cell_distance(self, cell_a: str, cell_b: str) -> float:
        """0 for the same cell; categorical mismatch = 1; numeric = |bin difference|; wildcard = 0.5."""
        da = dict(p.split("=", 1) for p in cell_a.split("|"))
        db = dict(p.split("=", 1) for p in cell_b.split("|"))
        dist = 0.0
        for a in self.cell_axes:
            va, vb = da.get(a, "*"), db.get(a, "*")
            if va == vb:
                continue
            if "*" in (va, vb):
                dist += 0.5
            elif self.axes[a]["kind"] == "numeric":
                bins = [str(b) for b in self.axes[a]["bins"]]
                ia = bins.index(va[1:].split(",")[0]) if va[1:].split(",")[0] in bins else 0
                ib = bins.index(vb[1:].split(",")[0]) if vb[1:].split(",")[0] in bins else 0
                dist += abs(ia - ib)
            else:
                dist += 1.0
        return dist

    @staticmethod
    def _parts(cell: str) -> dict[str, str]:
        return dict(p.split("=", 1) for p in cell.split("|"))

    def covers(self, general: str, specific: str) -> bool:
        """True if every axis of `general` is a wildcard or equals `specific` (general is an ancestor-or-self)."""
        g, s = self._parts(general), self._parts(specific)
        return all(g.get(a, "*") in ("*", s.get(a, "*")) for a in self.cell_axes)

    def join(self, a: str, b: str, max_new_wildcards: int) -> str | None:
        """Least general cell covering both (differing axes become '*'), or None if that needs more than
        `max_new_wildcards` axes wildcarded beyond those already wildcarded in both (v4.1 evidence back-off)."""
        pa, pb = self._parts(a), self._parts(b)
        out, new = [], 0
        for ax in self.cell_axes:
            va, vb = pa.get(ax, "*"), pb.get(ax, "*")
            if va == vb:
                out.append(f"{ax}={va}")
            else:
                new += 1
                out.append(f"{ax}=*")
        return "|".join(out) if new <= max_new_wildcards else None

    def parent(self, cell: str) -> str | None:
        """Back-off: wildcard the last non-wildcard axis (used when a cell has too little data)."""
        parts = cell.split("|")
        for i in range(len(parts) - 1, -1, -1):
            k, v = parts[i].split("=", 1)
            if v != "*":
                parts[i] = f"{k}=*"
                return "|".join(parts)
        return None
