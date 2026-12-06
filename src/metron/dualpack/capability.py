"""Self-model (meta layer): Beta-Bernoulli success per coordinate cell, surprise, convergence."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from metron.dualpack.ontology import Ontology


@dataclass
class CapabilityMap:
    ontology: Ontology
    cells: dict[str, dict] = field(default_factory=dict)
    min_n_for_cell: int = 3

    def _rec(self, cell: str) -> dict:
        return self.cells.setdefault(cell, {"s": 0, "f": 0, "stable_run": 0})

    def predict(self, cell: str) -> float:
        """P(success) with hierarchical back-off to wildcarded parents when data are thin."""
        c: str | None = cell
        while c is not None:
            r = self.cells.get(c)
            if r and r["s"] + r["f"] >= self.min_n_for_cell:
                return (r["s"] + 1.0) / (r["s"] + r["f"] + 2.0)
            c = self.ontology.parent(c)
        tot_s = sum(r["s"] for r in self.cells.values()); tot_f = sum(r["f"] for r in self.cells.values())
        return (tot_s + 1.0) / (tot_s + tot_f + 2.0)

    def surprise_bits(self, cell: str, success: bool) -> float:
        p = self.predict(cell)
        return -math.log2(p if success else 1.0 - p)

    def update(self, cell: str, success: bool) -> None:
        """Count the outcome in the cell and in every wildcard parent (so back-off has data)."""
        c: str | None = cell
        while c is not None:
            self._rec(c)["s" if success else "f"] += 1
            c = self.ontology.parent(c)

    def mark_change(self, cell: str, changed: bool) -> None:
        r = self._rec(cell)
        r["stable_run"] = 0 if changed else r["stable_run"] + 1

    def converged(self, cell: str, k: int) -> bool:
        r = self.cells.get(cell)
        return bool(r and r["stable_run"] >= k)

    def leaf_cells(self) -> list[str]:
        return sorted(c for c in self.cells if "=*" not in c)

    def convergence_fraction(self, k: int) -> float:
        leaves = self.leaf_cells()
        return sum(self.converged(c, k) for c in leaves) / len(leaves) if leaves else 0.0

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"cells": self.cells}, indent=1, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, ontology: Ontology) -> "CapabilityMap":
        p = Path(path)
        cells = json.loads(p.read_text(encoding="utf-8"))["cells"] if p.is_file() else {}
        return cls(ontology, cells)
