"""Generator-only side of the dual packs. Solver-side code must never import this package."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from metron.dualpack import Ontology, commons_dir
from metron.dualpack.store import LayeredStore
from metron.dualpack.gen.linkage import LinkPolicy, plan_next


def generator_store(domain_dir: str | Path) -> LayeredStore:
    d = Path(domain_dir)
    return LayeredStore(d / "private", Ontology.load(commons_dir(d)), role="generator")


def read_solver_view(domain_dir: str | Path) -> dict[str, Any]:
    """The ONLY window the generator has into the solver pack."""
    p = Path(domain_dir) / "solver" / "VIEW.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"cells": {}, "strategy_tags": {}}


__all__ = ["LinkPolicy", "generator_store", "plan_next", "read_solver_view"]
