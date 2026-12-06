"""Metron v4 dual domain packs (role-neutral part).

commons  = packs/<domain>/public/   white-box physics, bounds, invariants, ontology (both sides read)
solver   = packs/<domain>/solver/   the solver's own evolving pack (only the solver reads/writes it;
                                    the generator may read solver/VIEW.json and nothing else)
generator pack and the generator-side linkage live in `metron.dualpack.gen` (never imported
by solver-side code).
"""
from pathlib import Path

from metron.dualpack.capability import CapabilityMap
from metron.dualpack.convergence import Policy, ingest_episode, p_gain, review
from metron.dualpack.ontology import Ontology
from metron.dualpack.store import LAYERS, STATUSES, Item, LayeredStore
from metron.dualpack.view import export_view, write_view


def commons_dir(domain_dir: str | Path) -> Path:
    return Path(domain_dir) / "public"


def solver_store(domain_dir: str | Path) -> LayeredStore:
    d = Path(domain_dir)
    return LayeredStore(d / "solver", Ontology.load(commons_dir(d)), role="solver")


__all__ = ["CapabilityMap", "Item", "LAYERS", "LayeredStore", "Ontology", "Policy", "STATUSES",
           "commons_dir", "export_view", "ingest_episode", "p_gain", "review", "solver_store", "write_view"]
