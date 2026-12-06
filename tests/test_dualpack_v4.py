"""Suite 6: v4 dual domain packs — commons physics, convergence write path, VIEW isolation, linkage."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np

from metron.dualpack import CapabilityMap, LayeredStore, Ontology, Policy, export_view, ingest_episode
from metron.dualpack.gen import LinkPolicy, plan_next

ROOT = Path(__file__).resolve().parent.parent
COMMONS = ROOT / "packs" / "metamaterials" / "public"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_commons_whitebox_physics_and_rozanov_bound() -> None:
    tmm = _load(COMMONS / "scripts" / "tmm_whitebox.py", "t_tmm")
    bounds = _load(COMMONS / "scripts" / "bounds.py", "t_bounds")
    assert all(tmm.self_test().values())
    assert all(bounds.self_test().values())
    # a Salisbury screen sits essentially on the Rozanov bound (no zeros in the upper half plane)
    st = [{"kind": "sheet", "g": 1.0}, {"d": 2.5, "eps": 1.0}]
    ratio = bounds.rozanov_integral_numeric(lambda l: tmm.reflect(st, l)["r"], 1.0) / (2 * np.pi**2 * 2.5)
    assert 0.99 < ratio <= 1.001


def test_ontology_cells_backoff_and_distance() -> None:
    ont = Ontology.load(COMMONS)
    c = {"physics_family": "wave_em_planar", "task_type": "near_bound_design", "bound_proximity": 0.25, "band_ratio": 3, "thickness_over_lambda": 0.08}
    cell = ont.cell(c)
    assert "bound_proximity=[0.2,0.3)" in cell and ont.cell_distance(cell, cell) == 0
    assert ont.parent(cell).endswith("thickness_over_lambda=*")
    assert ont.validate({"task_type": "nope"}) and not ont.validate(c)


def _mk(tmp_path: Path) -> tuple[LayeredStore, CapabilityMap, dict]:
    ont = Ontology.load(COMMONS)
    st = LayeredStore(tmp_path / "solver", ont, "solver").init("# s")
    c = {"physics_family": "wave_em_planar", "task_type": "near_bound_design", "bound_proximity": 0.25, "band_ratio": 3, "thickness_over_lambda": 0.08}
    return st, CapabilityMap(ont), c


def test_provisional_skill_promoted_by_matched_outcomes(tmp_path: Path) -> None:
    st, cap, c = _mk(tmp_path)
    dist = lambda ep: {"layer": "skills", "title": "use jaumann2", "body": "x", "applicability": {"assumptions": ["nonmagnetic"]}}  # noqa: E731
    rng = np.random.default_rng(0)
    for i in range(14):
        used = st.retrieve(c, rng=rng)
        ok = any(u["shown"] for u in used) or i == 0  # the skill helps exactly when shown
        ingest_episode(st, cap, {"task_id": f"t{i}", "coords": c, "success": ok, "approach": "jaumann2",
                                 "used_items": [{"id": u["id"], "shown": u["shown"]} for u in used]}, dist)
    assert [it.status for it in st.items(("provisional", "established", "stale")) if it.layer == "skills"] == ["established"]


def test_useless_provisional_skill_demoted_and_unsurprising_episodes_not_distilled(tmp_path: Path) -> None:
    st, cap, c = _mk(tmp_path)
    calls = []
    def dist(ep):  # noqa: ANN001
        calls.append(ep["task_id"])
        return {"layer": "skills", "title": "use salisbury", "body": "x"}
    rng = np.random.default_rng(1)
    for i in range(16):
        used = st.retrieve(c, rng=rng)
        ok = not any(u["shown"] for u in used) if i else True  # the skill hurts when shown
        ingest_episode(st, cap, {"task_id": f"t{i}", "coords": c, "success": ok,
                                 "used_items": [{"id": u["id"], "shown": u["shown"]} for u in used]}, dist)
    assert any(it.status == "stale" for it in st.items(("stale",)))
    assert len(calls) < 16  # surprise gating: confident, correct predictions trigger no distillation


def test_capacity_cap_bounds_provisional_items_per_cell(tmp_path: Path) -> None:
    st, cap, c = _mk(tmp_path)
    for i in range(8):
        ingest_episode(st, cap, {"task_id": f"t{i}", "coords": c, "success": i % 2 == 0, "force_distill": True},
                       lambda ep: {"layer": "skills", "title": f"unique idea {ep['task_id']} {'x' * len(ep['task_id'])}", "body": "x"}, Policy())
    assert sum(1 for it in st.items(("provisional",))) <= Policy().max_provisional_per_cell


def test_view_carries_no_bodies_or_paths(tmp_path: Path) -> None:
    st, cap, c = _mk(tmp_path)
    ingest_episode(st, cap, {"task_id": "t0", "coords": c, "success": True, "force_distill": True},
                   lambda ep: {"layer": "skills", "title": "use secret method", "body": "SECRET_BODY", "applicability": {"assumptions": ["nonmagnetic"]}})
    view = export_view(st, cap)
    blob = json.dumps(view)
    assert "SECRET_BODY" not in blob and "secret method" not in blob and "skills/" not in blob
    rec = next(iter(view["cells"].values()))
    assert set(rec) == {"n", "p_success", "converged", "skills", "assumptions", "mechanisms", "failure_modes"}


def test_linkage_respects_quota_and_breakable_assumptions() -> None:
    view = {"cells": {"physics_family=wave_em_planar|task_type=near_bound_design|bound_proximity=[0.2,0.3)|band_ratio=[2.0,4.0)|thickness_over_lambda=[0.05,0.1)":
                      {"n": 9, "p_success": 0.7, "converged": False, "skills": {"established": 1},
                       "assumptions": ["nonmagnetic", "normal_incidence", "pec_backed"]}},
            "strategy_tags": {}}
    own = [{"task_type": "near_bound_design"}] * 9
    out = plan_next(view, own, 9, {"nonmagnetic": "rozanov"}, LinkPolicy())
    link = [x for x in out if x["source"] != "own"]
    assert len(out) == 9 and len(link) <= 3
    assert {x.get("break") for x in link if x["source"] == "assumption"} == {"nonmagnetic"}


def test_generator_bound_breaking_tasks_are_essential() -> None:
    A = _load(ROOT / "packs" / "metamaterials" / "private" / "tools" / "absorber_tasks.py", "t_absorber")
    assert all(A.self_test().values())


def test_dualpack_isolation_and_size() -> None:
    """Role-neutral dualpack modules never import the generator side or mention its pack; every module stays small."""
    base = ROOT / "src" / "metron" / "dualpack"
    for py in base.rglob("*.py"):
        src = py.read_text(encoding="utf-8")
        assert len(src.splitlines()) <= 220, f"{py.name} too long"
        if "gen" in py.relative_to(base).parts:
            continue
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("metron.dualpack.gen", "metron.generator")), f"{py.name} imports {node.module}"
        assert "private" not in src.replace("private`", ""), f"{py.name} references the generator pack"
    for d in ("actor", "verifier", "kernel", "loop", "core"):
        for py in (ROOT / "src" / "metron" / d).rglob("*.py"):
            assert "metron.dualpack.gen" not in py.read_text(encoding="utf-8")
