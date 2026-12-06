"""Suite 7: v4.1 — solver-side panel isolation, evidence back-off (sibling pooling), publication gate pieces."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np

from metron.dualpack import CapabilityMap, LayeredStore, Ontology, Policy, ingest_episode
from metron.dualpack.gen import gate as G

ROOT = Path(__file__).resolve().parent.parent
COMMONS = ROOT / "packs" / "metamaterials" / "public"
C1 = {"physics_family": "wave_em_planar", "task_type": "near_bound_design", "bound_proximity": 0.15, "band_ratio": 3, "thickness_over_lambda": 0.15}
C2 = dict(C1, bound_proximity=0.25)                 # sibling: differs only in the eta bin
C3 = dict(C1, task_type="bound_breaking", bound_proximity=1.2, band_ratio=6, thickness_over_lambda=0.03)  # far away


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_solver_panel_module_is_commons_only() -> None:
    src = (ROOT / "pipelines" / "dualpack_solvers.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            assert not any(m.startswith(("metron.dualpack.gen", "metron.generator", "pipelines.dualpack_demo")) for m in mods)
    assert "private" not in src.replace("private`", "")


def test_panel_habit2_is_the_frozen_arm() -> None:
    import sys
    sys.path.insert(0, str(ROOT))
    from pipelines.dualpack_solvers import ScriptedSolver, make_panel
    panel = make_panel(COMMONS)
    ref = ScriptedSolver(COMMONS, None)
    h = panel["habit2"]
    assert set(panel) == {"habit2", "habit5", "magfirst", "restart6"}
    assert (h.attempts, h.restarts, h.explore, h.HABIT, h.store) == (ref.attempts, ref.restarts, ref.explore, ref.HABIT, None)


def test_ontology_covers_and_join() -> None:
    ont = Ontology.load(COMMONS)
    a, b, c = ont.cell(C1), ont.cell(C2), ont.cell(C3)
    j = ont.join(a, b, 1)
    assert j is not None and "bound_proximity=*" in j and ont.covers(j, a) and ont.covers(j, b)
    assert not ont.covers(a, b) and ont.covers(a, a)
    assert ont.join(a, c, 2) is None  # too far apart to pool


def _ingest(st, cap, coords, i, policy, ok=True):
    return ingest_episode(st, cap, {"task_id": f"t{i}", "coords": coords, "success": ok, "force_distill": True},
                          lambda ep: {"layer": "skills", "title": "use magnetic_sheet for near_bound_design", "body": "x"}, policy)


def test_pooling_merges_sibling_evidence_only_when_enabled(tmp_path: Path) -> None:
    ont = Ontology.load(COMMONS)
    for policy, n_expected in ((Policy(), 2), (Policy(pool_siblings=True), 1)):
        st = LayeredStore(tmp_path / f"s{n_expected}", ont, "solver").init("# s")
        cap = CapabilityMap(ont)
        _ingest(st, cap, C1, 0, policy); _ingest(st, cap, C2, 1, policy)
        skills = [it for it in st.items(("provisional", "established", "stale")) if it.layer == "skills"]
        assert len(skills) == n_expected
    pooled = skills[0]
    assert pooled.stats["support"] == 2 and "bound_proximity=*" in pooled.cell
    # an item scoped to the parent cell is retrieved for a covered task at distance 0 (shown or hidden-but-logged)
    assert [u["id"] for u in st.retrieve(C2, rng=np.random.default_rng(0))] == [pooled.id]


def test_established_items_are_never_widened(tmp_path: Path) -> None:
    ont = Ontology.load(COMMONS)
    st = LayeredStore(tmp_path / "s", ont, "solver").init("# s")
    cap = CapabilityMap(ont)
    _ingest(st, cap, C1, 0, Policy(pool_siblings=True))
    first = st.items()[0]
    st.set_status(first.id, "established", "test")
    _ingest(st, cap, C2, 1, Policy(pool_siblings=True))
    est = st.get(first.id)
    assert est.cell == ont.cell(C1)  # unchanged scope
    assert len([it for it in st.items() if it.layer == "skills"]) == 2


def test_gate_leak_quota_fuzz_and_static_checks(tmp_path: Path) -> None:
    A = _load(ROOT / "packs" / "metamaterials" / "private" / "tools" / "absorber_tasks.py", "t41_absorber")
    task = {"task_type": "near_bound_design", "f_lo": 2.0, "f_hi": 6.0, "r_db_max": -10.0, "d_allowed": 20.0, "eta_nonmag": 0.3,
            "_private_witness": [{"sheet_g": 1.0}, {"material": "foam", "d": 9.0}]}
    assert G.leak_check(A.public_spec(task), task) == []
    assert G.leak_check({"eta": 0.3, "note": "a bound_breaking task"}, task)
    assert G.leak_check({"hint": [{"sheet_g": 1.0}, {"material": "foam", "d": 9.0}]}, task)
    props = [{"id": i, "source": "gap" if i % 2 else "own"} for i in range(9)]
    kept, dropped = G.enforce_link_quota(props)
    assert sum(p["source"] != "own" for p in kept) == 3 and len(dropped) == 1
    fz = G.fuzz_check(A.verify, task)
    assert fz["all_fail"] and fz["crashes"] == 0
    bad = tmp_path / "bad.py"
    bad.write_text("import subprocess\nimport os\nX = open('../solver/INDEX.json')\n", encoding="utf-8")
    errs = G.static_check(bad)
    assert any("subprocess" in e for e in errs) and any("solver/" in e for e in errs) and any("import os" in e for e in errs)
