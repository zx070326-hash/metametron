"""Suite 8: v4.2 — sandbox, typed verdict, ruler intake, casebook, law layer, strict adoption, solver-side isolation."""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from metron.dualpack import CapabilityMap, LayeredStore, Ontology, Policy, ingest_episode
from metron.dualpack.casebook import Casebook, validate
from metron.dualpack.convergence import sign_test_p
from metron.dualpack.gen.sandbox import SandboxedModule, SandboxError
from metron.dualpack.laws import LawBook

ROOT = Path(__file__).resolve().parent.parent
COMMONS = ROOT / "packs" / "metamaterials" / "public"
sys.path.insert(0, str(ROOT))
C1 = {"physics_family": "wave_em_planar", "task_type": "near_bound_design", "bound_proximity": 0.15, "band_ratio": 3, "thickness_over_lambda": 0.15}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


A = _load(ROOT / "packs" / "metamaterials" / "private" / "tools" / "absorber_tasks.py", "t42_absorber")
TASK = {"task_type": "near_bound_design", "f_lo": 2.0, "f_hi": 6.0, "r_db_max": -10.0, "d_allowed": 20.0, "eta_nonmag": 0.3}

MODULE = '''
from pathlib import Path
import numpy as np
def _find_public():
    for p in Path(__file__).resolve().parents:
        if (p / "public" / "scripts" / "tmm_whitebox.py").exists():
            return p / "public"
_PUB = _find_public()
PARAMS = {"f_lo": 2.0}
BOUND = {"name": "toy"}
def make_task(params): return {"f_lo": params["f_lo"], "arr": np.arange(3), "_private_x": 7}
def verify(task, sub): return {"passed": bool(sub == task["_private_x"]), "n": int(task["arr"].sum())}
def snoop(task): return open(r"%s", encoding="utf-8").read()
'''


def test_sandbox_proxy_roundtrip_and_isolation(tmp_path: Path) -> None:
    p = tmp_path / "m.py"
    p.write_text(MODULE % (ROOT / "README.md"), encoding="utf-8")
    with SandboxedModule(p, COMMONS, timeout_s=60) as m:
        assert m.PARAMS == {"f_lo": 2.0} and hasattr(m, "BOUND") and not hasattr(m, "CERTIFICATE")
        t = m.make_task(m.PARAMS)
        assert t["f_lo"] == 2.0 and t["arr"] == [0, 1, 2]        # the parent sees a JSON copy ...
        assert m.verify(t, 7) == {"passed": True, "n": 3}       # ... and the worker gets the live object back (numpy intact)
        with pytest.raises(SandboxError):
            m.snoop(t)                                           # reading the repo is refused
        assert any("open-read" in b for b in m.blocked)


def test_typed_verdict_and_mechanism_crash_fixed() -> None:
    v = A.verify(TASK, [{"sheet_g": 1.0}, {"material": "foam", "d": 9.0}])
    d = v["diagnosis"]
    assert v["passed"] is False and d["failure"] == "goal" and d["margins"]["goal_db"] > 0 and 0 <= d["counterexample"]["band_pos"] <= 1
    assert A.verify(TASK, "junk")["diagnosis"]["failure"] == "parse"
    mech = {"task_type": "mechanism_identification", "f_lo": 2.0, "f_hi": 4.0, "design": [{"sheet_g": 1.0}, {"material": "foam", "d": 9.0}]}
    for bad in ("junk", [1, 2], None, {"element": "x"}):
        assert A.verify(mech, bad)["passed"] is False          # v4.1 raised on these


def test_ruler_accepts_only_verified_frontier_claims() -> None:
    AG = _load(ROOT / "pipelines" / "dualpack_agent.py", "t42_agent")
    cal = json.loads((ROOT / "packs" / "metamaterials" / "private" / "meta" / "calibration.json").read_text(encoding="utf-8"))
    key = next(k for k, v in cal.items() if k.endswith("near_bound_design") and isinstance(v, dict) and v.get("eta_star", 0) > 0.1)
    f_lo, ratio, r_db = (float(x) for x in key.split("|")[:3])
    rec = cal[key]
    good = {"f_lo": f_lo, "f_hi": f_lo * ratio, "r_db_max": r_db, "eta": rec["eta_star"], "design": rec["witness"]["design"]}
    bogus = dict(good, eta=4.0)
    out = AG.accept_frontier_claims(AG._load(ROOT / "packs" / "metamaterials" / "private" / "tools" / "absorber_tasks.py", "t42a"),
                                    cal, [good, bogus, {"junk": 1}], "test")
    assert [o["accepted"] for o in out] == [True, False, False]
    assert cal[key]["witnessed_claims"][-1]["source"] == "test"


def test_casebook_schema(tmp_path: Path) -> None:
    cb = Casebook(tmp_path / "cb.jsonl")
    ch = cb.append({"kind": "change", "recurring_problem": "promotion_too_loose", "symptom": "x", "change": "y", "motivation": "z",
                    "sources": [{"ref": "run4", "evidence": "A"}], "expected": {"predictions": ["S1"]}, "context": {}})
    cb.append({"kind": "outcome", "change_id": ch["id"], "prediction": "S1", "verdict": "pass"})
    assert cb.check() == [] and len(cb.by_problem("promotion_too_loose")[0]["outcomes"]) == 1
    with pytest.raises(ValueError):
        cb.append({"kind": "outcome", "change_id": "cb-9999", "prediction": "S1", "verdict": "pass"})
    assert validate({"kind": "change", "recurring_problem": "nope"})
    shipped = ROOT / "docs" / "v42" / "casebook.jsonl"
    if shipped.is_file():
        assert Casebook(shipped).check() == []


def test_lawbook_write_time_check_and_deterministic_retirement(tmp_path: Path) -> None:
    lb = LawBook(tmp_path, COMMONS)
    assert lb.add("witness", {"family": "x"}, check=lambda p: False) is None
    assert lb.add("witness", {"family": "x"}, check=lambda p: True)["commons"] == lb.commons
    other = tmp_path / "commons2"
    import shutil
    shutil.copytree(COMMONS, other)
    (other / "scripts" / "bounds.py").write_text((other / "scripts" / "bounds.py").read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    assert len(LawBook(tmp_path, other)) == 0 and len(LawBook(tmp_path, COMMONS)) == 0  # retired, and retirement is permanent


def test_strict_adoption_needs_a_fresh_paired_window(tmp_path: Path) -> None:
    ont = Ontology.load(COMMONS)
    assert sign_test_p(5, 0) == pytest.approx(1 / 32) and sign_test_p(0, 0) == 1.0
    for result, expect in (({"n": 16, "b": 6, "c": 0}, "established"), ({"n": 16, "b": 0, "c": 0}, "stale")):
        st = LayeredStore(tmp_path / expect, ont, "solver").init("# s")
        cap = CapabilityMap(ont)
        pol = Policy(confirm_window=16)
        it = st.add("skills", "procedure", "use jaumann2 for near_bound_design", C1, "x")
        it.stats.update(shown_s=4, shown_f=0, hidden_s=0, hidden_f=3)
        st.put(it)
        calls = []
        ingest_episode(st, cap, {"task_id": "t", "coords": C1, "success": True}, lambda ep: None, pol,
                       lambda item, n: calls.append(n) or result)
        assert calls == [16] and st.get(it.id).status == expect
        st2 = LayeredStore(tmp_path / f"{expect}_no_confirmer", ont, "solver").init("# s")
        it2 = st2.add("skills", "procedure", "use jaumann2 for near_bound_design", C1, "x")
        it2.stats.update(shown_s=4, shown_f=0, hidden_s=0, hidden_f=3); st2.put(it2)
        ingest_episode(st2, CapabilityMap(ont), {"task_id": "t", "coords": C1, "success": True}, lambda ep: None, pol)
        assert st2.get(it2.id).status == "provisional"         # the online rule alone no longer establishes anything


def test_retrieval_defaults_unchanged_and_admit_filters(tmp_path: Path) -> None:
    ont = Ontology.load(COMMONS)
    st = LayeredStore(tmp_path / "s", ont, "solver").init("# s")
    a = st.add("skills", "procedure", "use jaumann2 for near_bound_design", C1, "x", status="established")
    st.add("skills", "procedure", "use magnetic for near_bound_design", C1, "x")
    r0 = [(u["id"], u["shown"]) for u in st.retrieve(C1, rng=np.random.default_rng(3))]
    r1 = [(u["id"], u["shown"]) for u in st.retrieve(C1, rng=np.random.default_rng(3), admit=None, ablate_p=0.0)]
    assert r0 == r1
    assert [u["id"] for u in st.retrieve(C1, rng=np.random.default_rng(3), admit=lambda it: it.id == a.id)] == [a.id]


def test_identity_dedupe_and_free_ids(tmp_path: Path) -> None:
    ont = Ontology.load(COMMONS)
    st = LayeredStore(tmp_path / "s", ont, "solver").init("# s")
    cap = CapabilityMap(ont)
    for fam in ("jaumann2", "salisbury"):  # titles share 5 of 7 tokens (Jaccard 0.71); identity keeps them apart
        ingest_episode(st, cap, {"task_id": fam, "coords": C1, "success": True, "force_distill": True},
                       lambda ep, f=fam: {"layer": "skills", "title": f"use {f} for near_bound_design", "body": "x",
                                          "applicability": {"family": f}}, Policy())
    assert len([it for it in st.items() if it.layer == "skills"]) == 2
    (st.root / "knowledge" / f"kn-{len(st.index()['items']) + 1:04d}-hand_written.md").write_text("x", encoding="utf-8")
    it = st.add("knowledge", "note", "auto", C1, "y")
    assert not it.id.startswith(f"kn-{len(st.index()['items']):04d}-hand") and (st.root / it.path).read_text(encoding="utf-8") == "y"


def test_v42_solver_is_commons_only_and_off_equals_frozen() -> None:
    for f in ("dualpack_solvers_v42.py",):
        src = (ROOT / "pipelines" / f).read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                assert not any(m.startswith(("metron.dualpack.gen", "metron.generator", "pipelines.dualpack_demo")) for m in mods)
        assert "private" not in src
    from pipelines.dualpack_solvers import ScriptedSolver
    from pipelines.dualpack_solvers_v42 import LawSolver
    task = dict(TASK, f_hi=4.0, d_allowed=12.0)
    spec = A.public_spec(task)
    a = ScriptedSolver(COMMONS, None).solve(spec, np.random.default_rng([1, 2]), np.random.default_rng([1, 2, 99]))
    b = LawSolver(COMMONS, None).solve(spec, np.random.default_rng([1, 2]), np.random.default_rng([1, 2, 99]))
    assert json.dumps(a[0]) == json.dumps(b[0]) and a[1]["approach"] == b[1]["approach"]


def test_necessity_refuses_noop_skills() -> None:
    from pipelines.dualpack_solvers_v42 import LawSolver, law_distiller
    ep = {"approach": "salisbury", "coords": dict(C1), "success": True, "task_id": "t", "cell_hint": "c"}
    assert law_distiller(ep, defaults=("dielectric", "salisbury")) is None            # the solver tries it anyway
    assert law_distiller(dict(ep, approach="jaumann2"), defaults=("dielectric", "salisbury"))["applicability"]["family"] == "jaumann2"

    class It:
        applicability = {"family": "salisbury"}
    s = LawSolver(COMMONS, None, laws=LawBook(None, COMMONS), probe_db=8.0, necessity=True)
    assert s.defaults() == ["dielectric", "salisbury"] and s.admit(A.public_spec(TASK))(It()) is False
