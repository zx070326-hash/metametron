"""Suite 9: v4.3 — coverage order, append activation, oblique slice, trial families, id repair, N harness, isolation."""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from metron.dualpack import coverage as CV
from metron.dualpack.laws import LawBook

ROOT = Path(__file__).resolve().parent.parent
PACK = ROOT / "packs" / "metamaterials"
COMMONS = PACK / "public"
sys.path.insert(0, str(ROOT))


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


A = _load(PACK / "private" / "tools" / "absorber_tasks.py", "t43_absorber")
O = _load(PACK / "private" / "tools" / "oblique_tasks.py", "t43_oblique")
TASK = {"task_type": "near_bound_design", "f_lo": 2.0, "f_hi": 4.0, "r_db_max": -10.0, "d_allowed": 12.0, "eta_nonmag": 0.3}


def _imports(src: str) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out += [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
    return out


def test_v43_solver_and_coverage_are_commons_only() -> None:
    for f in (ROOT / "pipelines" / "dualpack_solvers_v43.py", ROOT / "src" / "metron" / "dualpack" / "coverage.py"):
        src = f.read_text(encoding="utf-8")
        assert not any(m.startswith(("metron.dualpack.gen", "metron.generator", "pipelines.dualpack_demo")) for m in _imports(src))
        assert "private" not in src.replace("(no physics and no pack access", "")


def test_cover_solver_defaults_equal_v42() -> None:
    from pipelines.dualpack_solvers_v42 import LawSolver
    from pipelines.dualpack_solvers_v43 import CoverSolver
    spec = A.public_spec(TASK)
    for kw in ({}, {"span": True, "probe_db": 8.0, "necessity": True, "warm": True, "red_line": True}):
        la, lb = LawBook(None, COMMONS), LawBook(None, COMMONS)
        a = LawSolver(COMMONS, None, laws=la, **kw).solve(spec, np.random.default_rng([1, 2]), np.random.default_rng([1, 2, 99]))
        b = CoverSolver(COMMONS, None, laws=lb, **kw).solve(spec, np.random.default_rng([1, 2]), np.random.default_rng([1, 2, 99]))
        assert json.dumps(a[0]) == json.dumps(b[0]) and a[1]["approach"] == b[1]["approach"]


class _Forced:
    def __init__(self, fam: str, shown: bool):
        self.fam, self.shown = fam, shown

    def retrieve(self, coords, k=3, rng=None, **kw):  # noqa: ANN001, ARG002
        return [{"id": "x", "shown": self.shown, "title": f"use {self.fam} for near_bound_design", "path": "", "status": "established",
                 "applicability": {"family": self.fam}}]


def test_append_activation_never_worse_than_hidden() -> None:
    """Shown runs the hidden plan first with the same rng draws, then one extra attempt: shown >= hidden pairwise."""
    from pipelines.dualpack_solvers_v43 import CoverSolver
    for d in (6.0, 9.0, 14.0):
        spec = A.public_spec(dict(TASK, d_allowed=d))
        res = {}
        for shown in (True, False):
            s = CoverSolver(COMMONS, _Forced("magnetic_sheet", shown), laws=LawBook(None, COMMONS), probe_db=4.0, activation="append")
            sub, info = s.solve(spec, np.random.default_rng([3, int(d)]), np.random.default_rng([3, int(d), 99]))
            res[shown] = (A.verify(dict(TASK, d_allowed=d), sub)["passed"], info["self_check_db"])
        assert res[True][0] >= res[False][0] and res[True][1] <= res[False][1] + 1e-12


def test_oblique_slice_and_order() -> None:
    from pipelines.dualpack_solvers_v43 import CoverSolver
    assert all(O.self_test().values())
    t = {"f_lo": 2.0, "f_hi": 6.0, "r_db_max": -6.0, "d_allowed": 4.666}
    wit = [{"material": "ferrite_B", "d": 0.74}, {"material": "ferrite_A", "d": 3.92}]
    s = CoverSolver(COMMONS, None)
    spec = dict(O.public_spec(t))
    assert abs(s.worst_db(wit, spec, 201) - O.worst_db(wit, 2.0, 6.0)) < 1e-9          # solver evaluates at the slice
    assert s.worst_db(wit, dict(spec, incidence_angle_deg=0.0), 201) != s.worst_db(wit, spec, 201)
    w = {"f_lo": 2.0, "f_hi": 6.0, "r_db_max": -6.0, "d_allowed": 5.0, "incidence_angle_deg": 45.0, "polarization": "TE"}
    sub = dict(w, f_lo=3.0, f_hi=5.0, r_db_max=-5.0, d_allowed=4.7)
    assert CV.dominates(w, -6.4, 4.66, sub) and not CV.dominates(w, -6.4, 4.66, dict(sub, polarization="TM"))
    assert not CV.dominates(w, -6.4, 4.66, dict(sub, f_hi=6.5)) and not CV.dominates(w, -6.4, 4.66, dict(sub, d_allowed=4.0))


def test_coverage_helpers() -> None:
    a = {"spec": {"f_lo": 2.0, "f_hi": 6.0}, "worst_db": -12.0, "thickness": 5.0}
    b = {"spec": {"f_lo": 3.0, "f_hi": 5.0}, "worst_db": -10.0, "thickness": 6.0}   # dominated by a
    assert CV.antichain([a, b]) == [a]
    assert CV.zone(-0.1, 3.0, 4.0) == "inside" and CV.zone(3.0, 2.0, 4.0) == "band" and CV.zone(5.0, 2.0, 4.0) == "far"
    assert CV.ring_zone(0.2, 0.2, 0.25) == "inside" and CV.ring_zone(0.24, 0.2, 0.25) == "ring" and CV.ring_zone(0.3, 0.2, 0.25) == "far"
    assert CV.marginal_cover([True, True, False], [True, False, False]) == 1 / 3
    assert abs(CV.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12 and CV.spearman([1, 2], [1, 2]) is None
    assert CV.auc([1, 0, 1, 0], [1, 1, 0, 0]) == 0.5 and CV.auc([3, 2, 1], [1, 1, 0]) == 1.0
    s = CV.boundary_summary([(1.0, 2.0, -10.0)], [0.1, 0.2, 0.3, 0.4], lambda c, e: e <= 0.25)
    assert s == {"1.0|2.0|-10.0": 0.2}


def test_knowledge_ids_unique_and_trial_families_registered() -> None:
    for d in (PACK / "private" / "knowledge", ROOT / "docs" / "v41" / "agent" / "knowledge"):
        nums = [p.name[:7] for p in d.glob("kn-*.md")]
        assert len(nums) == len(set(nums)), d
    idx = json.loads((PACK / "private" / "INDEX.json").read_text(encoding="utf-8"))["items"]
    fams = {v["provenance"]["proposal"]: v for v in idx.values() if v.get("kind") == "task_family" and "proposal" in v["provenance"]}
    assert set(fams) == {"b1-p06", "b2-p05", "b2-p06", "b3-p05", "b4-p04", "b4-p05"}
    from metron.dualpack.gen.gate import static_check
    for fid, v in fams.items():
        assert v["status"] in ("provisional", "established", "stale") and (PACK / "private" / v["path"]).is_file()
        assert not static_check(PACK / "private" / v["path"]) and all(v["provenance"]["gates_sandboxed"].values())


def test_n_harness_prompt_and_audit(tmp_path: Path) -> None:
    import pipelines.dualpack_n as N
    t = N.prompt_template()
    assert all(k in t for k in ("{WS}", "{WS_POSIX}", "{TOOLS_RULE}")) and "private" not in t
    ws = tmp_path / "tools" / "b1-p06"
    calls = [{"tool": "Read", "input": {"file_path": str(ws / "TASK.json")}},
             {"tool": "Bash", "input": {"command": f"cd {N._posix(ws)} && python scratch/x.py"}},
             {"tool": "Read", "input": {"file_path": "D:\\metametron\\packs\\metamaterials\\private\\INDEX.json"}},
             {"tool": "Glob", "input": {"pattern": "**/*.py"}}]
    a = N.audit(calls, ws, "notools")
    assert a["nonread_tools"] == ["Bash"] and len(a["outside"]) == 2
    assert N.audit(calls[:2], ws, "tools")["outside"] == []
    sub, why = N.extract_submission("text\n```json\n[{\"element\": 2, \"mechanism\": \"magnetic_absorption\"}]\n```\nmore")
    assert why == "ok" and sub[0]["element"] == 2
