"""Unified Self-Contained Dualpack & LawCourt Substrate Test Suite (`tests/test_dualpack_substrate.py`)."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path
import shutil
import threading
import warnings

import numpy as np
import pytest

from metron.core.harbor import BudgetedHarborOracle, harbor_report_to_candidate_record
from metron.dualpack import CapabilityMap, LayeredStore, Ontology, Policy, coverage as CV, export_view, ingest_episode
from metron.dualpack.casebook import Casebook, validate
from metron.dualpack.convergence import sign_test_p
from metron.dualpack.gen import LinkPolicy, gate as G, plan_next
from metron.dualpack.gen.sandbox import SandboxError, SandboxedModule
from metron.dualpack.harbor_bridge import (
    commit_frontier_updates,
    generate_frontier_harbor_tasks,
    make_rescale_verifier,
    record_episode_to_substrate,
    refresh_solver_view,
    scan_hint_leaks,
    seed_red_lines_from_commons,
)
from metron.dualpack.laws import LawBook, commons_hash
from metron.generator.blackbox_mcp import BlackboxOracleState
from metron.generator.verifier_audit import check_ast_safety, run_verifier_self_test

ROOT = Path(__file__).resolve().parent.parent
EM_PACK = ROOT / "packs" / "metamaterials"
AC_PACK = ROOT / "packs" / "acoustics"
PDE_PACK = ROOT / "packs" / "pde_topology"
EM, AC, PDE = EM_PACK / "public", AC_PACK / "public", PDE_PACK / "public"

C1 = {
    "physics_family": "wave_em_planar",
    "task_type": "near_bound_design",
    "bound_proximity": 0.15,
    "band_ratio": 3,
    "thickness_over_lambda": 0.15,
}
C2 = dict(C1, bound_proximity=0.25)
C3 = dict(C1, task_type="bound_breaking", bound_proximity=1.2, band_ratio=6, thickness_over_lambda=0.03)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


LC = _load(EM / "scripts" / "lawcourt.py", "_test_lawcourt")


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# ---------------------------------------------------------------------------
# 1. Commons White-Box Physics & Byte-Identical Domain-Neutral Court
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["quad.py", "lawcourt.py"])
def test_domain_neutral_court_files_identical_in_both_commons(name: str) -> None:
    em_bytes = (EM / "scripts" / name).read_bytes()
    assert em_bytes == (AC / "scripts" / name).read_bytes()
    assert em_bytes == (PDE / "scripts" / name).read_bytes()


def test_commons_whitebox_physics_and_rozanov_bound() -> None:
    tmm = _load(EM / "scripts" / "tmm_whitebox.py", "t_tmm_em")
    bounds = _load(EM / "scripts" / "bounds.py", "t_bounds_em")
    assert all(tmm.self_test().values())
    assert all(bounds.self_test().values())
    st = [{"kind": "sheet", "g": 1.0}, {"d": 2.5, "eps": 1.0}]
    ratio = bounds.rozanov_integral_numeric(lambda l: tmm.reflect(st, l)["r"], 1.0) / (2 * np.pi**2 * 2.5)
    assert 0.99 < ratio <= 1.001

    ac_tmm = _load(AC / "scripts" / "tmm_acoustic.py", "t_tmm_ac")
    ac_bounds = _load(AC / "scripts" / "bounds.py", "t_bounds_ac")
    assert all(ac_tmm.self_test().values())
    assert all(ac_bounds.self_test().values())


@pytest.mark.parametrize(
    "pub,space",
    [
        (EM, {"theta_deg": [0, 85], "pol": ["TE", "TM"], "exit": "pec"}),
        (AC, {"theta_deg": [0, 85], "exit": "rigid"}),
    ],
)
def test_stable_reflection_matches_transfer_matrix(pub: Path, space: dict) -> None:
    A = LC.find_adapter(pub)
    rng = np.random.default_rng(3)
    lam = np.logspace(-1, 4, 120)
    for s, d in A.sample(rng, space, 25):
        st = A.build(d)
        kw = {"pol": s["pol"]} if "pol" in s else {}
        r1 = A.tmm.reflect(st, lam, exit=A._exit(s), theta_deg=s["theta_deg"], **kw)["r"]
        r2 = A.reflect_stable(st, lam, s)
        ok = np.isfinite(r1)
        assert np.max(np.abs(np.abs(r1[ok]) - np.abs(r2[ok]))) < 1e-9


@pytest.mark.parametrize("g", [0.5, 1.0, 2.0])
def test_exact_sheet_identity(g: float) -> None:
    A = LC.find_adapter(EM)
    d = [{"sheet_g": g}, {"eps": {"model": "const", "value": 6.85}, "mu": {"model": "const", "value": 1.0}, "d": 1.25}]
    obs = A.observable("ln_r_rel", {"theta_deg": 0.0, "pol": "TE", "exit": "pec"}, d)
    assert abs(obs / (2 * math.pi**2 * 1.25 * min(g, 1.0)) - 1) < 1e-3


@pytest.mark.parametrize(
    "pub,space,wkey",
    [
        (EM, {"theta_deg": 0.0, "pol": ["TE", "TM"], "exit": "pec"}, "mu_s"),
        (AC, {"theta_deg": 0.0, "exit": "rigid"}, "kappa_s"),
    ],
)
def test_cited_laws_hold_on_random_passive_stacks(pub: Path, space: dict, wkey: str) -> None:
    A = LC.find_adapter(pub)
    rng = np.random.default_rng(11)
    worst = 0.0
    for s, d in A.sample(rng, space, 25):
        rhs = 2 * math.pi**2 * sum(x[wkey] * x["d"] for x in A.static(d) if x["kind"] == "layer")
        worst = max(worst, A.observable("ln_r_rel", s, d) / rhs)
    assert worst <= 1 + LC.TOL


# ---------------------------------------------------------------------------
# 2. Ontology, LayeredStore, Convergence, VIEW, Coverage, Gate & Casebook
# ---------------------------------------------------------------------------


def test_ontology_cells_backoff_distance_covers_and_join() -> None:
    ont = Ontology.load(EM)
    c = dict(C1, bound_proximity=0.25)
    cell = ont.cell(c)
    assert "bound_proximity=[0.2,0.3)" in cell and ont.cell_distance(cell, cell) == 0
    assert ont.parent(cell).endswith("thickness_over_lambda=*")
    assert ont.validate({"task_type": "nope"}) and not ont.validate(c)

    a, b, far = ont.cell(C1), ont.cell(C2), ont.cell(C3)
    joined = ont.join(a, b, 1)
    assert joined is not None and "bound_proximity=*" in joined and ont.covers(joined, a) and ont.covers(joined, b)
    assert not ont.covers(a, b) and ont.covers(a, a)
    assert ont.join(a, far, 2) is None


def test_store_promotion_demotion_capacity_pooling_confirmation_and_view(tmp_path: Path) -> None:
    ont = Ontology.load(EM)
    # 1. Online matched A/B promotion
    st = LayeredStore(tmp_path / "promo", ont, "solver").init("# s")
    cap = CapabilityMap(ont)
    rng = np.random.default_rng(0)
    for i in range(14):
        used = st.retrieve(C2, rng=rng)
        ok = any(u["shown"] for u in used) or i == 0
        ingest_episode(
            st,
            cap,
            {"task_id": f"t{i}", "coords": C2, "success": ok, "used_items": [{"id": u["id"], "shown": u["shown"]} for u in used]},
            lambda _ep: {"layer": "skills", "title": "use jaumann2", "body": "x", "applicability": {"assumptions": ["nonmagnetic"]}},
        )
    assert [it.status for it in st.items(("provisional", "established", "stale")) if it.layer == "skills"] == ["established"]

    # 2. Harmful provisional demotion + surprise gating
    st_d = LayeredStore(tmp_path / "demote", ont, "solver").init("# s")
    cap_d = CapabilityMap(ont)
    calls: list[str] = []
    rng_d = np.random.default_rng(1)
    for i in range(16):
        used = st_d.retrieve(C2, rng=rng_d)
        ok = (not any(u["shown"] for u in used)) if i else True
        ingest_episode(
            st_d,
            cap_d,
            {"task_id": f"t{i}", "coords": C2, "success": ok, "used_items": [{"id": u["id"], "shown": u["shown"]} for u in used]},
            lambda ep: calls.append(ep["task_id"]) or {"layer": "skills", "title": "use salisbury", "body": "x"},
        )
    assert any(it.status == "stale" for it in st_d.items(("stale",))) and len(calls) < 16

    # 3. Capacity cap + sibling pooling + established non-widening
    st_c = LayeredStore(tmp_path / "cap", ont, "solver").init("# s")
    cap_c = CapabilityMap(ont)
    for i in range(8):
        ingest_episode(
            st_c,
            cap_c,
            {"task_id": f"t{i}", "coords": C2, "success": i % 2 == 0, "force_distill": True},
            lambda ep: {"layer": "skills", "title": f"unique idea {ep['task_id']} {'x' * len(ep['task_id'])}", "body": "x"},
            Policy(),
        )
    assert sum(1 for it in st_c.items(("provisional",))) <= Policy().max_provisional_per_cell

    for pol, n_exp in ((Policy(), 2), (Policy(pool_siblings=True), 1)):
        st_p = LayeredStore(tmp_path / f"pool_{n_exp}", ont, "solver").init("# s")
        cap_p = CapabilityMap(ont)
        for idx, crd in enumerate((C1, C2)):
            ingest_episode(
                st_p,
                cap_p,
                {"task_id": f"p{idx}", "coords": crd, "success": True, "force_distill": True},
                lambda _ep: {"layer": "skills", "title": "use magnetic_sheet for near_bound_design", "body": "x"},
                pol,
            )
        skills = [it for it in st_p.items(("provisional", "established", "stale")) if it.layer == "skills"]
        assert len(skills) == n_exp
    assert skills[0].stats["support"] == 2 and "bound_proximity=*" in skills[0].cell

    # Established items never widen
    st_nw = LayeredStore(tmp_path / "nowiden", ont, "solver").init("# s")
    cap_nw = CapabilityMap(ont)
    ingest_episode(st_nw, cap_nw, {"task_id": "e0", "coords": C1, "success": True, "force_distill": True}, lambda _ep: {"layer": "skills", "title": "use magnetic_sheet", "body": "x"}, Policy(pool_siblings=True))
    first = st_nw.items()[0]
    st_nw.set_status(first.id, "established", "test")
    ingest_episode(st_nw, cap_nw, {"task_id": "e1", "coords": C2, "success": True, "force_distill": True}, lambda _ep: {"layer": "skills", "title": "use magnetic_sheet", "body": "x"}, Policy(pool_siblings=True))
    assert st_nw.get(first.id).cell == ont.cell(C1) and len([it for it in st_nw.items() if it.layer == "skills"]) == 2

    # 4. Strict fresh paired confirmation window & sign test
    assert sign_test_p(5, 0) == pytest.approx(1 / 32) and sign_test_p(0, 0) == 1.0
    for result, expect in (({"n": 16, "b": 6, "c": 0}, "established"), ({"n": 16, "b": 0, "c": 0}, "stale")):
        st_cf = LayeredStore(tmp_path / f"cf_{expect}", ont, "solver").init("# s")
        it = st_cf.add("skills", "procedure", "use jaumann2", C1, "x")
        it.stats.update(shown_s=4, shown_f=0, hidden_s=0, hidden_f=3)
        st_cf.put(it)
        ingest_episode(st_cf, CapabilityMap(ont), {"task_id": "t", "coords": C1, "success": True}, lambda _ep: None, Policy(confirm_window=16), lambda _it, _n: result)
        assert st_cf.get(it.id).status == expect

    # 5. Retrieval admit filter, identity dedupe, free IDs, and VIEW body/path isolation
    st_v = LayeredStore(tmp_path / "view_iso", ont, "solver").init("# s")
    cap_v = CapabilityMap(ont)
    for fam in ("jaumann2", "salisbury"):
        ingest_episode(
            st_v,
            cap_v,
            {"task_id": fam, "coords": C1, "success": True, "force_distill": True},
            lambda _ep, f=fam: {"layer": "skills", "title": f"use {f} secret", "body": "SECRET_BODY", "applicability": {"family": f, "assumptions": ["nonmagnetic"]}},
        )
    assert len([it for it in st_v.items() if it.layer == "skills"]) == 2
    (st_v.root / "knowledge" / f"kn-{len(st_v.index()['items']) + 1:04d}-hand.md").write_text("x", encoding="utf-8")
    auto_it = st_v.add("knowledge", "note", "auto", C1, "y")
    assert not auto_it.id.endswith("hand")
    a_id = st_v.items()[0].id
    assert [u["id"] for u in st_v.retrieve(C1, rng=np.random.default_rng(3), admit=lambda x: x.id == a_id)] == [a_id]

    view = export_view(st_v, cap_v)
    blob = json.dumps(view)
    assert "SECRET_BODY" not in blob and "secret" not in blob and "skills/" not in blob
    rec = next(iter(view["cells"].values()))
    assert set(rec) == {"n", "p_success", "converged", "skills", "assumptions", "mechanisms", "failure_modes"}


def test_linkage_coverage_casebook_and_gate_checks(tmp_path: Path) -> None:
    # Linkage quota & breakable assumptions
    view = {
        "cells": {
            "physics_family=wave_em_planar|task_type=near_bound_design|bound_proximity=[0.2,0.3)|band_ratio=[2.0,4.0)|thickness_over_lambda=[0.05,0.1)": {
                "n": 9,
                "p_success": 0.7,
                "converged": False,
                "skills": {"established": 1},
                "assumptions": ["nonmagnetic", "normal_incidence", "pec_backed"],
            }
        },
        "strategy_tags": {},
    }
    out = plan_next(view, [{"task_type": "near_bound_design"}] * 9, 9, {"nonmagnetic": "rozanov"}, LinkPolicy())
    assert len(out) == 9 and sum(x["source"] != "own" for x in out) <= 3
    assert {x.get("break") for x in out if x["source"] == "assumption"} == {"nonmagnetic"}

    # Coverage partial order & helpers
    w = {"f_lo": 2.0, "f_hi": 6.0, "r_db_max": -6.0, "d_allowed": 5.0, "incidence_angle_deg": 45.0, "polarization": "TE"}
    sub = dict(w, f_lo=3.0, f_hi=5.0, r_db_max=-5.0, d_allowed=4.7)
    assert CV.dominates(w, -6.4, 4.66, sub) and not CV.dominates(w, -6.4, 4.66, dict(sub, polarization="TM"))
    assert not CV.dominates(w, -6.4, 4.66, dict(sub, f_hi=6.5)) and not CV.dominates(w, -6.4, 4.66, dict(sub, d_allowed=4.0))
    a = {"spec": {"f_lo": 2.0, "f_hi": 6.0}, "worst_db": -12.0, "thickness": 5.0}
    b = {"spec": {"f_lo": 3.0, "f_hi": 5.0}, "worst_db": -10.0, "thickness": 6.0}
    assert CV.antichain([a, b]) == [a]
    assert CV.zone(-0.1, 3.0, 4.0) == "inside" and CV.zone(3.0, 2.0, 4.0) == "band" and CV.zone(5.0, 2.0, 4.0) == "far"
    assert CV.ring_zone(0.2, 0.2, 0.25) == "inside" and CV.ring_zone(0.24, 0.2, 0.25) == "ring" and CV.ring_zone(0.3, 0.2, 0.25) == "far"
    assert CV.marginal_cover([True, True, False], [True, False, False]) == 1 / 3
    assert abs(CV.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12 and CV.spearman([1, 2], [1, 2]) is None
    assert CV.auc([1, 0, 1, 0], [1, 1, 0, 0]) == 0.5 and CV.auc([3, 2, 1], [1, 1, 0]) == 1.0
    assert CV.boundary_summary([(1.0, 2.0, -10.0)], [0.1, 0.2, 0.3, 0.4], lambda _c, e: e <= 0.25) == {"1.0|2.0|-10.0": 0.2}

    # Casebook schema
    cb = Casebook(tmp_path / "cb.jsonl")
    ch = cb.append(
        {
            "kind": "change",
            "recurring_problem": "promotion_too_loose",
            "symptom": "x",
            "change": "y",
            "motivation": "z",
            "sources": [{"ref": "run4", "evidence": "A"}],
            "expected": {"predictions": ["S1"]},
            "context": {},
        }
    )
    cb.append({"kind": "outcome", "change_id": ch["id"], "prediction": "S1", "verdict": "pass"})
    assert cb.check() == [] and len(cb.by_problem("promotion_too_loose")[0]["outcomes"]) == 1
    with pytest.raises(ValueError):
        cb.append({"kind": "outcome", "change_id": "cb-9999", "prediction": "S1", "verdict": "pass"})
    assert validate({"kind": "change", "recurring_problem": "nope"})

    # Gate checks
    A = _load(EM_PACK / "private" / "tools" / "absorber_tasks.py", "t_gate_absorber")
    task = {
        "task_type": "near_bound_design",
        "f_lo": 2.0,
        "f_hi": 6.0,
        "r_db_max": -10.0,
        "d_allowed": 20.0,
        "eta_nonmag": 0.3,
        "_private_witness": [{"sheet_g": 1.0}, {"material": "foam", "d": 9.0}],
    }
    assert G.leak_check(A.public_spec(task), task) == []
    assert G.leak_check({"eta": 0.3, "note": "a bound_breaking task"}, task)
    assert G.leak_check({"hint": [{"sheet_g": 1.0}, {"material": "foam", "d": 9.0}]}, task)
    kept, dropped = G.enforce_link_quota([{"id": i, "source": "gap" if i % 2 else "own"} for i in range(9)])
    assert sum(p["source"] != "own" for p in kept) == 3 and len(dropped) == 1
    fz = G.fuzz_check(A.verify, task)
    assert fz["all_fail"] and fz["crashes"] == 0
    bad = tmp_path / "bad.py"
    bad.write_text("import subprocess\nimport os\nX = open('../solver/INDEX.json')\n", encoding="utf-8")
    errs = G.static_check(bad)
    assert any("subprocess" in e for e in errs) and any("solver/" in e for e in errs) and any("import os" in e for e in errs)


# ---------------------------------------------------------------------------
# 3. SandboxedModule & Preserved Private Task Families (EM + Acoustics)
# ---------------------------------------------------------------------------


_SANDBOX_MOD = """
from pathlib import Path
import numpy as np
PARAMS = {"f_lo": 2.0}
BOUND = {"name": "toy"}
def make_task(params): return {"f_lo": params["f_lo"], "arr": np.arange(3), "_private_x": 7}
def verify(task, sub): return {"passed": bool(sub == task["_private_x"]), "n": int(task["arr"].sum())}
def snoop(task): return open(r"%s", encoding="utf-8").read()
"""


def test_sandbox_isolation_stderr_drain_and_preserved_task_families(tmp_path: Path) -> None:
    p = tmp_path / "m.py"
    p.write_text(_SANDBOX_MOD % (ROOT / "README.md"), encoding="utf-8")
    with SandboxedModule(p, EM, timeout_s=60) as m:
        assert m.PARAMS == {"f_lo": 2.0} and hasattr(m, "BOUND")
        t = m.make_task(m.PARAMS)
        assert t["f_lo"] == 2.0 and t["arr"] == [0, 1, 2]
        assert m.verify(t, 7) == {"passed": True, "n": 3}
        with pytest.raises(SandboxError):
            m.snoop(t)
        assert any("open-read" in b for b in m.blocked)

    # Stderr flood drain
    noisy = tmp_path / "noisy.py"
    noisy.write_text("import sys\ndef f(n):\n    for _ in range(n):\n        sys.stderr.write('warning ' * 50 + chr(10))\n    return n\n", encoding="utf-8")
    n0 = threading.active_count()
    with SandboxedModule(noisy, EM, timeout_s=20) as m:
        assert all(m.f(150) == 150 for _ in range(25))
        assert threading.active_count() - n0 <= 2

    # EM private tools & registered task families
    A = _load(EM_PACK / "private" / "tools" / "absorber_tasks.py", "t_sub_absorber")
    O = _load(EM_PACK / "private" / "tools" / "oblique_tasks.py", "t_sub_oblique")
    assert all(A.self_test().values()) and all(O.self_test().values())
    t_em = {"task_type": "near_bound_design", "f_lo": 2.0, "f_hi": 6.0, "r_db_max": -10.0, "d_allowed": 20.0, "eta_nonmag": 0.3}
    v = A.verify(t_em, [{"sheet_g": 1.0}, {"material": "foam", "d": 9.0}])
    assert v["passed"] is False and v["diagnosis"]["failure"] == "goal" and A.verify(t_em, "junk")["diagnosis"]["failure"] == "parse"
    mech = {"task_type": "mechanism_identification", "f_lo": 2.0, "f_hi": 4.0, "design": [{"sheet_g": 1.0}, {"material": "foam", "d": 9.0}]}
    for bad_sub in ("junk", [1, 2], None, {"element": "x"}):
        assert A.verify(mech, bad_sub)["passed"] is False

    kn_nums = [f.name[:7] for f in (EM_PACK / "private" / "knowledge").glob("kn-*.md")]
    assert len(kn_nums) == len(set(kn_nums))
    idx_items = json.loads((EM_PACK / "private" / "INDEX.json").read_text(encoding="utf-8"))["items"]
    fams = {v["provenance"]["proposal"]: v for v in idx_items.values() if v.get("kind") == "task_family" and "proposal" in v["provenance"]}
    assert set(fams) == {"b1-p06", "b2-p05", "b2-p06", "b3-p05", "b4-p04", "b4-p05"}
    for fam_v in fams.values():
        fpath = EM_PACK / "private" / fam_v["path"]
        assert fpath.is_file() and not G.static_check(fpath)
    for g2 in ("g2-01.py", "g2-02.py", "g2-03.py"):
        assert not G.static_check(EM_PACK / "private" / "tools" / "families" / g2)

    # Acoustic private task families in SandboxedModule
    for fid in ("a1-n01", "a2-o01"):
        with SandboxedModule(AC_PACK / "private" / "tools" / "families" / f"{fid}.py", AC, timeout_s=180) as m:
            t_ac = m.make_task(dict(m.PARAMS))
            assert m.verify(t_ac, t_ac["_private_witness"])["passed"]
            assert not m.verify(t_ac, [{"material": "foam_A", "d": 1.0}])["passed"]
            assert not m.verify(t_ac, "nonsense")["passed"]
            assert G.leak_check(m.public_spec(t_ac), dict(t_ac)) == []


# ---------------------------------------------------------------------------
# 4. Self-Contained LawCourt: hear, narrowing, retirement, anchor & s*
# ---------------------------------------------------------------------------


_CLAIM_HDR = """from __future__ import annotations
import importlib.util, math
from pathlib import Path
import numpy as np
def _adapter():
    for p in Path(__file__).resolve().parents:
        if (f := p / "public" / "scripts" / "court_adapter.py").is_file():
            s = importlib.util.spec_from_file_location("_ca", f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
    raise FileNotFoundError("public/scripts/court_adapter.py")
A = _adapter()
BASE = ["linear", "time_invariant", "passive", "causal", "planar_layered"]
"""


def _fresh_em_commons(tmp: Path) -> tuple[Path, Path]:
    pub = tmp / "public"
    shutil.copytree(EM, pub, ignore=shutil.ignore_patterns("__pycache__", "REGISTRY.json", "LEDGER.jsonl"))
    for f in (pub / "laws").glob("L-*.py"):
        if not f.name.startswith("L-0001"):
            f.unlink()
    reg = LC.Registry(pub)
    m1 = LC.load_module(pub / "laws" / "L-0001-rozanov.py")
    cl = m1.CLAIM
    reg.data["laws"]["L-0001"] = {
        "id": "L-0001",
        "name": cl["name"],
        "kind": cl["kind"],
        "observable": cl["observable"],
        "statement": cl["statement"],
        "assumptions": cl["assumptions"],
        "new_assumptions": {},
        "setting_space": cl["setting_space"],
        "parents": [],
        "module": "L-0001-rozanov.py",
        "sha256": LC.sha256_file(pub / "laws" / "L-0001-rozanov.py"),
        "status": "established",
        "origin": "cited",
        "provenance": [{"side": "cited", "author": "Rozanov2000"}],
        "corroborations": [],
        "court": {"note": "cited"},
        "anchor": True,
    }
    reg.save()
    claims = tmp / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    return pub, claims


def test_lawcourt_verdicts_narrowing_retirement_anchor_and_s_star(tmp_path: Path) -> None:
    pub, claims = _fresh_em_commons(tmp_path)
    (claims / "N1_te_cos2.py").write_text(
        _CLAIM_HDR
        + 'CLAIM = {"kind": "sum_rule", "name": "te_cos2", "observable": "ln_r_rel", "statement": "false cos^2", "assumptions": BASE + ["pec_backed"], "setting_space": {"theta_deg": [0.0, 85.0], "pol": "TE", "exit": "pec"}, "parents": ["L-0001"]}\n'
        + 'def applies(s, d): return s.get("pol") == "TE"\n'
        + 'def weight(s, l): st = A.static([l])[0]; return 0.0 if st["kind"] == "sheet" else 2 * math.pi**2 * math.cos(math.radians(s["theta_deg"]))**2 * st["mu_s"]\n'
        + 'def rhs(s, d): return sum(weight(s, e) * float(e["d"]) for e in d if "sheet_g" not in e)\n',
        encoding="utf-8",
    )
    (claims / "V1_vacuous.py").write_text(
        _CLAIM_HDR
        + 'CLAIM = {"kind": "sum_rule", "name": "te_sliver", "observable": "ln_r_rel", "statement": "sliver", "assumptions": BASE + ["pec_backed"], "setting_space": {"theta_deg": [0.0, 85.0], "pol": "TE", "exit": "pec"}}\n'
        + 'def applies(s, d): return s.get("pol") == "TE" and 44.99 <= s["theta_deg"] <= 45.01\n'
        + "def rhs(s, d): return 1.0\n",
        encoding="utf-8",
    )
    (claims / "R2_double.py").write_text(
        _CLAIM_HDR
        + 'CLAIM = {"kind": "sum_rule", "name": "rozanov_double", "observable": "ln_r_rel", "statement": "loose", "assumptions": BASE + ["pec_backed", "normal_incidence"], "setting_space": {"theta_deg": 0.0, "pol": ["TE", "TM"], "exit": "pec"}}\n'
        + "def applies(s, d): return True\n"
        + 'def rhs(s, d): return sum(4 * math.pi**2 * A.static([e])[0]["mu_s"] * float(e["d"]) for e in d if "sheet_g" not in e)\n',
        encoding="utf-8",
    )
    (claims / "R1_restated.py").write_text(
        _CLAIM_HDR
        + 'CLAIM = {"kind": "sum_rule", "name": "rozanov_again", "observable": "ln_r_rel", "statement": "same", "assumptions": BASE + ["pec_backed", "normal_incidence"], "setting_space": {"theta_deg": 0.0, "pol": ["TE", "TM"], "exit": "pec"}}\n'
        + "def applies(s, d): return True\n"
        + 'def rhs(s, d): return sum(2 * math.pi**2 * A.static([e])[0]["mu_s"] * float(e["d"]) for e in d if "sheet_g" not in e)\n',
        encoding="utf-8",
    )
    (claims / "P2h_tm_hf.py").write_text(
        _CLAIM_HDR
        + 'CLAIM = {"kind": "sum_rule", "name": "rozanov_oblique_tm_hf", "observable": "ln_r_rel", "statement": "TM hf", "assumptions": BASE + ["pec_backed", "hf_propagating"], "new_assumptions": {"hf_propagating": "Re(eps_inf mu_inf) >= sin^2 theta"}, "setting_space": {"theta_deg": [0.0, 85.0], "pol": "TM", "exit": "pec"}, "parents": ["L-0001"]}\n'
        + "def assume_hf_propagating(s, d):\n"
        + '    s2, lam = math.sin(math.radians(s.get("theta_deg", 0.0)))**2, np.array([1e-7])\n'
        + "    for l in A.build(d):\n"
        + '        if l["kind"] == "layer":\n'
        + '            e, m = (l["eps"](lam)[0] if callable(l["eps"]) else l["eps"]), (l["mu"](lam)[0] if callable(l["mu"]) else l["mu"])\n'
        + "            if (complex(e) * complex(m)).real < s2: return False\n"
        + "    return True\n"
        + 'def applies(s, d): return s.get("pol") == "TM"\n'
        + 'def weight(s, l): st = A.static([l])[0]; th = math.radians(s["theta_deg"]); return 0.0 if st["kind"] == "sheet" else 2 * math.pi**2 / math.cos(th) * (st["mu_s"] - math.sin(th)**2 / st["eps_s"])\n'
        + 'def rhs(s, d): return sum(weight(s, e) * float(e["d"]) for e in d if "sheet_g" not in e)\n',
        encoding="utf-8",
    )
    (claims / "P2_tm_unqualified.py").write_text(
        _CLAIM_HDR
        + 'CLAIM = {"kind": "sum_rule", "name": "rozanov_oblique_tm", "observable": "ln_r_rel", "statement": "TM raw", "assumptions": BASE + ["pec_backed"], "setting_space": {"theta_deg": [0.0, 85.0], "pol": "TM", "exit": "pec"}, "parents": ["L-0001"]}\n'
        + 'def applies(s, d): return s.get("pol") == "TM"\n'
        + 'def weight(s, l): st = A.static([l])[0]; th = math.radians(s["theta_deg"]); return 0.0 if st["kind"] == "sheet" else 2 * math.pi**2 / math.cos(th) * (st["mu_s"] - math.sin(th)**2 / st["eps_s"])\n'
        + 'def rhs(s, d): return sum(weight(s, e) * float(e["d"]) for e in d if "sheet_g" not in e)\n',
        encoding="utf-8",
    )

    court = LC.Court(pub, n_samples=70, seed=5, n_starts=1, max_iter=20, narrow_tries=0)
    v_false = court.hear(claims / "N1_te_cos2.py", {"side": "test", "author": "t"})
    assert v_false["verdict"] == "falsified" and v_false["counterexample"]["ratio"] > 1 + LC.TOL
    assert court.hear(claims / "V1_vacuous.py", {"side": "test", "author": "t"})["verdict"] == "vacuous"
    assert court.hear(claims / "R2_double.py", {"side": "test", "author": "t"})["verdict"] == "redundant"
    v_eq = court.hear(claims / "R1_restated.py", {"side": "test", "author": "t2"})
    assert v_eq["verdict"] == "equivalent" and v_eq["law"] == "L-0001"

    # Anchor before and after admitting oblique TM law + automatic narrowing of unqualified TM claim
    tm_spec = {
        "f_lo": 2.0,
        "f_hi": 6.0,
        "r_db_max": -10.0,
        "d_allowed": 5.5509,
        "incidence_angle_deg": 80.0,
        "polarization": "TM",
        "constituents": {"materials": ["foam", "fr4_like", "lossy_dielectric_A"]},
    }
    assert court.anchor(tm_spec)["k"] == 1
    v_adm = court.hear(claims / "P2h_tm_hf.py", {"side": "solver", "author": "s1"})
    assert v_adm["verdict"] == "admitted"
    lid_tm = v_adm["law"]
    a1 = court.anchor(tm_spec)
    assert a1["k"] == 0 and a1["anchor"] == lid_tm and 0 < a1["eta"] < 1
    assert court.anchor({"task": "attribution", "f_lo": 4.0, "f_hi": 8.0})["k"] is None

    court_narrow = LC.Court(pub, n_samples=160, seed=0, n_starts=2, max_iter=40, narrow_tries=2)
    v_nar = court_narrow.hear(claims / "P2_tm_unqualified.py", {"side": "generator", "author": "g1"})
    assert v_nar["verdict"] == "falsified" and (v_nar.get("narrowed") or {}).get("term") == "hf_propagating"

    # s* attainment advance & dependent flagging on retirement
    up = court.record_attainment({"theta_deg": 0.0, "pol": "TE", "exit": "pec"}, [{"sheet_g": 1.0}, {"material": "foam", "d": 2.5}], {"task_id": "t_s"})
    assert up and up[0]["law"] == "L-0001" and up[0]["s_star"] > 0.5
    assert court.anchor({"f_lo": 2.0, "f_hi": 5.0, "r_db_max": -10.0, "d_allowed": 8.0})["s_star"] == up[0]["s_star"]

    child = court.registry.admit(claims / "R2_double.py", {**LC.load_module(claims / "R2_double.py").CLAIM, "parents": [lid_tm]}, {}, {"side": "test", "author": "c"})
    flagged = court.registry.retire(lid_tm, "test retire", {"setting": {}, "design": []})
    assert flagged == [child] and "hf_propagating" not in LC.Court(pub).checkers()


# ---------------------------------------------------------------------------
# 5. Wave 1-3 Fixes: commons_hash (3 packs + s* invariance), BlackboxOracleState
#    0-Call Red-Line & Reasons, and 3-Pack harbor_bridge Contracts
# ---------------------------------------------------------------------------


def test_commons_hash_detects_all_three_packs_drift_and_ignores_s_star_frontier(tmp_path: Path) -> None:
    for name, src_dir, target_rel in (
        ("em", EM, "assets/rf_absorber_materials.json"),
        ("ac", AC, "scripts/tmm_acoustic.py"),
        ("pde", PDE, "assets/constants.json"),
    ):
        c1 = tmp_path / f"{name}_1"
        c2 = tmp_path / f"{name}_2"
        shutil.copytree(src_dir, c1)
        shutil.copytree(src_dir, c2)
        lb = LawBook(tmp_path / f"lb_{name}", c1)
        assert lb.add("witness", {"family": "x"}, check=lambda _p: True) is not None
        assert len(lb) == 1

        # Mutate domain-specific file -> commons_hash changes & LawBook deterministically retires card!
        tp = c2 / target_rel
        tp.write_text(tp.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        assert commons_hash(c1) != commons_hash(c2)
        assert len(LawBook(tmp_path / f"lb_{name}", c2)) == 0

    # Advancing s* (`law["frontier"]`) in REGISTRY.json MUST NOT change commons_hash or retire witnesses,
    # whereas retiring a law (`status -> retired`) MUST change commons_hash!
    em_stage = tmp_path / "em_frontier"
    shutil.copytree(EM, em_stage)
    lb_em = LawBook(tmp_path / "lb_em_fr", em_stage)
    lb_em.add("witness", {"family": "w"}, check=lambda _p: True)
    h_before = commons_hash(em_stage)
    reg = LC.Registry(em_stage)
    reg.update_frontier("L-0001", 0.9123, {"task_id": "t1"})
    assert commons_hash(em_stage) == h_before
    assert len(LawBook(tmp_path / "lb_em_fr", em_stage)) == 1
    reg.retire("L-0004", "drift test")
    assert commons_hash(em_stage) != h_before
    assert len(LawBook(tmp_path / "lb_em_fr", em_stage)) == 0


def test_blackbox_mcp_zero_cost_red_line_gate_and_reasons_preservation(tmp_path: Path) -> None:
    rl_path = tmp_path / ".metron_red_lines.json"
    rl_path.write_text(
        json.dumps(
            {
                "domain_id": "metamaterials",
                "task_coords": {"eta": 0.45, "eta_nonmag": 1.42, "incidence_angle_deg": 0.0, "polarization": "TE"},
                "spec": {"f_lo": 2.0, "f_hi": 5.0, "r_db_max": -12.0, "d_allowed": 4.0, "backing": "pec"},
                "red_lines": [
                    {"id": "law-00001", "law_id": "L-0001", "bound": "rozanov", "assumptions": ["planar_layered", "pec_backed", "normal_incidence", "nonmagnetic"], "predicate": "eta_nonmag > 1.0"}
                ],
            }
        ),
        encoding="utf-8",
    )
    vsrc = (
        "def verify(c):\n"
        "    layers = c.get('layers', [])\n"
        "    ok = any(e.get('material') == 'ferrite_A' for e in layers)\n"
        "    return {'passed': ok, 'primary_score': 10.0 if ok else -5.0, 'min_margin': 0.5 if ok else -2.5, 'reasons': ([] if ok else ['reflection_exceeded_-12dB'])}\n"
    )
    ledger = tmp_path / "mcp_ledger.jsonl"
    state = BlackboxOracleState(
        task={"task_id": "t_mcp_rl", "problem_statement": "test", "candidate_schema": {"type": "object"}, "verifier_source": vsrc},
        ledger_path=ledger,
        max_calls=5,
        red_lines_path=rl_path,
    )
    # 1. Nonmagnetic candidate violates L-0001 (`eta_nonmag = 1.42 > 1.0`) -> blocked at 0 Oracle cost!
    blocked = state.oracle_evaluate({"layers": [{"sheet_g": 1.0}, {"material": "foam", "d": 3.0}]})
    assert blocked["passed"] is False and blocked["blocked_by_red_line"] is True
    assert state.calls_used == 0 and blocked["calls_used"] == 0 and blocked["remaining_calls"] == 5
    assert blocked["reasons"] == blocked["violations"] and "L-0001" in blocked["reasons"][0]

    # 2. Magnetic candidate bypasses nonmagnetic red-line; failed ferrite_B attempt preserves BOTH reasons & violations!
    fail_ev = state.oracle_evaluate({"layers": [{"material": "ferrite_B", "d": 1.0}]})
    assert fail_ev["passed"] is False and state.calls_used == 1
    assert fail_ev["reasons"] == ["reflection_exceeded_-12dB"] and fail_ev["violations"] == ["reflection_exceeded_-12dB"]

    # Verify harbor_report_to_candidate_record preserves failure reasons even from violations-only dicts
    tasks = generate_frontier_harbor_tasks("acoustics", tmp_path / "hb_ac_one", n_tasks=1, seed=3, solver_dir=tmp_path / "ac_sol")
    rec = harbor_report_to_candidate_record(tasks[0], {"layers": []}, {"passed": False, "violations": ["custom_violation_msg"]})
    assert any("custom_violation_msg" in f["message"] for f in rec.physics_faults)

    events = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [e["event"] for e in events] == ["red_line_blocked", "eval"]


def test_harbor_bridge_all_three_domains_deferred_s_star_rescale_and_guards(tmp_path: Path) -> None:
    # 1. Guard against mutating git-tracked packs/ when solver_dir is None without allow_in_place=True
    with pytest.raises(ValueError, match="Refusing to mutate git-tracked packs"):
        generate_frontier_harbor_tasks("metamaterials", tmp_path / "unguarded", n_tasks=1)

    packs_stage = tmp_path / "packs"
    for dom in ("metamaterials", "acoustics", "pde_topology"):
        shutil.copytree(ROOT / "packs" / dom / "public", packs_stage / dom / "public")

    # 2. Planar-wave deferred s* commit, rescale verifier, dielectric backing preservation, G1/G2 self_test, and live VIEW cells
    for dom, expected_rl in (("metamaterials", 4), ("acoustics", 2)):
        cdir, sdir = packs_stage / dom / "public", packs_stage / dom / "solver"
        tasks = generate_frontier_harbor_tasks(dom, tmp_path / f"tasks_{dom}", n_tasks=2, seed=5, solver_dir=sdir, packs_root=packs_stage)
        assert len(tasks) == 2
        lb = LawBook(sdir, cdir)
        assert len(lb.active("red_line")) == expected_rl
        for ht in tasks:
            assert scan_hint_leaks(ht) == []
            vsrc = (ht.verify_script).read_text(encoding="utf-8")
            assert "def self_test" in vsrc
            from metron.core.harbor import extract_harbor_oracle_source
            osrc = extract_harbor_oracle_source(ht)
            assert check_ast_safety(osrc)[0] and run_verifier_self_test(osrc)[0]

        # Synthesize a passing design for tasks[0] and test defer_s_star=True (commons REGISTRY.json untouched!)
        A = LC.find_adapter(cdir)
        sp = tasks[0].metadata["spec"]
        from metron.dualpack.harbor_bridge import _synthesize_witness
        setting = {"theta_deg": float(sp["incidence_angle_deg"]), "pol": str(sp["polarization"]), "exit": "pec"} if dom == "metamaterials" else {"theta_deg": float(sp["incidence_angle_deg"]), "exit": "rigid"}
        wit, _wdb, _tw = _synthesize_witness(dom, A, setting, float(sp["f_lo"]), float(sp["f_hi"]), float(sp["r_db_max"]))
        cand = {"layers": wit}
        oracle_rep = BudgetedHarborOracle(tasks[0], max_oracle_calls=3).evaluate(cand)
        assert oracle_rep["passed"] is True

        resc_fn = make_rescale_verifier(dom, packs_root=packs_stage)
        assert resc_fn(tasks[0], cand)["passed"] is True
        assert resc_fn(tasks[0], {"layers": []})["passed"] is False

        reg_bytes_before = (cdir / "laws" / "REGISTRY.json").read_bytes()
        rec_out = record_episode_to_substrate(dom, tasks[0], cand, oracle_rep, solver_dir=sdir, packs_root=packs_stage, defer_s_star=True)
        assert rec_out["witness_added"] is True and rec_out["s_star_updates"] == [] and len(rec_out["pending_s_star"]) == 1
        assert (cdir / "laws" / "REGISTRY.json").read_bytes() == reg_bytes_before  # strictly frozen intra-generation!

        flushed = commit_frontier_updates(dom, rec_out["pending_s_star"], packs_root=packs_stage)
        assert len(flushed) >= 1 and (cdir / "laws" / "REGISTRY.json").read_bytes() != reg_bytes_before

        # Also record a failed episode to verify failure_modes & live VIEW cells
        record_episode_to_substrate(dom, tasks[1], {"layers": []}, {"passed": False, "reasons": ["bad_stack"], "min_margin": -3.0}, solver_dir=sdir, packs_root=packs_stage)
        vp = refresh_solver_view(dom, solver_dir=sdir, packs_root=packs_stage)
        vdata = json.loads(vp.read_text(encoding="utf-8"))
        assert vdata["cells"] and sum(c["n"] for c in vdata["cells"].values()) >= 2
        assert vdata["strategy_tags"].get("harbor_solver", 0) >= 2

    # 3. Dielectric backing preservation in record_episode_to_substrate
    em_cdir, em_sdir = packs_stage / "metamaterials" / "public", packs_stage / "metamaterials" / "solver"
    em_t0 = generate_frontier_harbor_tasks("metamaterials", tmp_path / "em_diel", n_tasks=1, seed=9, solver_dir=em_sdir, packs_root=packs_stage)[0]
    diel_meta = {**em_t0.metadata, "spec": {**em_t0.metadata["spec"], "incidence_angle_deg": 0.0, "backing": {"eps_sub": 9.0, "mu_sub": 1.0}}}
    diel_task = type(em_t0)(**{**em_t0.__dict__, "task_id": "t_diel", "metadata": diel_meta})
    record_episode_to_substrate("metamaterials", diel_task, {"layers": []}, {"passed": False, "reasons": ["diel_fail"]}, solver_dir=em_sdir, packs_root=packs_stage)
    fr_cards = [c for c in LawBook(em_sdir, em_cdir).active("failure_region") if c.get("task_id") == "t_diel"]
    assert fr_cards and fr_cards[0]["spec"]["backing"] == {"eps_sub": 9.0, "mu_sub": 1.0}

    # 4. 3rd Domain: pde_topology Harbor generation, substrate recording & VIEW export
    pde_sdir = packs_stage / "pde_topology" / "solver"
    pde_tasks = generate_frontier_harbor_tasks("pde_topology", tmp_path / "tasks_pde", n_tasks=1, seed=2, solver_dir=pde_sdir, packs_root=packs_stage)
    assert len(pde_tasks) == 1 and pde_tasks[0].domain_id == "pde_topology" and scan_hint_leaks(pde_tasks[0]) == []
    pde_rec = record_episode_to_substrate("pde_topology", pde_tasks[0], {}, {"passed": False, "reasons": ["pde_margin"]}, solver_dir=pde_sdir, packs_root=packs_stage)
    assert pde_rec["witness_added"] is False
    pde_vp = refresh_solver_view("pde_topology", solver_dir=pde_sdir, packs_root=packs_stage)
    assert json.loads(pde_vp.read_text(encoding="utf-8"))["cells"]


def test_dualpack_module_isolation_and_line_caps() -> None:
    base = ROOT / "src" / "metron" / "dualpack"
    for py in sorted(base.rglob("*.py")):
        src = py.read_text(encoding="utf-8")
        cap = 265 if py.name == "harbor_bridge.py" else 220
        assert len(src.splitlines()) <= cap, f"{py.name} exceeded {cap} lines: {len(src.splitlines())}"
        if "gen" in py.relative_to(base).parts or py.name == "harbor_bridge.py":
            continue
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("metron.dualpack.gen", "metron.generator")), f"{py.name} imports {node.module}"
        assert "private" not in src.replace("private`", ""), f"{py.name} references private pack"
    for d in ("actor", "verifier", "kernel", "loop", "core"):
        for py in (ROOT / "src" / "metron" / d).rglob("*.py"):
            assert "metron.dualpack.gen" not in py.read_text(encoding="utf-8")
