"""v4.4 law loop: the commons court, its quadrature, the law registry, anchors, the acoustic commons, and solver isolation."""
from __future__ import annotations

import json
import math
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

from pipelines.v44_court import LC  # noqa: E402  (the commons court, packs/*/public/scripts/lawcourt.py)

EM, AC = ROOT / "packs" / "metamaterials" / "public", ROOT / "packs" / "acoustics" / "public"
CTL = ROOT / "pipelines" / "v44_controls"


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _world(tmp: Path, pub: Path, domain: str) -> Path:
    """A throw-away commons with only the cited law, and the domain's controls placed where they find it."""
    w = tmp / "public"
    shutil.copytree(pub, w, ignore=shutil.ignore_patterns("__pycache__", "REGISTRY.json", "LEDGER.jsonl"))
    for f in (w / "laws").glob("L-*.py"):
        if not f.name.startswith("L-0001"):
            f.unlink()
    from pipelines.v44_court import init_registry
    init_registry(domain, w)
    shutil.copytree(CTL / domain, tmp / "claims")
    return w


@pytest.mark.parametrize("name", ["quad.py", "lawcourt.py"])
def test_domain_neutral_court_files_identical_in_both_commons(name):
    assert (EM / "scripts" / name).read_bytes() == (AC / "scripts" / name).read_bytes()


@pytest.mark.parametrize("pub,space", [
    (EM, {"theta_deg": [0, 85], "pol": ["TE", "TM"], "exit": "pec"}),
    (AC, {"theta_deg": [0, 85], "exit": "rigid"}),
])
def test_stable_reflection_matches_transfer_matrix(pub, space):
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
def test_exact_sheet_identity(g):
    """Sheet g on a lossless layer over PEC: ∫ ln(1/|r|) dλ = 2π² d min(g, 1) exactly; g = 1 puts exact zeros on the axis
    (the adversarial case for quadrature)."""
    A = LC.find_adapter(EM)
    d = [{"sheet_g": g}, {"eps": {"model": "const", "value": 6.85}, "mu": {"model": "const", "value": 1.0}, "d": 1.25}]
    o = A.observable("ln_r_rel", {"theta_deg": 0.0, "pol": "TE", "exit": "pec"}, d)
    assert abs(o / (2 * math.pi ** 2 * 1.25 * min(g, 1.0)) - 1) < 1e-3


@pytest.mark.parametrize("pub,space,wkey", [(EM, {"theta_deg": 0.0, "pol": ["TE", "TM"], "exit": "pec"}, "mu_s"),
                                             (AC, {"theta_deg": 0.0, "exit": "rigid"}, "kappa_s")])
def test_cited_laws_hold_on_random_passive_stacks(pub, space, wkey):
    A = LC.find_adapter(pub)
    rng = np.random.default_rng(11)
    worst = 0.0
    for s, d in A.sample(rng, space, 25):
        rhs = 2 * math.pi ** 2 * sum(x[wkey] * x["d"] for x in A.static(d) if x["kind"] == "layer")
        worst = max(worst, A.observable("ln_r_rel", s, d) / rhs)
    assert worst <= 1 + LC.TOL


def test_court_verdicts_on_controls(tmp_path):
    w = _world(tmp_path, EM, "metamaterials")
    court = LC.Court(w, n_samples=60, seed=5, n_starts=1, max_iter=20, narrow_tries=0)
    v = court.hear(tmp_path / "claims" / "N1_te_cos2.py", {"side": "test", "author": "t"})
    assert v["verdict"] == "falsified" and v["counterexample"]["ratio"] > 1 + LC.TOL
    assert court.hear(tmp_path / "claims" / "V1_vacuous.py", {"side": "test", "author": "t"})["verdict"] == "vacuous"
    assert court.hear(tmp_path / "claims" / "R2_rozanov_double.py", {"side": "test", "author": "t"})["verdict"] == "redundant"
    v = court.hear(tmp_path / "claims" / "R1_rozanov_restated.py", {"side": "test", "author": "t2"})
    assert v["verdict"] == "equivalent" and v["law"] == "L-0001"
    # nothing was admitted by these four; the restatement corroborated the cited law
    reg = LC.Registry(w)
    assert sorted(reg.data["laws"]) == ["L-0001"] and reg.get("L-0001")["corroborations"]


def test_registry_terms_dependents_and_retirement(tmp_path):
    w = _world(tmp_path, EM, "metamaterials")
    reg = LC.Registry(w)
    p3 = tmp_path / "claims" / "P3_substrate.py"
    claim = LC.load_module(p3).CLAIM
    lid = reg.admit(p3, claim, {"term_fns": {"no_static_conductivity": True, "lossless_nondispersive_exit": True}}, {"side": "test", "author": "a"})
    assert set(reg.data["terms"]) >= {"no_static_conductivity", "lossless_nondispersive_exit"}
    court = LC.Court(w)
    chk = court.checkers()
    assert "no_static_conductivity" in chk
    assert chk["no_static_conductivity"]({"theta_deg": 0.0, "exit": {"eps": 9.0}}, [{"material": "foam", "d": 1.0}])
    assert not chk["no_static_conductivity"]({"theta_deg": 0.0, "exit": {"eps": 9.0}}, [{"sheet_g": 1.0}, {"material": "foam", "d": 1.0}])
    child = reg.admit(tmp_path / "claims" / "P0_loose_te.py", {**LC.load_module(tmp_path / "claims" / "P0_loose_te.py").CLAIM, "parents": [lid]},
                      {}, {"side": "test", "author": "b"})
    flagged = reg.retire(lid, "test", {"setting": {}, "design": []})
    assert flagged == [child] and reg.get(lid)["status"] == "retired"
    assert "no_static_conductivity" not in LC.Court(w).checkers()   # a retired law's terms leave the vocabulary
    events = [json.loads(x)["event"] for x in (w / "laws" / "LEDGER.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[-1] == "retire" and events.count("admit") == 2


B3P05 = {"f_lo": 2.0, "f_hi": 6.0, "r_db_max": -10.0, "d_allowed": 5.5509, "incidence_angle_deg": 80.0, "polarization": "TM",
         "backing": "perfect electric conductor behind the last entry",
         "constituents": {"materials": ["foam", "fr4_like", "lossy_dielectric_A"], "sheets": "resistive sheets"}}


def test_anchor_moves_when_a_law_is_admitted(tmp_path):
    w = _world(tmp_path, EM, "metamaterials")
    a0 = LC.Court(w).anchor(B3P05)
    assert a0["k"] == 1 and a0["eta"] is None and a0["per_law"]["L-0001"]["violates"] == ["normal_incidence"]
    p2h = tmp_path / "claims" / "P2h_oblique_tm_hf.py"
    lid = LC.Registry(w).admit(p2h, LC.load_module(p2h).CLAIM, {"has_weight": True, "term_fns": {"hf_propagating": True}}, {"side": "test", "author": "a"})
    a1 = LC.Court(w).anchor(B3P05)
    assert a1["k"] == 0 and a1["anchor"] == lid and 0 < a1["eta"] < 1
    # the commons_0 (normal-incidence) eta would have said "impossible"; the oblique TM law gives the real distance
    req = a1["required"]
    assert req / (2 * math.pi ** 2 * B3P05["d_allowed"]) > 1


def test_anchor_tolerates_non_design_specs():
    a = LC.Court(EM).anchor({"task": "absorption_mechanism_attribution", "f_lo": 4.0, "f_hi": 8.0})
    assert a["k"] is None and "task_view" in a["why"]


def test_acoustic_family_witnesses_pass_and_trivial_fails():
    from metron.dualpack.gen.sandbox import SandboxedModule
    for fid in ("a1-n01", "a2-o01"):
        with SandboxedModule(ROOT / "packs" / "acoustics" / "private" / "tools" / "families" / f"{fid}.py", AC, timeout_s=300) as m:
            t = m.make_task(dict(m.PARAMS))
            assert m.verify(t, t["_private_witness"])["passed"]
            assert not m.verify(t, [{"material": "foam_A", "d": 1.0}])["passed"]
            assert not m.verify(t, "nonsense")["passed"]
            from metron.dualpack.gen.gate import leak_check
            assert leak_check(m.public_spec(t), dict(t)) == []


def test_solver_workspaces_hold_commons_only(tmp_path):
    from pipelines import v44_loop as L
    L.setup_solve("AC", tmp_path)
    wss = [p for p in (tmp_path / "AC").glob("*/*") if p.is_dir()]
    assert len(wss) == 4
    for ws in wss:
        names = {p.name for p in ws.rglob("*")}
        assert "private" not in names and "solver" not in names and "families" not in names
        assert (ws / "public" / "laws" / "REGISTRY.json").is_file() and (ws / "public" / "scripts" / "lawcourt.py").is_file()
        assert (ws / "neighbor").exists() == ws.parent.name.startswith("neighbor")
        spec = json.loads((ws / "TASK.json").read_text(encoding="utf-8"))
        assert "_private_witness" not in json.dumps(spec)
    for p in (tmp_path / "AC").glob("prompt_*.md"):
        t = p.read_text(encoding="utf-8")
        assert "{" + "WS}" not in t and "private" not in t.replace("private/", "")


def test_sandbox_survives_a_stderr_flood(tmp_path):
    """v4.2 sandbox bug found in v4.4: stderr was a pipe nobody drained, so a module that printed ~80 KB of warnings
    blocked forever and every later call timed out (a claim's rhs silently became 'unavailable'). One reader per stream now."""
    import threading
    from metron.dualpack.gen.sandbox import SandboxedModule
    mod = tmp_path / "noisy.py"
    mod.write_text("import sys\ndef f(n):\n    for _ in range(n):\n        sys.stderr.write('warning ' * 50 + chr(10))\n    return n\n", encoding="utf-8")
    n0 = threading.active_count()
    with SandboxedModule(mod, EM, timeout_s=20) as m:
        assert all(m.f(200) == 200 for _ in range(50))
        assert threading.active_count() - n0 <= 2


def test_hand_back_is_the_report_even_if_a_late_text_follows(tmp_path):
    """v4.4 S1: an agent handed back its report (with the json submission), then a late background-task notice woke it and
    it wrote one line; the reader took that line as the final message ('no json block'). The hand-back wins now."""
    from pipelines.dualpack_n import HANDBACK, extract_submission, read_transcript

    def a(content):
        return json.dumps({"type": "assistant", "message": {"content": content}})
    tr = tmp_path / "t.jsonl"
    report = "(a)" + chr(10) + "```json" + chr(10) + "[1]" + chr(10) + "```"
    tr.write_text(chr(10).join([
        a([{"type": "text", "text": "working"}, {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}]),
        a([{"type": "tool_use", "name": HANDBACK, "input": {"message": report}}]),
        a([{"type": "text", "text": "the background runs were already in my report"}])]), encoding="utf-8")
    calls, final = read_transcript(tr)
    assert extract_submission(final) == ([1], "ok") and [c["tool"] for c in calls] == ["Bash"]
