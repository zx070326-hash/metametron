"""Suite 12: Dynamic Hysteresis Sleep Consolidation, Two-Tier `Domain -> Meta` Compounding & Escalated Curriculum (`tests/test_sleep_and_meta.py`).

Verifies:
  1. Delta-event hysteresis trigger (`min_gap=2` anti-thrashing even when active skills remain `>= 5`,
     early fire on pyrrhic/debt/compounding delta, `max_gap=5` 0-Oracle heartbeat, and `sleep_state.json` persistence).
  2. Step 1: 0-Oracle zombie & net-falsified skill pruning + dead custom `tools/*.py` pruning into `stale/`
     + `coverage.antichain` `O(1)` anchor compaction (`<= max_anchors`).
  3. Step 2: 1-gen Pyrrhic-Victory (`calls_used >= ceil(0.7 * max_calls)`) `scratch/*.py -> tools/*.py`
     0-Oracle compilation passing `< 5s run_asset_self_test` + referencing `SKILL.md` reverse-slimming.
  4. Step 3: Orthogonal `INCUBATING` branch grafting (non-colliding tools + disjoint-`when` skills) onto trunk
     + narrow `SKILL.md` envelope merge (`when = "(w1) or (w2)"`) guarded by `LawBook` `failure_region` counterexamples.
  5. Step 4: `is_domain_agnostic_meta_asset` AST/identifier decoupling (blocks `tmm`/`ferrite`/`rozanov`/`skfem`,
     promotes domain-agnostic surrogate/corner operator validated across `metamaterials` + `acoustics` into `base_v0/tools/`,
     verifies automatic inheritance by a fresh 3rd domain `pde_topology` branch, and summarizes `Casebook` recurring problems).
  6. End-to-end 3-generation closed-loop integration with `consolidation_escalated` (`Anchor-Twist-Tighten` + `spec_distance >= 0.12`).
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Mapping

from metron.actor.inner_harness import (
    derive_subclass_branch,
    init_base_inner_harness,
    load_inner_harness_instance,
    route_inner_harness,
    run_asset_self_test,
)
from metron.core.harbor import HarborTaskSpec
from metron.dualpack.casebook import Casebook
from metron.dualpack.coverage import dominates
from metron.dualpack.harbor_bridge import (
    generate_frontier_harbor_tasks,
    record_episode_to_substrate,
    refresh_solver_view,
    scan_hint_leaks,
    spec_distance,
)
from metron.dualpack.laws import LawBook
from metron.evolution.outer_harness import OuterHarnessOptimizer
from metron.kernel.archive import MetronArchive
from metron.loop.generation import GenerationConfig, run_generations
from metron.loop.sleep_consolidation import (
    SleepTriggerConfig,
    SleepWatermarkState,
    is_domain_agnostic_meta_asset,
    run_sleep_consolidation,
    should_trigger_sleep,
)
from metron.verifier.schema import VerifierSnapshot

ROOT = Path(__file__).resolve().parent.parent


def _make_mock_task(root: Path, task_id: str, domain_id: str = "metamaterials", spec: Mapping[str, Any] | None = None) -> HarborTaskSpec:
    tdir = root / task_id
    env, tst = tdir / "environment", tdir / "tests"
    env.mkdir(parents=True, exist_ok=True)
    tst.mkdir(parents=True, exist_ok=True)
    schema = {"type": "object", "required": ["layers"], "properties": {"layers": {"type": "array", "items": {"type": "object"}}}}
    (env / "candidate_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (tst / "verify_candidate.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser(); ap.add_argument('--app-dir'); ap.add_argument('--log-dir'); a = ap.parse_args()\n"
        "c = json.loads((Path(a.app_dir) / 'candidate.json').read_text())\n"
        "ok = bool(c.get('layers'))\n"
        "rep = {'passed': ok, 'reward': 1.0 if ok else 0.0, 'primary_score': 1.0 if ok else 0.0, 'min_margin': 0.2 if ok else -0.5}\n"
        "(Path(a.log_dir) / 'reward.json').write_text(json.dumps(rep))\n",
        encoding="utf-8",
    )
    meta: dict[str, Any] = {"tags": [domain_id, "whitebox_multifidelity"]}
    if spec is not None:
        meta["spec"] = dict(spec)
    return HarborTaskSpec(
        task_dir=tdir, task_id=task_id, domain_id=domain_id, track="whitebox_multifidelity",
        difficulty_tier="T3_FRONTIER", instruction_md=f"# {task_id}\nDesign `{domain_id}` stack.\n",
        candidate_schema=schema, environment_dir=env, verify_script=tst / "verify_candidate.py",
        test_sh=None, low_fidelity_script=None, public_materials_path=None, metadata=meta,
    )


def _write_skill(branch_dir: Path, skill_id: str, *, title: str, when: str, hypothesis: str = "Probe active corners.", falsify_if: str = "min_margin < -5.0", provenance: str = "trace_01", tools_used: str = "") -> Path:
    p = branch_dir / "skills" / skill_id / "SKILL.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "---",
        f"skill_id: {skill_id}",
        f"title: {title}",
        f"when: {when}",
        f"falsify_if: {falsify_if}",
        f"provenance: [{provenance}]",
        *([f"tools_used: [{tools_used}]"] if tools_used else []),
        "---",
        "## Hypothesis",
        hypothesis,
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_delta_event_hysteresis_trigger_anti_thrashing_and_heartbeat(tmp_path: Path) -> None:
    """Verify min_gap=2 cooldown, zero static-count thrashing when active skills >= 5, delta early fire, and max_gap=5 heartbeat."""
    cfg = SleepTriggerConfig(min_gap=2, max_gap=5)
    archive = MetronArchive(tmp_path / "arch_trig")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    bdir = derive_subclass_branch(archive, "base_v0", "b_five_skills", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
    archive.promote_trunk_branch("b_five_skills", generation=1, score=0.9)

    # Populate 6 orthogonal healthy active skills with distinct title stems (>= 5 static count!).
    titles = ("Chebyshev Corner", "Sobol Grid", "Lagrange Dual", "Simplex Polish", "Spline Residual", "Pareto Margin")
    for idx, title in enumerate(titles):
        _write_skill(bdir, f"healthy_sk_{idx}", title=title, when=f"idx_tag == {idx}")

    # 1. Cooldown check: even with huge pyrrhic & debt deltas, gap=1 < min_gap=2 MUST NOT fire.
    st = SleepWatermarkState(last_sleep_gen=2, pyrrhic_scratch_delta=3, zombie_skills_delta=4)
    ok, reason = should_trigger_sleep(3, st, cfg)
    assert ok is False and "cooldown_min_gap" in reason

    # 2. Early fire once gap >= min_gap on pyrrhic delta, then reset delta counters.
    ok2, reason2 = should_trigger_sleep(4, st, cfg)
    assert ok2 is True and "pyrrhic_scratch" in reason2

    st.save(archive)
    rep = run_sleep_consolidation(4, archive, active_branch_id="b_five_skills", cfg=cfg)
    assert rep["triggered"] is True
    reloaded = SleepWatermarkState.load(archive)
    assert reloaded.last_sleep_gen == 4
    assert reloaded.pyrrhic_scratch_delta == 0 and reloaded.zombie_skills_delta == 0

    # 3. Anti-thrashing: 6 active skills STILL live on the branch, yet with 0 new deltas, gens 5, 6, 7, 8 DO NOT fire!
    assert len(load_inner_harness_instance(archive, rep["consolidated_branch_id"]).collect_active_skills()) == 6
    for g in (5, 6, 7, 8):
        r_no = run_sleep_consolidation(g, archive, active_branch_id=rep["consolidated_branch_id"], cfg=cfg)
        assert r_no["triggered"] is False, f"Unexpected thrash at gen {g}: {r_no}"

    # 4. Debt delta early fire at gap >= 2 when 2 new zombie/dead-tool deltas arrive.
    debt_st = SleepWatermarkState(last_sleep_gen=4, zombie_skills_delta=1, dead_tools_delta=1)
    assert should_trigger_sleep(6, debt_st, cfg) == (True, "debt_delta")

    # 5. Heartbeat fire at max_gap=5 (gen 9 - last_sleep_gen 4 == 5) even with zero deltas.
    r_hb = run_sleep_consolidation(9, archive, active_branch_id=rep["consolidated_branch_id"], cfg=cfg)
    assert r_hb["triggered"] is True and "max_gap_heartbeat" in r_hb["reason"]


def test_step1_zero_oracle_pruning_and_antichain_anchor_compaction(tmp_path: Path) -> None:
    """Verify Step 1 moves zombie/net-falsified skills and unreferenced tools to stale/ and compacts anchors via antichain to <= max_anchors."""
    archive = MetronArchive(tmp_path / "arch_s1")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    bdir = derive_subclass_branch(archive, "base_v0", "trunk_s1", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)

    (bdir / "tools" / "used_matcher.py").write_text("def self_test() -> dict:\n    return {'passed': True}\n", encoding="utf-8")
    (bdir / "tools" / "dead_orphan.py").write_text("def self_test() -> dict:\n    return {'passed': True}\n", encoding="utf-8")
    _write_skill(bdir, "sk_healthy", title="Healthy Matcher", when="f_lo >= 1.5", tools_used="tools/used_matcher.py")
    _write_skill(bdir, "sk_zombie", title="Never Triggered Zombie", when="f_lo > 999.0")
    _write_skill(bdir, "sk_falsified", title="Repeatedly Falsified", when="f_lo >= 1.0")
    archive.promote_trunk_branch("trunk_s1", generation=1, score=0.8)

    # Record 2 uncovered generations of traces: sk_healthy helped once, sk_falsified ignored/falsified twice, sk_zombie 0 triggers.
    for g in (1, 2):
        w_fals = tmp_path / f"ws_fals_{g}"
        (w_fals / "skills" / "sk_falsified").mkdir(parents=True, exist_ok=True)
        (w_fals / "skills" / "sk_falsified" / "SKILL.md").write_text((bdir / "skills" / "sk_falsified" / "SKILL.md").read_text("utf-8"), encoding="utf-8")
        archive.save_trace(f"g{g}_base", f"t_fail_{g}", trajectory_jsonl="checked sk_falsified falsify_if -> unbind\n", certificate={"passed": False, "domain_id": "metamaterials"}, workspace_dir=w_fals, calls_used=3, max_calls=8)
    w_ok = tmp_path / "ws_ok_2"
    (w_ok / "skills" / "sk_healthy").mkdir(parents=True, exist_ok=True)
    (w_ok / "skills" / "sk_healthy" / "SKILL.md").write_text((bdir / "skills" / "sk_healthy" / "SKILL.md").read_text("utf-8"), encoding="utf-8")
    archive.save_trace("g2_base", "t_ok_2", trajectory_jsonl="ran sk_healthy with used_matcher\n", certificate={"passed": True, "domain_id": "metamaterials"}, workspace_dir=w_ok, calls_used=2, max_calls=8)

    # Build 7 anchor tasks: 2 strictly dominated looser tasks + 5 non-dominated frontier slices -> must compact to max_anchors=4!
    specs = [
        ("anc_tight_1", {"f_lo": 1.8, "f_hi": 4.8, "r_db_max": -12.0, "d_allowed": 5.0, "incidence_angle_deg": 0.0, "polarization": "TE"}),
        ("anc_dom_1", {"f_lo": 2.0, "f_hi": 4.5, "r_db_max": -10.0, "d_allowed": 8.0, "incidence_angle_deg": 0.0, "polarization": "TE"}),  # dominated by anc_tight_1!
        ("anc_tight_2", {"f_lo": 2.0, "f_hi": 5.0, "r_db_max": -11.5, "d_allowed": 5.5, "incidence_angle_deg": 30.0, "polarization": "TE"}),
        ("anc_dom_2", {"f_lo": 2.1, "f_hi": 4.8, "r_db_max": -9.0, "d_allowed": 9.0, "incidence_angle_deg": 30.0, "polarization": "TE"}),  # dominated by anc_tight_2!
        ("anc_tight_3", {"f_lo": 2.0, "f_hi": 5.0, "r_db_max": -11.0, "d_allowed": 6.0, "incidence_angle_deg": 30.0, "polarization": "TM"}),
        ("anc_tight_4", {"f_lo": 1.6, "f_hi": 3.8, "r_db_max": -10.5, "d_allowed": 6.2, "incidence_angle_deg": 45.0, "polarization": "TE"}),
        ("anc_loose_5", {"f_lo": 2.4, "f_hi": 5.2, "r_db_max": -8.0, "d_allowed": 14.0, "incidence_angle_deg": 45.0, "polarization": "TM"}),
    ]
    anchors = [_make_mock_task(tmp_path / "anc", tid, spec=sp) for tid, sp in specs]

    cfg = SleepTriggerConfig(min_gap=2, zombie_window_gens=2, max_anchors=4)
    rep = run_sleep_consolidation(2, archive, active_branch_id="trunk_s1", anchor_tasks=anchors, cfg=cfg)
    assert rep["triggered"] is True
    assert set(rep["pruned_skills"]) == {"sk_zombie", "sk_falsified"}
    assert rep["pruned_tools"] == ["dead_orphan.py"]

    cons_id = rep["consolidated_branch_id"]
    cons_dir = archive.inner_harnesses_dir / cons_id
    cons_inst = load_inner_harness_instance(archive, cons_id)
    assert [s.skill_id for s in cons_inst.collect_active_skills()] == ["sk_healthy"]
    assert set(cons_inst.collect_active_files("tools")) == {"used_matcher.py"}
    assert (cons_dir / "stale" / "skills" / "sk_zombie" / "SKILL.md").is_file()
    assert (cons_dir / "stale" / "skills" / "sk_falsified" / "SKILL.md").is_file()
    assert (cons_dir / "stale" / "tools" / "dead_orphan.py").is_file()

    comp_ids = rep["compacted_anchor_ids"]
    assert len(comp_ids) == 4
    assert "anc_dom_1" not in comp_ids and "anc_dom_2" not in comp_ids
    assert {"anc_tight_1", "anc_tight_2", "anc_tight_3", "anc_tight_4"} == set(comp_ids)


def test_step2_pyrrhic_victory_zero_oracle_scratch_distillation_and_reverse_slimming(tmp_path: Path) -> None:
    """Verify 1-gen Pyrrhic victory (calls_used >= ceil(0.7 * max_calls)) compiles scratch/*.py -> tools/*.py and reverse-slims SKILL.md."""
    archive = MetronArchive(tmp_path / "arch_s2")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    bdir = derive_subclass_branch(archive, "base_v0", "trunk_s2", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)

    verbose_hypothesis = (
        "Manually sample 15 log-spaced thickness ratios across the target frequency band, evaluate local Chebyshev "
        "corner residuals at the band edges and center, rank worst-case margin slack, and keep only positive slack candidates."
    )
    sk_path = _write_skill(bdir, "corner_slack_probe", title="Corner Slack Probe", when="d_allowed > 1.0", hypothesis=verbose_hypothesis)
    idle_sk_path = _write_skill(bdir, "other_idle_skill", title="Unrelated Idle Skill", when="d_allowed <= 0.5", hypothesis=verbose_hypothesis)
    verbose_len = len(sk_path.read_text(encoding="utf-8"))
    archive.promote_trunk_branch("trunk_s2", generation=1, score=0.75)

    # Save ONE high-cost passing Pyrrhic trace (8 / 10 calls >= 0.7 * 10) with real TASK.json + candidate.json,
    # a numeric helper, a mixed dict/list spec+layers helper, and a broken function in scratch/, PLUS a rejected g2_cand trace!
    ws = tmp_path / "ws_pyrrhic"
    (ws / "scratch").mkdir(parents=True, exist_ok=True)
    (ws / "skills" / "corner_slack_probe").mkdir(parents=True, exist_ok=True)
    shutil.copy2(sk_path, ws / "skills" / "corner_slack_probe" / "SKILL.md")
    (ws / "TASK.json").write_text(json.dumps({"task_id": "t_pyrrhic", "spec": {"f_lo": 2.0, "f_hi": 5.0, "r_db_max": -12.0, "d_allowed": 6.5}}), encoding="utf-8")
    (ws / "candidate.json").write_text(json.dumps({"layers": [{"sheet_g": 0.8}, {"material": "foam", "d": 4.2}]}), encoding="utf-8")
    (ws / "scratch" / "probe_helper.py").write_text(
        "import numpy as np\n\n"
        "def rank_corner_slack(f_lo: float, f_hi: float, d_budget: float) -> dict:\n"
        "    pts = np.linspace(f_lo, f_hi, 7)\n"
        "    bw = float(pts[-1] - pts[0])\n"
        "    slack = float(d_budget) / max(bw, 1e-6)\n"
        "    return {'bw': bw, 'slack': slack}\n\n"
        "def summarize_spec_layers(spec: dict, layers: list) -> dict:\n"
        "    span = float(spec['f_hi']) - float(spec['f_lo'])\n"
        "    thick = sum(float(x.get('d', 0.0)) for x in layers if isinstance(x, dict))\n"
        "    return {'span': span, 'thick': thick}\n\n"
        "def broken_div_zero(x: float) -> float:\n"
        "    val = x + 1.0\n"
        "    return val / 0.0\n",
        encoding="utf-8",
    )
    archive.save_trace(
        "g2_base", "t_pyrrhic", trajectory_jsonl="ran corner_slack_probe via scratch/probe_helper.py\n",
        certificate={"passed": True, "domain_id": "metamaterials"}, workspace_dir=ws, calls_used=8, max_calls=10,
    )
    ws_rej = tmp_path / "ws_rej_cand"
    (ws_rej / "scratch").mkdir(parents=True, exist_ok=True)
    (ws_rej / "scratch" / "rej.py").write_text("def rejected_cand_helper(a: float, b: float) -> dict:\n    s = a + b\n    return {'s': s, 'd': b - a}\n", encoding="utf-8")
    archive.save_trace("g2_cand", "t_pyrrhic", trajectory_jsonl="rejected cand\n", certificate={"passed": True, "domain_id": "metamaterials"}, workspace_dir=ws_rej, calls_used=9, max_calls=10)

    rep = run_sleep_consolidation(2, archive, active_branch_id="trunk_s2")
    assert rep["triggered"] is True and "pyrrhic_scratch" in rep["reason"]
    assert set(rep["distilled_tools"]) == {"tools/rank_corner_slack.py", "tools/summarize_spec_layers.py"}
    assert rep["slimmed_skills"] == ["corner_slack_probe"]

    cons_id = rep["consolidated_branch_id"]
    for tname in ("rank_corner_slack.py", "summarize_spec_layers.py"):
        tool_p = archive.inner_harnesses_dir / cons_id / "tools" / tname
        assert tool_p.is_file()
        st_res = run_asset_self_test(tool_p, timeout_sec=5.0)
        assert st_res.passed is True and st_res.wall_sec < 5.0
    assert not (archive.inner_harnesses_dir / cons_id / "tools" / "broken_div_zero.py").exists()
    assert not (archive.inner_harnesses_dir / cons_id / "tools" / "rejected_cand_helper.py").exists()

    slimmed_md = (archive.inner_harnesses_dir / cons_id / "skills" / "corner_slack_probe" / "SKILL.md").read_text(encoding="utf-8")
    assert len(slimmed_md) < verbose_len
    assert "tools/rank_corner_slack.py" in slimmed_md
    cons_inst = load_inner_harness_instance(archive, cons_id)
    idle_after = next(s for s in cons_inst.collect_active_skills() if s.skill_id == "other_idle_skill")
    assert idle_after.raw_markdown.strip() == idle_sk_path.read_text(encoding="utf-8").strip()


def test_step3_orthogonal_branch_grafting_and_failure_region_guarded_skill_merge(tmp_path: Path) -> None:
    """Verify Step 3 grafts non-colliding tools & disjoint-when skills from INCUBATING and guards narrow skill merges against LawBook failure_region."""
    commons_dir = ROOT / "packs" / "metamaterials" / "public"
    solver_dir = tmp_path / "solver_s3"
    lawbook = LawBook(solver_dir, commons_dir)

    archive = MetronArchive(tmp_path / "arch_s3")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)

    # Trunk has a shared tool + TE narrow skill + two risky narrow skills spanning a known failure_region.
    trunk_dir = derive_subclass_branch(archive, "base_v0", "trunk_s3", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
    (trunk_dir / "tools" / "shared_matcher.py").write_text("def self_test() -> dict:\n    return {'passed': True}\n", encoding="utf-8")
    (trunk_dir / "tools" / "risky_probe.py").write_text("def self_test() -> dict:\n    return {'passed': True}\n", encoding="utf-8")
    _write_skill(trunk_dir, "planar_te_slice", title="Planar Slice TE", when="polarization == 'TE' and incidence_angle_deg == 0", hypothesis="Match normal TE sheet.", falsify_if="min_margin < -5.0", tools_used="tools/shared_matcher.py")
    _write_skill(trunk_dir, "risky_low_band", title="Risky Band V1", when="f_lo >= 1.5 and f_lo <= 2.5 and polarization == 'TM'", tools_used="tools/risky_probe.py")
    _write_skill(trunk_dir, "risky_high_band", title="Risky Band V2", when="f_lo >= 2.2 and f_lo <= 3.2 and polarization == 'TM'", tools_used="tools/risky_probe.py")
    archive.promote_trunk_branch("trunk_s3", generation=1, score=0.82)

    # Active trace referencing trunk tools so Step 1 keeps them alive.
    archive.save_trace("g1_base", "t0", trajectory_jsonl="used shared_matcher and risky_probe\n", certificate={"passed": True, "domain_id": "metamaterials"}, calls_used=2, max_calls=8)

    # INCUBATING branch 1: orthogonal tool + disjoint-when skill (TE at 30 deg, shares shared_matcher -> safe to merge with planar_te_slice!) + colliding when skill.
    inc1 = derive_subclass_branch(archive, "base_v0", "inc_ortho_1", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
    (inc1 / "tools" / "oblique_ angle_fix.py".replace(" ", "")).write_text("def self_test() -> dict:\n    return {'passed': True}\n", encoding="utf-8")
    _write_skill(inc1, "planar_oblique_te", title="Planar Slice V2", when="polarization == 'TE' and incidence_angle_deg == 30", hypothesis="Scale cos(theta) oblique TE spacer.", falsify_if="worst_db > -4.0", tools_used="tools/shared_matcher.py")
    _write_skill(inc1, "colliding_te_0", title="Colliding Overlap", when="polarization == 'TE' and incidence_angle_deg <= 15", tools_used="tools/shared_matcher.py")
    archive.admit_incubating_branch("inc_ortho_1", generation=1, min_margin=-0.1, margin_gain=0.35, aligned_verifier_digest=v0.digest)

    # Record a zero/negative-margin LawBook failure_region counterexample inside risky_low_band U risky_high_band!
    bad_fc = lawbook.add(
        "failure_region",
        {
            "task_id": "t_counterexample",
            "spec": {"f_lo": 2.4, "f_hi": 5.2, "r_db_max": -12.0, "d_allowed": 3.5, "incidence_angle_deg": 45.0, "polarization": "TM"},
            "min_margin": -0.42,
            "counterexample": {"worst_db": -6.8, "f_worst": 2.4},
            "falsified_skills": ["risky_low_band", "risky_high_band"],
        },
        check=lambda p: p["min_margin"] <= 0.0,
    )
    assert bad_fc is not None

    rep = run_sleep_consolidation(2, archive, lawbook, active_branch_id="trunk_s3")
    assert rep["triggered"] is True
    assert "tools/oblique_angle_fix.py" in rep["grafted_tools"]
    assert "planar_oblique_te" in rep["grafted_skills"]
    assert "colliding_te_0" not in rep["grafted_skills"]

    # Safe pair (planar_te_slice + planar_oblique_te) merged; risky pair blocked by LawBook failure_region!
    assert len(rep["merged_skills"]) == 1
    merged_entry = rep["merged_skills"][0]
    assert set(merged_entry["from"]) == {"planar_te_slice", "planar_oblique_te"}
    assert merged_entry["when"] == "(polarization == 'TE' and incidence_angle_deg == 0) or (polarization == 'TE' and incidence_angle_deg == 30)"

    assert len(rep["blocked_merges"]) == 1
    assert set(rep["blocked_merges"][0]["skills"]) == {"risky_low_band", "risky_high_band"}
    assert rep["blocked_merges"][0]["blocked_by_failure_region"] == bad_fc["id"]

    cons_inst = load_inner_harness_instance(archive, rep["consolidated_branch_id"])
    active_sids = {s.skill_id for s in cons_inst.collect_active_skills()}
    assert merged_entry["merged_skill_id"] in active_sids
    merged_sk_obj = next(s for s in cons_inst.collect_active_skills() if s.skill_id == merged_entry["merged_skill_id"])
    assert "Match normal TE sheet." in merged_sk_obj.hypothesis and "Scale cos(theta) oblique TE spacer." in merged_sk_obj.hypothesis
    assert merged_sk_obj.falsify_if == "(min_margin < -5.0) and (worst_db > -4.0)"
    assert "planar_te_slice" not in active_sids and "planar_oblique_te" not in active_sids
    assert {"risky_low_band", "risky_high_band"} <= active_sids


def test_step4_ast_domain_agnostic_meta_promotion_and_third_domain_inheritance(tmp_path: Path) -> None:
    """Verify is_domain_agnostic_meta_asset blocks physics couplings, promotes cross-domain universal tool to base_v0/tools/, and 3rd domain inherits it."""
    coupled_samples = [
        "import tmm_whitebox\ndef solve(): return 1\n",
        "def check(): return {'mat': 'ferrite_A', 'sheet_g': 0.5}\n",
        "def bound(d): return rozanov_limit(d)\n",
        "from domain_pack.scripts import court_adapter\n",
        "import skfem\ndef fem(): return True\n",
        "def em_params(eps, mu): return eps * mu\n",
        "def band_ghz(f_lo, f_hi, r_db): return (f_hi - f_lo) * r_db\n",
        "def stack(): return {'salisbury': 1, 'helmholtz': 2}\n",
        "import subprocess\ndef bad_proc(): return 1\n",
        "---\nskill_id: s_bad\nwhen: True\nfalsify_if: m < 0\nprovenance: [t1]\n---\n## Hypothesis\nUse `mpp_r` with `rigid_backed` foam.\n",
    ]
    for code in coupled_samples:
        ok, errs = is_domain_agnostic_meta_asset(code)
        assert ok is False and len(errs) >= 1

    universal_tool_src = (
        "from __future__ import annotations\n"
        "import numpy as np\n"
        "from scipy.optimize import minimize\n\n"
        "def calibrate_minimax_corners(residuals: list[float], margins: list[float]) -> dict:\n"
        "    r = np.asarray(residuals, dtype=float)\n"
        "    m = np.asarray(margins, dtype=float)\n"
        "    res = minimize(lambda w: float(np.max(np.abs(r - w[0] * m))), [0.5], method='Nelder-Mead', options={'maxiter': 30})\n"
        "    return {'gain': round(float(res.x[0]), 5), 'worst_err': round(float(res.fun), 5)}\n\n"
        "def self_test() -> dict:\n"
        "    out = calibrate_minimax_corners([0.2, 0.4, 0.6], [0.1, 0.2, 0.3])\n"
        "    return {'passed': out['worst_err'] < 0.05}\n"
    )
    ok_u, errs_u = is_domain_agnostic_meta_asset(universal_tool_src)
    assert ok_u is True and errs_u == []

    coupled_tool_src = (
        "def ferrite_tmm_helper(x: float = 1.0) -> dict:\n"
        "    return {'ferrite_scale': x}\n\n"
        "def self_test() -> dict:\n"
        "    return {'passed': True}\n"
    )

    archive = MetronArchive(tmp_path / "arch_s4")
    v0 = VerifierSnapshot("V0", 0, None)
    base_dir = init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)

    # Validate across TWO distinct domains: metamaterials + acoustics!
    for dom in ("metamaterials", "acoustics"):
        bdir = derive_subclass_branch(archive, "base_v0", f"b_{dom}", domain_cluster=dom, aligned_verifier_digest=v0.digest)
        (bdir / "tools" / "minimax_surrogate.py").write_text(universal_tool_src, encoding="utf-8")
        (bdir / "tools" / "ferrite_helper.py").write_text(coupled_tool_src, encoding="utf-8")
        archive.promote_trunk_branch(f"b_{dom}", generation=1, score=0.88)
        ws = tmp_path / f"ws_{dom}"
        (ws / "tools").mkdir(parents=True, exist_ok=True)
        (ws / "tools" / "minimax_surrogate.py").write_text(universal_tool_src, encoding="utf-8")
        (ws / "tools" / "ferrite_helper.py").write_text(coupled_tool_src, encoding="utf-8")
        archive.save_trace(
            f"g1_{dom}", f"t_{dom}",
            trajectory_jsonl="invoked minimax_surrogate and ferrite_helper\n",
            certificate={"passed": True, "domain_id": dom}, workspace_dir=ws, calls_used=3, max_calls=8,
        )

    # Log a Casebook change + falsified outcome to verify Step 4 Signal-3 Casebook introspection summary.
    cb = Casebook(archive.casebook_path)
    ch = cb.append({
        "kind": "change", "recurring_problem": "physics_residual_gap", "symptom": "corner mismatch",
        "change": "single-point fit", "motivation": "test", "sources": [{"ref": "trace:g1", "evidence": "A"}],
        "expected": {"predictions": ["ratchet"], "gain": "+margin"}, "context": {"domain_id": "metamaterials"}, "infra": False,
    })
    cb.append({"kind": "outcome", "change_id": ch["id"], "prediction": "ratchet", "verdict": "falsified", "run": "g1"})

    rep = run_sleep_consolidation(2, archive, active_branch_id="b_acoustics")
    assert rep["triggered"] is True and "meta_candidate" in rep["reason"]
    assert rep["promoted_meta_tools"] == ["tools/minimax_surrogate.py"]
    assert "ferrite_helper.py" in rep["rejected_meta_assets"]
    assert (base_dir / "tools" / "minimax_surrogate.py").is_file()
    assert not (base_dir / "tools" / "ferrite_helper.py").exists()
    assert rep["casebook_meta_summary"]["top_unresolved_problem"] == "physics_residual_gap"

    # Derive a brand-new 3rd heterogeneous domain branch (`pde_topology`) -> inherits minimax_surrogate automatically!
    derive_subclass_branch(archive, "base_v0", "sub_pde_fresh", domain_cluster="pde_topology", aligned_verifier_digest=v0.digest)
    pde_inst = load_inner_harness_instance(archive, "sub_pde_fresh")
    assert "minimax_surrogate.py" in pde_inst.collect_active_files("tools")
    assert "ferrite_helper.py" not in pde_inst.collect_active_files("tools")
    pde_task = _make_mock_task(tmp_path / "pde_t", "t_pde_01", domain_id="pde_topology")
    mf = pde_inst.prepare_workspace(pde_task, tmp_path / "pde_work")
    assert "tools/minimax_surrogate.py" in mf["tools"]


def test_three_generation_end_to_end_sleep_and_anchor_twist_tighten_curriculum(tmp_path: Path) -> None:
    """Verify 3-generation run integrating Anchor-Twist-Tighten (`consolidation_escalated` + `spec_distance >= 0.12`) with automatic Sleep Consolidation."""
    packs_stage = tmp_path / "packs"
    commons_dir = packs_stage / "metamaterials" / "public"
    solver_dir = packs_stage / "metamaterials" / "solver"
    shutil.copytree(ROOT / "packs" / "metamaterials" / "public", commons_dir)

    archive = MetronArchive(tmp_path / "archive_3gen")
    lawbook = LawBook(solver_dir, commons_dir)
    from pipelines.run_generation import _dry_outer_proposer, _dry_physics_runner

    generated_batches: dict[int, list[HarborTaskSpec]] = {}

    def _gen_fn(g: int) -> list[HarborTaskSpec]:
        batch = generate_frontier_harbor_tasks(
            "metamaterials", tmp_path / "harbor" / f"gen_{g}", n_tasks=3, seed=11 + g * 19,
            solver_dir=solver_dir, packs_root=packs_stage,
        )
        generated_batches[g] = batch
        return batch

    injected = {"done": False}

    def _pyrrhic_aware_runner(*, harness: Any, task_spec: HarborTaskSpec, work_dir: Path, guarded_oracle: Any, **kw: Any) -> dict[str, Any]:
        out = _dry_physics_runner(harness=harness, task_spec=task_spec, work_dir=work_dir, guarded_oracle=guarded_oracle, **kw)
        # On first passing solve in Gen 1, record a high-cost Pyrrhic scratch discovery (`calls_used = 6 / 8 >= 0.7`) so Sleep triggers at Gen 2!
        if out["passed"] and not injected["done"]:
            injected["done"] = True
            sc_dir = work_dir / "scratch"
            sc_dir.mkdir(parents=True, exist_ok=True)
            (sc_dir / "adaptive_bracket.py").write_text(
                "def bracket_step_scale(lo: float, hi: float, budget: float) -> dict:\n"
                "    span = max(hi - lo, 1e-4)\n"
                "    return {'step': span * 0.25, 'ratio': budget / span}\n",
                encoding="utf-8",
            )
            out["calls_used"] = 6
        return out

    cfg = GenerationConfig(
        domain_id="metamaterials", max_calls=8, eval_seed=11, commons_dir=commons_dir, lawbook=lawbook,
        task_generator_fn=_gen_fn,
        substrate_recorder_fn=lambda t, c, r, g: record_episode_to_substrate(
            "metamaterials", t, c, r, solver_dir=solver_dir, packs_root=packs_stage, provenance={"generation": g}
        ),
        view_exporter_fn=lambda _g: refresh_solver_view("metamaterials", solver_dir=solver_dir, packs_root=packs_stage),
    )
    opt = OuterHarnessOptimizer(archive, proposer_fn=_dry_outer_proposer)
    recs = run_generations(archive, cfg, num_generations=3, outer_optimizer=opt, runner_fn=_pyrrhic_aware_runner)
    assert len(recs) == 3

    # Gen 1 cooldown holds (`1 - 0 < min_gap=2`); Gen 2 triggers sleep and distills `tools/bracket_step_scale.py`; Gen 3 cooldown holds (`3 - 2 < 2`)!
    assert recs[0].sleep_governance_report is not None and recs[0].sleep_governance_report["triggered"] is False
    assert recs[1].sleep_governance_report is not None and recs[1].sleep_governance_report["triggered"] is True
    assert "tools/bracket_step_scale.py" in recs[1].sleep_governance_report["distilled_tools"]
    assert recs[1].active_trunk_branch.startswith("sleep_g2_")
    assert recs[2].sleep_governance_report is not None and recs[2].sleep_governance_report["triggered"] is False

    # Verify @curriculum's Anchor-Twist-Tighten `consolidation_escalated` tasks in Gen 2 & Gen 3:
    for g in (2, 3):
        batch = generated_batches[g]
        esc = [t for t in batch if t.metadata.get("task_source") == "consolidation_escalated"]
        own = [t for t in batch if t.metadata.get("task_source") == "own"]
        assert len(esc) == 1 and len(own) == 2
        for i, ta in enumerate(batch):
            assert scan_hint_leaks(ta) == []
            for tb in batch[i + 1:]:
                assert spec_distance(ta, tb) >= 0.12
        # Escalated task was NOT trivially short-circuited by prior U(W) witnesses (`dominates == False`).
        assert esc[0].task_id not in recs[g - 1].short_circuited_task_ids
    prior_wits = lawbook.active("witness")
    assert len(prior_wits) >= 2
    assert all(not dominates(dict(w["spec"]), float(w["worst_db"]), float(w["thickness"]), dict(generated_batches[3][0].metadata["spec"])) or generated_batches[3][0].metadata.get("task_source") != "consolidation_escalated" for w in prior_wits[:1])


def test_p0_sleep_oo_override_survival_disabled_assets_fgt_gate_and_real_signal3(tmp_path: Path) -> None:
    """Verify P0 #4, #6, #7, #10, P1 #6: OO harness.py/prompt.md override survival, disabled_assets tombstones, FGT==0 Sleep gate, monotonic cumulative_gen, and real Signal 3 OuterHarnessEvolver advancement."""
    v0 = VerifierSnapshot("V0", 0, None)
    anc_task = _make_mock_task(tmp_path / "oo_anc", "t_anc_oo", spec={"f_lo": 2.0, "f_hi": 4.5, "r_db_max": -10.0, "d_allowed": 8.0})

    def _build_oo_archive(tag: str) -> MetronArchive:
        arch = MetronArchive(tmp_path / f"arch_p0_sleep_{tag}")
        init_base_inner_harness(arch, aligned_verifier_digest=v0.digest)
        # Parent branch has custom prompt.md + zombie skill + dead tool; child subclasses parent with custom harness.py attribute!
        pdir = derive_subclass_branch(arch, "base_v0", "b_parent", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
        base_prompt = (arch.inner_harnesses_dir / "base_v0" / "prompt.md").read_text("utf-8")
        (pdir / "prompt.md").write_text(base_prompt + "\n<!-- CUSTOM_PARENT_PROMPT_V1 -->\n", encoding="utf-8")
        (pdir / "tools" / "parent_dead.py").write_text("def self_test() -> dict:\n    return {'passed': True}\n", encoding="utf-8")
        _write_skill(pdir, "sk_parent_zombie", title="Parent Zombie", when="f_lo > 999.0")
        arch.promote_trunk_branch("b_parent", generation=1, score=0.80)
        cdir = derive_subclass_branch(arch, "b_parent", "b_child", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
        (cdir / "harness.py").write_text((cdir / "harness.py").read_text("utf-8") + "\n    custom_oo_tag = 'SURVIVED_OO_OVERRIDE'\n", encoding="utf-8")
        (cdir / "tools" / "live_tool.py").write_text("def self_test() -> dict:\n    return {'passed': True}\n", encoding="utf-8")
        _write_skill(cdir, "sk_child_live", title="Child Live Skill", when="f_lo >= 1.0", tools_used="tools/live_tool.py")
        arch.promote_trunk_branch("b_child", generation=2, score=0.86)
        for g in (1, 2, 3):
            ws = tmp_path / f"ws_oo_{tag}_{g}"
            (ws / "skills" / "sk_child_live").mkdir(parents=True, exist_ok=True)
            shutil.copy2(cdir / "skills" / "sk_child_live" / "SKILL.md", ws / "skills" / "sk_child_live" / "SKILL.md")
            arch.save_trace(f"g{g}_base", f"t_oo_{g}", trajectory_jsonl="python live_tool sk_child_live\n", certificate={"passed": True, "domain_id": "metamaterials"}, workspace_dir=ws, calls_used=2, max_calls=6)
        return arch

    # 1a. FGT == 0 gate: if the consolidated candidate regresses on anchor_tasks, Sleep rejects consolidation and preserves b_child!
    arch_rej = _build_oo_archive("rej")
    rep_rej = run_sleep_consolidation(
        3, arch_rej, active_branch_id="b_child", anchor_tasks=[anc_task],
        anchor_eval_fn=lambda bid, _ts: {"t_anc_oo": {"passed": bid == "b_child", "composite_score": 0.9 if bid == "b_child" else 0.2, "oob_count": 0}},
        force=True,
    )
    assert rep_rej["triggered"] is True
    assert rep_rej["consolidated_branch_id"] == "b_child"
    assert rep_rej["consolidation_rejected_reason"] is not None
    assert rep_rej["pruned_skills"] == []
    assert arch_rej.latest_node_states(kind="inner_harness")["b_child"].status == "ACTIVE"

    # 1b. With a passing anchor_eval_fn (FGT == 0), Sleep promotes sleep_g*_metamaterials subclassing b_child (NOT base_v0)!
    archive = _build_oo_archive("ok")
    rep_ok = run_sleep_consolidation(
        3, archive, active_branch_id="b_child", anchor_tasks=[anc_task],
        anchor_eval_fn=lambda _bid, _ts: {"t_anc_oo": {"passed": True, "composite_score": 0.9, "oob_count": 0}},
        force=True,
    )
    cons_id = rep_ok["consolidated_branch_id"]
    assert cons_id.startswith("sleep_g") and cons_id != "b_child"
    assert set(rep_ok["pruned_skills"]) == {"sk_parent_zombie"} and rep_ok["pruned_tools"] == ["parent_dead.py"]
    cons_inst = load_inner_harness_instance(archive, cons_id)
    assert cons_inst.meta["parent_id"] == "b_child"
    assert {"skills/sk_parent_zombie", "tools/parent_dead.py"} <= set(cons_inst.meta["disabled_assets"])
    assert getattr(cons_inst, "custom_oo_tag", None) == "SURVIVED_OO_OVERRIDE"
    assert "CUSTOM_PARENT_PROMPT_V1" in cons_inst.read_prompt_template()
    assert [s.skill_id for s in cons_inst.collect_active_skills()] == ["sk_child_live"]
    assert set(cons_inst.collect_active_files("tools")) == {"live_tool.py"}
    # Router routes to cons_id and NEVER resurrects superseded b_child or b_parent zombie assets!
    assert route_inner_harness(archive, anc_task, active_verifier_digest=v0.digest).selected_branch_id == cons_id

    # Resumed g=1 invocation advances cumulative_gen monotonically instead of getting stuck < last_sleep_gen:
    st_before = SleepWatermarkState.load(archive)
    eff_resumed = st_before.advance_gen(1, is_signal_tick=True)
    assert eff_resumed > st_before.last_sleep_gen

    # 2. Real Signal 3 (`OuterHarnessEvolver`) advancement (`outer_v0 -> outer_v1`) during Sleep Step 4!
    arch_sig3 = MetronArchive(tmp_path / "arch_sig3")
    t_sig = _make_mock_task(tmp_path / "sig3_tasks", "t_sig3")

    def _outer_aware_proposer(cand_dir: Path, _ro: Path, ctx: Mapping[str, Any]) -> str:
        has_sig3_marker = "SIGNAL3_REFINED_GUIDANCE" in str(ctx.get("prompt") or "")
        tname = "calibrated_v1.py" if has_sig3_marker else "coarse_v0.py"
        (cand_dir / "tools" / tname).write_text("def self_test() -> dict:\n    return {'passed': True}\n", encoding="utf-8")
        return f"Propose {tname}"

    def _meta_proposer(cand_outer_dir: Path, _ro_meta: Path, _ctx: Mapping[str, Any]) -> str:
        pp = cand_outer_dir / "diagnose_prompt.md"
        pp.write_text(pp.read_text("utf-8").rstrip() + "\n5. SIGNAL3_REFINED_GUIDANCE: audit T1/T2 margin bottlenecks before editing.\n", encoding="utf-8")
        return "Refine diagnose_prompt.md with Signal-3 meta-episode guidance while preserving 5-canary TCB"

    def _sig3_runner(*, manifest: Mapping[str, list[str]], task_spec: HarborTaskSpec, **_: Any) -> dict[str, Any]:
        tls = set(manifest.get("tools") or ())
        if "tools/calibrated_v1.py" in tls:
            ok, sc, mg = True, 0.95, 0.25
        elif "tools/coarse_v0.py" in tls:
            ok, sc, mg = False, 0.45, -0.35
        else:
            ok, sc, mg = False, 0.35, -0.50
        rep = {"passed": ok, "primary_score": sc, "min_margin": mg}
        return {"task_id": task_spec.task_id, "passed": ok, "calls_used": 2, "best_primary_score": sc, "best_min_margin": mg, "best_candidate": {"layers": [{"sheet_g": 1.0}]}, "best_report": rep, "oob_count": 0}

    cfg_sig3 = GenerationConfig(
        domain_id="metamaterials", max_calls=5, eval_seed=5, evolve_outer=True,
        meta_proposer_fn=_meta_proposer, sleep_config=SleepTriggerConfig(min_gap=2, max_gap=5),
    )
    recs_sig3 = run_generations(
        arch_sig3, cfg_sig3, num_generations=2, initial_verifier=v0,
        outer_optimizer=OuterHarnessOptimizer(arch_sig3, proposer_fn=_outer_aware_proposer),
        runner_fn=_sig3_runner,
        per_generation_inputs={1: {"frontier_tasks": [t_sig]}, 2: {"frontier_tasks": [t_sig]}},
    )
    assert recs_sig3[0].active_outer_id == "outer_v0"
    assert recs_sig3[1].sleep_governance_report is not None and recs_sig3[1].sleep_governance_report["triggered"] is True
    oev = recs_sig3[1].sleep_governance_report["outer_evolution"]
    assert oev is not None and oev["integrity_passed"] is True and oev["adopted"] is True
    assert recs_sig3[1].active_outer_id == "outer_v1"
