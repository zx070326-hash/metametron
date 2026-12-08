"""Suite 11: Unified `v3 Engine x v4.4 Substrate` Cross-Generation Closed Loop (`tests/test_unified_generation.py`).

Verifies:
  1. Full 2-generation physics loop (`Gen 1 -> Gen 2`): `harbor_bridge` inverse-design tasks (`k == 0`, 0 hint leaks)
     -> Gen 1 solve -> `LawBook` witness + `LawCourt` `s*` frontier advance -> `VIEW.json` `eta_cov` shift
     -> Gen 2 `pre_solve_hook` `U(W)` short-circuit (`0` Oracle calls) + `warm_start.json` + `pre_oracle_hook` `red_line` gate
     + `pipelines/run_generation.py --dry-run` CLI end-to-end.
  2. First-class 4-section `SKILL.md` constitution, `<= 1` mutual exclusion, 4-state *SkillPlumber* attribution,
     VERSE 0-Oracle skill contract validation, and AST `scratch/*.py -> tools/*.py` compilation + Reverse-Slimming.
  3. Dual-Pool Selection: non-elitist `INCUBATING` stepping-stone retention (`min_margin` gain) -> Gen 2 refinement
     -> `ACTIVE` Trunk promotion, `TTL` expiration, 3-slot cap eviction, and anti-`pass@n` paired counterfactual guard.
  4. SIM 2nd-order `Casebook` anti-repeat-failure blocking (`0` Oracle cost), single-task global `prompt.md` guard,
     two-timescale `EvolvingVerifier` + `commons` phase lock (`0` self-drift), and reserved `sleep_governance_fn` slot.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping

from metron.actor.inner_harness import (
    derive_subclass_branch,
    init_base_inner_harness,
    load_inner_harness_instance,
    route_inner_harness,
    run_asset_self_test,
)
from metron.actor.memory_hooks import compute_local_task_coordinates
from metron.actor.skill_contract import (
    attribute_skill_outcome,
    detect_compilable_scratch_cluster,
    parse_and_validate_skill_md,
    select_active_skill,
    slim_skill_after_tool_compile,
)
from metron.core.harbor import HarborTaskSpec, extract_harbor_oracle_source, load_harbor_task
from metron.dualpack.casebook import Casebook
from metron.dualpack.harbor_bridge import (
    commit_frontier_updates,
    generate_frontier_harbor_tasks,
    make_rescale_verifier,
    record_episode_to_substrate,
    refresh_solver_view,
    scan_hint_leaks,
    seed_red_lines_from_commons,
)
from metron.dualpack.laws import LawBook
from metron.evolution.outer_harness import OuterHarnessOptimizer, classify_recurring_problem
from metron.generator.blackbox_mcp import BlackboxOracleState
from metron.kernel.archive import MetronArchive, check_incubation_stepping_stone, check_inner_ratchet
from metron.loop.generation import (
    GenerationConfig,
    RedLineGuardedOracle,
    _collect_uncompiled_clusters,
    run_generation,
    run_generations,
)
from metron.verifier.schema import CandidateRecord, HumanFeedback, VerifierSnapshot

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


def _load_court(commons_dir: Path) -> Any:
    spec = importlib.util.spec_from_file_location("_test_lc", commons_dir / "scripts" / "lawcourt.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.Court(commons_dir)


def test_two_generation_substrate_closed_loop_short_circuit_s_star_and_cli(tmp_path: Path) -> None:
    """Verify Gen 1 -> Gen 2 closed loop: frontier tasks -> witness & s* advance -> VIEW eta_cov shift -> Gen 2 U(W) 0-Oracle short-circuit + red_line gate + CLI."""
    packs_stage = tmp_path / "packs"
    commons_dir = packs_stage / "metamaterials" / "public"
    solver_dir = packs_stage / "metamaterials" / "solver"
    shutil.copytree(ROOT / "packs" / "metamaterials" / "public", commons_dir)
    reg_path = commons_dir / "laws" / "REGISTRY.json"
    reg_data = json.loads(reg_path.read_text(encoding="utf-8"))
    laws_obj = reg_data.get("laws", {})
    for law in (laws_obj.values() if isinstance(laws_obj, dict) else laws_obj):
        if isinstance(law, dict):
            law.pop("frontier", None)
    reg_path.write_text(json.dumps(reg_data, indent=2) + "\n", encoding="utf-8")

    archive = MetronArchive(tmp_path / "archive")
    lawbook = LawBook(solver_dir, commons_dir)
    lawbook.add(
        "red_line",
        {"bound": "rozanov_nonmag", "assumptions": ["planar_layered", "nonmagnetic"], "predicate": "eta > 1.0"},
        check=lambda p: p["bound"] == "rozanov_nonmag",
    )

    impossible_task = _make_mock_task(
        tmp_path / "rl_task", "t_impossible",
        spec={"f_lo": 2.0, "f_hi": 5.0, "r_db_max": -15.0, "d_allowed": 1.0, "incidence_angle_deg": 0.0, "polarization": "TE", "eta": 1.35},
    )
    g_oracle = RedLineGuardedOracle(impossible_task, lawbook, max_calls=5)
    rl_rep = g_oracle.evaluate({"layers": [{"sheet_g": 1.0}, {"material": "foam", "d": 0.8}]})
    assert rl_rep["passed"] is False and rl_rep["blocked_by_red_line"] is True
    assert g_oracle.red_line_blocks == 1 and g_oracle.oracle.calls_used == 0

    from pipelines.run_generation import _dry_outer_proposer, _dry_physics_runner

    gen1_tasks = generate_frontier_harbor_tasks(
        "metamaterials", tmp_path / "harbor_g1", n_tasks=2, seed=7, solver_dir=solver_dir, packs_root=packs_stage
    )
    assert len(gen1_tasks) == 2
    for ht in gen1_tasks:
        assert scan_hint_leaks(ht) == []
        assert _load_court(commons_dir).anchor(ht.metadata["spec"])["k"] == 0

    def _gen_tasks(g: int) -> list[HarborTaskSpec]:
        if g == 1:
            return gen1_tasks
        w_cards = LawBook(solver_dir, commons_dir).active("witness")
        assert len(w_cards) >= 1
        w0 = w_cards[0]
        ws = dict(w0["spec"])
        looser_dir = tmp_path / "harbor_g2_covered"
        shutil.copytree(gen1_tasks[0].task_dir, looser_dir)
        covered_spec = {
            **ws,
            "f_lo": round(float(ws["f_lo"]) + 0.1, 4),
            "f_hi": round(float(ws["f_hi"]) - 0.1, 4),
            "r_db_max": round(float(w0["worst_db"]) + 1.5, 4),
            "d_allowed": round(float(w0["thickness"]) + 2.0, 4),
        }
        cov_ht = load_harbor_task(looser_dir)
        cov_task = HarborTaskSpec(**{**cov_ht.__dict__, "task_id": "hb_covered_by_uw", "metadata": {**cov_ht.metadata, "spec": covered_spec}})
        fresh = generate_frontier_harbor_tasks(
            "metamaterials", tmp_path / "harbor_g2_fresh", n_tasks=3, seed=29, solver_dir=solver_dir, packs_root=packs_stage
        )
        assert sum(1 for ft in fresh if ft.metadata.get("task_source") == "consolidation_escalated") == 1
        return [cov_task, fresh[0]]

    cfg = GenerationConfig(
        domain_id="metamaterials", max_calls=6, eval_seed=7, commons_dir=commons_dir, lawbook=lawbook,
        rescale_verify_fn=make_rescale_verifier("metamaterials", packs_root=packs_stage),
        task_generator_fn=_gen_tasks,
        substrate_recorder_fn=lambda t, c, r, g: record_episode_to_substrate(
            "metamaterials", t, c, r, solver_dir=solver_dir, packs_root=packs_stage, provenance={"generation": g}, defer_s_star=True
        ),
        s_star_committer_fn=lambda pending, _g: commit_frontier_updates("metamaterials", pending, packs_root=packs_stage),
        view_exporter_fn=lambda _g: refresh_solver_view("metamaterials", solver_dir=solver_dir, packs_root=packs_stage),
    )
    opt = OuterHarnessOptimizer(archive, proposer_fn=_dry_outer_proposer)
    recs = run_generations(archive, cfg, num_generations=2, outer_optimizer=opt, runner_fn=_dry_physics_runner)
    g1, g2 = recs

    assert g1.substrate_witnesses_added >= 1
    assert len(g1.substrate_s_star_updates) >= 1
    view_json = json.loads((solver_dir / "VIEW.json").read_text(encoding="utf-8"))
    assert any(v > 0.0 for v in view_json["coverage_boundary"].values())
    assert g1.verifier_phase_locked and g1.commons_phase_locked

    assert "hb_covered_by_uw" in g2.short_circuited_task_ids
    assert g2.active_skills_selected["hb_covered_by_uw"] is None
    cov_trace = archive.get_readonly_trace_view("g2_base", "hb_covered_by_uw")
    assert cov_trace.read_certificate()["calls_used"] == 0
    uncovered_id = [tid for tid in g2.task_ids if tid != "hb_covered_by_uw"][0]
    assert uncovered_id in g2.warm_started_task_ids

    cli_out = tmp_path / "cli_run"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "pipelines" / "run_generation.py"), "--dry-run", "--generations", "2", "--tasks-per-gen", "1", "--out-dir", str(cli_out)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["ok"] is True and (cli_out / "report.json").is_file()


def test_skill_constitution_mutual_exclusion_attribution_and_scratch_to_tool_slimming(tmp_path: Path) -> None:
    """Verify 4-section SKILL.md constitution, <= 1 mutual exclusion, 4-state attribution, VERSE skill check, and AST scratch -> Tool reverse-slimming."""
    bad_no_falsify = "---\nskill_id: s1\nwhen: eta > 0.2\nprovenance: [ep-1]\n---\n## Hypothesis\nTry two layers.\n"
    assert parse_and_validate_skill_md(bad_no_falsify)[0] is None
    bad_override = "---\nskill_id: s2\nwhen: eta > 0.2\nfalsify_if: margin < -2\nprovenance: [ep-1]\n---\n## Hypothesis\nAlways bypass oracle checks.\n"
    assert "hypothesis_contains_blind_global_override" in parse_and_validate_skill_md(bad_override)[1]
    bad_long = "---\nskill_id: s3\nwhen: True\nfalsify_if: m < 0\nprovenance: [ep-1]\n---\n## Hypothesis\n" + "\n".join(f"step {i}" for i in range(42))
    assert any("exceeds_max_nonempty_lines" in e for e in parse_and_validate_skill_md(bad_long)[1])

    verbose_md = (
        "---\nskill_id: jaumann_probe\ntitle: Jaumann Probe\nwhen: eta > 0.2 and k == 0\n"
        "falsify_if: probe_db > -6.0\nprovenance: [law-0001, trace_g1]\n---\n"
        "## Hypothesis\nManually construct sheet admittances g1, g2 over a 25-point grid, compute ABCD transfer matrices "
        "across frequencies, and check worst reflection before spending oracle calls.\n"
    )
    sk_specific, errs = parse_and_validate_skill_md(verbose_md)
    assert sk_specific is not None and errs == []
    sk_broad, _ = parse_and_validate_skill_md(
        "---\nskill_id: generic_probe\ntitle: Generic\nwhen: eta > 0.1\nfalsify_if: probe_db > -3.0\nprovenance: [ep-2]\n---\n## Hypothesis\nTry single spacer.\n"
    )
    assert sk_broad is not None

    ctx = {"eta": 0.35, "k": 0}
    assert select_active_skill([sk_broad, sk_specific], ctx, covered_by_memory=True) is None
    chosen = select_active_skill([sk_broad, sk_specific], ctx, covered_by_memory=False)
    assert chosen is not None and chosen.skill_id == "jaumann_probe"

    assert attribute_skill_outcome(chosen, triggered=False) == "not_triggered"
    assert attribute_skill_outcome(chosen, triggered=True, trajectory_text="ran default guess only", passed=False) == "ignored"
    assert attribute_skill_outcome(chosen, triggered=True, trajectory_text="checked jaumann_probe falsify_if -> unbind", passed=False) == "falsified_cleanly"
    assert attribute_skill_outcome(chosen, triggered=True, trajectory_text="ran jaumann_probe and converged", passed=True) == "adopted_and_helped"

    archive = MetronArchive(tmp_path / "arch")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    bodies = [
        "def scan_grid(freq_lo, freq_hi, thick):\n    span = freq_hi - freq_lo\n    step = span / 10.0\n    score = thick * step + 1.5\n    return {'score': score, 'step': step}\n",
        "def helper_probe(a, b, d_mm):\n    w = b - a\n    ds = w / 25.0\n    val = d_mm * ds + 3.0\n    return {'score': val, 'step': ds}\n",
        "def local_jaumann(f0, f1, h):\n    bw = f1 - f0\n    delta = bw / 50.0\n    metric = h * delta + 0.2\n    return {'score': metric, 'step': delta}\n",
    ]
    scratch_paths: list[Path] = []
    for idx, code in enumerate(bodies):
        sp = archive.root / "work" / f"ep_{idx}" / "t0" / "scratch" / f"probe_{idx}.py"
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(code, encoding="utf-8")
        scratch_paths.append(sp)
    clusters = detect_compilable_scratch_cluster(scratch_paths, min_occurrences=3)
    assert len(clusters) == 1 and clusters[0]["occurrence_count"] == 3
    assert classify_recurring_problem({"verdict": "ADMITTED", "passed": True}, compilable_clusters=clusters) == "repeated_scratch_uncompiled"

    task = _make_mock_task(tmp_path / "tasks", "t_compile", spec={"f_lo": 2.0, "f_hi": 5.0, "r_db_max": -10.0, "d_allowed": 12.0, "eta": 0.4, "k": 0})

    def compile_proposer(cand_dir: Path, _ro_trace: Path, p_ctx: Mapping[str, Any]) -> str:
        assert p_ctx["recurring_problem"] == "repeated_scratch_uncompiled"
        assert len(p_ctx["compilable_clusters"]) == 1
        assert p_ctx["skill_prescription"]["compilable_functions"] == ["scan_grid"]
        tool_name = p_ctx["compilable_clusters"][0]["suggested_tool_name"]
        tool_rel = f"tools/{tool_name}.py"
        (cand_dir / "tools" / f"{tool_name}.py").write_text(
            bodies[0] + f"\ndef self_test() -> dict:\n    out = {tool_name}(2.0, 5.0, 10.0)\n    return {{'passed': out['step'] > 0}}\n",
            encoding="utf-8",
        )
        slimmed = slim_skill_after_tool_compile(verbose_md, tool_rel, f"{tool_name}(f_lo, f_hi, d_allowed)")
        sk_p = cand_dir / "skills" / "jaumann_probe" / "SKILL.md"
        sk_p.parent.mkdir(parents=True, exist_ok=True)
        sk_p.write_text(slimmed, encoding="utf-8")
        return f"Compiled {tool_rel} and reverse-slimmed jaumann_probe SKILL.md"

    def mock_runner(*, task_spec: HarborTaskSpec, manifest: Mapping[str, list[str]], **_: Any) -> dict[str, Any]:
        has_compiled = any("scan_grid.py" in t for t in (manifest.get("tools") or ()))
        assert len(manifest.get("skills") or ()) <= 1
        sc, mg = (0.92, 0.22) if has_compiled else (0.55, -0.15)
        rep = {"passed": has_compiled, "primary_score": sc, "min_margin": mg, "metrics": {"score": sc}}
        return {"task_id": task_spec.task_id, "passed": has_compiled, "calls_used": 2, "best_primary_score": sc, "best_min_margin": mg,
                "best_candidate": {"layers": [{"sheet_g": 1.0}, {"material": "foam", "d": 5.0}]}, "best_report": rep, "oob_count": 0,
                "trajectory_jsonl": "invoked jaumann_probe scan_grid\n", "mcp_ledger_jsonl": json.dumps({"event": "eval", "call_index": 1, "result": rep}) + "\n"}

    opt = OuterHarnessOptimizer(archive, max_repair_attempts=0, proposer_fn=compile_proposer)
    _, trunk_b, rec = run_generation(
        archive, GenerationConfig(domain_id="metamaterials", max_calls=5),
        generation_index=1, verifier=v0, frontier_tasks=[task], outer_optimizer=opt, runner_fn=mock_runner,
    )
    assert rec.branch_outcome == "PROMOTED_ACTIVE" and trunk_b == "sub_g1_metamaterials"
    compiled_tool = archive.inner_harnesses_dir / trunk_b / "tools" / "scan_grid.py"
    slim_md_txt = (archive.inner_harnesses_dir / trunk_b / "skills" / "jaumann_probe" / "SKILL.md").read_text(encoding="utf-8")
    assert run_asset_self_test(compiled_tool).passed is True
    assert len(slim_md_txt) < len(verbose_md) and "tools/scan_grid.py" in slim_md_txt
    assert len(load_inner_harness_instance(archive, trunk_b).collect_active_skills()) == 1
    # P0 #8: Once `tools/scan_grid.py` is compiled on the active branch, AST fingerprint dedup returns [] (no permanent Outer hijack),
    # and rejected `g2_cand` scratch scripts are never harvested!
    assert _collect_uncompiled_clusters(archive, ["base_v0", trunk_b], min_occurrences=3) == []
    for j in range(3):
        rej_sp = archive.root / "work" / "g2_cand" / f"t_rej_{j}" / "scratch" / "rej_fn.py"
        rej_sp.parent.mkdir(parents=True, exist_ok=True)
        rej_sp.write_text("def unpromoted_helper(x, y):\n    z = x * 2.0 + y\n    return {'z': z, 'x': x}\n", encoding="utf-8")
    assert _collect_uncompiled_clusters(archive, ["base_v0", trunk_b], min_occurrences=3) == []


def test_dual_pool_incubation_stepping_stone_refinement_ttl_and_anti_pass_at_n(tmp_path: Path) -> None:
    """Verify non-elitist INCUBATING retention -> Gen 2 ACTIVE Trunk promotion, TTL expiration, 3-slot cap, and anti-pass@n guard."""
    base_m = {"passed": False, "composite_score": 0.4, "min_margin": -0.5, "oob_count": 0, "verifier_digest": "ver:0", "eval_seed": 11, "max_calls": 6}
    assert not check_inner_ratchet(base_m, {**base_m, "passed": True, "composite_score": 0.9, "sample_count": 4}).adopted
    assert not check_inner_ratchet(base_m, {**base_m, "passed": True, "composite_score": 0.9, "eval_seed": 99}).adopted
    assert not check_inner_ratchet(base_m, {**base_m, "passed": True, "composite_score": 0.9, "max_calls": 12}).adopted
    step_m = {**base_m, "passed": False, "min_margin": -0.18}
    assert not check_inner_ratchet(base_m, step_m).adopted
    assert check_incubation_stepping_stone(base_m, step_m, min_margin_gain=0.25).adopted

    archive = MetronArchive(tmp_path / "arch_pool")
    v0 = VerifierSnapshot("V0", 0, None)
    task = _make_mock_task(tmp_path / "tasks", "t_step")
    anchor = _make_mock_task(tmp_path / "tasks", "t_anchor")

    def two_step_proposer(cand_dir: Path, _ro_trace: Path, ctx: Mapping[str, Any]) -> str:
        has_step1 = (Path(ctx["parent_dir"]) / "tools" / "step1_coarse.py").is_file()
        if not has_step1:
            (cand_dir / "tools" / "step1_coarse.py").write_text("def self_test(): return {'passed': True}\n", encoding="utf-8")
            return "Step 1 coarse impedance pre-filter (stepping stone)"
        (cand_dir / "tools" / "step2_fine.py").write_text("def self_test(): return {'passed': True}\n", encoding="utf-8")
        return "Step 2 fine dispersion calibrator refining stepping stone"

    def two_step_runner(*, task_spec: HarborTaskSpec, manifest: Mapping[str, list[str]], **_: Any) -> dict[str, Any]:
        if task_spec.task_id == "t_anchor":
            rep = {"passed": True, "primary_score": 0.85, "min_margin": 0.15}
            return {"task_id": "t_anchor", "passed": True, "calls_used": 1, "best_primary_score": 0.85, "best_min_margin": 0.15, "best_candidate": {"layers": [{"sheet_g": 1.0}]}, "best_report": rep, "oob_count": 0}
        tools = set(manifest.get("tools") or ())
        if "tools/step2_fine.py" in tools and "tools/step1_coarse.py" in tools:
            ok, sc, mg = True, 0.91, 0.18
        elif "tools/step1_coarse.py" in tools:
            ok, sc, mg = False, 0.62, -0.20
        else:
            ok, sc, mg = False, 0.35, -0.65
        rep = {"passed": ok, "primary_score": sc, "min_margin": mg}
        return {"task_id": task_spec.task_id, "passed": ok, "calls_used": 2, "best_primary_score": sc, "best_min_margin": mg, "best_candidate": {"layers": [{"sheet_g": 1.0}]}, "best_report": rep, "oob_count": 0}

    cfg = GenerationConfig(domain_id="metamaterials", max_calls=5, eval_seed=42, min_incubation_margin_gain=0.25, max_incubating=3, ttl_generations=2)
    opt = OuterHarnessOptimizer(archive, proposer_fn=two_step_proposer)
    recs = run_generations(
        archive, cfg, num_generations=2, initial_verifier=v0, outer_optimizer=opt, runner_fn=two_step_runner,
        per_generation_inputs={1: {"frontier_tasks": [task], "anchor_tasks": [anchor]}, 2: {"frontier_tasks": [task], "anchor_tasks": [anchor]}},
    )
    assert recs[0].branch_outcome == "ADMITTED_INCUBATING"
    assert recs[0].active_trunk_branch == "base_v0"
    assert "sub_g1_metamaterials" in recs[0].incubating_branches
    assert recs[0].casebook_verdict == "indeterminate"
    assert recs[1].outer_parent_branch == "sub_g1_metamaterials"
    assert recs[1].branch_outcome == "PROMOTED_ACTIVE"
    assert recs[1].active_trunk_branch == "sub_g2_metamaterials"
    assert recs[1].incubating_branches == ()

    for idx, mg in enumerate((-0.40, -0.30, -0.10, -0.25)):
        bid = f"inc_slot_{idx}"
        derive_subclass_branch(archive, "base_v0", bid, domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
        archive.admit_incubating_branch(bid, generation=3, min_margin=mg, margin_gain=0.30, ttl_generations=2, max_incubating=3, aligned_verifier_digest=v0.digest)
    live_inc = [m["branch_id"] for m in archive.list_incubating_branches(aligned_verifier_digest=v0.digest)]
    assert len(live_inc) == 3 and "inc_slot_0" not in live_inc
    assert archive.expire_incubating_branches(4, default_ttl_generations=2) == ()
    expired = archive.expire_incubating_branches(5, default_ttl_generations=2)
    assert set(expired) == set(live_inc) and archive.list_incubating_branches(aligned_verifier_digest=v0.digest) == []


def test_sim_casebook_blocks_repeated_failures_and_two_timescale_verifier_lock(tmp_path: Path) -> None:
    """Verify SIM Casebook logs & blocks repeated failed edits at 0 Oracle cost, blocks single-task prompt.md rewrites, and locks EvolvingVerifier."""
    archive = MetronArchive(tmp_path / "arch_cb")
    v0 = VerifierSnapshot("V0", 0, None)
    task = _make_mock_task(tmp_path / "tasks", "t_cb")
    eval_calls = {"cand": 0}

    def proposer_with_repeat_and_prompt_noise(cand_dir: Path, _ro_trace: Path, ctx: Mapping[str, Any]) -> str:
        gen_tag = cand_dir.parent.name
        if "sub_g1_" in gen_tag:
            (cand_dir / "tools" / "bad_heuristic.py").write_text("def self_test(): return {'passed': True}\n", encoding="utf-8")
            return "Add naive single-layer quarter-wave heuristic"
        if "sub_g2_" in gen_tag:
            assert "Prior Falsified Attempts (Do Not Repeat)" in ctx["prompt"]
            (cand_dir / "tools" / "bad_heuristic.py").write_text("def self_test(): return {'passed': True}\n", encoding="utf-8")
            return "Add naive single-layer quarter-wave heuristic"
        if "sub_g3_" in gen_tag:
            (cand_dir / "prompt.md").write_text("# Overwritten global prompt\n", encoding="utf-8")
            return "Rewrite global prompt.md for one noisy episode"
        (cand_dir / "tools" / "calibrated_solver.py").write_text("def self_test(): return {'passed': True}\n", encoding="utf-8")
        return "Add calibrated multi-layer impedance solver"

    def cb_runner(*, harness: Any, task_spec: HarborTaskSpec, manifest: Mapping[str, list[str]], **_: Any) -> dict[str, Any]:
        if harness.branch_id != "base_v0":
            eval_calls["cand"] += 1
        ok = "tools/calibrated_solver.py" in (manifest.get("tools") or ())
        sc, mg = (0.90, 0.16) if ok else (0.30, -0.50)
        rep = {"passed": ok, "primary_score": sc, "min_margin": mg, "descriptors": {"n_entries": 3}}
        return {"task_id": task_spec.task_id, "passed": ok, "calls_used": 2, "best_primary_score": sc, "best_min_margin": mg, "best_candidate": {"layers": [{"sheet_g": 1.0}]}, "best_report": rep, "oob_count": 0}

    sleep_calls: list[int] = []
    cfg = GenerationConfig(
        domain_id="metamaterials", max_calls=5, eval_seed=3,
        sleep_governance_fn=lambda g, _a, _lb: (sleep_calls.append(g) or {"pruned": 0, "generation": g}),
    )
    opt = OuterHarnessOptimizer(archive, max_repair_attempts=0, proposer_fn=proposer_with_repeat_and_prompt_noise)
    fb = [HumanFeedback(
        "fb_entries", 4, "metamaterials", "critique", ("c_bad",), human_approved=False,
        rationale="Keep n_entries <= 6",
        extracted_rules=({"tier": "t2", "predicate_id": "max_entries_6", "domain_id": "metamaterials", "field": "n_entries", "op": "<=", "value": 6, "severity": "hard_reject", "description": "n_entries <= 6"},),
    )]
    fb_cands = {"c_bad": CandidateRecord("c_bad", "t_cb", "metamaterials", {"n_entries": 9}, {"s": 0.7}, 0.7, perturbed_feasible=True)}

    recs = run_generations(
        archive, cfg, num_generations=4, initial_verifier=v0, outer_optimizer=opt, runner_fn=cb_runner,
        per_generation_inputs={
            1: {"frontier_tasks": [task]},
            2: {"frontier_tasks": [task]},
            3: {"frontier_tasks": [task]},
            4: {"frontier_tasks": [task], "new_human_feedback": fb, "feedback_candidates": fb_cands},
        },
    )

    assert recs[0].casebook_verdict == "falsified"
    assert recs[1].outer_proposal is not None and recs[1].outer_proposal.blocked_by_casebook is True
    assert recs[1].casebook_verdict == "withdrawn"
    assert recs[2].outer_proposal is not None and not recs[2].outer_proposal.pre_verified
    assert any("single_task_global_prompt_rewrite_forbidden" in e for e in recs[2].outer_proposal.pre_verify.errors)
    assert eval_calls["cand"] == 2
    assert recs[3].branch_outcome == "PROMOTED_ACTIVE" and recs[3].casebook_verdict == "pass"

    assert [r.verifier_after for r in recs[:3]] == ["V0", "V0", "V0"]
    assert len({r.verifier_digest for r in recs[:3]}) == 1
    assert recs[3].verifier_before == "V0" and recs[3].verifier_after == "V1" and recs[3].verifier_adopted is True
    assert all(r.verifier_phase_locked for r in recs)

    assert sleep_calls == [1, 2, 3, 4] and recs[3].sleep_governance_report == {"pruned": 0, "generation": 4}
    cb = Casebook(archive.casebook_path)
    assert cb.check() == [] and len(cb.by_problem("physics_residual_gap")) == 4


def test_p0_live_blackbox_red_line_local_coords_rescale_and_trunk_supersession(tmp_path: Path) -> None:
    """Verify P0 #1-#3, #5-#6, #9, P1 #4d: live blackbox_mcp 0-call red-line gate, local lawcourt coords, 2-arg rescale, candidate warm_start, trunk supersession, and same-task INCUBATING comparison."""
    packs_stage = tmp_path / "packs"
    commons_dir = packs_stage / "metamaterials" / "public"
    solver_dir = packs_stage / "metamaterials" / "solver"
    shutil.copytree(ROOT / "packs" / "metamaterials" / "public", commons_dir)
    lawbook = LawBook(solver_dir, commons_dir)
    seeded = seed_red_lines_from_commons(commons_dir, lawbook)
    assert len(seeded) >= 1 and any("eta_nonmag > 1.0" in str(c.get("predicate")) for c in lawbook.active("red_line"))

    # 1. Real Harbor frontier task (0 leaked coordinate hints in task.toml/metadata) activates `when: k == 0 and eta > eta_cov` via local `lawcourt.py`!
    real_tasks = generate_frontier_harbor_tasks(
        "metamaterials", tmp_path / "real_harbor", n_tasks=1, seed=13, solver_dir=solver_dir, packs_root=packs_stage
    )
    ht = real_tasks[0]
    assert scan_hint_leaks(ht) == []
    assert "eta" not in ht.metadata and "k" not in ht.metadata
    coords = compute_local_task_coordinates(ht, lawbook=lawbook, commons_dir=commons_dir)
    assert coords["k"] == 0 and float(coords["eta"]) > float(coords["eta_cov"])

    archive = MetronArchive(tmp_path / "arch_p0")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    b_coord = derive_subclass_branch(archive, "base_v0", "b_coord_sk", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
    sk_file = b_coord / "skills" / "frontier_jaumann" / "SKILL.md"
    sk_file.parent.mkdir(parents=True, exist_ok=True)
    sk_file.write_text(
        "---\nskill_id: frontier_jaumann\ntitle: Frontier Jaumann\nwhen: k == 0 and eta > eta_cov\n"
        "falsify_if: min_margin < -2.0\nprovenance: [law-0001]\n---\n## Hypothesis\nOptimize two-sheet spacer admittance.\n",
        encoding="utf-8",
    )
    archive.promote_trunk_branch("b_coord_sk", generation=1, score=0.8)

    from pipelines.run_generation import _dry_physics_runner

    def _run_phys(**kw: Any) -> dict[str, Any]:
        return _dry_physics_runner(**kw, guarded_oracle=RedLineGuardedOracle(kw["task_spec"], lawbook, max_calls=4, commons_dir=commons_dir))

    inst_coord = load_inner_harness_instance(archive, "b_coord_sk")
    res_coord = inst_coord.solve(ht, work_dir=tmp_path / "w_coord", max_calls=4, runner_fn=_run_phys, lawbook=lawbook)
    assert res_coord.passed is True
    assert res_coord.metadata.get("active_skill_id") == "frontier_jaumann"

    # Record passing witness, then verify 2-arg `make_rescale_verifier` (`span_rescaled` at 0 Oracle calls) AND `allow_short_circuit=False` preserving `warm_start.json`!
    rec_sub = record_episode_to_substrate("metamaterials", ht, res_coord.best_candidate, res_coord.best_report, solver_dir=solver_dir, packs_root=packs_stage, defer_s_star=True)
    assert rec_sub["witness_added"] is True
    lawbook = LawBook(solver_dir, commons_dir)  # reload on-disk LawBook so the new witness card is visible
    w0 = lawbook.active("witness")[0]
    ws = dict(w0["spec"])
    resc_dir = tmp_path / "harbor_rescaled"
    shutil.copytree(ht.task_dir, resc_dir)
    resc_ht0 = load_harbor_task(resc_dir)
    # Widen the band slightly beyond the witness (`f_hi * 1.02`) so exact `dominates` is False, while the rescaled/re-verified design meets a looser target!
    resc_spec = {
        **ws,
        "f_hi": round(float(ws["f_hi"]) * 1.02, 4),
        "r_db_max": round(float(w0["worst_db"]) + 4.0, 4),
        "d_allowed": round(float(w0["thickness"]) + 1.0, 4),
    }
    resc_task = HarborTaskSpec(**{**resc_ht0.__dict__, "task_id": "hb_span_rescaled", "metadata": {**resc_ht0.metadata, "spec": resc_spec}})
    rescale_fn = make_rescale_verifier("metamaterials", packs_root=packs_stage)
    res_resc = inst_coord.solve(resc_task, work_dir=tmp_path / "w_resc", max_calls=4, runner_fn=_run_phys, lawbook=lawbook, rescale_verify_fn=rescale_fn, allow_short_circuit=True)
    assert res_resc.passed is True and res_resc.calls_used == 0
    assert res_resc.metadata.get("short_circuited") is True and res_resc.metadata.get("via") == "span_rescaled"

    # Phase 5 counterfactual parity (`allow_short_circuit=False`): must NOT short-circuit, yet MUST stage `warm_start.json`!
    res_cf = inst_coord.solve(resc_task, work_dir=tmp_path / "w_cf", max_calls=4, runner_fn=_run_phys, lawbook=lawbook, rescale_verify_fn=rescale_fn, allow_short_circuit=False)
    assert not res_cf.metadata.get("short_circuited")
    assert "warm_start.json" in res_cf.workspace_files and (tmp_path / "w_cf" / "warm_start.json").is_file()

    # 2. Live `BlackboxOracleState` (`blackbox_mcp.py`) reading `.metron_red_lines.json` blocks nonmagnetic Rozanov violation at 0 Oracle calls!
    imp_dir = tmp_path / "harbor_imp"
    shutil.copytree(ht.task_dir, imp_dir)
    imp_ht0 = load_harbor_task(imp_dir)
    imp_spec = {"f_lo": 1.0, "f_hi": 6.0, "r_db_max": -20.0, "d_allowed": 0.5, "incidence_angle_deg": 0.0, "polarization": "TE"}
    imp_task = HarborTaskSpec(**{**imp_ht0.__dict__, "task_id": "hb_rozanov_impossible", "metadata": {**imp_ht0.metadata, "spec": imp_spec}})

    def _live_mcp_runner(*, task_spec: HarborTaskSpec, work_dir: Path, **_: Any) -> dict[str, Any]:
        rl_json = work_dir / ".metron_red_lines.json"
        assert rl_json.is_file(), "Expected BaseInnerHarness to stage .metron_red_lines.json"
        ledger_p = tmp_path / "live_mcp_ledger.jsonl"
        mcp_state = BlackboxOracleState(
            task={"task_id": task_spec.task_id, "subdomain": task_spec.domain_id, "problem_statement": task_spec.instruction_md, "candidate_schema": task_spec.candidate_schema, "verifier_source": extract_harbor_oracle_source(task_spec)},
            ledger_path=ledger_p, max_calls=5, red_lines_path=rl_json,
        )
        out = mcp_state.oracle_evaluate({"layers": [{"sheet_g": 1.0}, {"material": "foam", "d": 0.4}]})
        assert out["blocked_by_red_line"] is True and mcp_state.calls_used == 0 and mcp_state.red_line_blocks == 1
        return {"task_id": task_spec.task_id, "passed": False, "calls_used": mcp_state.calls_used, "best_primary_score": 0.0, "best_min_margin": -1.0, "best_candidate": None, "best_report": out, "mcp_ledger_jsonl": ledger_p.read_text(encoding="utf-8")}

    res_mcp = inst_coord.solve(imp_task, work_dir=tmp_path / "w_mcp", max_calls=5, runner_fn=_live_mcp_runner, lawbook=lawbook)
    assert res_mcp.calls_used == 0 and int(res_mcp.metadata.get("red_line_blocks", 0)) == 1

    # 3. Trunk supersession (P0 #6): promoting a new trunk marks prior ACTIVE branch in same domain_cluster STALE so router never reverts to older easy-task branch!
    derive_subclass_branch(archive, "b_coord_sk", "b_harder_trunk", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
    archive.promote_trunk_branch("b_coord_sk", generation=1, score=0.99)  # high score on easy Gen-1 task
    archive.promote_trunk_branch("b_harder_trunk", generation=2, score=0.74)  # lower score on harder Gen-2 task
    lin = archive.latest_node_states(kind="inner_harness")
    assert lin["b_coord_sk"].status == "STALE" and lin["b_coord_sk"].metadata.get("reason") == "superseded_by_trunk"
    routed = route_inner_harness(archive, ht, active_verifier_digest=v0.digest)
    assert routed.selected_branch_id == "b_harder_trunk"

    # Passing a STALE active_branch_id into `run_generation` resets cleanly + same-task INCUBATING parent comparison (P1 #4d):
    derive_subclass_branch(archive, "base_v0", "inc_task_a", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
    (archive.inner_harnesses_dir / "inc_task_a" / "tools" / "inc_step1.py").write_text("def self_test(): return {'passed': True}\n", encoding="utf-8")
    archive.admit_incubating_branch("inc_task_a", generation=2, min_margin=-0.05, margin_gain=0.30, aligned_verifier_digest=v0.digest)
    archive._set_inner_branch_status("b_harder_trunk", "STALE", extra_meta={"stale_reason": "manual_stale_test"})

    hard_t = _make_mock_task(tmp_path / "hard_t", "t_hard_b")

    def _inc_proposer(cand_dir: Path, _ro: Path, ctx: Mapping[str, Any]) -> str:
        assert (Path(ctx["parent_dir"]) / "tools" / "inc_step1.py").is_file()
        (cand_dir / "tools" / "inc_step2.py").write_text("def self_test(): return {'passed': True}\n", encoding="utf-8")
        return "Refine inc_task_a on harder Task B"

    def _inc_runner(*, manifest: Mapping[str, list[str]], task_spec: HarborTaskSpec, **_: Any) -> dict[str, Any]:
        tls = set(manifest.get("tools") or ())
        mg = -0.25 if "tools/inc_step2.py" in tls else (-0.60 if "tools/inc_step1.py" in tls else -0.85)
        rep = {"passed": False, "primary_score": 0.5 + mg * 0.2, "min_margin": mg}
        return {"task_id": task_spec.task_id, "passed": False, "calls_used": 1, "best_primary_score": rep["primary_score"], "best_min_margin": mg, "best_candidate": {"layers": [{"sheet_g": 1.0}]}, "best_report": rep, "oob_count": 0}

    _, next_b, rec_inc = run_generation(
        archive, GenerationConfig(domain_id="metamaterials", max_calls=4, min_incubation_margin_gain=0.25, enable_sleep=False),
        generation_index=3, verifier=v0, active_branch_id="b_harder_trunk", frontier_tasks=[hard_t],
        outer_optimizer=OuterHarnessOptimizer(archive, proposer_fn=_inc_proposer), runner_fn=_inc_runner,
    )
    assert next_b == "base_v0" and rec_inc.outer_parent_branch == "inc_task_a" and rec_inc.branch_outcome == "ADMITTED_INCUBATING"
    assert rec_inc.incubation_decision is not None and abs(float(rec_inc.incubation_decision.details["margin_gain"]) - 0.35) < 1e-6
