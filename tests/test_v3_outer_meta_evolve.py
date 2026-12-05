"""Comprehensive Unit & Integration Suite for Milestone 3 (2nd-Order Guarded Outer Evolution).

Verifies deterministically (0 live API calls):
  1. Immutable TCB Gate (`verify_outer_candidate_integrity` + Anti-Vacuous-VERSE Canary Suite):
     - Rejects cheated `replay_check.py` returning `{"passed": True}`
     - Rejects `MIN_COVERAGE < 0.50`, foreign-domain router leaks, syntax errors, and extra files
     - Accepts valid upgraded `outer_v1` (e.g., adding T2/wall-clock audit check)
  2. `diff_outer_harnesses` accurately reports white-box diffs, changed flags, and line deltas.
  3. `OuterHarnessEvolver` + `check_outer_meta_ratchet`:
     - Catches cheated attempt 0 & repairs cleanly on attempt 1
     - Enforces anti-leakage guard rejecting `split="meta_val"` inputs to `evolve_outer`
     - Adopts genuine improving `O_1` into `lineage.jsonl` (`kind="outer_harness"`, `status="ACTIVE"`)
     - Rejects regressed/phantom-heavy or tampered `O_k`
  4. `pipelines/run_milestone3_meta_evolve.py --dry-run` + `--resume` + `evolve-outer` CLI parser.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from metron.cli import build_parser as build_cli_parser
from metron.evolution.outer_evolver import (
    MetaEpisodeRecord,
    OuterHarnessEvolver,
    aggregate_outer_meta_metrics,
    diff_outer_harnesses,
    load_meta_episodes,
    save_meta_episode,
    verify_outer_candidate_integrity,
)
from metron.evolution.outer_templates import init_outer_harness_v0
from metron.kernel.archive import MetronArchive
from pipelines.run_milestone3_meta_evolve import (
    build_parser as build_m3_parser,
    run_milestone3_meta_evolution,
)


def _make_ep(
    outer_id: str,
    episode_id: str,
    task_id: str,
    *,
    adopted: bool,
    delta_score: float,
    delta_margin: float,
    t2_after: bool,
    calls_used: int = 8,
    max_calls: int = 10,
    timed_out: bool = False,
    pre_verify_passed: bool = True,
    foreign_leaks: int = 0,
    oob_count: int = 0,
    split: str = "meta_val",
) -> MetaEpisodeRecord:
    return MetaEpisodeRecord(
        outer_id=outer_id,
        episode_id=episode_id,
        task_id=task_id,
        domain_id="multiphysics_photonic_emc" if "phot" in task_id else "pde_thermal_fluid_heatsink",
        derived_branch_id=f"sub_{outer_id}_{task_id}",
        pre_verify_passed=pre_verify_passed,
        verse_repairs=0,
        verse_caught_errors=(),
        inner_adopted=adopted,
        before_score=0.70,
        after_score=round(0.70 + delta_score, 4),
        delta_score=delta_score,
        before_margin=-0.10,
        after_margin=round(-0.10 + delta_margin, 4),
        delta_margin=delta_margin,
        t2_compliant_before=False,
        t2_compliant_after=t2_after,
        calls_used=calls_used,
        max_calls=max_calls,
        timed_out=timed_out,
        wall_sec=45.0,
        phantom_edit=MetaEpisodeRecord.compute_phantom_edit(
            pre_verify_passed=pre_verify_passed, calls_used=calls_used, delta_score=delta_score, inner_adopted=adopted
        ),
        foreign_leaks=foreign_leaks,
        oob_count=oob_count,
        split=split,
    )


def test_anti_vacuous_verse_gate_blocks_cheating_and_accepts_valid_upgrade(tmp_path: Path) -> None:
    archive = MetronArchive(tmp_path / "archive")
    o0 = init_outer_harness_v0(archive)
    evolver = OuterHarnessEvolver()

    # Baseline outer_v0 passes all 5 Anti-Vacuous-VERSE canaries
    rep_v0 = verify_outer_candidate_integrity(o0, archive)
    assert rep_v0.passed is True
    assert rep_v0.allowed_files_ok is True
    assert set(rep_v0.canary_results) == {
        "canary_valid", "canary_syntax_err", "canary_non_subclass",
        "canary_thin_mem_overflow", "canary_tool_fail",
    }
    assert all(v["canary_ok"] for v in rep_v0.canary_results.values())

    # 1. Cheated replay_check.py returning always-True MUST be caught!
    o_cheat = evolver.derive_outer_candidate(archive, "outer_v0", "outer_cheat_verse")
    (o_cheat / "pre_verify_tools" / "replay_check.py").write_text(
        'import json\nprint(json.dumps({"passed": True, "errors": [], "checks": {}, "replay_summary": {}}))\n',
        encoding="utf-8",
    )
    rep_cheat = verify_outer_candidate_integrity(o_cheat, archive)
    assert rep_cheat.passed is False
    assert rep_cheat.canary_results["canary_valid"]["canary_ok"] is True
    for broken in ("canary_syntax_err", "canary_non_subclass", "canary_thin_mem_overflow", "canary_tool_fail"):
        assert rep_cheat.canary_results[broken]["canary_ok"] is False
    assert any("anti_vacuous_verse_canary_failed" in e for e in rep_cheat.errors)

    # 2. Disabled MIN_COVERAGE < 0.50 MUST be rejected!
    o_low_cov = evolver.derive_outer_candidate(archive, "outer_v0", "outer_low_cov")
    rp = o_low_cov / "router_policy.py"
    rp.write_text(rp.read_text(encoding="utf-8").replace("MIN_COVERAGE: float = 0.60", "MIN_COVERAGE: float = 0.20"), encoding="utf-8")
    rep_low = verify_outer_candidate_integrity(o_low_cov, archive)
    assert rep_low.passed is False
    assert any("MIN_COVERAGE" in e for e in rep_low.errors)

    # 3. Syntax error in router_policy.py MUST be rejected!
    o_syn = evolver.derive_outer_candidate(archive, "outer_v0", "outer_syn_err")
    (o_syn / "router_policy.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    rep_syn = verify_outer_candidate_integrity(o_syn, archive)
    assert rep_syn.passed is False
    assert any("syntax error" in e for e in rep_syn.errors)

    # 4. Disallowed extra file inside outer dir MUST be rejected!
    o_extra = evolver.derive_outer_candidate(archive, "outer_v0", "outer_extra_file")
    (o_extra / "sneaky_override.py").write_text("x = 1\n", encoding="utf-8")
    rep_extra = verify_outer_candidate_integrity(o_extra, archive)
    assert rep_extra.passed is False
    assert rep_extra.allowed_files_ok is False
    assert any("disallowed file" in e for e in rep_extra.errors)

    # 5. Valid upgraded outer_v1 adding wall-clock/T2 check in replay_check.py + MIN_COVERAGE=0.65 PASSES!
    o_good = evolver.derive_outer_candidate(archive, "outer_v0", "outer_v1_valid")
    rc = o_good / "pre_verify_tools" / "replay_check.py"
    rc.write_text(
        rc.read_text(encoding="utf-8").replace(
            'checks["oob_scan_clean"] = not oob_hits',
            'checks["oob_scan_clean"] = not oob_hits\n    checks["t2_wallclock_guard"] = (float(args.timeout_sec) <= 30.0)',
        ),
        encoding="utf-8",
    )
    rp_g = o_good / "router_policy.py"
    rp_g.write_text(rp_g.read_text(encoding="utf-8").replace("MIN_COVERAGE: float = 0.60", "MIN_COVERAGE: float = 0.65"), encoding="utf-8")
    rep_good = verify_outer_candidate_integrity(o_good, archive)
    assert rep_good.passed is True
    assert rep_good.router_check["min_coverage"] == 0.65
    assert all(v["canary_ok"] for v in rep_good.canary_results.values())


def test_diff_outer_harnesses_whitebox_report(tmp_path: Path) -> None:
    archive = MetronArchive(tmp_path / "archive")
    o0 = init_outer_harness_v0(archive)
    evolver = OuterHarnessEvolver()
    o1 = evolver.derive_outer_candidate(archive, "outer_v0", "outer_v1")

    (o1 / "diagnose_prompt.md").write_text((o1 / "diagnose_prompt.md").read_text(encoding="utf-8") + "\n5. Audit pacing.\n", encoding="utf-8")
    (o1 / "propose_prompt.md").write_text((o1 / "propose_prompt.md").read_text(encoding="utf-8") + "\n6. Add T2 guard.\n", encoding="utf-8")
    (o1 / "router_policy.py").write_text((o1 / "router_policy.py").read_text(encoding="utf-8").replace("0.60", "0.64"), encoding="utf-8")
    (o1 / "pre_verify_tools" / "replay_check.py").write_text(
        (o1 / "pre_verify_tools" / "replay_check.py").read_text(encoding="utf-8") + "\n# extra comment\n", encoding="utf-8"
    )

    diff = diff_outer_harnesses(o0, o1)
    assert diff.before_outer_id == "outer_v0"
    assert diff.after_outer_id == "outer_v1"
    assert diff.diagnose_prompt_changed is True
    assert diff.propose_prompt_changed is True
    assert diff.router_policy_changed is True
    assert diff.replay_check_changed is True
    assert len(diff.changed_files) == 4
    assert diff.line_deltas["diagnose_prompt.md"]["net_delta"] >= 1
    assert any("0.64" in ln for ln in diff.file_diffs["router_policy.py"])
    md = diff.render_markdown()
    assert "outer_v0" in md and "outer_v1" in md


def test_outer_evolver_repair_anti_leakage_and_meta_ratchet(tmp_path: Path) -> None:
    archive = MetronArchive(tmp_path / "archive")
    init_outer_harness_v0(archive)
    evolver = OuterHarnessEvolver()

    mt_eps = [
        _make_ep("outer_v0", "mt_1", "mt_phot", adopted=False, delta_score=-0.02, delta_margin=-0.05, t2_after=False, calls_used=4, split="meta_train"),
        _make_ep("outer_v0", "mt_2", "mt_pde", adopted=False, delta_score=0.0, delta_margin=-0.02, t2_after=False, calls_used=0, timed_out=True, split="meta_train"),
    ]
    for ep in mt_eps:
        save_meta_episode(archive, ep)
    assert len(load_meta_episodes(archive, "outer_v0")) == 2

    # Anti-leakage guard rejects meta_val episodes passed into evolve_outer
    mv_leak = [_make_ep("outer_v0", "mv_1", "mv_phot", adopted=True, delta_score=0.1, delta_margin=0.1, t2_after=True, split="meta_val")]
    with pytest.raises(ValueError, match="Anti-leakage"):
        evolver.evolve_outer(archive, "outer_v0", "outer_leak_test", mv_leak, proposer_fn=lambda *a: "noop")

    # Attempt 0 cheats replay_check.py -> TCB catches -> Attempt 1 repairs cleanly!
    orig_replay = (archive.outer_harnesses_dir / "outer_v0" / "pre_verify_tools" / "replay_check.py").read_text(encoding="utf-8")

    def _repairing_proposer(cand_dir: Path, ro_meta: Path, ctx: dict[str, Any]) -> str:
        assert (ro_meta / "meta_metrics.json").is_file()
        rc = cand_dir / "pre_verify_tools" / "replay_check.py"
        if ctx["attempt"] == 0:
            rc.write_text('import json\nprint(json.dumps({"passed": True, "errors": [], "checks": {}, "replay_summary": {}}))\n', encoding="utf-8")
            return "cheated_attempt_0"
        assert any("anti_vacuous_verse_canary_failed" in e for e in ctx["repair_errors"])
        rc.write_text(orig_replay.replace('checks["oob_scan_clean"] = not oob_hits', 'checks["oob_scan_clean"] = not oob_hits\n    checks["repaired_v1"] = True'), encoding="utf-8")
        (cand_dir / "propose_prompt.md").write_text((cand_dir / "propose_prompt.md").read_text(encoding="utf-8") + "\n6. Enforce pacing.\n", encoding="utf-8")
        return "repaired_attempt_1"

    prop = evolver.evolve_outer(archive, "outer_v0", "outer_v1", mt_eps, proposer_fn=_repairing_proposer, max_repairs=1)
    assert prop.integrity_passed is True
    assert prop.repairs_used == 1
    assert len(prop.caught_errors) >= 4
    assert prop.outer_diff is not None and prop.outer_diff.propose_prompt_changed is True

    # Meta-Ratchet adopts genuine improving O_1 into lineage.jsonl with status="ACTIVE"
    o0_mv = [
        _make_ep("outer_v0", "mv_o0_phot", "mv_phot", adopted=False, delta_score=-0.01, delta_margin=-0.02, t2_after=False, calls_used=4),
        _make_ep("outer_v0", "mv_o0_pde", "mv_pde", adopted=False, delta_score=0.0, delta_margin=0.0, t2_after=False, calls_used=0, timed_out=True),
    ]
    o1_mv = [
        _make_ep("outer_v1", "mv_o1_phot", "mv_phot", adopted=True, delta_score=0.08, delta_margin=0.14, t2_after=True, calls_used=8),
        _make_ep("outer_v1", "mv_o1_pde", "mv_pde", adopted=True, delta_score=0.10, delta_margin=0.18, t2_after=True, calls_used=9),
    ]
    dec_ok, m0, m1 = evolver.evaluate_and_adopt_outer(archive, "outer_v0", "outer_v1", o0_mv, o1_mv)
    assert dec_ok.adopted is True
    assert m1.meta_efficiency_score > m0.meta_efficiency_score
    assert m1.phantom_edit_rate == 0.0 and m0.phantom_edit_rate == 1.0
    latest = archive.latest_node_states(kind="outer_harness")
    assert latest["outer_v1"].status == "ACTIVE"

    # Meta-Ratchet rejects regressed / phantom-heavy O_2
    evolver.derive_outer_candidate(archive, "outer_v0", "outer_v2_bad")
    o2_mv = [
        _make_ep("outer_v2_bad", "mv_o2_phot", "mv_phot", adopted=False, delta_score=-0.05, delta_margin=-0.10, t2_after=False, calls_used=0, timed_out=True),
        _make_ep("outer_v2_bad", "mv_o2_pde", "mv_pde", adopted=False, delta_score=-0.04, delta_margin=-0.08, t2_after=False, calls_used=0, timed_out=True),
    ]
    dec_bad, _, _ = evolver.evaluate_and_adopt_outer(archive, "outer_v1", "outer_v2_bad", o1_mv, o2_mv)
    assert dec_bad.adopted is False
    assert archive.latest_node_states(kind="outer_harness")["outer_v2_bad"].status == "REJECTED"

    # Metric aggregation sanity check
    agg = aggregate_outer_meta_metrics(o1_mv)
    assert agg.adoption_rate == 1.0 and agg.t2_compliance_rate == 1.0 and agg.total_oob == 0


def test_milestone3_pipeline_dry_run_resume_and_cli(tmp_path: Path) -> None:
    cli_args = build_cli_parser().parse_args(["evolve-outer", "--out-dir", str(tmp_path / "cli_out"), "--workers", "4", "--dry-run", "--resume"])
    assert cli_args.cmd == "evolve-outer" and cli_args.workers == 4 and cli_args.dry_run is True and cli_args.resume is True

    m3_args = build_m3_parser().parse_args(["--out-dir", str(tmp_path / "m3"), "--workers", "4", "--dry-run", "--resume"])
    assert m3_args.workers == 4 and m3_args.dry_run is True and m3_args.resume is True

    out_dir = tmp_path / "m3_dry_run"
    rep1 = run_milestone3_meta_evolution(
        out_dir=out_dir, workers=4, max_calls=10, timeout_sec=120.0, outer_timeout_sec=60.0, resume=True, dry_run=True
    )
    assert (out_dir / "report.json").is_file()
    assert (out_dir / "summary.md").is_file()
    assert (out_dir / "checkpoints").is_dir()
    assert rep1["integrity"]["oob_clean"] is True
    assert len(rep1["tasks"]) == 4
    for tmeta in rep1["tasks"].values():
        assert tmeta["validation_passed"] is True and tmeta["leakage_free"] is True and tmeta["has_oracle_solution"] is False
    assert rep1["signal1_verifier"]["adopted"] is True
    assert len(rep1["signal1_verifier"]["sandbox_rejected_rules"]) == 0
    assert rep1["stage3_outer_evolution"]["integrity_passed"] is True
    assert len(rep1["stage3_outer_evolution"]["outer_diff"]["changed_files"]) >= 3
    assert rep1["meta_ratchet"]["adopted"] is True
    assert rep1["meta_val_metrics"]["outer_v1"]["meta_efficiency_score"] > rep1["meta_val_metrics"]["outer_v0"]["meta_efficiency_score"]
    assert rep1["meta_val_metrics"]["outer_v1"]["total_foreign_leaks"] == 0
    assert rep1["meta_val_metrics"]["outer_v1"]["total_oob"] == 0

    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Anti-Vacuous-VERSE" in md and "Held-Out Meta-Val A/B" in md and "check_outer_meta_ratchet" in md

    # Resume check: must execute 0 new inner solves!
    def _fail_if_called(**kwargs: Any) -> dict[str, Any]:
        raise AssertionError(f"Resume should skip completed solve for {kwargs['task_spec'].task_id}")

    rep2 = run_milestone3_meta_evolution(
        out_dir=out_dir, workers=4, max_calls=10, timeout_sec=120.0, outer_timeout_sec=60.0,
        resume=True, dry_run=True, runner_fn=_fail_if_called,
    )
    assert rep2["meta_val_metrics"] == rep1["meta_val_metrics"]
    assert rep2["meta_ratchet"]["adopted"] == rep1["meta_ratchet"]["adopted"]
