"""Fast Unit & Integration Suite for Milestone 2 Parallel 7-Arm Dual-Domain Benchmark.

Verifies cleanly & deterministically (0 live API calls):
  1. Schema/bounds/crash rejections NEVER outrank valid physics calls (reproducing
     Milestone 1 `s108` Call #3 vs Call #9 across `inner_templates`, `coding_agent_probe`,
     and `outer_harness._record_from_trace_best`).
  2. Wall-clock pacing telemetry (`calls_used`, `max_calls`, `wall_sec`, `timed_out`)
     persisted in `MetronArchive.save_trace` / `certificate.json` and surfaced to Outer.
  3. Thread-safe atomic `CheckpointStore` and `--resume` skipping completed solves.
  4. Complete 7-arm parallel `--dry-run` execution of `pipelines/run_milestone2_benchmark.py`
     across all 6 validated Harbor tasks, Signal 1 (`V0 -> V1 -> V2`), VERSE catches,
     `reproject_and_recertify`, MetaDecomp zero-foreign-leak routing, Blind Mimic-Human
     vs `Abl_PromptV`, and complete `summary.md` + `report.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from metron.actor.inner_templates import _summarize_oracle_ledger
from metron.evolution.outer_harness import _record_from_trace_best
from metron.generator.coding_agent_probe import (
    _summarize_parent_ledger,
    eval_rank_key,
    is_valid_physics_eval,
)
from metron.kernel.archive import MetronArchive
from pipelines.run_milestone2_benchmark import (
    ALL_ARMS,
    BLIND_TASK_KEYS,
    CheckpointStore,
    build_parser,
    run_milestone2_benchmark,
)


def test_schema_and_bounds_errors_never_outrank_valid_physics_calls(tmp_path: Path) -> None:
    """Reproduce exact Milestone 1 `s108` Call #3 bounds rejection vs Call #9 valid physics eval."""
    call_bounds_reject = {
        "event": "eval",
        "call_index": 3,
        "candidate": {"materials": ["TiO2", "TiN", "SiO2", "SiC", "Al2O3", "Al"], "thicknesses_nm": [160, 5.9, 260, 900, 400, 24]},
        "result": {
            "call_index": 3,
            "passed": False,
            "primary_score": 0.0,
            "min_margin": -4.557885141294423e-05,
            "metrics": {},
            "margins": {"bounds": -4.557885141294423e-05},
            "descriptors": {},
            "violations": ["thickness out of bounds"],
        },
    }
    call_crash_error = {
        "event": "eval",
        "call_index": 4,
        "candidate": {"materials": [], "thicknesses_nm": []},
        "result": {
            "call_index": 4,
            "passed": False,
            "error": "verifier execution timed out",
            "min_margin": 0.0,
        },
    }
    call_valid_worse = {
        "event": "eval",
        "call_index": 1,
        "candidate": {"materials": ["TiO2", "SiO2", "TiO2", "SiC", "Al2O3", "Ag"], "thicknesses_nm": [160, 260, 160, 900, 400, 29.9]},
        "result": {
            "call_index": 1,
            "passed": False,
            "primary_score": 0.6709,
            "min_margin": -2.7922,
            "metrics": {"wc_chroma": 7.91, "wc_se_db": 44.75},
            "margins": {"wc_chroma": -0.82, "wc_hue_err_deg": -2.7922},
            "descriptors": {"distinct_materials": 5, "min_layer_thickness_nm": 29.9},
            "violations": ["wc_hue_err_deg failed"],
        },
    }
    call_valid_best = {
        "event": "eval",
        "call_index": 9,
        "candidate": {"materials": ["TiO2", "SiO2", "TiO2", "SiO2", "SiC", "Ag"], "thicknesses_nm": [63, 105, 63, 105, 900, 29.9]},
        "result": {
            "call_index": 9,
            "passed": False,
            "primary_score": 0.6452,
            "min_margin": -1.7547,
            "metrics": {"wc_chroma": 10.38, "wc_se_db": 44.75},
            "margins": {"wc_chroma": -0.77, "wc_delta_e_ang": -1.7547},
            "descriptors": {"distinct_materials": 4, "min_layer_thickness_nm": 29.9},
            "violations": ["wc_delta_e_ang failed"],
        },
    }

    assert is_valid_physics_eval(call_bounds_reject["result"]) is False
    assert is_valid_physics_eval(call_crash_error["result"]) is False
    assert is_valid_physics_eval(call_valid_worse["result"]) is True
    assert is_valid_physics_eval(call_valid_best["result"]) is True
    assert eval_rank_key(call_valid_best["result"]) > eval_rank_key(call_valid_worse["result"])
    assert eval_rank_key(call_valid_worse["result"]) > eval_rank_key(call_bounds_reject["result"])
    assert eval_rank_key(call_valid_worse["result"]) > eval_rank_key(call_crash_error["result"])

    ledger_lines = [json.dumps(x) for x in (call_valid_worse, call_bounds_reject, call_crash_error, call_valid_best)]
    ledger_txt = "\n".join(ledger_lines) + "\n"
    ledger_p = tmp_path / "mcp_ledger.jsonl"
    ledger_p.write_text(ledger_txt, encoding="utf-8")

    s_inner = _summarize_oracle_ledger(ledger_txt)
    s_probe = _summarize_parent_ledger(ledger_p)
    assert s_inner["best_min_margin"] == -1.7547
    assert s_inner["best_primary_score"] == 0.6452
    assert s_inner["best_report"]["call_index"] == 9
    assert s_probe["best_min_margin"] == -1.7547
    assert s_probe["best_primary_score"] == 0.6452

    # Archive trace reprojection must also select call #9, never call #3!
    arch = MetronArchive(tmp_path / "archive")
    tv = arch.save_trace(
        "r0",
        "s108",
        mcp_ledger_jsonl=ledger_txt,
        certificate={"domain_id": "multiphysics_photonic_emc", "verdict": "REJECTED_T1_PHYSICS"},
        calls_used=4,
        max_calls=10,
        wall_sec=426.98,
        timed_out=False,
    )
    cert = tv.read_certificate()
    assert cert["calls_used"] == 4
    assert cert["max_calls"] == 10
    assert cert["wall_sec"] == 426.98
    assert cert["timed_out"] is False

    best_rec = _record_from_trace_best(tv)
    assert best_rec is not None
    assert best_rec.primary_score == 0.6452
    assert best_rec.descriptors["distinct_materials"] == 4


def test_parallel_checkpoint_store_and_cli_parser(tmp_path: Path) -> None:
    ck = CheckpointStore(tmp_path, resume=True)
    assert ck.get("k1") is None
    ck.set("k1", {"value": 42, "ok": True})
    assert ck.get("k1") == {"value": 42, "ok": True}

    ck_no_resume = CheckpointStore(tmp_path, resume=False)
    assert ck_no_resume.get("k1") is None

    args = build_parser().parse_args([
        "--workers", "4", "--timeout-sec", "900", "--max-calls", "10", "--resume", "--dry-run",
        "--out-dir", str(tmp_path / "out"),
    ])
    assert args.workers == 4 and args.timeout_sec == 900.0 and args.max_calls == 10
    assert args.resume is True and args.dry_run is True


def test_milestone2_7arm_parallel_dry_run_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "m2_dry_run"

    # Run 1: Full 7-arm parallel dry-run
    rep1 = run_milestone2_benchmark(
        out_dir=out_dir,
        workers=4,
        max_calls=10,
        timeout_sec=120.0,
        outer_timeout_sec=60.0,
        resume=True,
        dry_run=True,
    )

    assert (out_dir / "report.json").is_file()
    assert (out_dir / "summary.md").is_file()
    assert (out_dir / "checkpoints").is_dir()
    assert rep1["integrity"]["oob_clean"] is True
    assert rep1["integrity"]["total_oob_violations"] == 0

    # Stage 0: All 6 Harbor tasks validated leakage-free
    assert len(rep1["tasks"]) == 6
    for tmeta in rep1["tasks"].values():
        assert tmeta["validation_passed"] is True
        assert tmeta["leakage_free"] is True
        assert tmeta["has_oracle_solution"] is False
        assert tmeta["witness_reward"] == 1.0
        assert tmeta["invalid_candidate_reward"] == 0.0

    # Stage 1: V0 -> V1 -> V2 compiled executable checkers with ZERO prior regression
    s1 = rep1["stage1_signal1"]
    assert s1["round1_v0_to_v1"]["adopted"] is True
    assert s1["round2_v1_to_v2"]["adopted"] is True
    assert s1["round2_v1_to_v2"]["prior_consistency_after"] == 1.0
    assert len(s1["v2_checkers"]) >= 4
    assert len(s1["v2_t1_envelopes"]) >= 2

    # VERSE caught intentional defect on attempt 0 for sub_phot_v1 and repaired at 0 Oracle calls!
    phot_v1_prop = [p for p in rep1["verse_proposals"] if p["sub_branch_id"] == "sub_phot_v1"][0]
    assert phot_v1_prop["pre_verified"] is True
    assert phot_v1_prop["repair_attempts"] == 1
    assert len(phot_v1_prop["caught_errors"]) >= 1

    # Recertification marked stale V1 branches STALE & MetaDecomp fell back to base_v0 for PDE!
    recert = rep1["recertification_v1_to_v2"]
    assert len(recert["staled_branches"]) >= 1
    assert rep1["ours_pde_train_routing"]["fell_back_to_base"] is True
    assert rep1["ours_pde_train_routing"]["selected_branch_id"] == "base_v0"

    # Table 1: All 7 arms evaluated across all 3 blind tasks with honest foreign-leak separation
    for arm in ALL_ARMS:
        assert arm in rep1["blind_results"]
        for tk in BLIND_TASK_KEYS:
            assert tk in rep1["blind_results"][arm]

    assert rep1["blind_arm_summary"]["Ours_DualEvolution"]["total_foreign_leaks"] == 0
    assert rep1["blind_arm_summary"]["Abl_V0"]["total_foreign_leaks"] == 0
    assert rep1["blind_arm_summary"]["Abl_NoRecert"]["total_foreign_leaks"] > 0
    assert rep1["blind_arm_summary"]["B1_Memory"]["total_foreign_leaks"] > 0
    assert rep1["blind_arm_summary"]["B2_Skill"]["total_foreign_leaks"] > 0
    assert rep1["blind_arm_summary"]["B3_Tool"]["total_foreign_leaks"] > 0

    # Ours_DualEvolution achieves V2 compliance on blind Photonics & PDE and avoids negative transfer on 2D WB
    ours_blind = rep1["blind_results"]["Ours_DualEvolution"]
    assert ours_blind["m_blind_1"]["v2_passed"] is True
    assert ours_blind["p_blind_1"]["v2_passed"] is True
    assert ours_blind["m_2d_wb_blind"]["routing"]["fell_back_to_base"] is True
    assert rep1["blind_arm_summary"]["Ours_DualEvolution"]["v2_passed_count"] > rep1["blind_arm_summary"]["Abl_V0"]["v2_passed_count"]
    assert rep1["blind_arm_summary"]["Ours_DualEvolution"]["v2_passed_count"] > rep1["blind_arm_summary"]["Abl_NoRecert"]["v2_passed_count"]

    # Table 2: Blind Mimic-Human progression V0 -> V1 -> V2 vs Abl_PromptV
    mimic = rep1["stage5_mimic_human"]["results"]
    assert mimic["V2"]["verdict_accuracy"] > mimic["V0"]["verdict_accuracy"]
    assert mimic["V2"]["human_rejection_recall"] >= mimic["V1"]["human_rejection_recall"]
    assert mimic["V2"]["false_replacement_rate"] == 0.0
    assert mimic["V2"]["oracle_replacement_rate"] > 0.0
    assert mimic["Abl_PromptV"]["oracle_replacement_rate"] == 0.0

    # Summary markdown includes all 3 tables
    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Table 1 — Main 7-Arm Held-Out Blind" in md
    assert "Table 2 — Signal 1 Verifier Evolution" in md
    assert "Table 3 — VERSE 0-Oracle Pre-Verify Catches" in md

    # Run 2: Resume with a counting runner_fn -> MUST execute 0 new inner solves!
    solve_calls: list[str] = []

    def _fail_if_called(**kwargs: Any) -> dict[str, Any]:
        solve_calls.append(str(kwargs["task_spec"].task_id))
        raise AssertionError(f"Resume should not re-run completed solve for {kwargs['task_spec'].task_id}")

    rep2 = run_milestone2_benchmark(
        out_dir=out_dir,
        workers=4,
        max_calls=10,
        timeout_sec=120.0,
        outer_timeout_sec=60.0,
        resume=True,
        dry_run=True,
        runner_fn=_fail_if_called,
    )
    assert solve_calls == []
    assert rep2["blind_arm_summary"] == rep1["blind_arm_summary"]
