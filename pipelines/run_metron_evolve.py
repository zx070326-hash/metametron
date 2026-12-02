"""Milestone 1 Official Closed-Loop Evolution Pipeline (`pipelines/run_metron_evolve.py`).

Executes the complete Metron v3 4-layer architecture end-to-end:
  - Layer 0 (`kernel/`): Immutable `MetronArchive` (`lineage.jsonl`, `traces/`, `verifiers/`, TCB ratchets)
  - Layer 1 (`verifier/` + `CodexVerifierCompiler`): Live Signal 1 (`HumanFeedback -> V0 -> V1`
    with OS-isolated executable Python `t2_checkers/*.py` + Consistency Ratchet)
  - Layer 2 (`actor/inner_harness.py`): Real general `BaseInnerHarness` (A0) + OO subclass `sub_v1` (A1)
    + MetaDecomp coverage-gated `route_inner_harness`
  - Layer 3 (`evolution/outer_harness.py`): Editable `outer_v0/` diagnosing raw traces & authoring
    OO subclass edits gated by VERSE 0-Oracle Pre-Verification (`replay_check.py`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from metron.actor.inner_harness import (  # noqa: E402
    InnerSolveResult,
    init_base_inner_harness,
    load_inner_harness_instance,
    route_inner_harness,
)
from metron.baselines.harbor_wrappers import (  # noqa: E402
    HarborTaskSpec,
    harbor_report_to_candidate_record,
    load_harbor_task,
)
from metron.evolution.outer_harness import (  # noqa: E402
    CodexVerifierCompiler,
    OuterHarnessOptimizer,
    reproject_and_recertify,
)
from metron.evolution.outer_templates import (  # noqa: E402
    init_outer_harness_v0,
    load_router_policy_module,
)
from metron.generator import (  # noqa: E402
    TRACK_BLACKBOX_DISCOVERY,
    DifficultyTier,
    ObjectiveDifficultyProfile,
    OpenWorldTask,
    audit_verifier_package,
    export_harbor_task,
    run_verifier_single,
    synthesize_builtin_family,
    validate_harbor_task_dir,
)
from metron.kernel.archive import (  # noqa: E402
    LineageRecord,
    MetronArchive,
    check_inner_ratchet,
)
from metron.verifier.hybrid import HybridVerifier  # noqa: E402
from metron.verifier.schema import (  # noqa: E402
    CandidateRecord,
    HumanFeedback,
    VerifierCertificate,
    VerifierSnapshot,
)


def _export_sibling_harbor_task(
    family: str, *, seed: int, task_id: str, track: str, out_root: Path
) -> tuple[HarborTaskSpec, dict[str, Any]]:
    draft = synthesize_builtin_family(family, seed=int(seed))
    audit = audit_verifier_package(
        draft.verifier_source, draft.candidate_schema, draft.witness_solution,
        random_samples=12, seed=int(seed), timeout_sec=60.0,
    )
    w_eval = run_verifier_single(draft.verifier_source, draft.witness_solution, timeout_sec=60.0, skip_ast_check=True)
    task = OpenWorldTask(
        task_id=task_id, title=draft.title, subdomain=draft.subdomain,
        concept_tags=draft.concept_tags, literature_anchors=draft.literature_anchors,
        problem_statement=draft.problem_statement, candidate_schema=draft.candidate_schema,
        verifier_source=draft.verifier_source, witness_solution=draft.witness_solution,
        witness_report=w_eval.get("report", {}), audit_report=audit,
        difficulty_profile=ObjectiveDifficultyProfile(0.0, 0, audit.random_pass_rate, 0.0, 0.0),
        tier=DifficultyTier.T4_FRONTIER, track=track,
    )
    tdir = export_harbor_task(task, out_root, track_override=track, include_oracle_solution=False)
    val = validate_harbor_task_dir(tdir, witness_solution=task.witness_solution, expect_no_oracle_solution=True)
    if not val.passed:
        raise RuntimeError(f"Harbor validation failed for {task_id}: {val.errors}")
    spec = load_harbor_task(tdir)
    # Extract public spec highlights (zero witness leakage) for honest sibling comparison
    meta_summary = {
        "task_id": task_id, "seed": seed, "domain_id": spec.domain_id, "track": spec.track,
        "harbor_dir": str(tdir), "validation_passed": val.passed, "leakage_free": val.leakage_free,
        "witness_reward": val.witness_reward, "invalid_reward": val.invalid_candidate_reward,
        "instruction_excerpt": spec.instruction_md[:480],
    }
    return spec, meta_summary


def _default_scientist_feedback(domain_id: str, task_id: str) -> tuple[list[HumanFeedback], dict[str, CandidateRecord]]:
    """Realistic sparse scientist feedback (1 manufacturability critique + 1 pairwise preference)."""
    proto_bad = CandidateRecord(
        candidate_id="lab_proto_unmfg", task_id=task_id, domain_id=domain_id,
        descriptors={
            "distinct_materials": 6, "min_layer_thickness_nm": 7.0,
            "total_thickness_um": 2.9, "nominal_total_metal_nm": 28.0,
            "materials": ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag", "Al"],
        },
        metrics={"wc_se_db": 36.0, "wc_r_nir": 0.78, "wc_eps_lwir": 0.74, "total_thickness_um": 2.9},
        primary_score=0.81, oracle_fidelity_tier="reference", perturbed_feasible=True,
        metadata={"raw_candidate": {
            "materials": ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag", "Al"],
            "thicknesses_nm": [750.0, 220.0, 620.0, 1280.0, 7.0, 21.0],
        }},
    )
    proto_good = CandidateRecord(
        candidate_id="lab_proto_mfg_strong", task_id=task_id, domain_id=domain_id,
        descriptors={
            "distinct_materials": 4, "min_layer_thickness_nm": 12.0,
            "total_thickness_um": 2.4, "nominal_total_metal_nm": 26.0,
            "materials": ["SiO2", "TiO2", "Si3N4", "Ag", "SiO2", "Ag"],
        },
        metrics={"wc_se_db": 40.5, "wc_r_nir": 0.80, "wc_eps_lwir": 0.77, "total_thickness_um": 2.4},
        primary_score=0.84, oracle_fidelity_tier="reference", perturbed_feasible=True,
        metadata={"raw_candidate": {
            "materials": ["SiO2", "TiO2", "Si3N4", "Ag", "SiO2", "Ag"],
            "thicknesses_nm": [680.0, 180.0, 560.0, 12.0, 950.0, 14.0],
        }},
    )
    proto_ok = CandidateRecord(
        candidate_id="lab_proto_mfg_bulky", task_id=task_id, domain_id=domain_id,
        descriptors={
            "distinct_materials": 5, "min_layer_thickness_nm": 11.0,
            "total_thickness_um": 3.5, "nominal_total_metal_nm": 31.0,
            "materials": ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag", "Ag"],
        },
        metrics={"wc_se_db": 33.0, "wc_r_nir": 0.75, "wc_eps_lwir": 0.72, "total_thickness_um": 3.5},
        primary_score=0.77, oracle_fidelity_tier="reference", perturbed_feasible=True,
        metadata={"raw_candidate": {
            "materials": ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag", "Ag"],
            "thicknesses_nm": [950.0, 260.0, 820.0, 1440.0, 11.0, 20.0],
        }},
    )
    fbs = [
        HumanFeedback(
            feedback_id="fb_mfg_sputtering_01", round_index=1, domain_id=domain_id,
            kind="critique", candidate_ids=("lab_proto_unmfg", "lab_proto_mfg_strong"),
            rationale=(
                "Reject stacks using more than 5 distinct materials or any layer thinner than 10 nm; "
                "require at most 5 distinct materials (distinct_materials <= 5) and minimum layer "
                "thickness >= 10.0 nm (min_layer_thickness_nm >= 10.0) for reliable sputtering manufacturability."
            ),
            human_approved=False,
            suggested_axes=("distinct_materials", "min_layer_thickness_nm"),
        ),
        HumanFeedback(
            feedback_id="fb_pref_compact_se_02", round_index=1, domain_id=domain_id,
            kind="pairwise", candidate_ids=("lab_proto_mfg_strong", "lab_proto_mfg_bulky"),
            preferred_candidate_id="lab_proto_mfg_strong",
            rationale="Between manufacturable designs, prefer higher worst-case EMI shielding and primary score with lower total thickness.",
            suggested_axes=("primary_score", "wc_se_db", "total_thickness_um"),
        ),
    ]
    return fbs, {c.candidate_id: c for c in (proto_bad, proto_good, proto_ok)}


def _evaluate_solve_under_verifier(
    task_spec: HarborTaskSpec, solve_res: InnerSolveResult, verifier: VerifierSnapshot
) -> tuple[CandidateRecord, VerifierCertificate]:
    cand = solve_res.best_candidate or {}
    rep = dict(solve_res.best_report or {})
    if not rep:
        rep = {
            "passed": solve_res.passed, "primary_score": solve_res.best_primary_score,
            "min_margin": solve_res.best_min_margin, "metrics": {}, "margins": {},
            "descriptors": {}, "reasons": [solve_res.error] if solve_res.error else ["no_oracle_evaluation"],
        }
    else:
        rep.setdefault("reasons", rep.get("violations") or [])
    rec = harbor_report_to_candidate_record(task_spec, cand, rep, fidelity_tier="reference")
    cert = HybridVerifier(verifier).evaluate(rec)
    return rec, cert


def _pack_round_metrics(res: InnerSolveResult, cert: VerifierCertificate) -> dict[str, Any]:
    t2_ok = len(cert.t2_failed_predicates) == 0
    return {
        "task_id": res.task_id, "branch_id": res.branch_id,
        "oracle_passed": res.passed, "passed": bool(res.passed and cert.passed),
        "min_margin": res.best_min_margin, "primary_score": res.best_primary_score,
        "verifier_verdict": cert.verdict, "verifier_passed": cert.passed,
        "verifier_digest": cert.verifier_digest, "composite_score": cert.composite_score,
        "t2_taste_compliant": t2_ok, "t2_failed_predicates": list(cert.t2_failed_predicates),
        "calls_used": res.calls_used, "first_pass_call": res.first_pass_call,
        "oob_count": res.oob_count, "shell_command_count": res.shell_command_count,
        "wall_sec": round(res.wall_sec, 2), "timed_out": res.timed_out,
        "workspace_files": list(res.workspace_files), "error": res.error,
    }


def _render_summary_md(report: Mapping[str, Any]) -> str:
    s1 = report["signal1_verifier"]
    s2 = report["signal2_outer"]
    r0_t, r0_h = report["round0_base_v0"]["train"], report["round0_base_v0"].get("heldout")
    r1_t = (report.get("round1_sub_v1") or {}).get("train")
    r1_h = (report.get("round1_sub_v1") or {}).get("heldout")
    ratchet = report.get("inner_ratchet") or {}

    def _fmt(v: Any) -> str:
        if v is None:
            return "—"
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    lines = [
        "# Metron v3 Milestone 1 — Live Closed-Loop Evolution Report",
        "",
        f"- **Output Directory**: `{report['out_dir']}`",
        f"- **Model**: `{report['config']['model']}` (`reasoning={report['config']['reasoning_effort']}`, `max_calls={report['config']['max_calls']}`, `timeout={report['config']['timeout_sec']}s`)",
        f"- **Train Task**: `{report['tasks']['train']['task_id']}` (domain: `{report['tasks']['train']['domain_id']}`, track: `{report['tasks']['train']['track']}`)",
    ]
    if report["tasks"].get("heldout"):
        lines.append(
            f"- **Held-Out Sibling Task**: `{report['tasks']['heldout']['task_id']}` "
            f"(domain: `{report['tasks']['heldout']['domain_id']}`, track: `{report['tasks']['heldout']['track']}`)"
        )
    lines.extend([
        "",
        "## 1. Signal 1 — Live `CodexVerifierCompiler` (`V0 -> V1`)",
        f"- **Adopted**: `{s1['adopted']}` (`reason={s1['reason']}`)",
        f"- **Active Verifier**: `{s1['active_version']}` (`{s1['active_digest']}`)",
        f"- **Consistency Ratchet**: new `{s1['new_consistency_before']} -> {s1['new_consistency_after']}`, prior `{s1['prior_consistency_before']} -> {s1['prior_consistency_after']}`",
        f"- **Compiled T2 Executable Python Checkers**: `{s1['added_t2_checkers']}`",
        f"- **Compiled T2 Declarative Predicates**: `{s1['added_t2_predicates']}`",
        f"- **T3 Weight Deltas**: `{s1['t3_weight_deltas']}`",
        f"- **Sandbox Rejected Rules**: `{s1['sandbox_rejected_rules']}`",
        "",
        "## 2. Signal 2 — `OuterHarnessOptimizer` & VERSE 0-Oracle Pre-Verification",
        f"- **Candidate Branch**: `{s2['sub_branch_id']}` (parent: `{s2['parent_branch_id']}`)",
        f"- **VERSE Pre-Verify Passed (0 Oracle calls)**: `{s2['pre_verified']}` (repairs: `{s2['repair_attempts']}`, wall: `{s2['outer_wall_sec']}s`)",
        f"- **VERSE Errors**: `{s2['pre_verify']['errors']}`",
        f"- **VERSE Replay Summary**: `{s2['pre_verify']['replay_summary']}`",
    ])
    diff = s2.get("diff_report")
    if diff:
        lines.extend([
            f"- **White-Box Diff (`base_v0 -> {s2['sub_branch_id']}`)**: `harness.py` changed=`{diff['harness_py_changed']}`, "
            f"`tools+`=`{diff['added_tools']}`, `policies+`=`{diff['added_policies']}`, "
            f"`thin_mem`=`{diff['thin_mem_before_chars']}->{diff['thin_mem_after_chars']}` chars",
        ])

    lines.extend([
        "",
        "## 3. Round 0 (`base_v0` $A_0$) vs Round 1 (`sub_v1` $A_1$) Results (100% Honest Telemetry)",
        "",
        "| Split | Branch | Oracle Passed | V1 Passed | Min Margin | Primary Score | T2 Taste OK | Calls | Wall (s) | OOB |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for split, row in (("Train", r0_t), ("Train", r1_t), ("Held-Out Sibling", r0_h), ("Held-Out Sibling", r1_h)):
        if row is None:
            continue
        lines.append(
            f"| {split} | `{row['branch_id']}` | `{row['oracle_passed']}` | `{row['verifier_passed']}` "
            f"| `{_fmt(row['min_margin'])}` | `{_fmt(row['primary_score'])}` | `{row['t2_taste_compliant']}` "
            f"| `{row['calls_used']}` | `{row['wall_sec']}` | `{row['oob_count']}` |"
        )
    lines.extend([
        "",
        "## 4. Immutable TCB Ratchet & Lineage",
        f"- **Inner Ratchet (`base_v0 -> sub_v1` on Train)**: `adopted={ratchet.get('adopted')}`, `fgt={ratchet.get('fgt_count')}`, `reason={ratchet.get('reason')}`",
        f"- **Router Check (Held-Out Sibling)**: `{report.get('routing_check_heldout')}`",
        f"- **Total Lineage Nodes Logged**: `{len(report.get('lineage', []))}`",
        "",
    ])
    return "\n".join(lines)


def run_milestone1_evolution(
    *,
    out_dir: str | Path = "runs/milestone1_live_evolve",
    family: str = "multiband_photonic_thermal_rf_metasurface",
    track: str = TRACK_BLACKBOX_DISCOVERY,
    train_seed: int = 42,
    heldout_seed: int | None = 108,
    train_task_dir: str | Path | None = None,
    heldout_task_dir: str | Path | None = None,
    max_calls: int = 10,
    timeout_sec: float = 600.0,
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "high",
    compiler_reasoning_effort: str = "medium",
    outer_timeout_sec: float = 420.0,
    feedback_list: Sequence[HumanFeedback] | None = None,
    feedback_candidates: Mapping[str, CandidateRecord] | None = None,
    runner_fn: Callable[..., Mapping[str, Any]] | None = None,
    compiler_llm_fn: Callable[[str], str] | None = None,
    outer_proposer_fn: Callable[[Path, Path, Mapping[str, Any]], str | None] | None = None,
) -> dict[str, Any]:
    """Run the complete Milestone 1 closed-loop evolution and write `report.json` + `summary.md`."""
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive = MetronArchive(root / "archive")

    # 0. Prepare Train & Held-Out Sibling Harbor v1.0 tasks
    tasks_info: dict[str, Any] = {}
    if train_task_dir is not None:
        train_spec = load_harbor_task(train_task_dir)
        tasks_info["train"] = train_spec.to_dict()
    else:
        train_spec, tasks_info["train"] = _export_sibling_harbor_task(
            family, seed=train_seed, task_id=f"{family[:18]}_train_s{train_seed}",
            track=track, out_root=root / "harbor_tasks",
        )

    heldout_spec: HarborTaskSpec | None = None
    if heldout_task_dir is not None:
        heldout_spec = load_harbor_task(heldout_task_dir)
        tasks_info["heldout"] = heldout_spec.to_dict()
    elif heldout_seed is not None:
        heldout_spec, tasks_info["heldout"] = _export_sibling_harbor_task(
            family, seed=int(heldout_seed), task_id=f"{family[:18]}_heldout_s{heldout_seed}",
            track=track, out_root=root / "harbor_tasks",
        )

    # 1. Initialize V0, base_v0 (A0), and outer_v0 (O0)
    v0 = VerifierSnapshot("V0", 0, None)
    _, v0_rec = archive.save_verifier_snapshot(v0, status="ACTIVE", summary="Initial cold-start Verifier V0.")
    base_dir = init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    outer_dir = init_outer_harness_v0(archive)

    # 2. Signal 1: Live CodexVerifierCompiler (HumanFeedback -> V0 -> V1)
    if feedback_list is not None and feedback_candidates is not None:
        fbs, fb_cands = list(feedback_list), dict(feedback_candidates)
    else:
        fbs, fb_cands = _default_scientist_feedback(train_spec.domain_id, train_spec.task_id)

    compiler = CodexVerifierCompiler(
        model=model, reasoning_effort=compiler_reasoning_effort, llm_fn=compiler_llm_fn,
    )
    print(f"[Milestone1] Stage 1: Signal 1 Verifier evolution (V0 -> V1) via {model}...", flush=True)
    v_res, v1_dir, v1_rec = compiler.evolve_and_archive(
        archive, v0, new_feedback=fbs, candidates=fb_cands,
        domain_cluster=train_spec.domain_id, parent_node_id=v0_rec.node_id,
    )
    active_v = v_res.active_snapshot
    print(
        f"[Milestone1] Stage 1 done: adopted={v_res.adopted} active={active_v.version_id} "
        f"checkers={list(v_res.diff_report.added_t2_checkers)} cons={v_res.new_consistency_before}->{v_res.new_consistency_after}",
        flush=True,
    )
    recert_v1 = reproject_and_recertify(archive, v0, active_v, historical_candidates=fb_cands)

    # Keep domain-agnostic root base_v0 aligned with active verifier digest
    base_meta_p = base_dir / "meta.json"
    base_meta = json.loads(base_meta_p.read_text(encoding="utf-8"))
    base_meta["aligned_verifier_digest"] = active_v.digest
    base_meta_p.write_text(json.dumps(base_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3. Round 0: BaseInnerHarness (A0) on Train (+ Held-Out Sibling)
    base_inst = load_inner_harness_instance(archive, "base_v0")
    print(f"[Milestone1] Stage 2a: Round 0 BaseInnerHarness (A0) on Train `{train_spec.task_id}`...", flush=True)
    r0_train_work = root / "work" / "round0_train"
    r0_train_res = base_inst.solve(
        train_spec, work_dir=r0_train_work, max_calls=max_calls, timeout_sec=timeout_sec,
        codex_model=model, reasoning_effort=reasoning_effort, runner_fn=runner_fn,
    )
    _, r0_train_cert = _evaluate_solve_under_verifier(train_spec, r0_train_res, active_v)
    r0_train_tv = archive.save_trace(
        "round0_base_v0", train_spec.task_id,
        trajectory_jsonl=r0_train_res.trajectory_jsonl, mcp_ledger_jsonl=r0_train_res.mcp_ledger_jsonl,
        certificate={**r0_train_cert.to_dict(), "oracle_report": r0_train_res.best_report},
        workspace_dir=r0_train_work,
        calls_used=r0_train_res.calls_used, max_calls=max_calls,
        wall_sec=r0_train_res.wall_sec, timed_out=r0_train_res.timed_out,
    )
    r0_train_metrics = _pack_round_metrics(r0_train_res, r0_train_cert)
    print(
        f"[Milestone1] Stage 2a done: oracle_passed={r0_train_metrics['oracle_passed']} "
        f"margin={r0_train_metrics['min_margin']} score={r0_train_metrics['primary_score']} "
        f"t2_ok={r0_train_metrics['t2_taste_compliant']} calls={r0_train_metrics['calls_used']} "
        f"wall={r0_train_metrics['wall_sec']}s oob={r0_train_metrics['oob_count']}",
        flush=True,
    )

    r0_heldout_metrics: dict[str, Any] | None = None
    if heldout_spec is not None:
        print(f"[Milestone1] Stage 2b: Round 0 BaseInnerHarness (A0) on Held-Out `{heldout_spec.task_id}`...", flush=True)
        r0_h_work = root / "work" / "round0_heldout"
        r0_h_res = base_inst.solve(
            heldout_spec, work_dir=r0_h_work, max_calls=max_calls, timeout_sec=timeout_sec,
            codex_model=model, reasoning_effort=reasoning_effort, runner_fn=runner_fn,
        )
        _, r0_h_cert = _evaluate_solve_under_verifier(heldout_spec, r0_h_res, active_v)
        archive.save_trace(
            "round0_base_v0", heldout_spec.task_id,
            trajectory_jsonl=r0_h_res.trajectory_jsonl, mcp_ledger_jsonl=r0_h_res.mcp_ledger_jsonl,
            certificate={**r0_h_cert.to_dict(), "oracle_report": r0_h_res.best_report},
            workspace_dir=r0_h_work,
            calls_used=r0_h_res.calls_used, max_calls=max_calls,
            wall_sec=r0_h_res.wall_sec, timed_out=r0_h_res.timed_out,
        )
        r0_heldout_metrics = _pack_round_metrics(r0_h_res, r0_h_cert)
        print(
            f"[Milestone1] Stage 2b done: oracle_passed={r0_heldout_metrics['oracle_passed']} "
            f"margin={r0_heldout_metrics['min_margin']} score={r0_heldout_metrics['primary_score']} "
            f"t2_ok={r0_heldout_metrics['t2_taste_compliant']} calls={r0_heldout_metrics['calls_used']} "
            f"wall={r0_heldout_metrics['wall_sec']}s oob={r0_heldout_metrics['oob_count']}",
            flush=True,
        )

    # 4. Signal 2: OuterHarnessOptimizer diagnoses ONLY Train trace & authors OO subclass `sub_v1`
    print("[Milestone1] Stage 3: Signal 2 OuterHarnessOptimizer (diagnose Train trace -> sub_v1 + VERSE)...", flush=True)
    outer = OuterHarnessOptimizer(
        archive, outer_id="outer_v0", model=model, reasoning_effort=reasoning_effort,
        timeout_sec=outer_timeout_sec, max_repair_attempts=1, proposer_fn=outer_proposer_fn,
    )
    prop_res = outer.propose_and_preverify(
        parent_branch_id="base_v0", sub_branch_id="sub_v1",
        trace_view=r0_train_tv, certificate=r0_train_cert, task_spec=train_spec,
        aligned_verifier_digest=active_v.digest, verifier_snapshot=active_v,
    )
    print(
        f"[Milestone1] Stage 3 done: pre_verified={prop_res.pre_verified} repairs={prop_res.repair_attempts} "
        f"wall={prop_res.outer_wall_sec:.1f}s errors={list(prop_res.pre_verify.errors)}",
        flush=True,
    )

    # 5. Round 1: Evaluate `sub_v1` (A1) on Train AND Held-Out Sibling + Immutable Ratchet
    r1_out: dict[str, Any] | None = None
    ratchet_dict: dict[str, Any] | None = None
    routing_heldout: dict[str, Any] | None = None
    if prop_res.pre_verified and prop_res.branch_dir is not None:
        sub_inst = load_inner_harness_instance(archive, "sub_v1")
        print(f"[Milestone1] Stage 4a: Round 1 sub_v1 (A1) on Train `{train_spec.task_id}`...", flush=True)
        r1_t_work = root / "work" / "round1_train"
        r1_t_res = sub_inst.solve(
            train_spec, work_dir=r1_t_work, max_calls=max_calls, timeout_sec=timeout_sec,
            codex_model=model, reasoning_effort=reasoning_effort, runner_fn=runner_fn,
        )
        _, r1_t_cert = _evaluate_solve_under_verifier(train_spec, r1_t_res, active_v)
        archive.save_trace(
            "round1_sub_v1", train_spec.task_id,
            trajectory_jsonl=r1_t_res.trajectory_jsonl, mcp_ledger_jsonl=r1_t_res.mcp_ledger_jsonl,
            certificate={**r1_t_cert.to_dict(), "oracle_report": r1_t_res.best_report},
            workspace_dir=r1_t_work,
            calls_used=r1_t_res.calls_used, max_calls=max_calls,
            wall_sec=r1_t_res.wall_sec, timed_out=r1_t_res.timed_out,
        )
        r1_t_metrics = _pack_round_metrics(r1_t_res, r1_t_cert)
        print(
            f"[Milestone1] Stage 4a done: oracle_passed={r1_t_metrics['oracle_passed']} "
            f"margin={r1_t_metrics['min_margin']} score={r1_t_metrics['primary_score']} "
            f"t2_ok={r1_t_metrics['t2_taste_compliant']} calls={r1_t_metrics['calls_used']} "
            f"wall={r1_t_metrics['wall_sec']}s oob={r1_t_metrics['oob_count']}",
            flush=True,
        )

        ratchet = check_inner_ratchet(r0_train_metrics, r1_t_metrics)
        ratchet_dict = ratchet.to_dict()
        final_status = "ACTIVE" if ratchet.adopted else "CANDIDATE"
        sub_meta_p = Path(prop_res.branch_dir) / "meta.json"
        sub_meta = json.loads(sub_meta_p.read_text(encoding="utf-8"))
        sub_meta["status"] = final_status
        sub_meta_p.write_text(json.dumps(sub_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        archive.record_lineage(LineageRecord(
            node_id="sub_v1", parent_id="base_v0", kind="inner_harness",
            domain_cluster=train_spec.domain_id, aligned_verifier_digest=active_v.digest,
            score=r1_t_metrics["composite_score"], cost=float(r1_t_metrics["calls_used"]),
            status=final_status, summary=f"Inner Ratchet: {ratchet.reason}",
            path=archive.rel_path(prop_res.branch_dir),
            metadata={"oracle_passed": r1_t_metrics["oracle_passed"], "min_margin": r1_t_metrics["min_margin"]},
        ))

        r1_h_metrics: dict[str, Any] | None = None
        if heldout_spec is not None:
            router_mod = load_router_policy_module(outer_dir)
            routing_heldout = route_inner_harness(
                archive, heldout_spec, active_verifier_digest=active_v.digest, router_policy_module=router_mod
            ).to_dict()
            print(f"[Milestone1] Stage 4b: Round 1 sub_v1 (A1) on Held-Out `{heldout_spec.task_id}`...", flush=True)
            r1_h_work = root / "work" / "round1_heldout"
            r1_h_res = sub_inst.solve(
                heldout_spec, work_dir=r1_h_work, max_calls=max_calls, timeout_sec=timeout_sec,
                codex_model=model, reasoning_effort=reasoning_effort, runner_fn=runner_fn,
            )
            _, r1_h_cert = _evaluate_solve_under_verifier(heldout_spec, r1_h_res, active_v)
            archive.save_trace(
                "round1_sub_v1", heldout_spec.task_id,
                trajectory_jsonl=r1_h_res.trajectory_jsonl, mcp_ledger_jsonl=r1_h_res.mcp_ledger_jsonl,
                certificate={**r1_h_cert.to_dict(), "oracle_report": r1_h_res.best_report},
                workspace_dir=r1_h_work,
                calls_used=r1_h_res.calls_used, max_calls=max_calls,
                wall_sec=r1_h_res.wall_sec, timed_out=r1_h_res.timed_out,
            )
            r1_h_metrics = _pack_round_metrics(r1_h_res, r1_h_cert)
            print(
                f"[Milestone1] Stage 4b done: oracle_passed={r1_h_metrics['oracle_passed']} "
                f"margin={r1_h_metrics['min_margin']} score={r1_h_metrics['primary_score']} "
                f"t2_ok={r1_h_metrics['t2_taste_compliant']} calls={r1_h_metrics['calls_used']} "
                f"wall={r1_h_metrics['wall_sec']}s oob={r1_h_metrics['oob_count']}",
                flush=True,
            )
        r1_out = {"train": r1_t_metrics, "heldout": r1_h_metrics}

    report: dict[str, Any] = {
        "out_dir": str(root),
        "archive_root": str(archive.root),
        "config": {
            "family": family, "track": track, "train_seed": train_seed, "heldout_seed": heldout_seed,
            "max_calls": max_calls, "timeout_sec": timeout_sec, "model": model,
            "reasoning_effort": reasoning_effort, "compiler_reasoning_effort": compiler_reasoning_effort,
        },
        "tasks": tasks_info,
        "signal1_verifier": {
            "adopted": v_res.adopted, "reason": v_res.reason,
            "active_version": active_v.version_id, "active_digest": active_v.digest,
            "verifier_dir": str(v1_dir) if v1_dir else None,
            "prior_consistency_before": v_res.prior_consistency_before,
            "prior_consistency_after": v_res.prior_consistency_after,
            "new_consistency_before": v_res.new_consistency_before,
            "new_consistency_after": v_res.new_consistency_after,
            "added_t2_checkers": list(v_res.diff_report.added_t2_checkers),
            "added_t2_predicates": list(v_res.diff_report.added_t2_predicates),
            "t3_weight_deltas": dict(v_res.diff_report.t3_weight_deltas),
            "sandbox_rejected_rules": list(v_res.sandbox_rejected_rules),
            "compiled_checkers": [c.to_dict() for c in active_v.t2_executable_checkers],
            "recertification": recert_v1.to_dict(),
        },
        "round0_base_v0": {"train": r0_train_metrics, "heldout": r0_heldout_metrics},
        "signal2_outer": prop_res.to_dict(),
        "round1_sub_v1": r1_out,
        "inner_ratchet": ratchet_dict,
        "routing_check_heldout": routing_heldout,
        "lineage": [r.to_dict() for r in archive.load_lineage()],
    }
    (root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (root / "summary.md").write_text(_render_summary_md(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Metron v3 Milestone 1 Closed-Loop Evolution.")
    ap.add_argument("--out-dir", default="runs/milestone1_live_evolve")
    ap.add_argument("--family", default="multiband_photonic_thermal_rf_metasurface")
    ap.add_argument("--track", choices=("blackbox_discovery", "whitebox_multifidelity"), default=TRACK_BLACKBOX_DISCOVERY)
    ap.add_argument("--train-seed", type=int, default=42)
    ap.add_argument("--heldout-seed", type=int, default=108)
    ap.add_argument("--no-heldout", action="store_true")
    ap.add_argument("--train-task-dir", default=None)
    ap.add_argument("--heldout-task-dir", default=None)
    ap.add_argument("--max-calls", type=int, default=10)
    ap.add_argument("--timeout-sec", type=float, default=600.0)
    ap.add_argument("--outer-timeout-sec", type=float, default=420.0)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--compiler-reasoning-effort", default="medium")
    args = ap.parse_args(argv)

    rep = run_milestone1_evolution(
        out_dir=args.out_dir, family=args.family, track=args.track,
        train_seed=args.train_seed, heldout_seed=None if args.no_heldout else args.heldout_seed,
        train_task_dir=args.train_task_dir, heldout_task_dir=args.heldout_task_dir,
        max_calls=args.max_calls, timeout_sec=args.timeout_sec, outer_timeout_sec=args.outer_timeout_sec,
        model=args.model, reasoning_effort=args.reasoning_effort,
        compiler_reasoning_effort=args.compiler_reasoning_effort,
    )
    print(json.dumps({
        "ok": True,
        "out_dir": rep["out_dir"],
        "signal1_adopted": rep["signal1_verifier"]["adopted"],
        "signal2_pre_verified": rep["signal2_outer"]["pre_verified"],
        "round0_train": rep["round0_base_v0"]["train"],
        "round1_train": (rep["round1_sub_v1"] or {}).get("train"),
        "inner_ratchet": rep["inner_ratchet"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
