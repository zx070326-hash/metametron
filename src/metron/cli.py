"""Metron v2 + Generator v3 Command-Line Interface (`metron.cli`).

Active subcommands:
  - `generate`:      Synthesize audited Generator v3 metamaterial benchmarks
  - `export-harbor`: Export a built-in engine family to a validated Harbor v1.0 task dir
  - `dual-evolve`:   Run one Dual-Evolution RSI step (Signal 1 Verifier + Recertify + Signal 2 Actor)
  - `evolve-harbor`:  Run Harbor-native Dual-Evolution RSI over real Harbor v1.0 task dirs
  - `evolve-archive`: Run Metron v3 4-layer archive evolution (Signal 1 + OO Inner + Outer VERSE)
  - `evolve-outer`:   Run Milestone 3 2nd-order guarded Outer-Harness evolution (`O_0 -> O_1`)
  - `benchmark-rsi`:  Run the 10-arm Dual-Domain Real-Physics RSI Benchmark suite
  - `check-solvers`: Inspect installed physics solvers (`torcwa`, `skfem`, ...) and built-in engines
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metron",
        description="Metron v2 (3-Layer Dual-Evolution RSI) & Generator v3 (Dual-Track Harbor) CLI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check-solvers", help="Probe installed community physics solvers and built-in engines.")

    p_gen = sub.add_parser("generate", help="Synthesize & audit Generator v3 metamaterial benchmarks.")
    p_gen.add_argument("--mode", choices=("engines", "whitebox-2d", "seed-grounded", "paper-free"), default="engines")
    p_gen.add_argument("--track", choices=("whitebox_multifidelity", "blackbox_discovery"), default=None)
    p_gen.add_argument("--families", type=str, default=None)
    p_gen.add_argument("--seed-ids", type=str, default=None)
    p_gen.add_argument("--num-tasks", type=int, default=1)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--max-rounds", type=int, default=0)
    p_gen.add_argument("--export-harbor", action="store_true")
    p_gen.add_argument("--external-solvers", action="store_true")
    p_gen.add_argument("--out-dir", type=str, default="runs/generator_v3")

    p_hb = sub.add_parser("export-harbor", help="Export one built-in engine family to a validated Harbor v1.0 task.")
    p_hb.add_argument("--family", required=True)
    p_hb.add_argument("--task-id", type=str, default=None)
    p_hb.add_argument("--track", choices=("whitebox_multifidelity", "blackbox_discovery"), default=None)
    p_hb.add_argument("--seed", type=int, default=42)
    p_hb.add_argument("--out-dir", required=True)

    p_de = sub.add_parser("dual-evolve", help="Run Metron v2 Dual-Evolution RSI (Verifier + Recertify + Actor).")
    p_de.add_argument("--workspace", required=True)
    p_de.add_argument("--verifier", default=None)
    p_de.add_argument("--harness", default=None)
    p_de.add_argument("--feedback", default=None)
    p_de.add_argument("--candidates", default=None)
    p_de.add_argument("--residuals", default=None)
    p_de.add_argument("--dry-run", action="store_true")

    p_eh = sub.add_parser("evolve-harbor", help="Run Harbor-native Dual-Evolution RSI on Harbor v1.0 tasks.")
    p_eh.add_argument("--task-dir", action="append", required=True, help="Harbor v1.0 task dir (repeatable).")
    p_eh.add_argument("--workspace", required=True, help="Persistent RSI workspace directory.")
    p_eh.add_argument("--verifier", default=None, help="Optional initial VerifierSnapshot JSON path.")
    p_eh.add_argument("--feedback", default=None, help="Optional HumanFeedback JSON list path.")
    p_eh.add_argument("--round-index", type=int, default=1)
    p_eh.add_argument("--max-oracle-calls", type=int, default=10)
    p_eh.add_argument("--seed", type=int, default=42)

    p_ea = sub.add_parser("evolve-archive", help="Run Metron v3 Archive closed-loop evolution (Signal 1 + OO Inner + Outer VERSE).")
    p_ea.add_argument("--out-dir", default="runs/milestone1_live_evolve")
    p_ea.add_argument("--family", default="multiband_photonic_thermal_rf_metasurface")
    p_ea.add_argument("--track", choices=("blackbox_discovery", "whitebox_multifidelity"), default="blackbox_discovery")
    p_ea.add_argument("--train-seed", type=int, default=42)
    p_ea.add_argument("--heldout-seed", type=int, default=108)
    p_ea.add_argument("--train-task-dir", default=None)
    p_ea.add_argument("--heldout-task-dir", default=None)
    p_ea.add_argument("--max-calls", type=int, default=10)
    p_ea.add_argument("--timeout-sec", type=float, default=600.0)
    p_ea.add_argument("--model", default="gpt-6.2-sol")
    p_ea.add_argument("--reasoning-effort", default="high")

    p_eo = sub.add_parser("evolve-outer", help="Run Milestone 3 2nd-order guarded Outer-Harness evolution (O0 -> O1).")
    p_eo.add_argument("--out-dir", default="runs/milestone3_meta_evolve")
    p_eo.add_argument("--workers", type=int, default=4)
    p_eo.add_argument("--max-calls", type=int, default=10)
    p_eo.add_argument("--timeout-sec", type=float, default=900.0)
    p_eo.add_argument("--outer-timeout-sec", type=float, default=600.0)
    p_eo.add_argument("--model", default="gpt-6.2-sol")
    p_eo.add_argument("--reasoning-effort", default="high")
    p_eo.add_argument("--resume", action="store_true")
    p_eo.add_argument("--dry-run", action="store_true")

    p_br = sub.add_parser("benchmark-rsi", help="Run the 10-arm Dual-Domain Real-Physics RSI Benchmark.")
    p_br.add_argument("--seed", type=int, default=2026)
    p_br.add_argument("--eval-budget", type=int, default=3)
    p_br.add_argument("--output-dir", type=str, default=None)
    return parser


def _cmd_check_solvers() -> int:
    from metron.generator import (
        ALL_GOLDEN_SEEDS,
        FRONTIER_PHYSICS_FAMILIES,
        HUMAN_SCIENTIST_GOLDEN_SEEDS,
        WHITEBOX_2D_PHYSICS_FAMILIES,
        detect_available_external_solvers,
    )

    solvers = detect_available_external_solvers()
    payload = {
        "ok": True,
        "available_solvers": sorted(k for k, v in solvers.items() if v.get("available")),
        "solvers": solvers,
        "builtin_engines": {
            "frontier_v2": list(FRONTIER_PHYSICS_FAMILIES),
            "whitebox_2d_rcwa": list(WHITEBOX_2D_PHYSICS_FAMILIES),
            "total": len(FRONTIER_PHYSICS_FAMILIES) + len(WHITEBOX_2D_PHYSICS_FAMILIES),
        },
        "golden_seeds": {"total": len(ALL_GOLDEN_SEEDS), "human_scientist": len(HUMAN_SCIENTIST_GOLDEN_SEEDS)},
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_export_harbor(args: argparse.Namespace) -> int:
    from metron.generator import (
        TRACK_BLACKBOX_DISCOVERY,
        TRACK_WHITEBOX_MULTIFIDELITY,
        DifficultyTier,
        ObjectiveDifficultyProfile,
        OpenWorldTask,
        audit_verifier_package,
        export_harbor_task,
        export_public_materials_json,
        run_verifier_single,
        synthesize_builtin_family,
        upgrade_multiband_emc_to_track_a,
        validate_harbor_task_dir,
    )

    draft = synthesize_builtin_family(args.family, seed=int(args.seed))
    eff_track = args.track or draft.track or TRACK_BLACKBOX_DISCOVERY
    if args.family == "multiband_photonic_thermal_rf_metasurface" and eff_track == TRACK_WHITEBOX_MULTIFIDELITY:
        draft = upgrade_multiband_emc_to_track_a(draft)

    audit = audit_verifier_package(
        draft.verifier_source, draft.candidate_schema, draft.witness_solution,
        random_samples=16, seed=int(args.seed), timeout_sec=60.0,
    )
    w_eval = run_verifier_single(draft.verifier_source, draft.witness_solution, timeout_sec=60.0, skip_ast_check=True)
    pub_mats = draft.public_materials or (
        export_public_materials_json(draft.public_material_ids) if draft.public_material_ids else None
    )
    is_wb = eff_track == TRACK_WHITEBOX_MULTIFIDELITY
    task = OpenWorldTask(
        task_id=args.task_id or f"hb_{args.family}",
        title=draft.title,
        subdomain=draft.subdomain,
        concept_tags=draft.concept_tags,
        literature_anchors=draft.literature_anchors,
        problem_statement=draft.problem_statement,
        candidate_schema=draft.candidate_schema,
        verifier_source=draft.verifier_source,
        witness_solution=draft.witness_solution,
        witness_report=w_eval.get("report", {}),
        audit_report=audit,
        difficulty_profile=ObjectiveDifficultyProfile(0.0, 0, audit.random_pass_rate, 0.0, 0.0),
        tier=DifficultyTier.T3_HARD,
        track=eff_track,
        public_materials=pub_mats if is_wb else None,
        low_fidelity_baseline_source=draft.low_fidelity_baseline_source if is_wb else None,
    )
    tdir = export_harbor_task(task, Path(args.out_dir).resolve(), track_override=eff_track)
    val = validate_harbor_task_dir(tdir, witness_solution=task.witness_solution)
    print(json.dumps({"ok": val.passed, "task_id": task.task_id, "track": eff_track, "harbor_task_dir": str(tdir), "validation": val.to_dict()}, indent=2, ensure_ascii=False))
    return 0 if val.passed else 1


def _cmd_dual_evolve(args: argparse.Namespace) -> int:
    from metron.actor import (
        ActorHarnessSnapshot,
        SignalRoutedActorProposer,
        apply_actor_mutation,
        create_empty_actor_harness,
        diff_actor_harnesses,
        recertify_harness_on_verifier_shift,
        route_from_certificates,
    )
    from metron.baselines import build_all_five_baselines
    from metron.verifier import (
        CandidateRecord,
        HumanFeedback,
        HybridVerifier,
        VerifierEvolver,
        VerifierSnapshot,
        export_dpo_distillation_pack,
        export_model_judgment_bench,
        export_sdpo_distillation_pack,
    )

    ws_dir = Path(args.workspace).resolve()
    ws_dir.mkdir(parents=True, exist_ok=True)
    v0 = VerifierSnapshot.load_json(args.verifier) if args.verifier else VerifierSnapshot("V0", 0, None)
    h0 = (
        ActorHarnessSnapshot.load_json(args.harness)
        if args.harness
        else create_empty_actor_harness(verifier_version=v0.version_id, verifier_digest=v0.digest)
    )
    if args.dry_run:
        plan = {
            "ok": True,
            "dry_run": True,
            "workspace": str(ws_dir),
            "verifier": {"version_id": v0.version_id, "digest": v0.digest, "t1_count": len(v0.t1_envelopes), "t2_count": len(v0.t2_predicates)},
            "actor_harness": {"harness_id": h0.harness_id, "digest": h0.digest, "active_thin_mem_chars": h0.active_thin_mem_chars},
            "available_baselines": sorted(build_all_five_baselines().keys()),
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    feedbacks = [HumanFeedback.from_dict(x) for x in (json.loads(Path(args.feedback).read_text(encoding="utf-8")) if args.feedback else [])]
    candidates = {str(k): CandidateRecord.from_dict(v) for k, v in (json.loads(Path(args.candidates).read_text(encoding="utf-8")) if args.candidates else {}).items()}
    residuals = json.loads(Path(args.residuals).read_text(encoding="utf-8")) if args.residuals else []

    v_res = VerifierEvolver().evolve(v0, new_feedback=feedbacks, candidates=candidates, physics_residuals=residuals)
    active_v, active_h, recert_rep = v_res.active_snapshot, h0, None
    if v_res.adopted:
        active_h, recert_rep = recertify_harness_on_verifier_shift(
            h0, old_verifier=v0, new_verifier=active_v, reference_candidates=candidates,
            auto_recompile_feasible_policy=True, auto_recompile_t1_tools=True,
        )

    applied: list[str] = []
    if candidates:
        hyb, proposer = HybridVerifier(active_v), SignalRoutedActorProposer()
        certs = [hyb.evaluate(c) for c in candidates.values()]
        for _ in range(4):
            has_t3 = any(
                bool(active_v.t3_preference.weights_for_domain(d)[0])
                and not any(
                    p.policy_kind == "search_strategy" and p.domain_id in ("*", d) and p.aligned_verifier_digest == active_v.digest
                    for p in active_h.active_policies()
                )
                for d in {c.domain_id for c in certs}
            )
            route = route_from_certificates(certs, has_uncompiled_t3_weights=has_t3)
            mut = proposer.propose(active_h, active_v, route, certs)
            if mut is None:
                t2 = [c for c in certs if c.verdict == "REJECTED_T2_TASTE"]
                if t2 and route.policy_subkind != "feasible_projection":
                    mut = proposer.propose(active_h, active_v, route_from_certificates(t2), t2)
                if mut is None:
                    break
            active_h = apply_actor_mutation(active_h, mut, verifier_version=active_v.version_id, verifier_digest=active_v.digest)
            applied.append(f"{mut.substrate}:{mut.target_id}")

    v_path = active_v.save_json(ws_dir / "verifier_active.json")
    h_path = active_h.save_json(ws_dir / "actor_harness_active.json")
    bench2 = export_model_judgment_bench(verifier_snapshot=active_v, candidates=candidates, feedbacks=feedbacks, output_path=ws_dir / "model_judgment_bench.json")
    dpo_rows = export_dpo_distillation_pack(verifier_snapshot=active_v, candidates=candidates, output_path=ws_dir / "dpo_pack.jsonl")
    sdpo_rows = export_sdpo_distillation_pack(verifier_snapshot=active_v, candidates=candidates, output_path=ws_dir / "sdpo_pack.jsonl")
    out = {
        "ok": True, "verifier_adopted": v_res.adopted, "verifier_reason": v_res.reason,
        "verifier_path": str(v_path), "actor_harness_path": str(h_path), "actor_mutations_applied": applied,
        "verifier_diff": v_res.diff_report.to_dict(), "recertification": recert_rep.to_dict() if recert_rep else None,
        "harness_diff": diff_actor_harnesses(h0, active_h).to_dict(),
        "side_bonus": {"model_judgment_bench_items": bench2["num_items"], "dpo_pairs": len(dpo_rows), "sdpo_records": len(sdpo_rows)},
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def _cmd_evolve_harbor(args: argparse.Namespace) -> int:
    from metron.loop import HarborDualEvolutionRunner
    from metron.verifier import HumanFeedback, VerifierSnapshot

    init_v = VerifierSnapshot.load_json(args.verifier) if args.verifier else None
    feedbacks = (
        [HumanFeedback.from_dict(x) for x in json.loads(Path(args.feedback).read_text(encoding="utf-8"))]
        if args.feedback
        else []
    )
    runner = HarborDualEvolutionRunner(args.workspace, initial_verifier=init_v)
    rep = runner.run_round(
        round_index=int(args.round_index),
        harbor_tasks=list(args.task_dir),
        max_oracle_calls=int(args.max_oracle_calls),
        new_human_feedback=feedbacks,
        seed=int(args.seed),
    )
    print(json.dumps({"ok": True, **rep.to_dict()}, indent=2, ensure_ascii=False))
    return 0


def _ensure_repo_on_syspath() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "check-solvers":
        return _cmd_check_solvers()
    if args.cmd == "export-harbor":
        return _cmd_export_harbor(args)
    if args.cmd == "dual-evolve":
        return _cmd_dual_evolve(args)
    if args.cmd == "evolve-harbor":
        return _cmd_evolve_harbor(args)
    _ensure_repo_on_syspath()
    if args.cmd == "generate":
        from pipelines.run_generator import run_generator_pipeline

        fams = [t.strip() for t in args.families.split(",") if t.strip()] if args.families else None
        sids = [t.strip() for t in args.seed_ids.split(",") if t.strip()] if args.seed_ids else None
        _, summary = run_generator_pipeline(
            mode=args.mode, track=args.track, families=fams, seed_ids=sids,
            num_tasks=args.num_tasks, seed=args.seed, max_rounds=args.max_rounds,
            export_harbor=bool(args.export_harbor), external_solvers=bool(args.external_solvers),
            out_dir=args.out_dir,
        )
        print(json.dumps({"ok": True, **summary}, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "evolve-archive":
        from pipelines.run_metron_evolve import run_milestone1_evolution

        rep = run_milestone1_evolution(
            out_dir=args.out_dir, family=args.family, track=args.track,
            train_seed=int(args.train_seed), heldout_seed=int(args.heldout_seed),
            train_task_dir=args.train_task_dir, heldout_task_dir=args.heldout_task_dir,
            max_calls=int(args.max_calls), timeout_sec=float(args.timeout_sec),
            model=args.model, reasoning_effort=args.reasoning_effort,
        )
        print(json.dumps({"ok": True, "out_dir": rep["out_dir"], "inner_ratchet": rep["inner_ratchet"]}, indent=2))
        return 0
    if args.cmd == "evolve-outer":
        from pipelines.run_milestone3_meta_evolve import run_milestone3_meta_evolution

        rep = run_milestone3_meta_evolution(
            out_dir=args.out_dir, workers=int(args.workers), max_calls=int(args.max_calls),
            timeout_sec=float(args.timeout_sec), outer_timeout_sec=float(args.outer_timeout_sec),
            model=args.model, reasoning_effort=args.reasoning_effort,
            resume=bool(args.resume), dry_run=bool(args.dry_run),
        )
        print(json.dumps({"ok": True, "out_dir": rep["out_dir"], "meta_ratchet": rep["meta_ratchet"]}, indent=2))
        return 0
    if args.cmd == "benchmark-rsi":
        from metron.loop import render_paper_report_markdown
        from pipelines.run_rsi_benchmark import run_dual_domain_benchmark

        rep = run_dual_domain_benchmark(seed=int(args.seed), eval_budget=int(args.eval_budget), output_dir=args.output_dir)
        print(render_paper_report_markdown(rep))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
