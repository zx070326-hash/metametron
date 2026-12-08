"""Metron v5 Command-Line Interface (`metron.cli`, <= 280 lines).

Seven crisp subcommands:
  - `packs`         : Discover Tier 1 Domain Packs (`packs/*/public/PACK.md`)
  - `check-solvers` : Inspect installed physics solvers (`torcwa`, `skfem`) & built-in engines
  - `generate`      : Run unified Dual-Track Harbor `TaskOracle` generator (`pipelines/generate.py`)
  - `export-harbor` : Export one built-in engine family to a validated Harbor v1.0 task dir
  - `generation`    : Run unified v5 Cross-Generation Evolution Loop (`pipelines/run_generation.py`)
  - `evolve`        : Run unified 4-layer Metron closed-loop evolution (`pipelines/evolve.py`)
  - `benchmark`     : Run parallel resumable multi-arm benchmark (`pipelines/benchmark.py`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _ensure_repo_on_syspath() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metron",
        description="Metron v3: 4-Layer Scientific RSI & Asymmetric Domain-Pack Benchmark CLI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("packs", help="List available Progressive-Disclosure Domain Packs (Tier 1 metadata).")
    sub.add_parser("check-solvers", help="Probe installed community physics solvers and built-in engines.")

    p_gen = sub.add_parser("generate", help="Synthesize & audit Dual-Track Harbor TaskOracle benchmarks.")
    p_gen.add_argument("--pack", choices=("metamaterials", "acoustics", "pde_topology", "open"), default="metamaterials")
    p_gen.add_argument("--domain", type=str, default=None)
    p_gen.add_argument("--domain-description", type=str, default="")
    p_gen.add_argument("--mode", choices=("engines", "whitebox-2d", "seed-grounded", "paper-free"), default="engines")
    p_gen.add_argument("--track", choices=("whitebox_multifidelity", "blackbox_discovery"), default=None)
    p_gen.add_argument("--families", type=str, default=None)
    p_gen.add_argument("--seed-ids", type=str, default=None)
    p_gen.add_argument("--num-tasks", type=int, default=None)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--max-rounds", type=int, default=0)
    p_gen.add_argument("--export-harbor", action="store_true")
    p_gen.add_argument("--external-solvers", action="store_true")
    p_gen.add_argument("--codex-audit", action="store_true")
    p_gen.add_argument("--run-ruler", action="store_true")
    p_gen.add_argument("--out-dir", type=str, default="runs/generated_benchmark")

    p_hb = sub.add_parser("export-harbor", help="Export one built-in engine family to a validated Harbor v1.0 task.")
    p_hb.add_argument("--family", required=True)
    p_hb.add_argument("--task-id", type=str, default=None)
    p_hb.add_argument("--track", choices=("whitebox_multifidelity", "blackbox_discovery"), default=None)
    p_hb.add_argument("--seed", type=int, default=42)
    p_hb.add_argument("--out-dir", required=True)

    p_ev = sub.add_parser("evolve", help="Run unified 4-layer Metron closed-loop evolution.")
    p_ev.add_argument("--out-dir", default="runs/metron_evolve")
    p_ev.add_argument("--family", default="multiband_photonic_thermal_rf_metasurface")
    p_ev.add_argument("--track", choices=("blackbox_discovery", "whitebox_multifidelity"), default="blackbox_discovery")
    p_ev.add_argument("--train-seed", type=int, default=42)
    p_ev.add_argument("--heldout-seed", type=int, default=108)
    p_ev.add_argument("--train-task-dir", default=None)
    p_ev.add_argument("--heldout-task-dir", default=None)
    p_ev.add_argument("--max-calls", type=int, default=10)
    p_ev.add_argument("--timeout-sec", type=float, default=600.0)
    p_ev.add_argument("--model", default="gpt-6.2-sol")
    p_ev.add_argument("--reasoning-effort", default="high")
    p_ev.add_argument("--evolve-outer", action="store_true")
    p_ev.add_argument("--dry-run", action="store_true")

    p_bm = sub.add_parser("benchmark", help="Run parallel resumable multi-arm Harbor + Archive benchmark.")
    p_bm.add_argument("--out-dir", default="runs/metron_benchmark")
    p_bm.add_argument("--arms", type=str, default=None)
    p_bm.add_argument("--workers", type=int, default=4)
    p_bm.add_argument("--max-calls", type=int, default=10)
    p_bm.add_argument("--timeout-sec", type=float, default=600.0)
    p_bm.add_argument("--model", default="gpt-6.2-sol")
    p_bm.add_argument("--resume", action="store_true")
    p_bm.add_argument("--dry-run", action="store_true")
    p_bm.add_argument("--include-outer-ab", action="store_true")

    p_ug = sub.add_parser("generation", help="Run unified v5 Cross-Generation Evolution Loop (Engine x Substrate).")
    p_ug.add_argument("--domain", choices=("metamaterials", "acoustics", "pde_topology"), default="metamaterials")
    p_ug.add_argument("--generations", type=int, default=2)
    p_ug.add_argument("--tasks-per-gen", type=int, default=2)
    p_ug.add_argument("--seed", type=int, default=0)
    p_ug.add_argument("--max-calls", type=int, default=8)
    p_ug.add_argument("--timeout-sec", type=float, default=600.0)
    p_ug.add_argument("--model", default="gpt-6.2-sol")
    p_ug.add_argument("--reasoning-effort", default="high")
    p_ug.add_argument("--codex-bin", default=None)
    p_ug.add_argument("--evolve-outer", action="store_true")
    p_ug.add_argument("--out-dir", default=None)
    p_ug.add_argument("--dry-run", action="store_true")
    return parser


def _cmd_packs() -> int:
    from metron.packs import discover_packs, load_public_pack

    items = []
    for meta in discover_packs():
        pub = load_public_pack(meta.domain_id)
        items.append({
            **meta.to_dict(),
            "public_assets": list(pub.asset_files),
            "public_scripts": list(pub.script_files),
        })
    print(json.dumps({"ok": True, "count": len(items), "packs": items}, indent=2, ensure_ascii=False))
    return 0


def _cmd_check_solvers() -> int:
    from metron.generator import (
        ALL_GOLDEN_SEEDS,
        FRONTIER_PHYSICS_FAMILIES,
        HUMAN_SCIENTIST_GOLDEN_SEEDS,
        PDE_SKFEM_PHYSICS_FAMILIES,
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
            "pde_skfem": list(PDE_SKFEM_PHYSICS_FAMILIES),
            "total": len(FRONTIER_PHYSICS_FAMILIES) + len(WHITEBOX_2D_PHYSICS_FAMILIES) + len(PDE_SKFEM_PHYSICS_FAMILIES),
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
        audit_task_oracle,
        export_harbor_task,
        export_public_materials_json,
        run_task_oracle,
        synthesize_builtin_family,
        upgrade_multiband_emc_to_track_a,
        validate_harbor_task_dir,
    )

    draft = synthesize_builtin_family(args.family, seed=int(args.seed))
    eff_track = args.track or draft.track or TRACK_BLACKBOX_DISCOVERY
    if args.family == "multiband_photonic_thermal_rf_metasurface" and eff_track == TRACK_WHITEBOX_MULTIFIDELITY:
        draft = upgrade_multiband_emc_to_track_a(draft)

    audit = audit_task_oracle(
        draft.verifier_source, draft.candidate_schema, draft.witness_solution,
        random_samples=16, seed=int(args.seed), timeout_sec=60.0,
    )
    w_eval = run_task_oracle(draft.verifier_source, draft.witness_solution, timeout_sec=60.0, skip_ast_check=True)
    pub_mats = draft.public_materials or (
        export_public_materials_json(draft.public_material_ids) if draft.public_material_ids else None
    )
    is_wb = eff_track == TRACK_WHITEBOX_MULTIFIDELITY
    task = OpenWorldTask(
        task_id=args.task_id or f"hb_{args.family}",
        title=draft.title, subdomain=draft.subdomain, concept_tags=draft.concept_tags,
        literature_anchors=draft.literature_anchors, problem_statement=draft.problem_statement,
        candidate_schema=draft.candidate_schema, verifier_source=draft.verifier_source,
        witness_solution=draft.witness_solution, witness_report=w_eval.get("report", {}),
        audit_report=audit, difficulty_profile=ObjectiveDifficultyProfile(0.0, 0, audit.random_pass_rate, 0.0, 0.0),
        tier=DifficultyTier.T3_HARD, track=eff_track,
        public_materials=pub_mats if is_wb else None,
        low_fidelity_baseline_source=draft.low_fidelity_baseline_source if is_wb else None,
    )
    tdir = export_harbor_task(task, Path(args.out_dir).resolve(), track_override=eff_track)
    val = validate_harbor_task_dir(tdir, witness_solution=task.witness_solution)
    print(json.dumps({"ok": val.passed, "task_id": task.task_id, "track": eff_track, "harbor_task_dir": str(tdir), "validation": val.to_dict()}, indent=2, ensure_ascii=False))
    return 0 if val.passed else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "packs":
        return _cmd_packs()
    if args.cmd == "check-solvers":
        return _cmd_check_solvers()
    if args.cmd == "export-harbor":
        return _cmd_export_harbor(args)
    _ensure_repo_on_syspath()
    if args.cmd == "generate":
        from pipelines.generate import run_generate_pipeline

        fams = [t.strip() for t in args.families.split(",") if t.strip()] if args.families else None
        sids = [t.strip() for t in args.seed_ids.split(",") if t.strip()] if args.seed_ids else None
        _, summary = run_generate_pipeline(
            pack=args.pack, domain=args.domain, domain_description=args.domain_description,
            mode=args.mode, track=args.track, families=fams, seed_ids=sids, num_tasks=args.num_tasks,
            seed=int(args.seed), max_rounds=int(args.max_rounds), export_harbor=bool(args.export_harbor),
            external_solvers=bool(args.external_solvers), codex_audit=bool(args.codex_audit),
            run_ruler=bool(args.run_ruler), out_dir=args.out_dir,
        )
        print(json.dumps({"ok": True, **summary}, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "evolve":
        from pipelines.evolve import run_evolve_pipeline

        rep = run_evolve_pipeline(
            out_dir=args.out_dir, family=args.family, track=args.track,
            train_seed=int(args.train_seed), heldout_seed=int(args.heldout_seed),
            train_task_dir=args.train_task_dir, heldout_task_dir=args.heldout_task_dir,
            max_calls=int(args.max_calls), timeout_sec=float(args.timeout_sec),
            model=args.model, reasoning_effort=args.reasoning_effort,
            evolve_outer=bool(args.evolve_outer), dry_run=bool(args.dry_run),
        )
        print(json.dumps({"ok": rep["ok"], "out_dir": rep["out_dir"], "summary": rep["summary"]}, indent=2))
        return 0
    if args.cmd == "benchmark":
        from pipelines.benchmark import run_benchmark_pipeline

        arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else None
        rep = run_benchmark_pipeline(
            out_dir=args.out_dir, arms=arms, workers=int(args.workers), max_calls=int(args.max_calls),
            timeout_sec=float(args.timeout_sec), model=args.model, resume=bool(args.resume),
            dry_run=bool(args.dry_run), include_outer_ab=bool(args.include_outer_ab),
        )
        print(json.dumps({"ok": rep["ok"], "out_dir": rep["out_dir"], "arms": list(rep["arms"].keys()), "side_bonus": rep["side_bonus"]}, indent=2))
        return 0
    if args.cmd == "generation":
        from pipelines.run_generation import run_generation_pipeline

        rep = run_generation_pipeline(
            domain=args.domain, generations=int(args.generations), tasks_per_gen=int(args.tasks_per_gen),
            seed=int(args.seed), max_calls=int(args.max_calls), timeout_sec=float(args.timeout_sec),
            model=args.model, reasoning_effort=args.reasoning_effort, codex_bin=args.codex_bin,
            evolve_outer=bool(args.evolve_outer), out_dir=args.out_dir, dry_run=bool(args.dry_run),
        )
        print(json.dumps({k: rep[k] for k in ("ok", "domain", "dry_run", "num_generations", "commons_phase_locked", "final_trunk_branch", "final_outer_id", "sleep_triggered_generations", "coverage_boundary") if k in rep}, indent=2))
        return 0 if rep["ok"] else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
