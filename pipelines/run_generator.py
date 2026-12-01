"""Unified Generator v3 Benchmark Pipeline (`pipelines/run_generator.py`).

Supports all 4 active synthesis modes across both Track A (`whitebox_multifidelity`)
and Track B (`blackbox_discovery`), with optional:
  - 5-gate isolated physical audit (G1-G5) + zero-LLM black-box calibration
  - AST structural & concept deduplication (`ASTDeduplicationGate`)
  - Community physics solver cross-validation (`torcwa`, `skfem`)
  - Standard `laude-institute/harbor` v1.0 task export & leakage validation (`--export-harbor`)
  - Single-family `CodexTaskAuditor` self-audit (`--codex-audit`)
  - Live `CodingAgentRulerProbe` calibration (`--run-ruler --ruler-timeout 900`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from metron.generator import (  # noqa: E402
    DEFAULT_RULER_TIMEOUT_SEC,
    FRONTIER_PHYSICS_FAMILIES,
    HUMAN_SCIENTIST_GOLDEN_SEEDS,
    TRACK_BLACKBOX_DISCOVERY,
    TRACK_WHITEBOX_MULTIFIDELITY,
    VALID_SOLVER_BACKENDS,
    VALID_TRACKS,
    WHITEBOX_2D_PHYSICS_FAMILIES,
    ASTDeduplicationGate,
    CodexOpenWorldSynthesizer,
    CodexTaskAuditor,
    CodingAgentRulerProbe,
    ExternalTaskSynthesizer,
    HardnessConfig,
    OpenWorldBenchmark,
    OpenWorldMetamaterialFactory,
    get_golden_seed_by_id,
    validate_harbor_task_dir,
)


def _csv_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def run_generator_pipeline(
    *,
    mode: str = "engines",
    track: str | None = None,
    families: list[str] | None = None,
    seed_ids: list[str] | None = None,
    num_tasks: int | None = None,
    solver_backend: str = "numpy",
    seed: int = 42,
    max_rounds: int = 1,
    export_harbor: bool = False,
    codex_audit: bool = False,
    run_ruler: bool = False,
    ruler_timeout: float = DEFAULT_RULER_TIMEOUT_SEC,
    ruler_max_calls: int = 10,
    external_solvers: bool = False,
    enable_dedup: bool = False,
    out_dir: str | Path = "runs/generator_v3",
) -> tuple[OpenWorldBenchmark, dict[str, Any]]:
    """Run Generator v3 end-to-end and export benchmark + optional Harbor tasks."""
    if mode not in ("engines", "seed-grounded", "paper-free", "whitebox-2d"):
        raise ValueError(f"Unsupported mode {mode!r}")
    if solver_backend not in VALID_SOLVER_BACKENDS:
        raise ValueError(f"Unsupported solver_backend {solver_backend!r}")

    eff_track = track or (
        TRACK_WHITEBOX_MULTIFIDELITY
        if mode in ("whitebox-2d", "seed-grounded", "paper-free")
        else TRACK_BLACKBOX_DISCOVERY
    )
    if eff_track not in VALID_TRACKS:
        raise ValueError(f"Unsupported track {eff_track!r}")

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    harbor_dir = (out_path / "harbor") if export_harbor else None

    auditor = CodexTaskAuditor() if codex_audit else None
    ruler = (
        CodingAgentRulerProbe(
            timeout_sec=float(ruler_timeout),
            max_calls=int(ruler_max_calls),
        )
        if run_ruler
        else None
    )
    dedup_gate = (
        ASTDeduplicationGate(include_builtin_engines=True)
        if (enable_dedup or mode in ("seed-grounded", "paper-free"))
        else None
    )

    external_hooks: dict[str, ExternalTaskSynthesizer] = {}
    selected_families: list[str] = []
    profile = "frontier_v2"

    if mode == "engines":
        selected_families = list(families) if families else list(FRONTIER_PHYSICS_FAMILIES)
        eff_num = int(num_tasks) if num_tasks is not None else len(selected_families)
    elif mode == "whitebox-2d":
        profile = "whitebox_2d"
        selected_families = list(families) if families else list(WHITEBOX_2D_PHYSICS_FAMILIES)
        eff_num = int(num_tasks) if num_tasks is not None else len(selected_families)
    elif mode == "seed-grounded":
        target_ids = list(seed_ids) if seed_ids else [gs.seed_id for gs in HUMAN_SCIENTIST_GOLDEN_SEEDS[:2]]
        for sid in target_ids:
            gs = get_golden_seed_by_id(sid)
            if gs is None:
                raise KeyError(f"Unknown golden seed_id {sid!r}")
            hook_name = f"seed_{sid}"
            external_hooks[hook_name] = CodexOpenWorldSynthesizer(
                golden_seed=gs,
                mode="seed_grounded",
                track=eff_track,
                solver_backend=solver_backend,
                dedup_gate=dedup_gate,
            )
            selected_families.append(hook_name)
        eff_num = int(num_tasks) if num_tasks is not None else len(selected_families)
    else:  # paper-free
        eff_num = int(num_tasks) if num_tasks is not None else 1
        for idx in range(eff_num):
            hook_name = f"paper_free_{idx + 1:02d}"
            external_hooks[hook_name] = CodexOpenWorldSynthesizer(
                mode="paper_free_autonomous",
                track=eff_track,
                solver_backend=solver_backend,
                dedup_gate=dedup_gate,
            )
            selected_families.append(hook_name)

    factory = OpenWorldMetamaterialFactory(
        coding_agent_probe=ruler,
        coding_agent_max_calls=int(ruler_max_calls),
        track=eff_track,
        run_external_solver_validation=bool(external_solvers),
        ast_dedup_gate=dedup_gate if mode in ("seed-grounded", "paper-free") else None,
        enable_ast_dedup=bool(enable_dedup),
        codex_auditor=auditor,
        require_codex_audit=bool(codex_audit),
        profile=profile,
        max_rounds=int(max_rounds),
        seed=int(seed),
        external_hooks=external_hooks or None,
        timeout_sec=60.0 if mode == "whitebox-2d" else 25.0,
    )

    init_hardness = (
        HardnessConfig(hardness_level=2, target_tightness=0.95, perturbation_frac=0.04, n_coupled_objectives=5)
        if mode == "whitebox-2d"
        else None
    )

    bench = factory.generate_benchmark(
        num_tasks=eff_num,
        families=selected_families,
        benchmark_id=f"metron_gen_v3_{mode.replace('-', '_')}",
        name=f"Metron Generator v3 ({mode} / {eff_track})",
        version="3.0.0",
        initial_hardness=init_hardness,
        output_dir=out_path,
        harbor_output_dir=harbor_dir,
    )

    harbor_validations: dict[str, dict[str, Any]] = {}
    if harbor_dir is not None:
        for task in bench.tasks:
            tdir = harbor_dir / task.task_id
            if tdir.is_dir():
                vrep = validate_harbor_task_dir(tdir, witness_solution=task.witness_solution)
                harbor_validations[task.task_id] = vrep.to_dict()

    report_summary = {
        "mode": mode,
        "track": eff_track,
        "benchmark_id": bench.benchmark_id,
        "benchmark_digest": bench.benchmark_digest,
        "total_tasks": bench.total_tasks,
        "rejected_count": bench.rejected_count,
        "tier_stats": bench.tier_stats,
        "output_dir": str(out_path),
        "harbor_dir": str(harbor_dir) if harbor_dir is not None else None,
        "harbor_validations": harbor_validations,
    }
    (out_path / "pipeline_summary.json").write_text(
        json.dumps(report_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return bench, report_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Metron Generator v3 Unified Pipeline (Dual-Track + Harbor v1.0)."
    )
    parser.add_argument(
        "--mode",
        choices=("engines", "seed-grounded", "paper-free", "whitebox-2d"),
        default="engines",
        help="Synthesis mode: built-in Frontier v2 engines, 2D White-Box torcwa RCWA, seed-grounded, or paper-free.",
    )
    parser.add_argument(
        "--track",
        choices=VALID_TRACKS,
        default=None,
        help="Benchmark track override (`whitebox_multifidelity` or `blackbox_discovery`).",
    )
    parser.add_argument(
        "--families",
        type=str,
        default=None,
        help="Comma-separated engine family IDs (for `--mode engines` or `--mode whitebox-2d`).",
    )
    parser.add_argument(
        "--seed-ids",
        type=str,
        default=None,
        help="Comma-separated GoldenSeed IDs (for `--mode seed-grounded`).",
    )
    parser.add_argument("--num-tasks", type=int, default=None, help="Number of tasks to synthesize.")
    parser.add_argument(
        "--solver-backend",
        choices=VALID_SOLVER_BACKENDS,
        default="numpy",
        help="Target solver backend hint for LLM synthesis modes (`numpy`, `torcwa`, `skfem`).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rounds", type=int, default=1)
    parser.add_argument("--export-harbor", action="store_true", help="Export and validate Harbor v1.0 tasks.")
    parser.add_argument("--codex-audit", action="store_true", help="Run CodexTaskAuditor self-audit.")
    parser.add_argument("--run-ruler", action="store_true", help="Run CodingAgentRulerProbe calibration.")
    parser.add_argument("--ruler-timeout", type=float, default=DEFAULT_RULER_TIMEOUT_SEC)
    parser.add_argument("--ruler-max-calls", type=int, default=10)
    parser.add_argument("--external-solvers", action="store_true", help="Run external solver cross-validation.")
    parser.add_argument("--dedup", action="store_true", help="Enable AST structural deduplication gate.")
    parser.add_argument("--out-dir", type=str, default="runs/generator_v3")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _, summary = run_generator_pipeline(
        mode=args.mode,
        track=args.track,
        families=_csv_list(args.families) or None,
        seed_ids=_csv_list(args.seed_ids) or None,
        num_tasks=args.num_tasks,
        solver_backend=args.solver_backend,
        seed=args.seed,
        max_rounds=args.max_rounds,
        export_harbor=bool(args.export_harbor),
        codex_audit=bool(args.codex_audit),
        run_ruler=bool(args.run_ruler),
        ruler_timeout=float(args.ruler_timeout),
        ruler_max_calls=int(args.ruler_max_calls),
        external_solvers=bool(args.external_solvers),
        enable_dedup=bool(args.dedup),
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
