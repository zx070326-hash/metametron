"""Synthesize and export the 3 Compact Intrinsically-Hard Metamaterial Challenges.

Generates:
  1. `ihm_001_rcwa_diffractive_metagrating` (11 params · 1D Full-Wave RCWA with Li TM rule)
  2. `ihm_002_elastodynamic_psv_oblique_metamaterial` (10 params · 4x4 Coupled Oblique P-SV S-Matrix)
  3. `ihm_003_nonlinear_bistable_snapthrough` (10 params · 2D Corotational Nonlinear FEM + Bifurcation)

Exports public `benchmark.json` (zero witness leakage), `sealed_witnesses.json`,
and `summary.md` under `runs/intrinsic_hard_metamaterial_bench/`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from metron.generator.open_world.bare_llm_probe import PhysicsDifficultyCalibrator  # noqa: E402
from metron.generator.open_world.intrinsic_hard_templates import (  # noqa: E402
    INTRINSIC_HARD_FAMILIES,
    synthesize_intrinsic_hard_family,
)
from metron.generator.open_world.physics_templates import HardnessConfig  # noqa: E402
from metron.generator.open_world.schema import (  # noqa: E402
    DifficultyTier,
    ObjectiveDifficultyProfile,
    OpenWorldBenchmark,
    OpenWorldTask,
    export_open_world_benchmark,
)
from metron.generator.open_world.verifier_audit import (  # noqa: E402
    audit_verifier_package,
    run_verifier_single,
)


def main() -> None:
    t0 = time.perf_counter()
    calibrator = PhysicsDifficultyCalibrator(random_samples=64, local_opt_budget=24, timeout_sec=20.0)
    tasks: list[OpenWorldTask] = []

    hc = HardnessConfig(
        hardness_level=2,
        target_tightness=0.94,
        perturbation_frac=0.05,
        n_coupled_objectives=4,
        de_cliche_seed=1,
    )

    for idx, fam in enumerate(INTRINSIC_HARD_FAMILIES, start=1):
        ts = time.perf_counter()
        seed = 20260 + idx * 101
        draft = synthesize_intrinsic_hard_family(fam, concepts=(), hardness=hc, seed=seed)
        audit = audit_verifier_package(
            draft.verifier_source,
            draft.candidate_schema,
            draft.witness_solution,
            random_samples=64,
            seed=seed,
            timeout_sec=25.0,
        )
        assert audit.passed, f"5-gate audit failed for {fam}: {audit.reasons}"
        w_eval = run_verifier_single(
            draft.verifier_source,
            draft.witness_solution,
            timeout_sec=25.0,
            skip_ast_check=True,
        )
        witness_report = w_eval.get("report", {})
        cal = calibrator.calibrate(
            draft.verifier_source,
            draft.candidate_schema,
            draft.witness_solution,
            witness_report=witness_report,
            precomputed_random_pass_rate=audit.random_pass_rate,
            seed=seed,
        )
        profile = ObjectiveDifficultyProfile(
            bare_llm_pass_at_k=0.0,
            bare_llm_shots=0,
            random_pass_rate=cal.random_pass_rate,
            simple_opt_gap=cal.simple_opt_gap,
            perturbation_drop_rel=cal.perturbation_drop_rel,
            escalation_rounds=0,
            probe_backend="pending_gpt62sol_10call_eval",
            probe_details={"physics_calibration": cal.details},
        )
        task_id = f"ihm_{idx:03d}_{fam}"
        task = OpenWorldTask(
            task_id=task_id,
            title=draft.title,
            subdomain=draft.subdomain,
            concept_tags=draft.concept_tags,
            literature_anchors=draft.literature_anchors,
            problem_statement=draft.problem_statement,
            candidate_schema=draft.candidate_schema,
            verifier_source=draft.verifier_source,
            witness_solution=draft.witness_solution,
            witness_report=witness_report,
            audit_report=audit,
            difficulty_profile=profile,
            tier=DifficultyTier.T4_FRONTIER,
            metadata={"family_id": fam, "hardness": hc.to_dict()},
        )
        tasks.append(task)
        print(
            f"[SYNTH OK] {task_id} | 5-gate=PASS | margin={audit.witness_margin:.4f} | "
            f"random={audit.random_pass_rate:.4f} | simple_opt_gap={cal.simple_opt_gap:.4f} | "
            f"elapsed={time.perf_counter()-ts:.1f}s",
            flush=True,
        )

    bench = OpenWorldBenchmark(
        benchmark_id="metamat_intrinsic_hard_v1",
        name="Compact Intrinsically-Hard Metamaterial Frontier Benchmark v1",
        version="1.0.0",
        tasks=tuple(tasks),
        rejected_count=0,
        metadata={"elapsed_sec": round(time.perf_counter() - t0, 2)},
    )
    out_dir = REPO_ROOT / "runs" / "intrinsic_hard_metamaterial_bench"
    paths = export_open_world_benchmark(bench, out_dir)
    print(
        json.dumps(
            {
                "benchmark_id": bench.benchmark_id,
                "benchmark_digest": bench.benchmark_digest,
                "num_tasks": len(bench.tasks),
                "exported": {k: str(v) for k, v in paths.items()},
                "total_elapsed_sec": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
