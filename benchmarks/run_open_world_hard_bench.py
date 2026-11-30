"""Run Open-World Hard Metamaterial Benchmark Generation with Live Bare-LLM Probing.

Generates method-neutral, 5-gate physics-audited, witness-guaranteed metamaterial
frontier tasks across 4 distinct physics subdomains (phononic Bloch bandgaps,
dispersive thermal-photonic selective stacks, Timoshenko auxetic re-entrant
lattices, and coupled thermoviscous ventilated acoustic metasurfaces), optionally
stress-tested live against a REAL bare frontier LLM (`codex` / `claude`) in
strict zero-tool single-pass mode.

Outputs cleanly under `--output-dir` (default: `runs/open_world_metamaterial_bench`):
  - `benchmark.json`        (public benchmark; strictly ZERO `witness_solution` leakage!)
  - `sealed_witnesses.json` (private existence witnesses + margins for reproducibility audit)
  - `summary.md`            (full difficulty profile, bare-LLM pass@k, and 5-gate audit table)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from metron.generator.open_world import (  # noqa: E402
    CLIBareLLMProbe,
    DifficultyTier,
    HardnessConfig,
    HeuristicBareProber,
    OpenWorldMetamaterialFactory,
)


def build_cli_probe(probe_kind: str, model: str | None, timeout_sec: float) -> CLIBareLLMProbe | HeuristicBareProber:
    if probe_kind == "heuristic":
        return HeuristicBareProber()
    if probe_kind == "codex":
        cmd = [
            "/Users/alienation/.local/bin/codex",
            "exec",
            "--skip-git-repo-check",
            "--ephemeral",
            "--trust",
            "--sandbox",
            "read-only",
            "-c",
            'model_reasoning_effort="low"',
        ]
        if model:
            cmd.extend(["-m", model])
        cmd.append("{prompt}")
        return CLIBareLLMProbe(
            command_template=cmd,
            backend_name=f"bare_codex:{model or 'gpt-6.2-astra'}",
            timeout_sec=timeout_sec,
            verify_timeout_sec=20.0,
            pass_prompt_via_stdin=False,
        )
    if probe_kind == "claude":
        cmd = [
            "/Users/alienation/.local/bin/claude",
            "-p",
            "--tools",
            "",
            "--",
            "{prompt}",
        ]
        if model:
            cmd = [
                "/Users/alienation/.local/bin/claude",
                "-p",
                "--model",
                model,
                "--tools",
                "",
                "--",
                "{prompt}",
            ]
        return CLIBareLLMProbe(
            command_template=cmd,
            backend_name=f"bare_claude:{model or 'default'}",
            timeout_sec=timeout_sec,
            verify_timeout_sec=20.0,
            pass_prompt_via_stdin=False,
        )
    raise ValueError(f"Unsupported --probe kind: {probe_kind!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Open-World Hard Metamaterial Benchmark")
    parser.add_argument(
        "--probe",
        choices=("codex", "claude", "heuristic"),
        default="codex",
        help="Bare-LLM probe backend (codex / claude for real live bare probing, or heuristic).",
    )
    parser.add_argument("--model", default=None, help="Optional model override for CLI probe.")
    parser.add_argument("--num-tasks", type=int, default=4, help="Number of hard tasks to synthesize.")
    parser.add_argument("--shots", type=int, default=2, help="Bare-LLM shots per task per round.")
    parser.add_argument("--max-rounds", type=int, default=2, help="Max hardness escalation rounds.")
    parser.add_argument("--timeout", type=float, default=90.0, help="Timeout per bare-LLM shot (sec).")
    parser.add_argument(
        "--concepts",
        default=str(REPO_ROOT / "runs" / "open_world_metamaterial_bench" / "frontier_concepts.json"),
        help="Path to external literature concepts JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "runs" / "open_world_metamaterial_bench"),
        help="Output directory for benchmark.json, sealed_witnesses.json, and summary.md.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic generation seed.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    probe = build_cli_probe(args.probe, args.model, args.timeout)
    concepts_path = Path(args.concepts)
    out_dir = Path(args.output_dir)

    factory = OpenWorldMetamaterialFactory(
        concepts_json_path=concepts_path if concepts_path.is_file() else None,
        bare_probe=probe,
        target_tier=DifficultyTier.T4_FRONTIER,
        target_max_bare_pass=0.0,
        target_max_random_pass=0.02,
        max_rounds=args.max_rounds,
        bare_shots=args.shots,
        audit_random_samples=64,
        local_opt_budget=20,
        seed=args.seed,
    )

    bench = factory.generate_benchmark(
        num_tasks=args.num_tasks,
        benchmark_id="metamat_open_world_hard_v1",
        name="Open-World Hard Metamaterial Frontier Benchmark v1",
        version="1.0.0",
        initial_hardness=HardnessConfig(
            hardness_level=2,
            target_tightness=0.82,
            perturbation_frac=0.06,
            n_coupled_objectives=3,
        ),
        output_dir=out_dir,
    )
    elapsed = time.perf_counter() - t0

    print(
        json.dumps(
            {
                "benchmark_id": bench.benchmark_id,
                "benchmark_digest": bench.benchmark_digest,
                "probe_backend": probe.backend_name,
                "num_tasks": len(bench.tasks),
                "elapsed_sec": round(elapsed, 2),
                "tasks": [
                    {
                        "task_id": t.task_id,
                        "subdomain": t.subdomain,
                        "tier": t.tier.value,
                        "bare_llm_pass_at_k": t.difficulty_profile.bare_llm_pass_at_k,
                        "bare_llm_shots": t.difficulty_profile.bare_llm_shots,
                        "bare_llm_parsed_shots": (
                            t.difficulty_profile.probe_details.get("bare_probe", {}).get("parsed_shots")
                        ),
                        "random_pass_rate": t.difficulty_profile.random_pass_rate,
                        "simple_opt_gap": t.difficulty_profile.simple_opt_gap,
                        "witness_passed": t.audit_report.g3_witness_passed,
                        "all_5_gates_passed": t.audit_report.passed,
                        "escalation_rounds": t.difficulty_profile.escalation_rounds,
                    }
                    for t in bench.tasks
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
