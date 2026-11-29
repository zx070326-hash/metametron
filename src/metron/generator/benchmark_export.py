"""Deterministic JSON + human-readable Markdown exporter for Benchmark #1 (`Metron-Frontier Bench`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from metron.generator.schema import (
    ALL_CHALLENGE_AXES,
    DIFFICULTY_TIER_ORDER,
    FrontierBenchmark,
    GeneratedTask,
    compute_benchmark_digest,
)


def benchmark_to_json_dict(
    benchmark: FrontierBenchmark,
    *,
    include_timestamps: bool = False,
    include_baseline_candidates: bool = False,
) -> dict[str, Any]:
    """Convert a `FrontierBenchmark` to a deterministic JSON-serializable dictionary."""
    return benchmark.to_dict(
        include_timestamps=include_timestamps,
        include_baseline_candidates=include_baseline_candidates,
    )


def benchmark_to_json_str(
    benchmark: FrontierBenchmark,
    *,
    include_timestamps: bool = False,
    include_baseline_candidates: bool = False,
) -> str:
    """Serialize a `FrontierBenchmark` to deterministic formatted JSON."""
    payload = benchmark_to_json_dict(
        benchmark,
        include_timestamps=include_timestamps,
        include_baseline_candidates=include_baseline_candidates,
    )
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _summarize_declarative_constraints(task: GeneratedTask) -> list[str]:
    lines: list[str] = []
    for cname, cbody in sorted(task.spec.constraints.items()):
        if not isinstance(cbody, dict):
            continue
        op = cbody.get("op")
        val = cbody.get("value")
        desc = cbody.get("descriptor") or cname
        src = cbody.get("source", "")
        if op is not None:
            lines.append(f"`{cname}`: `{desc} {op} {val!r}` *(source={src})*")
        else:
            lines.append(f"`{cname}` = `{val!r}` *(source={src})*")
    return lines


def render_benchmark_markdown(benchmark: FrontierBenchmark) -> str:
    """Render a publication-grade Markdown summary (`summary.md`) for Metron-Frontier Bench."""
    lines: list[str] = []
    lines.append(f"# {benchmark.name} (`{benchmark.benchmark_id}`)")
    lines.append("")
    lines.append(f"- **Version**: `{benchmark.version}`")
    lines.append(f"- **Deterministic Digest**: `{benchmark.benchmark_digest}`")
    lines.append(f"- **Verified Tasks**: `{benchmark.total_tasks}`")
    lines.append(f"- **Rejected Proposals (Quality-Gated)**: `{benchmark.rejected_count}`")
    if benchmark.metadata:
        mode = benchmark.metadata.get("mode", "unknown")
        lines.append(f"- **Generation Mode**: `{mode}`")
    lines.append("")

    # 1. Domain Breakdown
    lines.append("## 1. Coverage by Physics Domain")
    lines.append("")
    lines.append("| Domain Pack | Verified Tasks |")
    lines.append("|---|---:|")
    for dom, cnt in sorted(benchmark.domain_stats.items()):
        lines.append(f"| `{dom}` | {cnt} |")
    if not benchmark.domain_stats:
        lines.append("| *(none)* | 0 |")
    lines.append("")

    # 2. Challenge Axis Breakdown
    lines.append("## 2. Coverage by Challenge Axis")
    lines.append("")
    lines.append("| Challenge Axis | Verified Tasks |")
    lines.append("|---|---:|")
    for ax in ALL_CHALLENGE_AXES:
        cnt = benchmark.axis_stats.get(ax.value, 0)
        lines.append(f"| `{ax.value}` | {cnt} |")
    lines.append("")

    # 3. Difficulty Tier Breakdown
    lines.append("## 3. Coverage by Difficulty Tier")
    lines.append("")
    lines.append("| Difficulty Tier | Verified Tasks |")
    lines.append("|---|---:|")
    for tier in DIFFICULTY_TIER_ORDER:
        cnt = benchmark.tier_stats.get(tier.value, 0)
        lines.append(f"| `{tier.value}` | {cnt} |")
    lines.append("")

    # 4. Quality Gate Audit Summary
    lines.append("## 4. Quality Gate Audit Summary")
    lines.append("")
    n_solvable = sum(1 for t in benchmark.tasks if t.gate_report.solvable)
    n_nontrivial = sum(1 for t in benchmark.tasks if t.gate_report.nontrivial)
    n_unique = sum(1 for t in benchmark.tasks if not t.gate_report.duplicate)
    total_probes = sum(t.gate_report.probe_attempts for t in benchmark.tasks)
    total_oracle = sum(t.gate_report.oracle_calls_used for t in benchmark.tasks)
    lines.append(
        f"- **Solvable (non-empty feasible region verified)**: `{n_solvable}/{benchmark.total_tasks}`"
    )
    lines.append(
        f"- **Non-Trivial (seed/shortcut baseline fails)**: `{n_nontrivial}/{benchmark.total_tasks}`"
    )
    lines.append(
        f"- **Deduplicated (`spec_digest` + `constraint_signature`)**: `{n_unique}/{benchmark.total_tasks}`"
    )
    lines.append(
        f"- **Bounded Gate Probes Executed**: `{total_probes}` (Reference Oracle calls: `{total_oracle}`)"
    )
    if benchmark.rejection_breakdown:
        parts = ", ".join(
            f"`{k}={v}`" for k, v in sorted(benchmark.rejection_breakdown.items())
        )
        lines.append(f"- **Rejected Breakdown**: {parts}")
    lines.append("")

    # 5. Task Catalog Table
    lines.append("## 5. Verified Frontier Task Catalog")
    lines.append("")
    lines.append(
        "| # | Task ID | Domain | Axis | Tier | Spec Digest | Baseline Faults | Feasible Probes |"
    )
    lines.append("|---:|---|---|---|---|---|---|---:|")
    for idx, task in enumerate(benchmark.tasks, start=1):
        gr = task.gate_report
        faults_str = ", ".join(gr.baseline_faults) if gr.baseline_faults else "TARGET_NOT_MET"
        spec_short = task.spec.spec_digest[:20]
        lines.append(
            f"| {idx} | `{task.task_id}` | `{task.domain_id}` | `{task.axis.value}` "
            f"| `{task.tier.value}` | `{spec_short}...` | `{faults_str}` "
            f"| {gr.probe_feasible_count}/{gr.probe_attempts} |"
        )
    lines.append("")

    # 6. Per-Task Scientific Details
    lines.append("## 6. Per-Task Specifications & Gate Evidence")
    lines.append("")
    for idx, task in enumerate(benchmark.tasks, start=1):
        gr = task.gate_report
        lines.append(f"### {idx}. `{task.task_id}` ({task.domain_id} · {task.tier.value})")
        lines.append("")
        lines.append(f"- **Title**: {task.spec.title}")
        lines.append(f"- **Axis**: `{task.axis.value}` | **Mutator**: `{task.mutator_name}`")
        lines.append(f"- **Spec Digest**: `{task.spec.spec_digest}`")
        lines.append(f"- **Parent Spec Digest**: `{task.parent_spec_digest}`")
        lines.append(f"- **Constraint Signature**: `{task.constraint_signature}`")
        lines.append(f"- **Rationale**: {task.rationale}")
        if task.spec.objectives.get("target_primary") is not None:
            pname = (task.spec.objectives.get("primary") or {}).get("name", "primary")
            pdir = (task.spec.objectives.get("primary") or {}).get("direction", "higher")
            cmp_sym = ">=" if pdir == "higher" else "<="
            lines.append(
                f"- **Target Primary**: `{pname} {cmp_sym} {task.spec.objectives['target_primary']}`"
            )
        if task.spec.robustness_spec:
            rob_items = ", ".join(
                f"`{k}={v}`" for k, v in sorted(task.spec.robustness_spec.items())
            )
            lines.append(f"- **Robustness Spec (`CORE_F05`)**: {rob_items}")
        lines.append(
            f"- **Gate Verdict**: `passed={gr.passed}`, `solvable={gr.solvable}`, "
            f"`nontrivial={gr.nontrivial}`, `baseline_passed={gr.baseline_passed}`, "
            f"`probes={gr.probe_feasible_count}/{gr.probe_attempts}`, "
            f"`best_feasible_primary={gr.feasible_probe_primary_best}`"
        )
        c_lines = _summarize_declarative_constraints(task)
        if c_lines:
            lines.append("- **Active Constraints**:")
            for cl in c_lines:
                lines.append(f"  - {cl}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def export_benchmark(
    benchmark: FrontierBenchmark,
    output_dir: str | Path,
    *,
    json_filename: str = "frontier_bench.json",
    md_filename: str = "summary.md",
    include_timestamps: bool = False,
    include_baseline_candidates: bool = False,
) -> dict[str, Path]:
    """Write deterministic JSON and Markdown summary files for `benchmark` into `output_dir`."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / json_filename
    md_path = out_path / md_filename

    json_path.write_text(
        benchmark_to_json_str(
            benchmark,
            include_timestamps=include_timestamps,
            include_baseline_candidates=include_baseline_candidates,
        ),
        encoding="utf-8",
    )
    md_path.write_text(render_benchmark_markdown(benchmark), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def load_benchmark_json(
    path: str | Path, *, verify_digest: bool = True
) -> FrontierBenchmark:
    """Load a `FrontierBenchmark` from JSON and optionally verify `benchmark_digest`."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    bench = FrontierBenchmark.from_dict(raw)
    if verify_digest:
        expected = compute_benchmark_digest(
            benchmark_id=bench.benchmark_id,
            name=bench.name,
            version=bench.version,
            tasks=bench.tasks,
        )
        if bench.benchmark_digest != expected:
            raise ValueError(
                f"FrontierBenchmark digest mismatch: recorded={bench.benchmark_digest}, "
                f"recomputed={expected}."
            )
    return bench
