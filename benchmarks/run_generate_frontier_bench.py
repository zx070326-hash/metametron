"""Generate Verified Benchmark #1 (`Metron-Frontier Bench v1`) across Mechanics & Photonics.

Runs REAL physics verification via `SpongeLatticeNM2021Pack` (2D Euler-Bernoulli buckling +
Tier-2 manufacturing/oblique-load perturbations) and `MultibandPhotonicEMCPack` (2x2 Redheffer
S-matrix optical/solar/TIR + Maxwell RF EMI + Tier-2 tolerance perturbations) through
`FrontierGeneratorPipeline` and `TaskQualityGate`.

Writes ONLY:
  - `runs/frontier_bench_v1/frontier_bench.json`
  - `runs/frontier_bench_v1/summary.md`

All temporary Metron SQLite workspaces are created inside `tempfile.TemporaryDirectory()`
and automatically removed so zero stray process files remain.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from metron.core.types import EvidenceSource, Spec
from metron.domains.multiband_photonic_emc.pack import (
    MultibandPhotonicEMCPack,
    build_default_multiband_spec,
)
from metron.domains.sponge_lattice_nm2021 import (
    SpongeLatticeNM2021Pack,
    build_paper_design,
    compute_total_volume,
)
from metron.generator import (
    ALL_CHALLENGE_AXES,
    FrontierGeneratorPipeline,
    SeedTask,
    TaskQualityGate,
    build_photonic_naive_baseline,
    export_benchmark,
    load_benchmark_json,
    seal_spec,
)

DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "frontier_bench_v1"


def build_seed_tasks() -> list[SeedTask]:
    """Build canonical seed problems spanning Mechanics (`sponge_lattice_nm2021`) and Photonics (`multiband_photonic_emc`)."""
    # 1. Mechanics seed: 2x2 Glass-Sponge Design A (Fernandes et al., Nature Materials 2021)
    des_a2 = build_paper_design("A", n_cells=2, n_subdiv=2)
    vol_a2 = compute_total_volume(
        des_a2["nodes"], des_a2["struts"], des_a2["widths"], des_a2["depth"]
    )
    sponge_seed_spec = seal_spec(
        Spec(
            spec_id="seed_sponge_nm2021_2x2",
            domain_pack_id=SpongeLatticeNM2021Pack.PACK_ID,
            title="Glass-Sponge 2x2 Buckling Lattice Seed (Fernandes et al., NM 2021)",
            objectives={
                "primary": {"name": "norm_critical_stress", "direction": "higher"},
                "template_topology": des_a2,
            },
            constraints={
                "max_volume": {
                    "value": round(vol_a2, 6),
                    "source": EvidenceSource.LITERATURE.value,
                    "citation": "Fernandes et al., Nature Materials 2021, Design A equal-mass volume",
                },
                "min_width": {
                    "value": 0.05,
                    "source": EvidenceSource.LITERATURE.value,
                },
                "max_width": {
                    "value": 0.25,
                    "source": EvidenceSource.DOMAIN_HARD_RULE.value,
                },
                "max_span_x": {"value": 4.0, "source": EvidenceSource.LITERATURE.value},
                "max_span_y": {"value": 4.0, "source": EvidenceSource.LITERATURE.value},
            },
            robustness_spec={
                "width_erosion_frac": 0.05,
                "eigenmode_imperfection_amp": 0.02,
                "nodal_imperfection_amp": 0.01,
                "load_tilt_deg": 5.0,
                "min_retention_ratio": 0.70,
                "require_perturbed_feasibility": True,
            },
            budget_limits={"max_reference_oracle_calls": 24},
        )
    )
    sponge_seed = SeedTask(
        spec=sponge_seed_spec,
        baseline_candidate=des_a2,
        metadata={"domain_family": "mechanics", "paper": "Nature Materials 2021"},
    )

    # 2. Photonics seed: Ultra-Broadband 4-Band Multiphysics Selective Structure
    photonic_seed_spec = seal_spec(
        build_default_multiband_spec(
            spec_id="seed_multiband_photonic_emc_v1",
            require_strict_delta_e_ab=True,
            require_hemi_tir=True,
            max_oracle_calls=24,
        )
    )
    photonic_seed = SeedTask(
        spec=photonic_seed_spec,
        baseline_candidate=build_photonic_naive_baseline(),
        metadata={"domain_family": "photonics_emc", "bands": "Vis+Solar+TIR+RF"},
    )

    return [sponge_seed, photonic_seed]


def generate_frontier_benchmark(
    *,
    output_dir: Path = DEFAULT_OUT_DIR,
    max_per_seed: int = 6,
) -> Path:
    t0 = time.perf_counter()
    packs = {
        SpongeLatticeNM2021Pack.PACK_ID: SpongeLatticeNM2021Pack(),
        MultibandPhotonicEMCPack.PACK_ID: MultibandPhotonicEMCPack(),
    }
    seeds = build_seed_tasks()

    gate = TaskQualityGate(
        max_probe_attempts=10,
        min_feasible_probes=1,
        run_robustness_check=True,
        allow_preflight_only_solvability=False,
    )
    pipeline = FrontierGeneratorPipeline(quality_gate=gate, seed=20261129)

    benchmark = pipeline.generate_from_seeds(
        seeds,
        domain_packs=packs,
        max_per_seed=max_per_seed,
        axes=ALL_CHALLENGE_AXES,
        benchmark_id="metron-frontier-bench-v1",
        benchmark_name="Metron-Frontier Bench v1 (Mechanics + Photonics)",
        version="1.0.0",
    )

    paths = export_benchmark(
        benchmark,
        output_dir,
        json_filename="frontier_bench.json",
        md_filename="summary.md",
        include_timestamps=False,
        include_baseline_candidates=False,
    )

    # Round-trip digest integrity verification
    reloaded = load_benchmark_json(paths["json"], verify_digest=True)
    assert reloaded.benchmark_digest == benchmark.benchmark_digest
    assert reloaded.total_tasks == benchmark.total_tasks

    wall = time.perf_counter() - t0
    print(f"Generated {benchmark.name} in {wall:.2f}s")
    print(f"  Digest        : {benchmark.benchmark_digest}")
    print(f"  Verified tasks: {benchmark.total_tasks} (rejected={benchmark.rejected_count})")
    print(f"  Domains       : {benchmark.domain_stats}")
    print(f"  Axes          : {benchmark.axis_stats}")
    print(f"  Tiers         : {benchmark.tier_stats}")
    print(f"  JSON          : {paths['json']}")
    print(f"  Markdown      : {paths['markdown']}")
    return paths["json"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate verified Metron-Frontier Bench v1 across mechanics & photonics."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for frontier_bench.json and summary.md.",
    )
    parser.add_argument(
        "--max-per-seed",
        type=int,
        default=6,
        help="Maximum verified tasks to admit per seed spec.",
    )
    args = parser.parse_args()
    generate_frontier_benchmark(output_dir=args.out_dir, max_per_seed=args.max_per_seed)


if __name__ == "__main__":
    main()
