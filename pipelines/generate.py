"""Official Pipeline 1: Dual-Track Harbor `TaskOracle` Generator (`pipelines/generate.py`).

Synthesizes, 5-gate audits (`G1`-`G5`), optionally cross-validates (`torcwa`, `skfem`),
and exports Harbor v1.0 Track A (`whitebox_multifidelity`) / Track B (`blackbox_discovery`)
benchmarks backed by asymmetric Domain Packs (`packs/<domain>/{public, private}`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from metron.generator import (  # noqa: E402
    DEFAULT_RULER_TIMEOUT_SEC,
    FRONTIER_PHYSICS_FAMILIES,
    HUMAN_SCIENTIST_GOLDEN_SEEDS,
    PDE_SKFEM_PHYSICS_FAMILIES,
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
from metron.packs import (  # noqa: E402
    GeneratorDomainPack,
    generic_generator_pack,
    load_generator_pack,
)


def _csv_list(raw: str | None) -> list[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()] if raw else []


def _resolve_pack(pack: str, domain: str | None, description: str) -> GeneratorDomainPack:
    if domain and domain.strip():
        return generic_generator_pack(domain.strip(), description=description)
    if pack == "open":
        return generic_generator_pack("open_scientific_domain", description=description)
    return load_generator_pack(pack)


def run_generate_pipeline(
    *,
    pack: str = "metamaterials",
    domain: str | None = None,
    domain_description: str = "",
    mode: str = "engines",
    track: str | None = None,
    families: list[str] | None = None,
    seed_ids: list[str] | None = None,
    num_tasks: int | None = None,
    solver_backend: str | None = None,
    seed: int = 42,
    max_rounds: int = 1,
    export_harbor: bool = False,
    codex_audit: bool = False,
    run_ruler: bool = False,
    ruler_timeout: float = DEFAULT_RULER_TIMEOUT_SEC,
    ruler_max_calls: int = 10,
    external_solvers: bool = False,
    enable_dedup: bool = False,
    out_dir: str | Path = "runs/generated_benchmark",
) -> tuple[OpenWorldBenchmark, dict[str, Any]]:
    """Run Metron v3 `TaskOracle` generation across `metamaterials`, `pde_topology`, or open domains."""
    if mode not in ("engines", "whitebox-2d", "seed-grounded", "paper-free"):
        raise ValueError(f"Unsupported mode {mode!r}")

    dom_pack = _resolve_pack(pack, domain, domain_description)
    eff_mode = "paper-free" if (mode == "engines" and not dom_pack.engine_ids and not families) else mode
    eff_backend = solver_backend or ("skfem" if dom_pack.domain_id == "pde_topology" else "numpy")
    if eff_backend not in VALID_SOLVER_BACKENDS:
        raise ValueError(f"Unsupported solver_backend {eff_backend!r}")

    eff_track = track or (
        TRACK_WHITEBOX_MULTIFIDELITY
        if (eff_mode in ("whitebox-2d", "seed-grounded", "paper-free") or dom_pack.domain_id != "metamaterials")
        else TRACK_BLACKBOX_DISCOVERY
    )
    if eff_track not in VALID_TRACKS:
        raise ValueError(f"Unsupported track {eff_track!r}")

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    harbor_dir = (out_path / "harbor") if export_harbor else None
    auditor = CodexTaskAuditor(domain_context=dom_pack) if codex_audit else None
    ruler = CodingAgentRulerProbe(timeout_sec=float(ruler_timeout), max_calls=int(ruler_max_calls)) if run_ruler else None
    dedup_gate = ASTDeduplicationGate(include_builtin_engines=True) if (enable_dedup or eff_mode in ("seed-grounded", "paper-free")) else None

    external_hooks: dict[str, ExternalTaskSynthesizer] = {}
    selected_families: list[str] = []
    profile = "frontier_v2"

    if eff_mode == "engines":
        selected_families = list(families) if families else (
            list(PDE_SKFEM_PHYSICS_FAMILIES) if dom_pack.domain_id == "pde_topology"
            else (list(FRONTIER_PHYSICS_FAMILIES) if dom_pack.domain_id == "metamaterials" else list(dom_pack.engine_ids))
        )
        eff_num = int(num_tasks) if num_tasks is not None else len(selected_families)
    elif eff_mode == "whitebox-2d":
        profile = "whitebox_2d"
        selected_families = list(families) if families else (
            list(PDE_SKFEM_PHYSICS_FAMILIES) if dom_pack.domain_id == "pde_topology" else list(WHITEBOX_2D_PHYSICS_FAMILIES)
        )
        eff_num = int(num_tasks) if num_tasks is not None else len(selected_families)
    elif eff_mode == "seed-grounded":
        seed_pool = dom_pack.seeds if dom_pack.seeds else HUMAN_SCIENTIST_GOLDEN_SEEDS
        target_ids = list(seed_ids) if seed_ids else [gs.seed_id for gs in seed_pool[:2]]
        for sid in target_ids:
            gs = dom_pack.get_seed(sid) or get_golden_seed_by_id(sid)
            if gs is None:
                raise KeyError(f"Unknown golden seed_id {sid!r} for pack {dom_pack.domain_id!r}")
            hook = f"seed_{sid}"
            external_hooks[hook] = CodexOpenWorldSynthesizer(
                golden_seed=gs, domain_context=dom_pack, mode="seed_grounded",
                track=eff_track, solver_backend=eff_backend, dedup_gate=dedup_gate,
            )
            selected_families.append(hook)
        eff_num = int(num_tasks) if num_tasks is not None else len(selected_families)
    else:
        eff_num = int(num_tasks) if num_tasks is not None else 1
        for idx in range(eff_num):
            hook = f"paper_free_{dom_pack.domain_id}_{idx + 1:02d}"
            external_hooks[hook] = CodexOpenWorldSynthesizer(
                domain_context=dom_pack, mode="paper_free_autonomous",
                track=eff_track, solver_backend=eff_backend, dedup_gate=dedup_gate,
            )
            selected_families.append(hook)

    factory = OpenWorldMetamaterialFactory(
        domain_context=dom_pack, coding_agent_probe=ruler, coding_agent_max_calls=int(ruler_max_calls),
        track=eff_track, run_external_solver_validation=bool(external_solvers),
        ast_dedup_gate=dedup_gate if eff_mode in ("seed-grounded", "paper-free") else None,
        enable_ast_dedup=bool(enable_dedup), codex_auditor=auditor, require_codex_audit=bool(codex_audit),
        profile=profile, max_rounds=int(max_rounds), seed=int(seed), external_hooks=external_hooks or None,
        timeout_sec=60.0 if (eff_mode == "whitebox-2d" or dom_pack.domain_id == "pde_topology") else 25.0,
    )
    init_h = HardnessConfig(2, 0.95, 0.04, 5) if eff_mode == "whitebox-2d" else None
    bench = factory.generate_benchmark(
        num_tasks=eff_num, families=selected_families,
        benchmark_id=f"metron_v3_{dom_pack.domain_id}_{eff_mode.replace('-', '_')}",
        name=f"Metron v3 TaskOracle Suite ({dom_pack.display_name} / {eff_mode} / {eff_track})",
        version="3.0.0", initial_hardness=init_h, output_dir=out_path, harbor_output_dir=harbor_dir,
    )

    harbor_vals: dict[str, dict[str, Any]] = {}
    if harbor_dir is not None:
        for t in bench.tasks:
            tdir = harbor_dir / t.task_id
            if tdir.is_dir():
                harbor_vals[t.task_id] = validate_harbor_task_dir(tdir, witness_solution=t.witness_solution).to_dict()

    summary = {
        "mode": eff_mode, "pack": dom_pack.domain_id, "domain_display_name": dom_pack.display_name,
        "solver_backend": eff_backend, "track": eff_track, "benchmark_id": bench.benchmark_id,
        "benchmark_digest": bench.benchmark_digest, "total_tasks": bench.total_tasks,
        "rejected_count": bench.rejected_count, "tier_stats": bench.tier_stats,
        "output_dir": str(out_path), "harbor_dir": str(harbor_dir) if harbor_dir else None,
        "harbor_validations": harbor_vals,
    }
    (out_path / "pipeline_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return bench, summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Metron v3 Dual-Track Harbor TaskOracle Generator.")
    p.add_argument("--pack", choices=("metamaterials", "pde_topology", "open"), default="metamaterials")
    p.add_argument("--domain", type=str, default=None, help="Arbitrary zero-pack open scientific domain name.")
    p.add_argument("--domain-description", type=str, default="")
    p.add_argument("--mode", choices=("engines", "whitebox-2d", "seed-grounded", "paper-free"), default="engines")
    p.add_argument("--track", choices=VALID_TRACKS, default=None)
    p.add_argument("--families", type=str, default=None, help="Comma-separated engine family IDs.")
    p.add_argument("--seed-ids", type=str, default=None, help="Comma-separated golden seed IDs.")
    p.add_argument("--num-tasks", type=int, default=None)
    p.add_argument("--solver-backend", choices=VALID_SOLVER_BACKENDS, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-rounds", type=int, default=1)
    p.add_argument("--export-harbor", action="store_true")
    p.add_argument("--codex-audit", action="store_true")
    p.add_argument("--run-ruler", action="store_true")
    p.add_argument("--ruler-timeout", type=float, default=DEFAULT_RULER_TIMEOUT_SEC)
    p.add_argument("--ruler-max-calls", type=int, default=10)
    p.add_argument("--external-solvers", action="store_true")
    p.add_argument("--enable-dedup", action="store_true")
    p.add_argument("--out-dir", type=str, default="runs/generated_benchmark")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _, summary = run_generate_pipeline(
        pack=args.pack, domain=args.domain, domain_description=args.domain_description, mode=args.mode,
        track=args.track, families=_csv_list(args.families) or None, seed_ids=_csv_list(args.seed_ids) or None,
        num_tasks=args.num_tasks, solver_backend=args.solver_backend, seed=int(args.seed),
        max_rounds=int(args.max_rounds), export_harbor=bool(args.export_harbor),
        codex_audit=bool(args.codex_audit), run_ruler=bool(args.run_ruler),
        ruler_timeout=float(args.ruler_timeout), ruler_max_calls=int(args.ruler_max_calls),
        external_solvers=bool(args.external_solvers), enable_dedup=bool(args.enable_dedup), out_dir=args.out_dir,
    )
    print(json.dumps({"ok": True, **summary}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
