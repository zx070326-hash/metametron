"""Open-World Metamaterial Benchmark Factory (`OpenWorldMetamaterialFactory`, Generator v2).

Unifies:
  - Pre-injected Human Scientist & Top-Journal Paper Golden Seeds (`DEFAULT_GOLDEN_SEEDS`,
    plus optional external `golden_seeds_json_path`)
  - Open-world literature concept catalog (`DEFAULT_CONCEPT_PRIMITIVES` + `concepts_json_path`)
  - 6 compact (11-12 param) high-fidelity Frontier v2 engines (`FRONTIER_PHYSICS_FAMILIES`),
    3 intrinsic hard engines, 4 legacy open-world families, AND pluggable open-world
    `ExternalTaskSynthesizer` hooks (including `CodexOpenWorldSynthesizer`)
  - G1-G5 deterministic audit + 10/60-call blind black-box & T1 surrogate-mirage calibration
  - Optional single-family `CodexTaskAuditor` self-audit and real 10-call `gpt-6.2-sol (high)`
    `CodingAgentRulerProbe`
  - Portfolio difficulty controller targeting `>= 75%` Advanced + Frontier (`T3_HARD + T4_FRONTIER`)
    with strict `benchmark.json` / `sealed_witnesses.json` anti-leakage split export.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

from metron.generator.backward_synth import (
    BackwardHardnessSynthesizer,
    SynthesisResult,
)

if TYPE_CHECKING:
    from metron.packs.loader import GeneratorDomainPack as DomainContext
from metron.generator.bare_llm_probe import BareLLMProbe
from metron.generator.codex_auditor import TaskAuditor
from metron.generator.coding_agent_probe import CodingAgentProbe
from metron.generator.dedup import ASTDeduplicationGate
from metron.generator.engines import (
    ALL_BUILTIN_SUBDOMAINS,
    FRONTIER_PHYSICS_FAMILIES,
    WHITEBOX_2D_PHYSICS_FAMILIES,
    ExternalTaskSynthesizer,
    HardnessConfig,
)
from metron.generator.harbor_export import export_harbor_benchmark
from metron.generator.schema import (
    ConceptPrimitive,
    DifficultyTier,
    GoldenSeed,
    OpenWorldBenchmark,
    OpenWorldTask,
    export_open_world_benchmark,
)
from metron.packs import load_generator_pack


def _load_seeds_file(path: str | Path) -> list[GoldenSeed]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.get("golden_seeds", raw.get("seeds", [])) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    return [GoldenSeed.from_dict(x) for x in items if isinstance(x, dict)]


def _seed_by_engine(engine_id: str, seeds: tuple[GoldenSeed, ...] | list[GoldenSeed]) -> GoldenSeed | None:
    return next((gs for gs in seeds if gs.target_engine == engine_id), None)

DEFAULT_CONCEPT_PRIMITIVES: tuple[ConceptPrimitive, ...] = (
    ConceptPrimitive(
        concept_id="bloch_bragg_laminate",
        subdomain="acoustic_phononic",
        name="Multi-Phase Bloch-Floquet Elastic Laminate",
        physics_principles=(
            "Exact 1D longitudinal transfer-matrix unimodularity det(M)=1",
            "Rytov dispersion cos(q*a)=0.5*Tr(M(omega)) with impedance-contrast Bragg stopbands",
        ),
        competing_objectives=(
            "Broad relative stopband gap-to-midgap ratio",
            "Low volumetric effective density vs high static Reuss axial modulus",
        ),
        fabrication_realities=(
            "+/-5-8% adhesive bondline and ply thickness tolerances",
            "Finite laboratory catalog of solid metals, ceramics, and structural polymers",
        ),
        literature_ref="Hussein et al., Appl. Mech. Rev. 66, 040802 (2014)",
        tags=("phononic_crystal", "bloch_floquet"),
    ),
    ConceptPrimitive(
        concept_id="coiled_space_ventilated_mpp",
        subdomain="acoustic_phononic",
        name="Asymmetric Ventilated Coiled-Space Acoustic Metasurface",
        physics_principles=(
            "Two-port asymmetric shunt transfer-matrix scattering breaking the 50% symmetric absorption bound",
            "Maa micro-perforated panel viscous impedance coupled with Stinson thermoviscous coiled channels",
        ),
        competing_objectives=(
            "Broadband low-frequency absorption and high transmission loss",
            "High open airflow ventilation area ratio within ultra-subwavelength depth (<= lambda/15)",
        ),
        fabrication_realities=(
            "3D-printing micro-pore diameter drift and folded cavity length shrinkage (+/-5-8%)",
            "Strict internal baffle wall packing inside fixed subwavelength unit-cell volume",
        ),
        literature_ref="Ghaffarivardavagh et al., Phys. Rev. B 99, 024302 (2019)",
        tags=("ventilated_acoustic", "space_coiling", "thermoviscous"),
    ),
    ConceptPrimitive(
        concept_id="dispersive_radiative_cooler",
        subdomain="thermal_radiative",
        name="Dispersive Phonon-Polariton Radiative Cooling Stack",
        physics_principles=(
            "Unconditionally stable Parratt Fresnel multilayer optics for TE and TM polarizations",
            "Si-O / Si-N Reststrahlen phonon absorption bands in 8-13 um coupled with solar Bragg reflection",
        ),
        competing_objectives=(
            "AM1.5G solar reflectance > 0.94 over realistic lossy aluminum interband dip",
            "High hemispherical and 60-deg oblique 8-13 um emissivity within <= 3 um total film budget",
        ),
        fabrication_realities=(
            "+/-6-9% thin-film sputtering/PECVD deposition thickness drift",
            "Wide-angle oblique incidence phase detuning up to 60 deg",
        ),
        literature_ref="Raman et al., Nature 515, 540-544 (2014); Fan & Li, Nat. Photonics 16 (2022)",
        tags=("radiative_cooling", "fresnel_tmm", "phonon_polariton"),
    ),
    ConceptPrimitive(
        concept_id="rib_reinforced_auxetic_lattice",
        subdomain="mechanical_architected",
        name="Rib-Reinforced Timoshenko Auxetic Re-Entrant Lattice",
        physics_principles=(
            "Periodic 2D Timoshenko beam-frame FEM homogenization capturing axial, flexural, and shear compliance",
            "Opposing Poisson-ratio tug-of-war between re-entrant struts and internal stiffening diagonal ribs",
        ),
        competing_objectives=(
            "Strong negative Poisson's ratio vs high specific axial stiffness E_x/rho_eff",
            "Low relative density vs shear-corrected Euler-Engesser compressive buckling & yield reserves",
        ),
        fabrication_realities=(
            "+/-7-10% additive-manufacturing strut erosion/over-extrusion and joint angle drift",
            "Minimum non-self-intersection internal vertex clearance",
        ),
        literature_ref="Lakes, Annu. Rev. Mater. Res. 47, 63-81 (2017); Gibson & Ashby (1997)",
        tags=("auxetic", "timoshenko_beam", "buckling_resistant"),
    ),
    ConceptPrimitive(
        concept_id="minmax_fabrication_robustness",
        subdomain="multiphysics_coupled",
        name="Worst-Case Corner Fabrication Tolerance Coupling",
        physics_principles=(
            "Min-max feasibility over correlated and anti-correlated geometric drift corners",
            "Elimination of fragile high-Q single-point resonances",
        ),
        competing_objectives=(
            "Peak nominal performance vs flat worst-case tolerance plateau",
        ),
        fabrication_realities=(
            "Correlated etch/deposition bias and alternating layer/strut tolerances",
        ),
        literature_ref="Wang et al., Struct. Multidisc. Optim. 64, 1-24 (2021)",
        tags=("minmax_robustness", "tolerance_design"),
    ),
    ConceptPrimitive(
        concept_id="discrete_lab_catalog_minlp",
        subdomain="multiphysics_coupled",
        name="Discrete Real-Material Catalog Mixed-Integer Coupling",
        physics_principles=(
            "Non-convex mixed-integer coupling of discrete constitutive tensors with continuous geometry",
        ),
        competing_objectives=(
            "Constitutive contrast maximization under density, loss, and yield bounds",
        ),
        fabrication_realities=(
            "Stock laboratory material availability with realistic dispersive losses and moduli",
        ),
        literature_ref="Sigmund & Maute, Struct. Multidisc. Optim. 48, 1031-1055 (2013)",
        tags=("discrete_catalog", "minlp"),
    ),
)

_ALL_SUBDOMAIN_MAP: dict[str, str] = dict(ALL_BUILTIN_SUBDOMAINS)


def load_concepts_json(path: str | Path) -> list[ConceptPrimitive]:
    """Load open-world `ConceptPrimitive` records from an external JSON file."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("concepts", [])
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unsupported concepts JSON structure in {p}: expected list or dict with `concepts`")

    if not isinstance(items, list):
        raise ValueError(f"`concepts` field in {p} must be a list")
    return [ConceptPrimitive.from_dict(item) for item in items if isinstance(item, dict)]


class OpenWorldMetamaterialFactory:
    """End-to-end scalable generator producing audited, difficulty-tiered metamaterial benchmarks."""

    def __init__(
        self,
        *,
        concepts: list[ConceptPrimitive] | tuple[ConceptPrimitive, ...] | None = None,
        concepts_json_path: str | Path | None = None,
        golden_seeds: list[GoldenSeed] | tuple[GoldenSeed, ...] | None = None,
        golden_seeds_json_path: str | Path | None = None,
        bare_probe: BareLLMProbe | None = None,
        coding_agent_probe: CodingAgentProbe | None = None,
        run_bare_10call: bool = False,
        coding_agent_max_calls: int = 10,
        secondary_budget_calls: int | None = None,
        track: str | None = None,
        run_external_solver_validation: bool = False,
        enable_ast_dedup: bool = False,
        ast_dedup_threshold: float = 0.82,
        ast_dedup_gate: ASTDeduplicationGate | None = None,
        codex_auditor: TaskAuditor | None = None,
        require_codex_audit: bool = False,
        target_tier: DifficultyTier = DifficultyTier.T4_FRONTIER,
        target_max_bare_pass: float | None = None,
        target_max_random_pass: float | None = None,
        min_advanced_frontier_ratio: float = 0.75,
        profile: str = "frontier_v2",
        max_rounds: int = 3,
        bare_shots: int = 4,
        audit_random_samples: int = 64,
        local_opt_budget: int = 20,
        run_blackbox_baseline: bool = True,
        blackbox_budget_full: int = 40,
        seed: int = 42,
        external_hooks: dict[str, ExternalTaskSynthesizer] | None = None,
        timeout_sec: float = 20.0,
        domain_context: DomainContext | None = None,
    ) -> None:
        self.domain_context = domain_context
        is_meta = domain_context is None or domain_context.domain_id == "metamaterials"
        loaded_gs: list[GoldenSeed] = (
            list(domain_context.seeds)
            if domain_context is not None
            else list(load_generator_pack("metamaterials").seeds)
        )
        if golden_seeds:
            loaded_gs.extend(golden_seeds)
        if golden_seeds_json_path is not None:
            loaded_gs.extend(_load_seeds_file(golden_seeds_json_path))
        seen_gs: set[str] = set()
        dedup_gs: list[GoldenSeed] = []
        for gs in loaded_gs:
            if gs.seed_id not in seen_gs:
                seen_gs.add(gs.seed_id)
                dedup_gs.append(gs)
        self.golden_seeds: tuple[GoldenSeed, ...] = tuple(dedup_gs)

        loaded: list[ConceptPrimitive] = list(DEFAULT_CONCEPT_PRIMITIVES) if is_meta else []
        loaded.extend(gs.to_concept_primitive() for gs in self.golden_seeds)
        if concepts:
            loaded.extend(concepts)
        if concepts_json_path is not None:
            loaded.extend(load_concepts_json(concepts_json_path))

        seen_cid: set[str] = set()
        dedup_concepts: list[ConceptPrimitive] = []
        for c in loaded:
            key = c.concept_id or c.name
            if key not in seen_cid:
                seen_cid.add(key)
                dedup_concepts.append(c)
        self.concepts: tuple[ConceptPrimitive, ...] = tuple(dedup_concepts)
        self.external_hooks: dict[str, ExternalTaskSynthesizer] = dict(external_hooks or {})
        self.profile = str(profile)
        self.track = track
        self.enable_ast_dedup = bool(enable_ast_dedup or ast_dedup_gate is not None)
        self.ast_dedup_threshold = float(ast_dedup_threshold)
        self.ast_dedup_gate = ast_dedup_gate
        self.min_advanced_frontier_ratio = float(min_advanced_frontier_ratio)
        self.seed = int(seed)
        self.synthesizer = BackwardHardnessSynthesizer(
            bare_probe=bare_probe,
            coding_agent_probe=coding_agent_probe,
            run_bare_10call=run_bare_10call,
            coding_agent_max_calls=coding_agent_max_calls,
            secondary_budget_calls=secondary_budget_calls,
            track=track,
            run_external_solver_validation=run_external_solver_validation,
            codex_auditor=codex_auditor,
            require_codex_audit=require_codex_audit,
            target_tier=target_tier,
            target_max_bare_pass=target_max_bare_pass,
            target_max_random_pass=target_max_random_pass,
            max_rounds=max_rounds,
            bare_shots=bare_shots,
            audit_random_samples=audit_random_samples,
            local_opt_budget=local_opt_budget,
            run_blackbox_baseline=run_blackbox_baseline,
            blackbox_budget_full=blackbox_budget_full,
            timeout_sec=timeout_sec,
            domain_context=domain_context,
        )

    def _select_concepts_for_family(
        self,
        family_id: str,
        rng: random.Random,
    ) -> tuple[ConceptPrimitive, ...]:
        chosen: list[ConceptPrimitive] = []
        gs = _seed_by_engine(family_id, self.golden_seeds)
        if gs is not None:
            chosen.append(gs.to_concept_primitive())

        target_sub = _ALL_SUBDOMAIN_MAP.get(family_id, "")
        primary = [c for c in self.concepts if c.subdomain == target_sub and c not in chosen]
        cross = [c for c in self.concepts if c.subdomain == "multiphysics_coupled" and c not in chosen]
        other = [
            c
            for c in self.concepts
            if c.subdomain not in (target_sub, "multiphysics_coupled") and c not in chosen
        ]

        if primary:
            chosen.append(rng.choice(primary))
        if cross:
            chosen.append(rng.choice(cross))
        elif other:
            chosen.append(rng.choice(other))
        return tuple(chosen)

    def _default_families(self) -> list[str]:
        if self.domain_context is not None and self.domain_context.domain_id != "metamaterials":
            return list(self.domain_context.engine_ids) + list(self.external_hooks.keys())
        if self.profile == "whitebox_2d":
            return list(WHITEBOX_2D_PHYSICS_FAMILIES) + list(self.external_hooks.keys())
        return list(FRONTIER_PHYSICS_FAMILIES) + list(self.external_hooks.keys())

    def generate_benchmark(
        self,
        *,
        num_tasks: int = 4,
        families: list[str] | tuple[str, ...] | None = None,
        benchmark_id: str = "open_world_metamaterial_v2",
        name: str = "Open-World Frontier Metamaterial Benchmark v2",
        version: str = "2.0.0",
        initial_hardness: HardnessConfig | None = None,
        enforce_min_advanced_frontier: bool = False,
        output_dir: str | Path | None = None,
        harbor_output_dir: str | Path | None = None,
    ) -> OpenWorldBenchmark:
        """Synthesize, audit, escalate, deduplicate, and optionally export an `OpenWorldBenchmark`."""
        available_sources: list[str] = list(families) if families else self._default_families()
        if not available_sources:
            raise ValueError("No physics families or external hooks configured")

        rng = random.Random(self.seed)
        tasks: list[OpenWorldTask] = []
        seen_digests: set[str] = set()
        dedup_gate = (
            self.ast_dedup_gate
            if self.ast_dedup_gate is not None
            else (
                ASTDeduplicationGate(
                    ast_threshold=self.ast_dedup_threshold,
                    include_builtin_engines=False,
                )
                if self.enable_ast_dedup
                else None
            )
        )
        rejected_count = 0
        synthesis_logs: list[dict[str, Any]] = []

        # Budget for non-Advanced/Frontier slots when portfolio enforcement is active
        max_sub_advanced = (
            max(0, int(num_tasks - math.ceil(self.min_advanced_frontier_ratio * num_tasks)))
            if enforce_min_advanced_frontier
            else num_tasks
        )
        sub_advanced_accepted = 0

        max_attempts = max(num_tasks * 3, num_tasks + 3)
        attempt = 0
        while len(tasks) < num_tasks and attempt < max_attempts:
            family_id = available_sources[attempt % len(available_sources)]
            source: str | ExternalTaskSynthesizer = self.external_hooks.get(family_id, family_id)
            task_seed = self.seed + 1009 * attempt + 17
            selected_concepts = self._select_concepts_for_family(family_id, rng)
            gs = _seed_by_engine(family_id, self.golden_seeds)
            task_id = f"owm_{len(tasks) + 1:03d}_{family_id}"

            if initial_hardness is not None:
                hc = HardnessConfig(
                    hardness_level=initial_hardness.hardness_level,
                    target_tightness=initial_hardness.target_tightness,
                    perturbation_frac=initial_hardness.perturbation_frac,
                    n_coupled_objectives=initial_hardness.n_coupled_objectives,
                    de_cliche_seed=attempt + 1,
                )
            elif gs is not None:
                hc = HardnessConfig(
                    hardness_level=2,
                    target_tightness=gs.default_tightness,
                    perturbation_frac=gs.default_perturbation,
                    n_coupled_objectives=4,
                    de_cliche_seed=attempt + 1,
                )
            else:
                hc = HardnessConfig(
                    hardness_level=1,
                    target_tightness=0.75,
                    perturbation_frac=0.055,
                    n_coupled_objectives=3,
                    de_cliche_seed=attempt + 1,
                )

            res: SynthesisResult = self.synthesizer.synthesize(
                source,
                task_id=task_id,
                concepts=selected_concepts,
                seed=task_seed,
                initial_hardness=hc,
            )
            attempt += 1

            if not res.succeeded or res.task is None:
                rejected_count += 1
                synthesis_logs.append(
                    {
                        "family_id": family_id,
                        "status": "rejected_synthesis",
                        "reason": res.failure_reason,
                        "rounds": len(res.rounds),
                    }
                )
                continue

            if res.task.task_digest in seen_digests:
                rejected_count += 1
                synthesis_logs.append(
                    {
                        "family_id": family_id,
                        "status": "rejected_duplicate",
                        "task_digest": res.task.task_digest,
                    }
                )
                continue

            if dedup_gate is not None:
                d_rep = dedup_gate.check(
                    res.task.verifier_source,
                    res.task.concept_tags,
                    subdomain=res.task.subdomain,
                )
                if d_rep.is_duplicate:
                    rejected_count += 1
                    synthesis_logs.append(
                        {
                            "family_id": family_id,
                            "status": "rejected_ast_duplicate",
                            "max_ast_similarity": d_rep.max_ast_similarity,
                            "closest_ast_match_id": d_rep.closest_ast_match_id,
                            "reason": d_rep.reason,
                        }
                    )
                    continue

            is_adv_or_front = res.task.tier in (DifficultyTier.T3_HARD, DifficultyTier.T4_FRONTIER)
            if not is_adv_or_front and sub_advanced_accepted >= max_sub_advanced:
                rejected_count += 1
                synthesis_logs.append(
                    {
                        "family_id": family_id,
                        "status": "rejected_below_portfolio_tier_quota",
                        "tier": res.task.tier.value,
                        "rounds": len(res.rounds),
                    }
                )
                continue

            if not is_adv_or_front:
                sub_advanced_accepted += 1
            seen_digests.add(res.task.task_digest)
            if dedup_gate is not None:
                dedup_gate.register(
                    res.task.task_id,
                    res.task.verifier_source,
                    res.task.concept_tags,
                    subdomain=res.task.subdomain,
                )
            tasks.append(res.task)
            synthesis_logs.append(
                {
                    "task_id": res.task.task_id,
                    "family_id": family_id,
                    "status": "accepted",
                    "tier": res.task.tier.value,
                    "target_reached": res.target_reached,
                    "rounds": len(res.rounds),
                    "coding_agent_passed": res.task.difficulty_profile.coding_agent_passed,
                    "codex_audit_approved": (
                        res.task.codex_audit.approved if res.task.codex_audit is not None else None
                    ),
                    "task_digest": res.task.task_digest,
                }
            )

        adv_front_count = sum(
            1 for t in tasks if t.tier in (DifficultyTier.T3_HARD, DifficultyTier.T4_FRONTIER)
        )
        adv_front_ratio = (adv_front_count / float(len(tasks))) if tasks else 0.0

        benchmark = OpenWorldBenchmark(
            benchmark_id=benchmark_id,
            name=name,
            version=version,
            tasks=tuple(tasks),
            rejected_count=rejected_count,
            metadata={
                "seed": self.seed,
                "profile": self.profile,
                "domain_id": self.domain_context.domain_id if self.domain_context is not None else "metamaterials",
                "target_tier": self.synthesizer.target_tier.value,
                "min_advanced_frontier_ratio": self.min_advanced_frontier_ratio,
                "portfolio_target_met": bool(adv_front_ratio >= self.min_advanced_frontier_ratio - 1e-12),
                "probe_backend": (
                    getattr(self.synthesizer.coding_agent_probe, "backend_name", None)
                    or getattr(
                        self.synthesizer.bare_probe,
                        "backend_name",
                        type(self.synthesizer.bare_probe).__name__,
                    )
                ),
                "golden_seed_catalog_size": len(self.golden_seeds),
                "concept_catalog_size": len(self.concepts),
                "families_requested": list(available_sources),
                "synthesis_logs": synthesis_logs,
            },
        )

        if output_dir is not None:
            export_open_world_benchmark(benchmark, output_dir)
        if harbor_output_dir is not None:
            export_harbor_benchmark(benchmark, harbor_output_dir)

        return benchmark
