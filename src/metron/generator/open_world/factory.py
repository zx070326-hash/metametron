"""Open-World Metamaterial Benchmark Factory (`OpenWorldMetamaterialFactory`).

Loads optional external literature `concepts.json`, samples diverse metamaterial subdomains &
cross-mechanism concept combinations, executes `BackwardHardnessSynthesizer`, deduplicates
strictly by `task_digest`, and exports public `benchmark.json` + `sealed_witnesses.json` +
`summary.md`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from metron.generator.open_world.backward_synth import (
    BackwardHardnessSynthesizer,
    SynthesisResult,
)
from metron.generator.open_world.bare_llm_probe import BareLLMProbe
from metron.generator.open_world.physics_templates import (
    ALL_PHYSICS_FAMILIES,
    FAMILY_SUBDOMAINS,
    ExternalTaskSynthesizer,
    HardnessConfig,
)
from metron.generator.open_world.schema import (
    ConceptPrimitive,
    DifficultyTier,
    OpenWorldBenchmark,
    OpenWorldTask,
    export_open_world_benchmark,
)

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
        bare_probe: BareLLMProbe | None = None,
        target_tier: DifficultyTier = DifficultyTier.T4_FRONTIER,
        target_max_bare_pass: float | None = None,
        target_max_random_pass: float | None = None,
        max_rounds: int = 3,
        bare_shots: int = 4,
        audit_random_samples: int = 64,
        local_opt_budget: int = 20,
        seed: int = 42,
        external_hooks: dict[str, ExternalTaskSynthesizer] | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        loaded: list[ConceptPrimitive] = list(DEFAULT_CONCEPT_PRIMITIVES)
        if concepts:
            loaded.extend(concepts)
        if concepts_json_path is not None:
            loaded.extend(load_concepts_json(concepts_json_path))
        # Deduplicate concept catalog by concept_id while preserving order
        seen_cid: set[str] = set()
        dedup_concepts: list[ConceptPrimitive] = []
        for c in loaded:
            key = c.concept_id or c.name
            if key not in seen_cid:
                seen_cid.add(key)
                dedup_concepts.append(c)
        self.concepts: tuple[ConceptPrimitive, ...] = tuple(dedup_concepts)
        self.external_hooks: dict[str, ExternalTaskSynthesizer] = dict(external_hooks or {})
        self.seed = int(seed)
        self.synthesizer = BackwardHardnessSynthesizer(
            bare_probe=bare_probe,
            target_tier=target_tier,
            target_max_bare_pass=target_max_bare_pass,
            target_max_random_pass=target_max_random_pass,
            max_rounds=max_rounds,
            bare_shots=bare_shots,
            audit_random_samples=audit_random_samples,
            local_opt_budget=local_opt_budget,
            timeout_sec=timeout_sec,
        )

    def _select_concepts_for_family(
        self,
        family_id: str,
        rng: random.Random,
    ) -> tuple[ConceptPrimitive, ...]:
        target_sub = FAMILY_SUBDOMAINS.get(family_id, "")
        primary = [c for c in self.concepts if c.subdomain == target_sub]
        cross = [c for c in self.concepts if c.subdomain == "multiphysics_coupled"]
        other = [c for c in self.concepts if c.subdomain not in (target_sub, "multiphysics_coupled")]

        chosen: list[ConceptPrimitive] = []
        if primary:
            chosen.append(rng.choice(primary))
        if cross:
            chosen.append(rng.choice(cross))
        elif other:
            chosen.append(rng.choice(other))
        return tuple(chosen)

    def generate_benchmark(
        self,
        *,
        num_tasks: int = 4,
        families: list[str] | tuple[str, ...] | None = None,
        benchmark_id: str = "open_world_metamaterial_v1",
        name: str = "Open-World Hard Metamaterial Benchmark",
        version: str = "1.0.0",
        initial_hardness: HardnessConfig | None = None,
        output_dir: str | Path | None = None,
    ) -> OpenWorldBenchmark:
        """Synthesize, audit, escalate, deduplicate, and optionally export an `OpenWorldBenchmark`."""
        available_sources: list[str] = list(families) if families else (
            list(ALL_PHYSICS_FAMILIES) + list(self.external_hooks.keys())
        )
        if not available_sources:
            raise ValueError("No physics families or external hooks configured")

        rng = random.Random(self.seed)
        tasks: list[OpenWorldTask] = []
        seen_digests: set[str] = set()
        rejected_count = 0
        synthesis_logs: list[dict[str, Any]] = []

        max_attempts = max(num_tasks * 2, num_tasks + 2)
        attempt = 0
        while len(tasks) < num_tasks and attempt < max_attempts:
            family_id = available_sources[attempt % len(available_sources)]
            source: str | ExternalTaskSynthesizer = self.external_hooks.get(family_id, family_id)
            task_seed = self.seed + 1009 * attempt + 17
            selected_concepts = self._select_concepts_for_family(family_id, rng)
            task_id = f"owm_{len(tasks) + 1:03d}_{family_id}"

            if initial_hardness is not None:
                hc = HardnessConfig(
                    hardness_level=initial_hardness.hardness_level,
                    target_tightness=initial_hardness.target_tightness,
                    perturbation_frac=initial_hardness.perturbation_frac,
                    n_coupled_objectives=initial_hardness.n_coupled_objectives,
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

            seen_digests.add(res.task.task_digest)
            tasks.append(res.task)
            synthesis_logs.append(
                {
                    "task_id": res.task.task_id,
                    "family_id": family_id,
                    "status": "accepted",
                    "tier": res.task.tier.value,
                    "target_reached": res.target_reached,
                    "rounds": len(res.rounds),
                    "task_digest": res.task.task_digest,
                }
            )

        benchmark = OpenWorldBenchmark(
            benchmark_id=benchmark_id,
            name=name,
            version=version,
            tasks=tuple(tasks),
            rejected_count=rejected_count,
            metadata={
                "seed": self.seed,
                "target_tier": self.synthesizer.target_tier.value,
                "probe_backend": getattr(
                    self.synthesizer.bare_probe,
                    "backend_name",
                    type(self.synthesizer.bare_probe).__name__,
                ),
                "concept_catalog_size": len(self.concepts),
                "families_requested": list(available_sources),
                "synthesis_logs": synthesis_logs,
            },
        )

        if output_dir is not None:
            export_open_world_benchmark(benchmark, output_dir)

        return benchmark
