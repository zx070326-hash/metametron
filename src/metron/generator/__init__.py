"""Artifact 1: Automated Frontier Scientific Task Generator (`metron.generator`).

Synthesizes physically valid, quality-gated frontier tasks across Metron's
mechanics and photonics domains along four scientific challenge axes:
  - `PHYSICS_FIDELITY_TRAP` (`L3_FIDELITY`)
  - `HUMAN_TASTE_CONSTRAINT` (`L2_TASTE`)
  - `ENVELOPE_EXTRAPOLATION` (`L4_EXTRAPOLATION`)
  - `ADVERSARIAL_COUNTER_SPEC` (`L4_EXTRAPOLATION`)
"""

from metron.generator.benchmark_export import (
    benchmark_to_json_dict,
    benchmark_to_json_str,
    export_benchmark,
    load_benchmark_json,
    render_benchmark_markdown,
)
from metron.generator.mutators import (
    AdversarialCounterSpecMutator,
    EnvelopeExtrapolationMutator,
    HumanTasteConstraintMutator,
    MutationContext,
    PhysicsFidelityTrapMutator,
    SpecMutator,
    build_default_baseline_for_domain,
    build_default_mutators,
    build_photonic_compact_probe,
    build_photonic_naive_baseline,
)
from metron.generator.pipeline import FrontierGeneratorPipeline, ProposerHook
from metron.generator.quality_gate import TaskQualityGate
from metron.generator.schema import (
    ALL_CHALLENGE_AXES,
    AXIS_DEFAULT_TIER,
    DIFFICULTY_TIER_ORDER,
    ChallengeAxis,
    DifficultyTier,
    FrontierBenchmark,
    GeneratedTask,
    QualityGateReport,
    SeedTask,
    TaskProposal,
    compute_benchmark_digest,
    compute_constraint_signature,
    seal_spec,
    spec_from_dict,
    spec_to_dict,
)

__all__ = [
    "ALL_CHALLENGE_AXES",
    "AXIS_DEFAULT_TIER",
    "AdversarialCounterSpecMutator",
    "ChallengeAxis",
    "DIFFICULTY_TIER_ORDER",
    "DifficultyTier",
    "EnvelopeExtrapolationMutator",
    "FrontierBenchmark",
    "FrontierGeneratorPipeline",
    "GeneratedTask",
    "HumanTasteConstraintMutator",
    "MutationContext",
    "PhysicsFidelityTrapMutator",
    "ProposerHook",
    "QualityGateReport",
    "SeedTask",
    "SpecMutator",
    "TaskProposal",
    "TaskQualityGate",
    "benchmark_to_json_dict",
    "benchmark_to_json_str",
    "build_default_baseline_for_domain",
    "build_default_mutators",
    "build_photonic_compact_probe",
    "build_photonic_naive_baseline",
    "compute_benchmark_digest",
    "compute_constraint_signature",
    "export_benchmark",
    "load_benchmark_json",
    "render_benchmark_markdown",
    "seal_spec",
    "spec_from_dict",
    "spec_to_dict",
]
