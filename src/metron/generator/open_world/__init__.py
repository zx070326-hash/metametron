"""Open-World Hard Metamaterial Problem-Generation Pipeline (`src/metron/generator/open_world/`).

Method-neutral, witness-guaranteed metamaterial benchmark generator implementing:
  1. Method-neutral task & benchmark schemas with strict public/sealed-witness split export
  2. Five-gate isolated physical verifier auditor (AST safety, physics self-test, witness pass,
     trivial/random rejection, neighborhood smoothness)
  3. Four self-contained exact physics metamaterial generators + external LLM synthesizer hook
  4. Pluggable bare-LLM single-pass zero-tool probe (`CLIBareLLMProbe`, `HeuristicBareProber`)
     and zero-LLM `PhysicsDifficultyCalibrator`
  5. Backward witness-first carving (`y* -> x`) & iterative hardness escalation loop (`T1`-`T4`)
"""

from __future__ import annotations

from metron.generator.open_world.backward_synth import (
    BackwardHardnessSynthesizer,
    EscalationRoundRecord,
    SynthesisResult,
    classify_difficulty_tier,
)
from metron.generator.open_world.bare_llm_probe import (
    BareLLMProbe,
    CLIBareLLMProbe,
    HeuristicBareProber,
    PhysicsCalibrationResult,
    PhysicsDifficultyCalibrator,
    build_bare_llm_prompt,
    extract_json_object,
)
from metron.generator.open_world.factory import (
    DEFAULT_CONCEPT_PRIMITIVES,
    OpenWorldMetamaterialFactory,
    load_concepts_json,
)
from metron.generator.open_world.physics_templates import (
    ALL_PHYSICS_FAMILIES,
    FAMILY_SUBDOMAINS,
    FAMILY_SYNTHESIZERS,
    ExternalTaskSynthesizer,
    HardnessConfig,
    SynthesizedDraft,
    synthesize_auxetic_reentrant_lattice,
    synthesize_from_llm_hook,
    synthesize_phononic_bandgap_1d,
    synthesize_physics_family,
    synthesize_thermal_photonic_selective_stack,
    synthesize_ventilated_acoustic_metasurface,
)
from metron.generator.open_world.schema import (
    DIFFICULTY_TIER_ORDER,
    FORBIDDEN_JARGON_PATTERNS,
    TIER_RANK,
    ConceptPrimitive,
    DifficultyTier,
    ObjectiveDifficultyProfile,
    OpenWorldBenchmark,
    OpenWorldTask,
    VerifierAuditReport,
    assert_method_neutral,
    compute_open_world_benchmark_digest,
    compute_open_world_task_digest,
    export_open_world_benchmark,
    find_jargon_violations,
)
from metron.generator.open_world.verifier_audit import (
    ALLOWED_IMPORT_ROOTS,
    FORBIDDEN_CALL_NAMES,
    FORBIDDEN_IMPORT_ROOTS,
    audit_verifier_package,
    check_ast_safety,
    generate_neighborhood_perturbations,
    generate_trivial_candidates,
    run_verifier_on_candidates,
    run_verifier_self_test,
    run_verifier_single,
    sample_random_candidates,
)

__all__ = [
    # schema
    "ConceptPrimitive",
    "DIFFICULTY_TIER_ORDER",
    "DifficultyTier",
    "FORBIDDEN_JARGON_PATTERNS",
    "ObjectiveDifficultyProfile",
    "OpenWorldBenchmark",
    "OpenWorldTask",
    "TIER_RANK",
    "VerifierAuditReport",
    "assert_method_neutral",
    "compute_open_world_benchmark_digest",
    "compute_open_world_task_digest",
    "export_open_world_benchmark",
    "find_jargon_violations",
    # verifier_audit
    "ALLOWED_IMPORT_ROOTS",
    "FORBIDDEN_CALL_NAMES",
    "FORBIDDEN_IMPORT_ROOTS",
    "audit_verifier_package",
    "check_ast_safety",
    "generate_neighborhood_perturbations",
    "generate_trivial_candidates",
    "run_verifier_on_candidates",
    "run_verifier_self_test",
    "run_verifier_single",
    "sample_random_candidates",
    # physics_templates
    "ALL_PHYSICS_FAMILIES",
    "FAMILY_SUBDOMAINS",
    "FAMILY_SYNTHESIZERS",
    "ExternalTaskSynthesizer",
    "HardnessConfig",
    "SynthesizedDraft",
    "synthesize_auxetic_reentrant_lattice",
    "synthesize_from_llm_hook",
    "synthesize_phononic_bandgap_1d",
    "synthesize_physics_family",
    "synthesize_thermal_photonic_selective_stack",
    "synthesize_ventilated_acoustic_metasurface",
    # bare_llm_probe
    "BareLLMProbe",
    "CLIBareLLMProbe",
    "HeuristicBareProber",
    "PhysicsCalibrationResult",
    "PhysicsDifficultyCalibrator",
    "build_bare_llm_prompt",
    "extract_json_object",
    # backward_synth
    "BackwardHardnessSynthesizer",
    "EscalationRoundRecord",
    "SynthesisResult",
    "classify_difficulty_tier",
    # factory
    "DEFAULT_CONCEPT_PRIMITIVES",
    "OpenWorldMetamaterialFactory",
    "load_concepts_json",
]
