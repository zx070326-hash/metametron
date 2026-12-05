"""Generator v3: Open-World Frontier Benchmark & Static `TaskOracle` ($O_x$) Generator (`metron.generator`).

Backed directly by asymmetric Domain Packs (`packs/<domain>/{public, private}`):
  1. Built-in high-fidelity engines (`engines/`): 6 Frontier v2 + 2 White-Box 2D `torcwa` RCWA
     + 1 White-Box 2D `skfem` PDE engine.
  2. Autonomous open-world LLM synthesis (`codex_auditor.py`): `seed_grounded` + `paper_free_autonomous`.
  3. Standard `laude-institute/harbor` v1.0 dual-track export & anti-leakage validator (`harbor_export.py`),
     mounting ONLY `packs/<domain>/public/` on Track A (`whitebox_multifidelity`).
  4. Static physical `TaskOracle` ($O_x$) 5-gate audit (`audit_task_oracle`, `run_task_oracle`),
     AST deduplication (`dedup.py`), external solver cross-validation (`external_solvers.py`),
     and RSI bridge (`rsi_bridge.py`).
"""

from __future__ import annotations

import json
from pathlib import Path

from metron.generator.backward_synth import (
    BackwardHardnessSynthesizer,
    EscalationRoundRecord,
    SynthesisResult,
    classify_difficulty_tier,
)
from metron.generator.bare_llm_probe import (
    BareLLMProbe,
    CLIBareLLMProbe,
    HeuristicBareProber,
    PhysicsCalibrationResult,
    PhysicsDifficultyCalibrator,
    build_bare_llm_prompt,
    extract_json_object,
)
from metron.generator.codex_auditor import (
    VALID_SOLVER_BACKENDS,
    VALID_SYNTHESIS_MODES,
    CodexOpenWorldSynthesizer,
    CodexTaskAuditor,
    TaskAuditor,
    build_codex_audit_prompt,
    build_codex_synthesis_prompt,
)
from metron.generator.coding_agent_probe import (
    DEFAULT_RULER_TIMEOUT_SEC,
    BlackBoxBaselineResult,
    BudgetedBlackBoxProbe,
    CodingAgentProbe,
    CodingAgentProbeResult,
    CodingAgentRulerProbe,
)
from metron.generator.dedup import (
    ASTDeduplicationGate,
    DedupReport,
    compute_ast_ngrams,
    compute_ast_similarity,
    compute_concept_overlap,
    extract_normalized_ast_tokens,
)
from metron.generator.engines import (
    ALL_BUILTIN_FAMILIES,
    ALL_BUILTIN_SUBDOMAINS,
    ALL_BUILTIN_SYNTHESIZERS,
    FRONTIER_FAMILY_SUBDOMAINS,
    FRONTIER_FAMILY_SYNTHESIZERS,
    FRONTIER_PHYSICS_FAMILIES,
    PDE_SKFEM_FAMILY_SUBDOMAINS,
    PDE_SKFEM_FAMILY_SYNTHESIZERS,
    PDE_SKFEM_PHYSICS_FAMILIES,
    WHITEBOX_2D_FAMILY_SUBDOMAINS,
    WHITEBOX_2D_FAMILY_SYNTHESIZERS,
    WHITEBOX_2D_PHYSICS_FAMILIES,
    ExternalTaskSynthesizer,
    HardnessConfig,
    SynthesizedDraft,
    synthesize_architected_3d_truss_buckling_metamaterial,
    synthesize_bistable_multimode_snapthrough_metamaterial,
    synthesize_builtin_family,
    synthesize_from_llm_hook,
    synthesize_frontier_family,
    synthesize_grazing_flow_multimode_acoustic_metasurface,
    synthesize_multiband_photonic_thermal_rf_metasurface,
    synthesize_pde_01_thermal_fluid_heatsink,
    synthesize_pde_skfem_family,
    synthesize_photothermal_diffractive_metagrating,
    synthesize_viscoelastic_psv_metamaterial,
    synthesize_wb2d_01_angular_thermal,
    synthesize_wb2d_02_adaptive_cooler,
    synthesize_whitebox_2d_family,
    upgrade_multiband_emc_to_track_a,
)
from metron.generator.external_solvers import (
    SOLVER_SPECS,
    cross_validate_task_physics,
    detect_available_external_solvers,
)
from metron.generator.factory import (
    DEFAULT_CONCEPT_PRIMITIVES,
    OpenWorldMetamaterialFactory,
    load_concepts_json,
)
from metron.generator.harbor_export import (
    HarborValidationReport,
    export_harbor_benchmark,
    export_harbor_task,
    validate_harbor_task_dir,
)
from metron.generator.rsi_bridge import (
    RSIEscalationPlan,
    build_rsi_escalation_plan,
    extract_rsi_alignment_summary,
    open_world_eval_to_candidate_record,
)
from metron.generator.schema import (
    DIFFICULTY_TIER_ORDER,
    FORBIDDEN_JARGON_PATTERNS,
    TIER_RANK,
    TRACK_BLACKBOX_DISCOVERY,
    TRACK_WHITEBOX_MULTIFIDELITY,
    VALID_TRACKS,
    CodexAuditReport,
    ConceptPrimitive,
    DifficultyTier,
    GoldenSeed,
    ObjectiveDifficultyProfile,
    OpenWorldBenchmark,
    OpenWorldTask,
    TaskOracleAuditReport,
    TaskOraclePackage,
    VerifierAuditReport,
    assert_method_neutral,
    compute_open_world_benchmark_digest,
    compute_open_world_task_digest,
    export_open_world_benchmark,
    find_jargon_violations,
)
from metron.generator.verifier_audit import (
    ALLOWED_IMPORT_ROOTS,
    FORBIDDEN_CALL_NAMES,
    FORBIDDEN_IMPORT_ROOTS,
    audit_task_oracle,
    audit_verifier_package,
    check_ast_safety,
    generate_neighborhood_perturbations,
    generate_trivial_candidates,
    run_task_oracle,
    run_task_oracle_batch,
    run_task_oracle_self_test,
    run_verifier_on_candidates,
    run_verifier_self_test,
    run_verifier_single,
    sample_random_candidates,
)
from metron.packs import load_generator_pack, load_pack_script

# Single-source-of-truth bindings backed directly by packs/metamaterials/{public, private}
_META_PACK = load_generator_pack("metamaterials")
_MAT_LIB = load_pack_script("metamaterials", "materials_lib.py")

ALL_GOLDEN_SEEDS: tuple[GoldenSeed, ...] = _META_PACK.seeds
HUMAN_SCIENTIST_GOLDEN_SEEDS: tuple[GoldenSeed, ...] = tuple(
    s for s in ALL_GOLDEN_SEEDS if s.origin == "human_scientist_direct"
)
DEFAULT_GOLDEN_SEEDS: tuple[GoldenSeed, ...] = tuple(
    s for s in ALL_GOLDEN_SEEDS if s.origin != "human_scientist_direct"
)

CATALOG_VERSION = _MAT_LIB.CATALOG_VERSION
DISPERSION_CONVENTIONS = _MAT_LIB.DISPERSION_CONVENTIONS
PUBLIC_MATERIAL_CATALOG = _MAT_LIB.PUBLIC_MATERIAL_CATALOG
MaterialRecord = _MAT_LIB.MaterialRecord
eval_optical_permittivity = _MAT_LIB.eval_optical_permittivity
export_public_materials_json = _MAT_LIB.export_public_materials_json
fuchs_sondheimer_factor = _MAT_LIB.fuchs_sondheimer_factor
get_public_material = _MAT_LIB.get_public_material
list_public_materials = _MAT_LIB.list_public_materials
render_public_materials_python_literal = _MAT_LIB.render_public_materials_python_literal


def load_golden_seeds_json(path: str | Path) -> list[GoldenSeed]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.get("golden_seeds", raw.get("seeds", [])) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    return [GoldenSeed.from_dict(x) for x in items if isinstance(x, dict)]


def get_golden_seed_by_engine(engine_id: str, seeds: tuple[GoldenSeed, ...] | list[GoldenSeed] = ALL_GOLDEN_SEEDS) -> GoldenSeed | None:
    return next((gs for gs in seeds if gs.target_engine == engine_id), None)


def get_golden_seed_by_id(seed_id: str, seeds: tuple[GoldenSeed, ...] | list[GoldenSeed] = ALL_GOLDEN_SEEDS) -> GoldenSeed | None:
    return next((gs for gs in seeds if gs.seed_id == seed_id), None)


def apply_civilian_framing(seed: GoldenSeed) -> GoldenSeed:
    return seed.with_civilian_framing()


__all__ = [
    "ALL_BUILTIN_FAMILIES",
    "ALL_BUILTIN_SUBDOMAINS",
    "ALL_BUILTIN_SYNTHESIZERS",
    "ALL_GOLDEN_SEEDS",
    "ALLOWED_IMPORT_ROOTS",
    "ASTDeduplicationGate",
    "BackwardHardnessSynthesizer",
    "BareLLMProbe",
    "BlackBoxBaselineResult",
    "BudgetedBlackBoxProbe",
    "CATALOG_VERSION",
    "CLIBareLLMProbe",
    "CodexAuditReport",
    "CodexOpenWorldSynthesizer",
    "CodexTaskAuditor",
    "CodingAgentProbe",
    "CodingAgentProbeResult",
    "CodingAgentRulerProbe",
    "ConceptPrimitive",
    "DEFAULT_CONCEPT_PRIMITIVES",
    "DEFAULT_GOLDEN_SEEDS",
    "DEFAULT_RULER_TIMEOUT_SEC",
    "DIFFICULTY_TIER_ORDER",
    "DISPERSION_CONVENTIONS",
    "DedupReport",
    "DifficultyTier",
    "EscalationRoundRecord",
    "ExternalTaskSynthesizer",
    "FORBIDDEN_CALL_NAMES",
    "FORBIDDEN_IMPORT_ROOTS",
    "FORBIDDEN_JARGON_PATTERNS",
    "FRONTIER_FAMILY_SUBDOMAINS",
    "FRONTIER_FAMILY_SYNTHESIZERS",
    "FRONTIER_PHYSICS_FAMILIES",
    "GoldenSeed",
    "HUMAN_SCIENTIST_GOLDEN_SEEDS",
    "HarborValidationReport",
    "HardnessConfig",
    "HeuristicBareProber",
    "MaterialRecord",
    "ObjectiveDifficultyProfile",
    "OpenWorldBenchmark",
    "OpenWorldMetamaterialFactory",
    "OpenWorldTask",
    "PDE_SKFEM_FAMILY_SUBDOMAINS",
    "PDE_SKFEM_FAMILY_SYNTHESIZERS",
    "PDE_SKFEM_PHYSICS_FAMILIES",
    "PUBLIC_MATERIAL_CATALOG",
    "PhysicsCalibrationResult",
    "PhysicsDifficultyCalibrator",
    "RSIEscalationPlan",
    "SOLVER_SPECS",
    "SynthesisResult",
    "SynthesizedDraft",
    "TIER_RANK",
    "TRACK_BLACKBOX_DISCOVERY",
    "TRACK_WHITEBOX_MULTIFIDELITY",
    "TaskAuditor",
    "TaskOracleAuditReport",
    "TaskOraclePackage",
    "VALID_SOLVER_BACKENDS",
    "VALID_SYNTHESIS_MODES",
    "VALID_TRACKS",
    "VerifierAuditReport",
    "WHITEBOX_2D_FAMILY_SUBDOMAINS",
    "WHITEBOX_2D_FAMILY_SYNTHESIZERS",
    "WHITEBOX_2D_PHYSICS_FAMILIES",
    "apply_civilian_framing",
    "assert_method_neutral",
    "audit_task_oracle",
    "audit_verifier_package",
    "build_bare_llm_prompt",
    "build_codex_audit_prompt",
    "build_codex_synthesis_prompt",
    "build_rsi_escalation_plan",
    "check_ast_safety",
    "classify_difficulty_tier",
    "compute_ast_ngrams",
    "compute_ast_similarity",
    "compute_concept_overlap",
    "compute_open_world_benchmark_digest",
    "compute_open_world_task_digest",
    "cross_validate_task_physics",
    "detect_available_external_solvers",
    "eval_optical_permittivity",
    "export_harbor_benchmark",
    "export_harbor_task",
    "export_open_world_benchmark",
    "export_public_materials_json",
    "extract_json_object",
    "extract_normalized_ast_tokens",
    "extract_rsi_alignment_summary",
    "find_jargon_violations",
    "fuchs_sondheimer_factor",
    "generate_neighborhood_perturbations",
    "generate_trivial_candidates",
    "get_golden_seed_by_engine",
    "get_golden_seed_by_id",
    "get_public_material",
    "list_public_materials",
    "load_concepts_json",
    "load_golden_seeds_json",
    "open_world_eval_to_candidate_record",
    "render_public_materials_python_literal",
    "run_task_oracle",
    "run_task_oracle_batch",
    "run_task_oracle_self_test",
    "run_verifier_on_candidates",
    "run_verifier_self_test",
    "run_verifier_single",
    "sample_random_candidates",
    "synthesize_architected_3d_truss_buckling_metamaterial",
    "synthesize_bistable_multimode_snapthrough_metamaterial",
    "synthesize_builtin_family",
    "synthesize_from_llm_hook",
    "synthesize_frontier_family",
    "synthesize_grazing_flow_multimode_acoustic_metasurface",
    "synthesize_multiband_photonic_thermal_rf_metasurface",
    "synthesize_pde_01_thermal_fluid_heatsink",
    "synthesize_pde_skfem_family",
    "synthesize_photothermal_diffractive_metagrating",
    "synthesize_viscoelastic_psv_metamaterial",
    "synthesize_wb2d_01_angular_thermal",
    "synthesize_wb2d_02_adaptive_cooler",
    "synthesize_whitebox_2d_family",
    "upgrade_multiband_emc_to_track_a",
    "validate_harbor_task_dir",
]
