"""Artifact 3: Human-Mimicking 3-Tier Compilable Hybrid Verifier (`metron.verifier`)."""

from metron.verifier.bridge import (
    candidate_record_from_open_world,
    feedback_from_scientist_events,
)
from metron.verifier.evolver import (
    LLMDistillRuleCompiler,
    VerifierEvolutionResult,
    VerifierEvolver,
    diff_verifiers,
)
from metron.verifier.executable_taste import (
    ExecutableTasteChecker,
    checker_from_rule_dict,
    clear_executable_taste_cache,
    evaluate_executable_taste_checker,
    verify_executable_taste_checker,
)
from metron.verifier.fidelity_router import (
    FidelityPairSample,
    FidelityRouterStats,
    FidelityRoutingDecision,
    HarborFidelityRouter,
    load_harbor_low_fidelity_fn,
)
from metron.verifier.human_eval import (
    MimicHumanEvalReport,
    evaluate_mimic_human,
    evaluate_verifier_progression,
)
from metron.verifier.hybrid import EvolvingVerifier, HybridVerifier, evaluate_predicate, verify_predicate_sandbox
from metron.verifier.model_export import (
    evaluate_model_on_judgment_bench,
    export_dpo_distillation_pack,
    export_model_judgment_bench,
    export_sdpo_distillation_pack,
    make_rlvr_reward_fn,
)
from metron.verifier.safe_expr import (
    eval_safe_expression,
    extract_expression_variables,
    validate_safe_expression,
)
from metron.verifier.schema import (
    ALLOWED_PREDICATE_OPS,
    ActorRouteTarget,
    CandidateRecord,
    HumanFeedback,
    PhysicsEnvelopeRule,
    PreferenceWeights,
    TastePredicate,
    VerdictKind,
    VerifierCertificate,
    VerifierDiffReport,
    VerifierSnapshot,
)

__all__ = [
    "ALLOWED_PREDICATE_OPS",
    "ActorRouteTarget",
    "CandidateRecord",
    "EvolvingVerifier",
    "ExecutableTasteChecker",
    "FidelityPairSample",
    "FidelityRouterStats",
    "FidelityRoutingDecision",
    "HarborFidelityRouter",
    "HumanFeedback",
    "HybridVerifier",
    "LLMDistillRuleCompiler",
    "MimicHumanEvalReport",
    "PhysicsEnvelopeRule",
    "PreferenceWeights",
    "TastePredicate",
    "VerdictKind",
    "VerifierCertificate",
    "VerifierDiffReport",
    "VerifierEvolutionResult",
    "VerifierEvolver",
    "VerifierSnapshot",
    "candidate_record_from_open_world",
    "checker_from_rule_dict",
    "clear_executable_taste_cache",
    "diff_verifiers",
    "eval_safe_expression",
    "evaluate_executable_taste_checker",
    "evaluate_mimic_human",
    "evaluate_model_on_judgment_bench",
    "evaluate_predicate",
    "evaluate_verifier_progression",
    "export_dpo_distillation_pack",
    "export_model_judgment_bench",
    "export_sdpo_distillation_pack",
    "extract_expression_variables",
    "feedback_from_scientist_events",
    "load_harbor_low_fidelity_fn",
    "make_rlvr_reward_fn",
    "validate_safe_expression",
    "verify_executable_taste_checker",
    "verify_predicate_sandbox",
]
