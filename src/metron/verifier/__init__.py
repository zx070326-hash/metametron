"""Artifact 3: Human-Mimicking 3-Tier Compilable Hybrid Verifier (`metron.verifier`)."""

from metron.verifier.bridge import (
    candidate_record_from_metron,
    candidate_record_from_oracle_result,
    inject_verifier_taste_into_spec,
)
from metron.verifier.evolver import VerifierEvolutionResult, VerifierEvolver, diff_verifiers
from metron.verifier.human_eval import MimicHumanEvalReport, evaluate_mimic_human
from metron.verifier.hybrid import HybridVerifier, evaluate_predicate
from metron.verifier.model_export import (
    export_dpo_distillation_pack,
    export_model_judgment_bench,
    make_rlvr_reward_fn,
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
    "HumanFeedback",
    "HybridVerifier",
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
    "candidate_record_from_metron",
    "candidate_record_from_oracle_result",
    "diff_verifiers",
    "evaluate_mimic_human",
    "evaluate_predicate",
    "export_dpo_distillation_pack",
    "export_model_judgment_bench",
    "inject_verifier_taste_into_spec",
    "make_rlvr_reward_fn",
]
