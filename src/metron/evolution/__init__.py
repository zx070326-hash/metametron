"""Layer 1 & Layer 3: Live Verifier Compiler, Editable Outer-Harness, VERSE & 2nd-Order Meta-Evolution (`metron.evolution`)."""

from metron.evolution.outer_evolver import (
    ALLOWED_OUTER_FILES,
    EDITABLE_OUTER_FILES,
    MetaEpisodeRecord,
    OuterDiffReport,
    OuterEvolutionProposalResult,
    OuterHarnessEvolver,
    OuterIntegrityReport,
    OuterMetaMetrics,
    aggregate_outer_meta_metrics,
    diff_outer_harnesses,
    load_meta_episodes,
    save_meta_episode,
    verify_outer_candidate_integrity,
)
from metron.evolution.outer_harness import (
    ArchiveRecertificationReport,
    CodexVerifierCompiler,
    OuterHarnessOptimizer,
    OuterProposalResult,
    reproject_and_recertify,
)
from metron.evolution.outer_templates import (
    PreVerifyResult,
    init_outer_harness_v0,
    load_router_policy_module,
    run_verse_pre_verify,
)

__all__ = [
    "ALLOWED_OUTER_FILES",
    "ArchiveRecertificationReport",
    "CodexVerifierCompiler",
    "EDITABLE_OUTER_FILES",
    "MetaEpisodeRecord",
    "OuterDiffReport",
    "OuterEvolutionProposalResult",
    "OuterHarnessEvolver",
    "OuterHarnessOptimizer",
    "OuterIntegrityReport",
    "OuterMetaMetrics",
    "OuterProposalResult",
    "PreVerifyResult",
    "aggregate_outer_meta_metrics",
    "diff_outer_harnesses",
    "init_outer_harness_v0",
    "load_meta_episodes",
    "load_router_policy_module",
    "reproject_and_recertify",
    "run_verse_pre_verify",
    "save_meta_episode",
    "verify_outer_candidate_integrity",
]
