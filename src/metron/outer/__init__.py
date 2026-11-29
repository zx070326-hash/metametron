"""Metron Outer-Harness: Domain-Agnostic Two-Substrate Continual Evolution.

Public API exports across:
  - archive.py       : ArchiveEntry, ParetoArchive, dominates()
  - bundle.py        : Content-addressed Two-Substrate (Code + Context) Inner-Harness H_k
  - protocol.py      : OuterTask, EpisodeCost, EpisodeOutcome, GenericStreamTaskEnv, MetronDomainTaskEnv
  - metrics.py       : RegressionBudget, LongHorizonMetrics (FGT / BWT / FWT / Cumulative CPG)
  - multifidelity.py : CandidateProbe, ActiveAcquisitionPolicy, ResidualPoint, MultiFidelityResidualDataset
  - orchestra.py     : RoleBudgetLedger, StageSpec, StageTrace, OrchestraTrace, run_staged_orchestra()
  - diagnose.py      : BottleneckDiagnosis, diagnose(), export_sdpo_record()
  - metabolism.py    : propose_prune_mutation(), find_promotion_or_sink_candidates(), build_sink_mutation()
  - engine.py        : OuterHarnessEngine, MetaProposer, CallableMetaProposer, HeuristicMetabolismProposer
  - llm_driver.py    : CLIExecSolverAdapter, CLIExecMetaProposer, run_automated_outer_loop()
"""

from __future__ import annotations

from metron.outer.archive import (
    ArchiveEntry,
    ParentSelectStrategy,
    ParetoArchive,
    dominates,
)
from metron.outer.bundle import (
    ALL_MUTATION_AXES,
    CODE_AXES,
    CONTEXT_AXES,
    DEFAULT_MAX_ALWAYS_CHARS,
    DEFAULT_SOLVE_PY,
    METABOLISM_AXES,
    BundleManifest,
    CompiledContext,
    EpisodicEntry,
    HarnessBundle,
    HarnessMutation,
    MutationAxis,
    ToolIndexEntry,
    TriggerCard,
    apply_mutation,
    compute_bundle_digest,
    create_empty_bundle,
)
from metron.outer.diagnose import (
    HARD_METROLOGY_FAULTS,
    BottleneckDiagnosis,
    diagnose,
    export_sdpo_record,
    is_code_sinkable_pattern,
)
from metron.outer.engine import (
    CallableMetaProposer,
    CurriculumReport,
    EvolutionStepResult,
    HeuristicMetabolismProposer,
    MetaProposer,
    OuterHarnessEngine,
)
from metron.outer.llm_driver import (
    CLIExecMetaProposer,
    CLIExecSolverAdapter,
    build_codex_exec_command,
    parse_and_validate_mutation,
    parse_cli_jsonl_telemetry,
    run_automated_outer_loop,
    serialize_meta_proposer_input,
)
from metron.outer.metabolism import (
    build_sink_mutation,
    find_promotion_or_sink_candidates,
    propose_prune_mutation,
)
from metron.outer.metrics import (
    LongHorizonMetrics,
    RegressionBudget,
    check_regression_gate,
    compute_long_horizon_metrics,
    cost_units,
    oriented_score,
)
from metron.outer.multifidelity import (
    ActiveAcquisitionPolicy,
    CandidateProbe,
    MultiFidelityResidualDataset,
    ResidualPoint,
)
from metron.outer.orchestra import (
    OrchestraTrace,
    RoleBudgetLedger,
    StageSpec,
    StageTrace,
    run_staged_orchestra,
)
from metron.outer.protocol import (
    EpisodeCost,
    EpisodeOutcome,
    GenericStreamTaskEnv,
    MetronDomainTaskEnv,
    OuterTask,
    TaskEnvironment,
)

__all__ = [
    "ALL_MUTATION_AXES",
    "CODE_AXES",
    "CONTEXT_AXES",
    "DEFAULT_MAX_ALWAYS_CHARS",
    "DEFAULT_SOLVE_PY",
    "HARD_METROLOGY_FAULTS",
    "METABOLISM_AXES",
    "ActiveAcquisitionPolicy",
    "ArchiveEntry",
    "BottleneckDiagnosis",
    "BundleManifest",
    "CLIExecMetaProposer",
    "CLIExecSolverAdapter",
    "CallableMetaProposer",
    "CandidateProbe",
    "CompiledContext",
    "CurriculumReport",
    "EpisodeCost",
    "EpisodeOutcome",
    "EpisodicEntry",
    "EvolutionStepResult",
    "GenericStreamTaskEnv",
    "HarnessBundle",
    "HarnessMutation",
    "HeuristicMetabolismProposer",
    "LongHorizonMetrics",
    "MetaProposer",
    "MetronDomainTaskEnv",
    "MultiFidelityResidualDataset",
    "MutationAxis",
    "OrchestraTrace",
    "OuterHarnessEngine",
    "OuterTask",
    "ParentSelectStrategy",
    "ParetoArchive",
    "RegressionBudget",
    "ResidualPoint",
    "RoleBudgetLedger",
    "StageSpec",
    "StageTrace",
    "TaskEnvironment",
    "ToolIndexEntry",
    "TriggerCard",
    "apply_mutation",
    "build_codex_exec_command",
    "build_sink_mutation",
    "check_regression_gate",
    "compute_bundle_digest",
    "compute_long_horizon_metrics",
    "cost_units",
    "create_empty_bundle",
    "diagnose",
    "dominates",
    "export_sdpo_record",
    "find_promotion_or_sink_candidates",
    "is_code_sinkable_pattern",
    "oriented_score",
    "parse_and_validate_mutation",
    "parse_cli_jsonl_telemetry",
    "propose_prune_mutation",
    "run_automated_outer_loop",
    "run_staged_orchestra",
    "serialize_meta_proposer_input",
]
