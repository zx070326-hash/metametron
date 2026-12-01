"""Layer 3: Thin Emergent RSI Loop (`metron.loop`) + Academic Benchmark Protocol."""

from metron.loop.benchmark_protocol import (
    ArmBenchmarkResult,
    CausalVerifierAblationResult,
    DualEvolutionBenchmarkReport,
    DualEvolutionBenchmarkSuite,
    RoundCurriculum,
    render_paper_report_markdown,
)
from metron.loop.harbor_rsi import (
    BudgetedHarborOracle,
    HarborAgentContext,
    HarborDualEvolutionRunner,
    HarborRSIRoundReport,
    HarborSolveTrajectory,
    HarborSolverFn,
    HarborTaskSpec,
    default_harbor_solver,
    harbor_report_to_candidate_record,
    load_harbor_task,
)
from metron.loop.rsi_loop import (
    DualEvolutionLoop,
    DualEvolutionRunSummary,
    FrontierBlindspotSignal,
    RSIRoundRecord,
    default_feasible_policy_proposer,
)

__all__ = [
    "ArmBenchmarkResult",
    "BudgetedHarborOracle",
    "CausalVerifierAblationResult",
    "DualEvolutionBenchmarkReport",
    "DualEvolutionBenchmarkSuite",
    "DualEvolutionLoop",
    "DualEvolutionRunSummary",
    "FrontierBlindspotSignal",
    "HarborAgentContext",
    "HarborDualEvolutionRunner",
    "HarborRSIRoundReport",
    "HarborSolveTrajectory",
    "HarborSolverFn",
    "HarborTaskSpec",
    "RSIRoundRecord",
    "RoundCurriculum",
    "default_feasible_policy_proposer",
    "default_harbor_solver",
    "harbor_report_to_candidate_record",
    "load_harbor_task",
    "render_paper_report_markdown",
]
