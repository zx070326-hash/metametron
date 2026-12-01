"""Layer 3: Thin Emergent RSI Loop (`metron.loop`) + Academic Benchmark Protocol."""

from metron.loop.benchmark_protocol import (
    ArmBenchmarkResult,
    CausalVerifierAblationResult,
    DualEvolutionBenchmarkReport,
    DualEvolutionBenchmarkSuite,
    RoundCurriculum,
    render_paper_report_markdown,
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
    "CausalVerifierAblationResult",
    "DualEvolutionBenchmarkReport",
    "DualEvolutionBenchmarkSuite",
    "DualEvolutionLoop",
    "DualEvolutionRunSummary",
    "FrontierBlindspotSignal",
    "RSIRoundRecord",
    "RoundCurriculum",
    "default_feasible_policy_proposer",
    "render_paper_report_markdown",
]
