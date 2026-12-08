"""Unified 4-Layer Harbor + Archive RSI, Cross-Generation & Sleep Consolidation Coordinators (`metron.loop`)."""

from metron.loop.generation import (
    GenerationConfig,
    GenerationRecord,
    RedLineGuardedOracle,
    run_generation,
    run_generations,
)
from metron.loop.rsi_loop import (
    DualEvolutionLoop,
    DualEvolutionRunSummary,
    FrontierBlindspotSignal,
    RSIRoundRecord,
)
from metron.loop.sleep_consolidation import (
    SleepTriggerConfig,
    SleepWatermarkState,
    is_domain_agnostic_meta_asset,
    record_generation_sleep_signals,
    run_sleep_consolidation,
    should_trigger_sleep,
)

__all__ = [
    "DualEvolutionLoop",
    "DualEvolutionRunSummary",
    "FrontierBlindspotSignal",
    "GenerationConfig",
    "GenerationRecord",
    "RSIRoundRecord",
    "RedLineGuardedOracle",
    "SleepTriggerConfig",
    "SleepWatermarkState",
    "is_domain_agnostic_meta_asset",
    "record_generation_sleep_signals",
    "run_generation",
    "run_generations",
    "run_sleep_consolidation",
    "should_trigger_sleep",
]
