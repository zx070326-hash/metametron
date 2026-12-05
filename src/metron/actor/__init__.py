"""Layer 2: Unified OO-Harness (`metron.actor`)."""

from metron.actor.diff_audit import (
    AlignedGateDecision,
    HarnessDiffReport,
    check_aligned_regression_gate,
    render_whitebox_diff_markdown,
    summarize_branch_diff,
)
from metron.actor.inner_harness import (
    MAX_THIN_MEM_CHARS,
    AssetSelfTestResult,
    InnerBranchDiffReport,
    InnerSolveResult,
    RouteBranchDecision,
    derive_subclass_branch,
    diff_inner_branches,
    extract_harbor_oracle_source,
    extract_harbor_verifier_source,
    init_base_inner_harness,
    load_inner_harness_instance,
    load_parent_harness_class,
    route_inner_harness,
    run_asset_self_test,
    run_codex_inner_solve,
)
from metron.actor.router import (
    SignalRouteDecision,
    SubstrateKind,
    route_from_certificates,
)
from metron.core.harbor import (
    BudgetedHarborOracle,
    HarborTaskSpec,
    harbor_report_to_candidate_record,
    load_harbor_task,
)

__all__ = [
    "AlignedGateDecision",
    "AssetSelfTestResult",
    "BudgetedHarborOracle",
    "HarborTaskSpec",
    "HarnessDiffReport",
    "InnerBranchDiffReport",
    "InnerSolveResult",
    "MAX_THIN_MEM_CHARS",
    "RouteBranchDecision",
    "SignalRouteDecision",
    "SubstrateKind",
    "check_aligned_regression_gate",
    "derive_subclass_branch",
    "diff_inner_branches",
    "extract_harbor_oracle_source",
    "extract_harbor_verifier_source",
    "harbor_report_to_candidate_record",
    "init_base_inner_harness",
    "load_harbor_task",
    "load_inner_harness_instance",
    "load_parent_harness_class",
    "render_whitebox_diff_markdown",
    "route_from_certificates",
    "route_inner_harness",
    "run_asset_self_test",
    "run_codex_inner_solve",
    "summarize_branch_diff",
]
