"""Artifact 2: Signal-Routed 3-Substrate Actor & Harness Evolution (`metron.actor`)."""

from metron.actor.diff_audit import (
    AlignedGateDecision,
    HarnessDiffReport,
    check_aligned_regression_gate,
    diff_actor_harnesses,
)
from metron.actor.harness import (
    MAX_THIN_MEM_CHARS,
    MAX_THIN_MEM_ENTRIES,
    ActorHarnessSnapshot,
    ActorMutation,
    AssetStatus,
    ExecPolicyAsset,
    ExecToolAsset,
    SubstrateKind,
    ThinMemEntry,
    apply_actor_mutation,
    compile_feasible_projection_policy,
    create_empty_actor_harness,
    strip_harness_substrates,
    validate_python_source,
)
from metron.actor.recertify import (
    RecertificationEvent,
    RecertificationReport,
    recertify_harness_on_verifier_shift,
)
from metron.actor.router import SignalRouteDecision, route_from_certificates

__all__ = [
    "MAX_THIN_MEM_CHARS",
    "MAX_THIN_MEM_ENTRIES",
    "ActorHarnessSnapshot",
    "ActorMutation",
    "AlignedGateDecision",
    "AssetStatus",
    "ExecPolicyAsset",
    "ExecToolAsset",
    "HarnessDiffReport",
    "RecertificationEvent",
    "RecertificationReport",
    "SignalRouteDecision",
    "SubstrateKind",
    "ThinMemEntry",
    "apply_actor_mutation",
    "check_aligned_regression_gate",
    "compile_feasible_projection_policy",
    "create_empty_actor_harness",
    "diff_actor_harnesses",
    "recertify_harness_on_verifier_shift",
    "route_from_certificates",
    "strip_harness_substrates",
    "validate_python_source",
]
