"""Layer 0: Immutable Archive & Trusted Computing Base (`metron.kernel`).

Provides tamper-evident lineage logging (`lineage.jsonl`), filesystem-first raw
execution trace storage (`traces/`), versioned verifier archival (`verifiers/`),
and immutable adoption ratchets (`check_inner_ratchet`, `check_outer_meta_ratchet`).
"""

from metron.kernel.archive import (
    VALID_BRANCH_STATUSES,
    LineageKind,
    LineageRecord,
    MetronArchive,
    RatchetDecision,
    TraceView,
    check_incubation_stepping_stone,
    check_inner_ratchet,
    check_outer_meta_ratchet,
)

__all__ = [
    "LineageKind",
    "LineageRecord",
    "MetronArchive",
    "RatchetDecision",
    "TraceView",
    "VALID_BRANCH_STATUSES",
    "check_incubation_stepping_stone",
    "check_inner_ratchet",
    "check_outer_meta_ratchet",
]
