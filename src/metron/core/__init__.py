"""Shared domain-agnostic primitives for Metron v2 (`metron.core`)."""

from metron.core.digest import (
    canonical_json,
    content_digest,
    files_digest,
    sha256_bytes,
)
from metron.core.types import (
    CORE_F01_HANDOFF_DIGEST_MISMATCH,
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    CORE_F05_ROBUSTNESS_COLLAPSE,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    FIDELITY_TIER_RANK,
    EvidenceSource,
    fidelity_tier_rank,
    utc_now_iso,
)

__all__ = [
    "CORE_F01_HANDOFF_DIGEST_MISMATCH",
    "CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL",
    "CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL",
    "CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE",
    "CORE_F05_ROBUSTNESS_COLLAPSE",
    "CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT",
    "EvidenceSource",
    "FIDELITY_TIER_RANK",
    "canonical_json",
    "content_digest",
    "fidelity_tier_rank",
    "files_digest",
    "sha256_bytes",
    "utc_now_iso",
]
