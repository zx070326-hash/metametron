"""Minimal shared epistemological primitives for Metron v2."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EvidenceSource(str, Enum):
    MEASURED_EMPIRICAL = "measured_empirical"
    REFERENCE_ORACLE = "reference_oracle"
    QUALIFIED_TOOL = "qualified_tool"
    LITERATURE = "literature"
    DOMAIN_HARD_RULE = "domain_hard_rule"
    SCIENTIST_PREF = "scientist_pref"
    CONVENTION = "convention"


# Built-in domain-agnostic core fault codes (CORE_F01 - CORE_F06)
CORE_F01_HANDOFF_DIGEST_MISMATCH = "CORE_F01_HANDOFF_DIGEST_MISMATCH"
CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL = "CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL"
CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL = "CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL"
CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE = "CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE"
CORE_F05_ROBUSTNESS_COLLAPSE = "CORE_F05_ROBUSTNESS_COLLAPSE"
CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT = "CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT"

# Domain-agnostic ordinal fidelity ranking for multi-fidelity discrepancy & anti-cherry-picking.
FIDELITY_TIER_RANK: dict[str, int] = {
    "surrogate": 0,
    "low_fidelity": 1,
    "reference": 2,
    "high_fidelity": 3,
    "independent_external": 4,
    "experimental": 5,
}


def fidelity_tier_rank(tier: str) -> int:
    """Return ordinal fidelity rank for a fidelity_tier label (unknown tiers default to 2)."""
    if tier in FIDELITY_TIER_RANK:
        return FIDELITY_TIER_RANK[tier]
    if tier.startswith("qualified_tool:"):
        return 0
    return 2
