"""Metron v2 Metrology Foundation (`metron.metrology`).

Clean semantic namespace re-exporting the immutable Zone C metrology kernel,
epistemic types (`CORE_F01..CORE_F06`), `MetronHarness`, `JournalStore`,
`DomainPack` SPI, and `ZoneBToolLibrary` from `metron.core` while preserving
100% backward compatibility for all existing `metron.core` imports and tests.
"""

from metron.core.admission import AdmissionView, compute_admission_view
from metron.core.authority import AuthorityGate
from metron.core.digest import (
    canonical_json,
    content_digest,
    core_zone_c_files,
    files_digest,
    sha256_bytes,
)
from metron.core.harness import MetronHarness
from metron.core.journal import JournalStore
from metron.core.qualify import QualificationEngine
from metron.core.rsi import PairedOutcome, RSIEngine
from metron.core.scientist import PaperBaselineAnchor, ScientistBridge
from metron.core.spi import DomainPack, DomainRegistry
from metron.core.tool_library import ZoneBToolLibrary
from metron.core.types import (
    CORE_F01_HANDOFF_DIGEST_MISMATCH,
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    CORE_F05_ROBUSTNESS_COLLAPSE,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    AdmissionStatus,
    AssessmentRole,
    AuthorityAction,
    AuthorityGrant,
    BudgetExhaustedError,
    CanonicalCandidate,
    Consequence,
    CostVector,
    Edge,
    EdgeKind,
    EvidenceSource,
    Exactness,
    Fault,
    GenerationStamp,
    OracleEvaluation,
    ProvenancedNumber,
    QualificationCertificate,
    QualificationStatus,
    Ruling,
    Spec,
    ToolKind,
    ToolRecord,
    fidelity_tier_rank,
    utc_now_iso,
)

__all__ = [
    "AdmissionStatus",
    "AdmissionView",
    "AssessmentRole",
    "AuthorityAction",
    "AuthorityGate",
    "AuthorityGrant",
    "BudgetExhaustedError",
    "CORE_F01_HANDOFF_DIGEST_MISMATCH",
    "CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL",
    "CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL",
    "CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE",
    "CORE_F05_ROBUSTNESS_COLLAPSE",
    "CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT",
    "CanonicalCandidate",
    "Consequence",
    "CostVector",
    "DomainPack",
    "DomainRegistry",
    "Edge",
    "EdgeKind",
    "EvidenceSource",
    "Exactness",
    "Fault",
    "GenerationStamp",
    "JournalStore",
    "MetronHarness",
    "OracleEvaluation",
    "PairedOutcome",
    "PaperBaselineAnchor",
    "ProvenancedNumber",
    "QualificationCertificate",
    "QualificationEngine",
    "QualificationStatus",
    "RSIEngine",
    "Ruling",
    "ScientistBridge",
    "Spec",
    "ToolKind",
    "ToolRecord",
    "ZoneBToolLibrary",
    "canonical_json",
    "compute_admission_view",
    "content_digest",
    "core_zone_c_files",
    "fidelity_tier_rank",
    "files_digest",
    "sha256_bytes",
    "utc_now_iso",
]
