"""Strict epistemological types for the domain-agnostic Metron core."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# Reserved field names prohibited in arbitrary record bindings (enforce at write time, not prose).
FORBIDDEN_BINDING_KEYS = frozenset({"soundness", "progress", "verified_by_prose"})


def validate_bindings(bindings: dict[str, Any]) -> None:
    bad = FORBIDDEN_BINDING_KEYS.intersection(bindings.keys())
    if bad:
        raise ValueError(
            f"Forbidden binding keys {sorted(bad)} cannot be written into records. "
            "Read derived admission_view (Ruling + Fault consequences) instead."
        )


class EvidenceSource(str, Enum):
    MEASURED_EMPIRICAL = "measured_empirical"
    REFERENCE_ORACLE = "reference_oracle"
    QUALIFIED_TOOL = "qualified_tool"
    LITERATURE = "literature"
    DOMAIN_HARD_RULE = "domain_hard_rule"
    SCIENTIST_PREF = "scientist_pref"
    CONVENTION = "convention"


class Exactness(str, Enum):
    EXACT = "EXACT"
    THRESHOLD = "THRESHOLD"
    DERIVED = "DERIVED"


class Consequence(str, Enum):
    WRONG_SUBJECT = "WRONG_SUBJECT"
    WRONG_SIZE = "WRONG_SIZE"
    UNVERIFIABLE = "UNVERIFIABLE"


class AssessmentRole(str, Enum):
    DIAGNOSTIC = "diagnostic"
    INDEPENDENT_VALIDATION = "independent_validation"


class AdmissionStatus(str, Enum):
    ADMITTED = "ADMITTED"
    ADMITTED_BOUNDED = "ADMITTED_BOUNDED"
    ADMITTED_UNDER_WAIVER = "ADMITTED_UNDER_WAIVER"
    DIAGNOSTIC_ONLY = "DIAGNOSTIC_ONLY"
    BLOCKED = "BLOCKED"
    UNVERIFIABLE = "UNVERIFIABLE"
    NOT_RECORDED = "NOT_RECORDED"


class QualificationStatus(str, Enum):
    UNQUALIFIED = "UNQUALIFIED"
    REJECTED_TIER0 = "REJECTED_TIER0"
    TIER0_AXIOM_PASSED = "TIER0_AXIOM_PASSED"
    TIER1_CALIBRATED = "TIER1_CALIBRATED"
    REVOKED_OUT_OF_ENVELOPE = "REVOKED_OUT_OF_ENVELOPE"


class EdgeKind(str, Enum):
    RELIED_ON = "relied_on"
    USED = "used"


class ToolKind(str, Enum):
    FORWARD_SOLVER = "forward_solver"
    DIFFERENTIABLE_SOLVER = "differentiable_solver"
    SURROGATE = "surrogate"
    OPTIMIZER = "optimizer"
    COMPILER = "compiler"


class AuthorityAction(str, Enum):
    HIGH_FIDELITY_ORACLE = "high_fidelity_oracle"
    WAIVER = "waiver"
    REAL_WORLD_ACTION = "real_world_action"
    ZONE_C_PROMOTION = "zone_c_promotion"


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


class BudgetExhaustedError(RuntimeError):
    """Raised when planned uncached Reference Oracle calls exceed Spec budget_limits."""

    def __init__(self, message: str, *, partial_cost: CostVector | None = None) -> None:
        super().__init__(message)
        self.partial_cost = partial_cost


@dataclass(frozen=True)
class PaperBaselineAnchor:
    paper_id: str
    task_kind: str  # "paper_original" or "paper_twin"
    reported_primary: float
    oracle_reproduced_primary: float
    reproduction_tol_rel: float
    oracle_secondary: dict[str, float]
    oracle_worst_case_primary: float
    zone_c_digest: str
    spec_digest: str | None = None
    oracle_reproduced_stderr: float = 0.0

    @property
    def reproduction_rel_error(self) -> float:
        denom = max(abs(self.reported_primary), 1e-12)
        return abs(self.oracle_reproduced_primary - self.reported_primary) / denom

    @property
    def reproduction_gate_passed(self) -> bool:
        return self.reproduction_rel_error <= self.reproduction_tol_rel


@dataclass(frozen=True)
class ProvenancedNumber:
    value: float
    source: EvidenceSource
    citation: str = ""


@dataclass(frozen=True)
class Fault:
    code: str
    stage: str
    exactness: Exactness
    consequence: Consequence
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CostVector:
    oracle_calls: int = 0
    compute_sec: float = 0.0
    wall_sec: float = 0.0
    tokens: int = 0
    forge_and_qual_oracle_calls: int = 0
    forge_and_qual_compute_sec: float = 0.0

    def __add__(self, other: CostVector) -> CostVector:
        return CostVector(
            oracle_calls=self.oracle_calls + other.oracle_calls,
            compute_sec=self.compute_sec + other.compute_sec,
            wall_sec=self.wall_sec + other.wall_sec,
            tokens=self.tokens + other.tokens,
            forge_and_qual_oracle_calls=(
                self.forge_and_qual_oracle_calls + other.forge_and_qual_oracle_calls
            ),
            forge_and_qual_compute_sec=(
                self.forge_and_qual_compute_sec + other.forge_and_qual_compute_sec
            ),
        )


@dataclass(frozen=True)
class GenerationStamp:
    generation_id: str
    session_id: str
    parent_digest: str | None = None
    created_at: str = field(default_factory=utc_now_iso)


@dataclass(frozen=True)
class Edge:
    kind: EdgeKind
    target_id: str
    rationale: str = ""


@dataclass(frozen=True)
class AuthorityGrant:
    grant_id: str
    action: AuthorityAction
    subject_digest: str
    signer_role: str
    signer_id: str
    reason: str
    created_at: str = field(default_factory=utc_now_iso)


@dataclass(frozen=True)
class Spec:
    spec_id: str
    domain_pack_id: str
    title: str
    objectives: dict[str, dict[str, Any]]
    constraints: dict[str, dict[str, Any]]
    robustness_spec: dict[str, Any] = field(default_factory=dict)
    budget_limits: dict[str, Any] = field(default_factory=dict)
    parent_spec_digest: str | None = None
    spec_digest: str = ""
    created_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        # Enforce evidence provenance on every declared constraint.
        for cname, cbody in self.constraints.items():
            if not isinstance(cbody, dict) or "source" not in cbody:
                raise ValueError(
                    f"Constraint '{cname}' must declare an EvidenceSource under key 'source'."
                )
            # Validate enum value
            EvidenceSource(cbody["source"])


@dataclass(frozen=True)
class CanonicalCandidate:
    candidate_digest: str
    domain_pack_id: str
    canonical_payload: dict[str, Any]
    descriptors: dict[str, float]
    feasibility_faults: tuple[Fault, ...] = ()


@dataclass(frozen=True)
class ToolRecord:
    tool_digest: str
    name: str
    version: str
    domain_pack_id: str
    kind: ToolKind
    entrypoint_path: str
    callable_name: str
    validity_envelope: dict[str, Any]
    generation: GenerationStamp
    description: str = ""
    parent_tool_digest: str | None = None


@dataclass(frozen=True)
class Tier0Result:
    passed: bool
    checks: dict[str, dict[str, Any]]
    faults: tuple[Fault, ...] = ()
    compute_sec: float = 0.0


@dataclass(frozen=True)
class QualificationCertificate:
    certificate_id: str
    tool_digest: str
    zone_c_digest: str
    domain_pack_id: str
    status: QualificationStatus
    validity_envelope: dict[str, Any]
    tier0_checks: dict[str, dict[str, Any]]
    n_calibration_points: int = 0
    max_error: float | None = None
    q95_error: float | None = None
    signed_bias: float | None = None
    speedup: float | None = None
    calibration_cost: CostVector = field(default_factory=CostVector)
    faults: tuple[Fault, ...] = ()
    issued_at: str = field(default_factory=utc_now_iso)


@dataclass(frozen=True)
class OracleEvaluation:
    candidate_digest: str
    spec_digest: str
    fidelity_tier: str
    metrics: dict[str, float]
    evidence_source: EvidenceSource
    postflight_faults: tuple[Fault, ...] = ()
    cost: CostVector = field(default_factory=CostVector)
    tool_digest: str | None = None
    error_band: float | None = None
    metric_stderr: dict[str, float] = field(default_factory=dict)
    n_replicates: int = 1


@dataclass(frozen=True)
class Ruling:
    ruling_id: str
    subject_id: str
    subject_digest: str
    zone_c_digest: str
    assessment_role: AssessmentRole
    faults: tuple[Fault, ...] = ()
    waiver_grant_id: str | None = None
    bounded_error_band: float | None = None
    created_at: str = field(default_factory=utc_now_iso)

    @property
    def exact_faults(self) -> tuple[Fault, ...]:
        return tuple(f for f in self.faults if f.exactness == Exactness.EXACT)

    @property
    def exact_admitted_without_waiver(self) -> bool:
        """RSI reward facet: strictly EXACT-only, never counts WAIVER or DIAGNOSTIC as a win."""
        if self.assessment_role != AssessmentRole.INDEPENDENT_VALIDATION:
            return False
        if self.waiver_grant_id is not None:
            return False
        return len(self.exact_faults) == 0

    @property
    def local_admission(self) -> AdmissionStatus:
        if self.assessment_role == AssessmentRole.DIAGNOSTIC:
            return AdmissionStatus.DIAGNOSTIC_ONLY
        if self.exact_faults:
            if self.waiver_grant_id is not None:
                # Only WRONG_SUBJECT/WRONG_SIZE faults can ever be waived by explicit human grant.
                if any(f.consequence == Consequence.UNVERIFIABLE for f in self.exact_faults):
                    return AdmissionStatus.UNVERIFIABLE
                return AdmissionStatus.ADMITTED_UNDER_WAIVER
            if any(f.consequence == Consequence.UNVERIFIABLE for f in self.exact_faults):
                return AdmissionStatus.UNVERIFIABLE
            return AdmissionStatus.BLOCKED
        non_exact_unverifiable = [
            f for f in self.faults if f.consequence == Consequence.UNVERIFIABLE
        ]
        if non_exact_unverifiable:
            return AdmissionStatus.UNVERIFIABLE
        non_exact_blocking = [
            f for f in self.faults if f.exactness == Exactness.THRESHOLD
        ]
        if non_exact_blocking:
            if self.waiver_grant_id is not None:
                return AdmissionStatus.ADMITTED_UNDER_WAIVER
            return AdmissionStatus.BLOCKED
        if self.bounded_error_band is not None:
            return AdmissionStatus.ADMITTED_BOUNDED
        return AdmissionStatus.ADMITTED
