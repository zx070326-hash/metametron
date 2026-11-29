"""Strict schemas for Artifact 3: Human-Mimicking 3-Tier Compilable Hybrid Verifier.

Defines:
  - `HumanFeedback`: sparse human scientist critique / pairwise / verdict signal
  - `TastePredicate`: deterministic executable human-taste rule compiled into Tier 2
  - `PhysicsEnvelopeRule`: Tier 1 trust-region & multi-fidelity residual threshold rule
  - `PreferenceWeights`: Tier 3 calibrated pairwise preference model parameters
  - `VerifierSnapshot`: content-addressed immutable version V_t of the 3-tier verifier
  - `VerifierCertificate`: factorized T1/T2/T3 verdict emitted to Actor Evolution
  - `VerifierDiffReport`: white-box audit of what changed from V_before -> V_after
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from metron.core.digest import content_digest
from metron.core.types import EvidenceSource, utc_now_iso

ALLOWED_PREDICATE_OPS: frozenset[str] = frozenset(
    {"<=", "<", ">=", ">", "==", "!=", "in", "subset_of", "disjoint_from"}
)

VerdictKind = Literal[
    "ADMITTED",
    "REJECTED_T1_PHYSICS",
    "REJECTED_T2_TASTE",
    "REJECTED_T3_PREF",
    "ESCALATE_TO_ORACLE",
]

ActorRouteTarget = Literal[
    "exec_tools",
    "exec_policy_feasible",
    "exec_policy_search",
    "thin_mem",
    "none",
]


@dataclass(frozen=True)
class CandidateRecord:
    """Normalized representation of a candidate design submitted to `HybridVerifier`."""

    candidate_id: str
    task_id: str
    domain_id: str
    descriptors: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    primary_score: float = 0.0
    physics_faults: tuple[dict[str, Any], ...] = ()
    oracle_fidelity_tier: str = "surrogate"
    oracle_discrepancy_rel: float = 0.0
    perturbed_feasible: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HumanFeedback:
    """Sparse human scientist feedback signal driving Verifier evolution (V_t -> V_{t+1})."""

    feedback_id: str
    round_index: int
    domain_id: str
    kind: Literal["critique", "pairwise", "verdict"]
    candidate_ids: tuple[str, ...]
    rationale: str
    preferred_candidate_id: str | None = None
    human_approved: bool | None = None
    suggested_axes: tuple[str, ...] = ()
    # Optional structured numeric/set hints extracted directly or via Distill-to-Code
    extracted_rules: tuple[dict[str, Any], ...] = ()
    is_held_out_eval: bool = False
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TastePredicate:
    """Tier-2 deterministic executable predicate distilled from human scientist intuition."""

    predicate_id: str
    field: str
    op: str
    value: Any
    description: str
    source_feedback_ids: tuple[str, ...] = ()
    domain_id: str = "*"  # "*" applies across domains, or specific domain_id
    severity: Literal["hard_reject", "soft_penalty"] = "hard_reject"
    penalty_weight: float = 0.25

    def __post_init__(self) -> None:
        if self.op not in ALLOWED_PREDICATE_OPS:
            raise ValueError(
                f"Unsupported TastePredicate op {self.op!r}; allowed={sorted(ALLOWED_PREDICATE_OPS)}"
            )
        if not self.field or not self.predicate_id:
            raise ValueError("TastePredicate requires non-empty predicate_id and field.")

    def to_declarative_constraint(self) -> dict[str, Any]:
        """Convert to a Metron Core declarative `spec.constraints` entry."""
        return {
            "descriptor": self.field,
            "op": self.op,
            "value": self.value,
            "source": EvidenceSource.SCIENTIST_PREF.value,
            "predicate_id": self.predicate_id,
            "description": self.description,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PhysicsEnvelopeRule:
    """Tier-1 trust-region envelope and multi-fidelity discrepancy gate."""

    rule_id: str
    domain_id: str = "*"
    max_surrogate_discrepancy_rel: float = 0.15
    require_perturbed_feasibility: bool = True
    feature_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Optional linear residual calibration correction: predicted_gap = bias + sum(w_k * x_k)
    residual_bias: float = 0.0
    residual_weights: dict[str, float] = field(default_factory=dict)
    source_feedback_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["feature_bounds"] = {k: list(v) for k, v in self.feature_bounds.items()}
        return d


@dataclass(frozen=True)
class PreferenceWeights:
    """Tier-3 calibrated linear/Bradley-Terry preference ranker over structured features."""

    feature_weights: dict[str, float] = field(default_factory=dict)
    feature_scales: dict[str, float] = field(default_factory=dict)
    bias: float = 0.0
    min_preference_threshold: float = -1e9
    trained_pair_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerifierSnapshot:
    """Immutable content-addressed snapshot of the 3-Tier Compilable Hybrid Verifier V_t."""

    version_id: str
    generation: int
    parent_version_id: str | None
    t1_envelopes: tuple[PhysicsEnvelopeRule, ...] = ()
    t2_predicates: tuple[TastePredicate, ...] = ()
    t3_preference: PreferenceWeights = field(default_factory=PreferenceWeights)
    distilled_feedback_ids: tuple[str, ...] = ()
    consistency_score: float = 1.0
    created_at: str = field(default_factory=utc_now_iso)

    @property
    def digest(self) -> str:
        payload = {
            "t1_envelopes": [e.to_dict() for e in self.t1_envelopes],
            "t2_predicates": [p.to_dict() for p in self.t2_predicates],
            "t3_preference": self.t3_preference.to_dict(),
        }
        return f"ver:{content_digest(payload)[:16]}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["digest"] = self.digest
        return d


@dataclass(frozen=True)
class VerifierCertificate:
    """Rich factorized diagnostic signal emitted by Verifier V_t -> Actor A_t."""

    verifier_version: str
    verifier_digest: str
    task_id: str
    candidate_id: str
    domain_id: str
    verdict: VerdictKind
    t1_oracle_replaced: bool
    t1_physics_faults: tuple[dict[str, Any], ...]
    t1_predicted_discrepancy_rel: float
    t2_failed_predicates: tuple[dict[str, Any], ...]
    t3_preference_score: float
    t3_tradeoff_summary: str
    recommended_actor_target: ActorRouteTarget
    composite_score: float

    @property
    def passed(self) -> bool:
        return self.verdict == "ADMITTED"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["passed"] = self.passed
        return d


@dataclass(frozen=True)
class VerifierDiffReport:
    """White-box structural diff auditing what changed from V_before -> V_after."""

    before_version: str
    after_version: str
    before_digest: str
    after_digest: str
    added_t1_rules: tuple[str, ...]
    updated_t1_rules: tuple[str, ...]
    added_t2_predicates: tuple[str, ...]
    tightened_t2_predicates: tuple[str, ...]
    t3_weight_deltas: dict[str, float]
    newly_absorbed_feedback_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
