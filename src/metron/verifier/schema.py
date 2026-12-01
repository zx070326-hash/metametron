"""Strict schemas for Artifact 3: Human-Mimicking 3-Tier Compilable Hybrid Verifier.

Defines:
  - `CandidateRecord`: normalized design payload + descriptors + fidelity telemetry
  - `HumanFeedback`: sparse human scientist critique / pairwise / verdict signal
  - `TastePredicate`: deterministic executable human-taste rule compiled into Tier 2
    (supports both declarative ops and AST-whitelisted multi-field pure `expr` rules)
  - `PhysicsEnvelopeRule`: Tier 1 trust-region (box + ellipsoidal) & conformalized
    multi-fidelity residual threshold rule
  - `PreferenceWeights`: Tier 3 calibrated Bradley-Terry preference model with diagonal
    Fisher uncertainty estimates for active human querying
  - `VerifierSnapshot`: content-addressed immutable version V_t with JSON serialization
  - `VerifierCertificate`: factorized T1/T2/T3 diagnostic verdict emitted to Actor
  - `VerifierDiffReport`: white-box structural audit of V_before -> V_after
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal, Mapping

from metron.core.digest import content_digest
from metron.core.types import EvidenceSource, utc_now_iso
from metron.verifier.executable_taste import ExecutableTasteChecker
from metron.verifier.safe_expr import validate_safe_expression

ALLOWED_PREDICATE_OPS: frozenset[str] = frozenset(
    {"<=", "<", ">=", ">", "==", "!=", "in", "subset_of", "disjoint_from", "expr"}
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
        d = asdict(self)
        d["physics_faults"] = [dict(f) for f in self.physics_faults]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CandidateRecord:
        return cls(
            candidate_id=str(data["candidate_id"]),
            task_id=str(data["task_id"]),
            domain_id=str(data["domain_id"]),
            descriptors=dict(data.get("descriptors") or {}),
            metrics={str(k): float(v) for k, v in (data.get("metrics") or {}).items()},
            primary_score=float(data.get("primary_score", 0.0)),
            physics_faults=tuple(dict(f) for f in (data.get("physics_faults") or ())),
            oracle_fidelity_tier=str(data.get("oracle_fidelity_tier", "surrogate")),
            oracle_discrepancy_rel=float(data.get("oracle_discrepancy_rel", 0.0)),
            perturbed_feasible=bool(data.get("perturbed_feasible", True)),
            metadata=dict(data.get("metadata") or {}),
        )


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
    # Optional structured numeric/set/expr hints extracted directly or via Distill-to-Code
    extracted_rules: tuple[dict[str, Any], ...] = ()
    is_held_out_eval: bool = False
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["candidate_ids"] = list(self.candidate_ids)
        d["suggested_axes"] = list(self.suggested_axes)
        d["extracted_rules"] = [dict(r) for r in self.extracted_rules]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HumanFeedback:
        return cls(
            feedback_id=str(data["feedback_id"]),
            round_index=int(data["round_index"]),
            domain_id=str(data["domain_id"]),
            kind=str(data["kind"]),  # type: ignore[arg-type]
            candidate_ids=tuple(str(c) for c in (data.get("candidate_ids") or ())),
            rationale=str(data.get("rationale", "")),
            preferred_candidate_id=(
                str(data["preferred_candidate_id"])
                if data.get("preferred_candidate_id") is not None
                else None
            ),
            human_approved=(
                bool(data["human_approved"]) if data.get("human_approved") is not None else None
            ),
            suggested_axes=tuple(str(a) for a in (data.get("suggested_axes") or ())),
            extracted_rules=tuple(dict(r) for r in (data.get("extracted_rules") or ())),
            is_held_out_eval=bool(data.get("is_held_out_eval", False)),
            created_at=str(data.get("created_at") or utc_now_iso()),
        )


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
    # Optional AST-validated pure expression for multi-field/derived rules (`op == "expr"`)
    expression: str = ""
    margin_expr: str = ""

    def __post_init__(self) -> None:
        if self.op not in ALLOWED_PREDICATE_OPS:
            raise ValueError(
                f"Unsupported TastePredicate op {self.op!r}; allowed={sorted(ALLOWED_PREDICATE_OPS)}"
            )
        if self.severity not in ("hard_reject", "soft_penalty"):
            raise ValueError(
                f"Unsupported TastePredicate severity {self.severity!r}; expected 'hard_reject' or 'soft_penalty'."
            )
        if not self.predicate_id:
            raise ValueError("TastePredicate requires non-empty predicate_id.")
        if self.op == "expr":
            expr_src = self.expression or (self.value if isinstance(self.value, str) else "")
            if not expr_src.strip():
                raise ValueError("TastePredicate with op='expr' requires non-empty `expression`.")
            validate_safe_expression(expr_src)
            if self.margin_expr.strip():
                validate_safe_expression(self.margin_expr)
            if not self.field:
                object.__setattr__(self, "field", "__expr__")
            if not self.expression:
                object.__setattr__(self, "expression", expr_src.strip())
        elif not self.field:
            raise ValueError("TastePredicate requires non-empty field.")

    def to_declarative_constraint(self) -> dict[str, Any]:
        """Convert to a Metron Core declarative `spec.constraints` entry."""
        out: dict[str, Any] = {
            "descriptor": self.field,
            "op": self.op,
            "value": self.value,
            "source": EvidenceSource.SCIENTIST_PREF.value,
            "predicate_id": self.predicate_id,
            "description": self.description,
        }
        if self.expression:
            out["expression"] = self.expression
        if self.margin_expr:
            out["margin_expr"] = self.margin_expr
        return out

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["source_feedback_ids"] = list(self.source_feedback_ids)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TastePredicate:
        return cls(
            predicate_id=str(data["predicate_id"]),
            field=str(data.get("field", "")),
            op=str(data["op"]),
            value=data.get("value"),
            description=str(data.get("description", "")),
            source_feedback_ids=tuple(str(x) for x in (data.get("source_feedback_ids") or ())),
            domain_id=str(data.get("domain_id", "*")),
            severity=str(data.get("severity", "hard_reject")),  # type: ignore[arg-type]
            penalty_weight=float(data.get("penalty_weight", 0.25)),
            expression=str(data.get("expression", "")),
            margin_expr=str(data.get("margin_expr", "")),
        )


@dataclass(frozen=True)
class PhysicsEnvelopeRule:
    """Tier-1 conformalized trust-region envelope and multi-fidelity discrepancy gate."""

    rule_id: str
    domain_id: str = "*"
    max_surrogate_discrepancy_rel: float = 0.15
    require_perturbed_feasibility: bool = True
    feature_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Calibrated linear residual predictor: predicted_gap = bias + sum(w_k * x_k)
    residual_bias: float = 0.0
    residual_weights: dict[str, float] = field(default_factory=dict)
    source_feedback_ids: tuple[str, ...] = ()
    # Conformalized finite-sample uncertainty upper bound: U(x) = |r_hat(x)| + conformal_quantile
    conformal_quantile: float = 0.0
    conformal_alpha: float = 0.10
    calibration_sample_count: int = 0
    # Optional standardized ellipsoidal trust region (RMS z-score <= max_z_radius)
    feature_means: dict[str, float] = field(default_factory=dict)
    feature_stds: dict[str, float] = field(default_factory=dict)
    max_z_radius: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["feature_bounds"] = {k: [float(v[0]), float(v[1])] for k, v in self.feature_bounds.items()}
        d["source_feedback_ids"] = list(self.source_feedback_ids)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhysicsEnvelopeRule:
        raw_bounds = data.get("feature_bounds") or {}
        bounds: dict[str, tuple[float, float]] = {
            str(k): (float(v[0]), float(v[1]))
            for k, v in raw_bounds.items()
            if isinstance(v, (list, tuple)) and len(v) == 2
        }
        return cls(
            rule_id=str(data["rule_id"]),
            domain_id=str(data.get("domain_id", "*")),
            max_surrogate_discrepancy_rel=float(data.get("max_surrogate_discrepancy_rel", 0.15)),
            require_perturbed_feasibility=bool(data.get("require_perturbed_feasibility", True)),
            feature_bounds=bounds,
            residual_bias=float(data.get("residual_bias", 0.0)),
            residual_weights={str(k): float(v) for k, v in (data.get("residual_weights") or {}).items()},
            source_feedback_ids=tuple(str(x) for x in (data.get("source_feedback_ids") or ())),
            conformal_quantile=float(data.get("conformal_quantile", 0.0)),
            conformal_alpha=float(data.get("conformal_alpha", 0.10)),
            calibration_sample_count=int(data.get("calibration_sample_count", 0)),
            feature_means={str(k): float(v) for k, v in (data.get("feature_means") or {}).items()},
            feature_stds={str(k): float(v) for k, v in (data.get("feature_stds") or {}).items()},
            max_z_radius=float(data.get("max_z_radius", 0.0)),
        )


@dataclass(frozen=True)
class PreferenceWeights:
    """Tier-3 calibrated Bradley-Terry preference ranker over structured features."""

    feature_weights: dict[str, float] = field(default_factory=dict)
    feature_scales: dict[str, float] = field(default_factory=dict)
    bias: float = 0.0
    min_preference_threshold: float = -1e9
    trained_pair_count: int = 0
    temperature: float = 1.0
    calibration_log_loss: float = 0.0
    # Diagonal Laplace/Fisher posterior variance per normalized feature (for active human querying)
    feature_uncertainties: dict[str, float] = field(default_factory=dict)
    # Optional per-domain isolated Bradley-Terry weights preventing cross-domain feature contamination
    domain_feature_weights: dict[str, dict[str, float]] = field(default_factory=dict)
    domain_feature_scales: dict[str, dict[str, float]] = field(default_factory=dict)
    domain_feature_uncertainties: dict[str, dict[str, float]] = field(default_factory=dict)

    def weights_for_domain(
        self, domain_id: str
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """Return `(weights, scales, uncertainties)` isolated for `domain_id` if available."""
        if domain_id in self.domain_feature_weights and self.domain_feature_weights[domain_id]:
            return (
                dict(self.domain_feature_weights[domain_id]),
                dict(self.domain_feature_scales.get(domain_id) or self.feature_scales),
                dict(self.domain_feature_uncertainties.get(domain_id) or self.feature_uncertainties),
            )
        return (
            dict(self.feature_weights),
            dict(self.feature_scales),
            dict(self.feature_uncertainties),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreferenceWeights:
        return cls(
            feature_weights={str(k): float(v) for k, v in (data.get("feature_weights") or {}).items()},
            feature_scales={str(k): float(v) for k, v in (data.get("feature_scales") or {}).items()},
            bias=float(data.get("bias", 0.0)),
            min_preference_threshold=float(data.get("min_preference_threshold", -1e9)),
            trained_pair_count=int(data.get("trained_pair_count", 0)),
            temperature=float(data.get("temperature", 1.0)),
            calibration_log_loss=float(data.get("calibration_log_loss", 0.0)),
            feature_uncertainties={
                str(k): float(v) for k, v in (data.get("feature_uncertainties") or {}).items()
            },
            domain_feature_weights={
                str(dom): {str(k): float(v) for k, v in (wmap or {}).items()}
                for dom, wmap in (data.get("domain_feature_weights") or {}).items()
            },
            domain_feature_scales={
                str(dom): {str(k): float(v) for k, v in (smap or {}).items()}
                for dom, smap in (data.get("domain_feature_scales") or {}).items()
            },
            domain_feature_uncertainties={
                str(dom): {str(k): float(v) for k, v in (umap or {}).items()}
                for dom, umap in (data.get("domain_feature_uncertainties") or {}).items()
            },
        )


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
    t2_executable_checkers: tuple[ExecutableTasteChecker, ...] = ()

    @property
    def digest(self) -> str:
        payload: dict[str, Any] = {
            "t1_envelopes": [e.to_dict() for e in self.t1_envelopes],
            "t2_predicates": [p.to_dict() for p in self.t2_predicates],
            "t3_preference": self.t3_preference.to_dict(),
        }
        if self.t2_executable_checkers:
            payload["t2_executable_checkers"] = [c.to_dict() for c in self.t2_executable_checkers]
        return f"ver:{content_digest(payload)[:16]}"

    def to_dict(self) -> dict[str, Any]:
        d = {
            "version_id": self.version_id,
            "generation": self.generation,
            "parent_version_id": self.parent_version_id,
            "t1_envelopes": [e.to_dict() for e in self.t1_envelopes],
            "t2_predicates": [p.to_dict() for p in self.t2_predicates],
            "t2_executable_checkers": [c.to_dict() for c in self.t2_executable_checkers],
            "t3_preference": self.t3_preference.to_dict(),
            "distilled_feedback_ids": list(self.distilled_feedback_ids),
            "consistency_score": self.consistency_score,
            "created_at": self.created_at,
            "digest": self.digest,
        }
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VerifierSnapshot:
        return cls(
            version_id=str(data["version_id"]),
            generation=int(data["generation"]),
            parent_version_id=(
                str(data["parent_version_id"])
                if data.get("parent_version_id") is not None
                else None
            ),
            t1_envelopes=tuple(
                PhysicsEnvelopeRule.from_dict(e) for e in (data.get("t1_envelopes") or ())
            ),
            t2_predicates=tuple(
                TastePredicate.from_dict(p) for p in (data.get("t2_predicates") or ())
            ),
            t3_preference=PreferenceWeights.from_dict(data.get("t3_preference") or {}),
            distilled_feedback_ids=tuple(
                str(fid) for fid in (data.get("distilled_feedback_ids") or ())
            ),
            consistency_score=float(data.get("consistency_score", 1.0)),
            created_at=str(data.get("created_at") or utc_now_iso()),
            t2_executable_checkers=tuple(
                ExecutableTasteChecker.from_dict(c)
                for c in (data.get("t2_executable_checkers") or ())
            ),
        )

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> VerifierSnapshot:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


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
    t1_conformal_upper_bound: float = 0.0
    epistemic_uncertainty: float = 0.0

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
    added_t2_checkers: tuple[str, ...] = ()
    updated_t2_checkers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
