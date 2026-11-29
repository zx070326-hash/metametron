"""Tier-1/Tier-2/Tier-3 Compilable Hybrid Verifier runtime (`HybridVerifier`).

Evaluates any `CandidateRecord` deterministically across:
  - T1 (`PhysicsEnvelopeVerifier`): hard metrology faults (`CORE_F01..F06`),
    perturbed feasibility (`CORE_F05`), feature trust-region bounds (`CORE_F04`),
    and calibrated multi-fidelity discrepancy (`CORE_F06`). Safely sets
    `t1_oracle_replaced=True` ONLY when inside certified trust bounds.
  - T2 (`TastePredicateLibrary`): deterministic executable human-taste predicates
    compiled from sparse human scientist feedback (zero variance, zero LLM cost).
  - T3 (`CalibratedPreferenceModel`): calibrated multi-objective preference score
    capturing subtle human trade-offs (performance vs simplicity vs robustness).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from metron.core.types import (
    CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    CORE_F05_ROBUSTNESS_COLLAPSE,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    fidelity_tier_rank,
)
from metron.verifier.schema import (
    ActorRouteTarget,
    CandidateRecord,
    PhysicsEnvelopeRule,
    PreferenceWeights,
    TastePredicate,
    VerdictKind,
    VerifierCertificate,
    VerifierSnapshot,
)


def _lookup_field(candidate: CandidateRecord, field: str) -> tuple[bool, Any]:
    if field in candidate.descriptors:
        return True, candidate.descriptors[field]
    if field in candidate.metrics:
        return True, candidate.metrics[field]
    if field == "primary_score":
        return True, candidate.primary_score
    if "." in field:
        cur: Any = candidate.descriptors
        for seg in field.split("."):
            if isinstance(cur, Mapping) and seg in cur:
                cur = cur[seg]
            else:
                cur = None
                break
        if cur is not None:
            return True, cur
    return False, None


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def evaluate_predicate(pred: TastePredicate, candidate: CandidateRecord) -> tuple[bool, dict[str, Any] | None]:
    """Evaluate one deterministic T2 TastePredicate against a candidate."""
    if pred.domain_id not in ("*", candidate.domain_id):
        return True, None

    found, obs = _lookup_field(candidate, pred.field)
    if not found:
        return False, {
            "predicate_id": pred.predicate_id,
            "field": pred.field,
            "op": pred.op,
            "limit": pred.value,
            "observed": None,
            "margin": None,
            "severity": pred.severity,
            "reason": f"Missing required taste descriptor {pred.field!r}",
            "source_feedback_ids": list(pred.source_feedback_ids),
        }

    op = pred.op
    limit = pred.value
    ok = False
    margin: float | None = None

    if op in ("<=", "<", ">=", ">"):
        if _is_num(obs) and _is_num(limit):
            o_f, l_f = float(obs), float(limit)
            if op == "<=":
                ok = o_f <= l_f
                margin = l_f - o_f
            elif op == "<":
                ok = o_f < l_f
                margin = l_f - o_f
            elif op == ">=":
                ok = o_f >= l_f
                margin = o_f - l_f
            elif op == ">":
                ok = o_f > l_f
                margin = o_f - l_f
    elif op == "==":
        ok = obs == limit
    elif op == "!=":
        ok = obs != limit
    elif op == "in":
        if isinstance(limit, (list, tuple, set, frozenset)):
            ok = obs in limit
    elif op == "subset_of":
        if isinstance(obs, (list, tuple, set, frozenset)) and isinstance(limit, (list, tuple, set, frozenset)):
            ok = set(obs).issubset(set(limit))
            if not ok:
                extra = sorted(str(x) for x in (set(obs) - set(limit)))
                margin = -float(len(extra))
    elif op == "disjoint_from":
        if isinstance(obs, (list, tuple, set, frozenset)) and isinstance(limit, (list, tuple, set, frozenset)):
            overlap = set(obs).intersection(set(limit))
            ok = len(overlap) == 0
            if not ok:
                margin = -float(len(overlap))

    if ok:
        return True, None

    return False, {
        "predicate_id": pred.predicate_id,
        "field": pred.field,
        "op": op,
        "limit": limit,
        "observed": obs,
        "margin": margin,
        "severity": pred.severity,
        "description": pred.description,
        "source_feedback_ids": list(pred.source_feedback_ids),
    }


def _evaluate_t1_physics(
    candidate: CandidateRecord,
    envelopes: Sequence[PhysicsEnvelopeRule],
) -> tuple[list[dict[str, Any]], bool, float, bool]:
    """Return `(faults, oracle_replaced, predicted_discrepancy_rel, escalate_to_oracle)`."""
    faults: list[dict[str, Any]] = [dict(f) for f in candidate.physics_faults]
    tier_rank = fidelity_tier_rank(candidate.oracle_fidelity_tier)
    is_exact_oracle = tier_rank >= 2  # reference / high_fidelity / external / experimental

    applicable = [e for e in envelopes if e.domain_id in ("*", candidate.domain_id)]
    if not applicable:
        applicable = [PhysicsEnvelopeRule(rule_id="default_envelope", domain_id="*")]

    predicted_gap = float(candidate.oracle_discrepancy_rel)
    out_of_envelope = False
    discrepancy_breach = False

    for rule in applicable:
        if rule.require_perturbed_feasibility and not candidate.perturbed_feasible:
            faults.append(
                {
                    "code": CORE_F05_ROBUSTNESS_COLLAPSE,
                    "rule_id": rule.rule_id,
                    "detail": "Candidate failed perturbed fabrication feasibility check.",
                }
            )

        # Predict residual discrepancy using rule's calibrated linear model (if surrogate/low-fid)
        if not is_exact_oracle and (rule.residual_weights or rule.residual_bias != 0.0):
            est = float(rule.residual_bias)
            for fname, weight in rule.residual_weights.items():
                found, val = _lookup_field(candidate, fname)
                if found and _is_num(val):
                    est += float(weight) * float(val)
            predicted_gap = max(predicted_gap, abs(est))

        # Feature trust-region bounds check (CORE_F04)
        for fname, (lo, hi) in rule.feature_bounds.items():
            found, val = _lookup_field(candidate, fname)
            if not found or not _is_num(val):
                continue
            vf = float(val)
            if vf < float(lo) or vf > float(hi):
                out_of_envelope = True
                faults.append(
                    {
                        "code": CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
                        "rule_id": rule.rule_id,
                        "field": fname,
                        "observed": vf,
                        "bounds": [float(lo), float(hi)],
                        "detail": f"Feature {fname}={vf:.4g} outside certified trust envelope [{lo}, {hi}].",
                    }
                )

        if predicted_gap > float(rule.max_surrogate_discrepancy_rel):
            discrepancy_breach = True
            faults.append(
                {
                    "code": CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    "rule_id": rule.rule_id,
                    "predicted_discrepancy_rel": round(predicted_gap, 6),
                    "limit": float(rule.max_surrogate_discrepancy_rel),
                    "detail": (
                        f"Multi-fidelity discrepancy {predicted_gap:.3f} exceeds envelope limit "
                        f"{rule.max_surrogate_discrepancy_rel:.3f}."
                    ),
                }
            )

    # Safe replacement of exact oracle `求`: ONLY when candidate came from a fast surrogate/low-fid
    # evaluator AND stayed cleanly inside all certified T1 trust envelopes with bounded discrepancy.
    escalate_to_oracle = (not is_exact_oracle) and (out_of_envelope or discrepancy_breach)
    oracle_replaced = (not is_exact_oracle) and (not escalate_to_oracle) and len(faults) == 0
    return faults, oracle_replaced, predicted_gap, escalate_to_oracle


def _score_t3_preference(
    candidate: CandidateRecord,
    pref: PreferenceWeights,
    soft_penalty_total: float,
) -> tuple[float, str]:
    """Compute calibrated preference score and concise human-readable trade-off summary."""
    score = float(pref.bias)
    contributions: list[tuple[float, str]] = []
    if not pref.feature_weights:
        score = float(candidate.primary_score) - soft_penalty_total
        return score, f"primary_score={candidate.primary_score:.4g}, soft_penalty={soft_penalty_total:.3g}"

    for fname, weight in pref.feature_weights.items():
        found, val = _lookup_field(candidate, fname)
        if not found or not _is_num(val):
            continue
        scale = float(pref.feature_scales.get(fname, 1.0))
        if abs(scale) < 1e-12:
            scale = 1.0
        norm_v = float(val) / scale
        contrib = float(weight) * norm_v
        score += contrib
        contributions.append((abs(contrib), f"{fname}:{contrib:+.3f}"))

    score -= soft_penalty_total
    contributions.sort(key=lambda item: item[0], reverse=True)
    top_terms = ", ".join(label for _, label in contributions[:4]) or "no_active_features"
    if soft_penalty_total > 0:
        top_terms += f", soft_taste_penalty:-{soft_penalty_total:.3f}"
    return score, top_terms


class HybridVerifier:
    """Executes an immutable `VerifierSnapshot` (V_t) to emit `VerifierCertificate` signals."""

    def __init__(self, snapshot: VerifierSnapshot) -> None:
        self.snapshot = snapshot

    def evaluate(self, candidate: CandidateRecord) -> VerifierCertificate:
        """Evaluate candidate across T1 (Physics) -> T2 (Taste-Exec) -> T3 (Preference)."""
        t1_faults, oracle_replaced, pred_gap, escalate = _evaluate_t1_physics(
            candidate, self.snapshot.t1_envelopes
        )

        failed_predicates: list[dict[str, Any]] = []
        hard_taste_failed = False
        soft_penalty_total = 0.0
        for pred in self.snapshot.t2_predicates:
            ok, failure = evaluate_predicate(pred, candidate)
            if not ok and failure is not None:
                failed_predicates.append(failure)
                if pred.severity == "hard_reject":
                    hard_taste_failed = True
                else:
                    soft_penalty_total += float(pred.penalty_weight)

        t3_score, t3_summary = _score_t3_preference(
            candidate, self.snapshot.t3_preference, soft_penalty_total
        )

        verdict: VerdictKind
        route: ActorRouteTarget

        if escalate and not hard_taste_failed:
            verdict = "ESCALATE_TO_ORACLE"
            route = "exec_tools"
        elif t1_faults:
            verdict = "REJECTED_T1_PHYSICS"
            route = "exec_tools"
        elif hard_taste_failed:
            verdict = "REJECTED_T2_TASTE"
            route = "exec_policy_feasible"
        elif t3_score < float(self.snapshot.t3_preference.min_preference_threshold):
            verdict = "REJECTED_T3_PREF"
            route = "exec_policy_search"
        else:
            verdict = "ADMITTED"
            route = "none"

        # Composite score separates admitted designs cleanly above rejected ones for ranking
        if verdict == "ADMITTED":
            composite = float(t3_score)
        elif verdict == "REJECTED_T3_PREF":
            composite = float(t3_score) - 10.0
        elif verdict == "REJECTED_T2_TASTE":
            composite = float(t3_score) - 100.0 - 10.0 * len(failed_predicates)
        else:
            composite = float(t3_score) - 1000.0 - 10.0 * len(t1_faults)

        return VerifierCertificate(
            verifier_version=self.snapshot.version_id,
            verifier_digest=self.snapshot.digest,
            task_id=candidate.task_id,
            candidate_id=candidate.candidate_id,
            domain_id=candidate.domain_id,
            verdict=verdict,
            t1_oracle_replaced=oracle_replaced,
            t1_physics_faults=tuple(t1_faults),
            t1_predicted_discrepancy_rel=round(pred_gap, 6),
            t2_failed_predicates=tuple(failed_predicates),
            t3_preference_score=round(t3_score, 6),
            t3_tradeoff_summary=t3_summary,
            recommended_actor_target=route,
            composite_score=round(composite, 6),
        )

    def compare_pair(
        self,
        cand_a: CandidateRecord,
        cand_b: CandidateRecord,
    ) -> tuple[str, VerifierCertificate, VerifierCertificate]:
        """Return preferred candidate_id (`cand_a.candidate_id` or `cand_b.candidate_id`)."""
        cert_a = self.evaluate(cand_a)
        cert_b = self.evaluate(cand_b)
        preferred = (
            cand_a.candidate_id if cert_a.composite_score >= cert_b.composite_score else cand_b.candidate_id
        )
        return preferred, cert_a, cert_b

    def export_declarative_constraints(self, domain_id: str | None = None) -> dict[str, dict[str, Any]]:
        """Compile T2 hard taste predicates directly into Metron Core `spec.constraints`."""
        out: dict[str, dict[str, Any]] = {}
        for pred in self.snapshot.t2_predicates:
            if pred.severity != "hard_reject":
                continue
            if domain_id is not None and pred.domain_id not in ("*", domain_id):
                continue
            out[pred.predicate_id] = pred.to_declarative_constraint()
        return out
