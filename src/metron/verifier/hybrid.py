"""Tier-1/Tier-2/Tier-3 Compilable Hybrid Verifier runtime (`HybridVerifier`).

Evaluates any `CandidateRecord` deterministically across:
  - T1 (`PhysicsEnvelopeVerifier`): hard metrology faults (`CORE_F01..F06`),
    perturbed feasibility (`CORE_F05`), box + ellipsoidal feature trust-region
    bounds (`CORE_F04`), and conformalized multi-fidelity residual upper bounds
    (`CORE_F06`). Safely sets `t1_oracle_replaced=True` ONLY when strictly inside
    certified trust bounds with bounded conformal residual.
  - T2 (`TastePredicateLibrary`): deterministic executable human-taste predicates
    (declarative operators AND AST-whitelisted multi-field pure `expr` predicates)
    compiled from sparse human scientist feedback (zero variance, zero LLM cost).
  - T3 (`CalibratedPreferenceModel`): calibrated Bradley-Terry preference ranker
    with diagonal Fisher uncertainty estimates powering active sparse human querying.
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
from metron.verifier.executable_taste import evaluate_executable_taste_checker
from metron.verifier.safe_expr import (
    eval_safe_expression,
    extract_expression_variables,
    validate_safe_expression,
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


def _candidate_expr_env(candidate: CandidateRecord) -> dict[str, Any]:
    env: dict[str, Any] = {}
    for k, v in candidate.metrics.items():
        env[str(k)] = v
    for k, v in candidate.descriptors.items():
        env[str(k)] = v
    env["primary_score"] = float(candidate.primary_score)
    return env


def evaluate_predicate(pred: TastePredicate, candidate: CandidateRecord) -> tuple[bool, dict[str, Any] | None]:
    """Evaluate one deterministic T2 TastePredicate (declarative or safe `expr`) against a candidate."""
    if pred.domain_id not in ("*", candidate.domain_id):
        return True, None

    if pred.op == "expr":
        expr_src = pred.expression or str(pred.value or "")
        env = _candidate_expr_env(candidate)
        req_vars = extract_expression_variables(expr_src)
        missing = [v for v in req_vars if v not in env]
        if missing:
            return False, {
                "predicate_id": pred.predicate_id,
                "field": pred.field,
                "op": "expr",
                "expression": expr_src,
                "limit": pred.value,
                "observed": None,
                "margin": None,
                "severity": pred.severity,
                "reason": f"Missing required expression variable(s): {missing}",
                "source_feedback_ids": list(pred.source_feedback_ids),
            }
        try:
            ok = bool(eval_safe_expression(expr_src, env))
        except Exception as exc:
            return False, {
                "predicate_id": pred.predicate_id,
                "field": pred.field,
                "op": "expr",
                "expression": expr_src,
                "limit": pred.value,
                "observed": None,
                "margin": None,
                "severity": pred.severity,
                "reason": f"Expression evaluation failed safely: {exc}",
                "source_feedback_ids": list(pred.source_feedback_ids),
            }
        if ok:
            return True, None
        margin_val: float | None = None
        if pred.margin_expr.strip():
            try:
                m_raw = eval_safe_expression(pred.margin_expr, env)
                if _is_num(m_raw):
                    margin_val = round(float(m_raw), 6)
            except Exception:
                margin_val = None
        return False, {
            "predicate_id": pred.predicate_id,
            "field": pred.field,
            "op": "expr",
            "expression": expr_src,
            "limit": pred.value,
            "observed": {v: env[v] for v in req_vars},
            "margin": margin_val,
            "severity": pred.severity,
            "description": pred.description,
            "source_feedback_ids": list(pred.source_feedback_ids),
        }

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


def verify_predicate_sandbox(
    pred: TastePredicate,
    probe_candidates: Sequence[CandidateRecord] = (),
) -> tuple[bool, list[str]]:
    """Deterministic pre-adoption sandbox unit-test gate for a compiled T2 `TastePredicate`.

    Verifies:
      1. AST whitelist safety (for `op == "expr"` and optional `margin_expr`).
      2. Null/empty-candidate safety (must never raise unhandled exceptions).
      3. Strict determinism (evaluating twice produces bit-identical output).
      4. Boundary/probe safety across provided candidates.
    """
    errors: list[str] = []
    if pred.op == "expr":
        try:
            validate_safe_expression(pred.expression)
            if pred.margin_expr.strip():
                validate_safe_expression(pred.margin_expr)
        except Exception as exc:
            errors.append(f"ast_validation_failed: {exc}")
            return False, errors

    empty_probe = CandidateRecord(
        candidate_id="__sandbox_empty__",
        task_id="__sandbox__",
        domain_id=pred.domain_id if pred.domain_id != "*" else "__sandbox_dom__",
        descriptors={},
        metrics={},
    )
    all_probes = [empty_probe, *list(probe_candidates)]
    for cand in all_probes:
        try:
            r1 = evaluate_predicate(pred, cand)
            r2 = evaluate_predicate(pred, cand)
        except Exception as exc:
            errors.append(f"runtime_exception on {cand.candidate_id}: {exc}")
            continue
        if r1 != r2:
            errors.append(f"nondeterministic_result on {cand.candidate_id}: {r1!r} != {r2!r}")

    return len(errors) == 0, errors


def _evaluate_t1_physics(
    candidate: CandidateRecord,
    envelopes: Sequence[PhysicsEnvelopeRule],
) -> tuple[list[dict[str, Any]], bool, float, float, bool, bool]:
    """Return `(faults, oracle_replaced, predicted_discrepancy_rel, conformal_upper_bound, hard_physics_failed, escalate)`."""
    faults: list[dict[str, Any]] = [dict(f) for f in candidate.physics_faults]
    hard_physics_failed = bool(candidate.physics_faults)
    tier_rank = fidelity_tier_rank(candidate.oracle_fidelity_tier)
    is_exact_oracle = tier_rank >= 2  # reference / high_fidelity / external / experimental

    applicable = [e for e in envelopes if e.domain_id in ("*", candidate.domain_id)]
    if not applicable:
        applicable = [PhysicsEnvelopeRule(rule_id="default_envelope", domain_id="*")]

    predicted_gap = float(candidate.oracle_discrepancy_rel)
    conformal_upper = float(candidate.oracle_discrepancy_rel)
    out_of_envelope = False
    discrepancy_breach = False

    for rule in applicable:
        if rule.require_perturbed_feasibility and not candidate.perturbed_feasible:
            hard_physics_failed = True
            faults.append(
                {
                    "code": CORE_F05_ROBUSTNESS_COLLAPSE,
                    "rule_id": rule.rule_id,
                    "detail": "Candidate failed perturbed fabrication feasibility check.",
                }
            )

        # Predict residual discrepancy using calibrated non-negative residual model + conformal quantile
        rule_pred = float(candidate.oracle_discrepancy_rel)
        if not is_exact_oracle and (rule.residual_weights or rule.residual_bias != 0.0):
            est = float(rule.residual_bias)
            for fname, weight in rule.residual_weights.items():
                found, val = _lookup_field(candidate, fname)
                if found and _is_num(val):
                    est += float(weight) * float(val)
            rule_pred = max(rule_pred, max(0.0, est))
        predicted_gap = max(predicted_gap, rule_pred)

        # Conformal finite-sample upper bound U_t(x) = r_hat(x) + q_{1-alpha}
        rule_upper = (
            rule_pred + max(0.0, float(rule.conformal_quantile))
            if not is_exact_oracle
            else rule_pred
        )
        conformal_upper = max(conformal_upper, rule_upper)

        # Box feature trust-region bounds check (CORE_F04)
        for fname, (lo, hi) in rule.feature_bounds.items():
            found, val = _lookup_field(candidate, fname)
            if not found or not _is_num(val):
                # Domain-specific trust envelope requires bounded descriptor to be present on surrogate
                if (not is_exact_oracle) and rule.domain_id == candidate.domain_id:
                    out_of_envelope = True
                    faults.append(
                        {
                            "code": CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
                            "rule_id": rule.rule_id,
                            "field": fname,
                            "observed": None,
                            "bounds": [float(lo), float(hi)],
                            "detail": (
                                f"Missing required trust-envelope feature {fname!r} "
                                f"for domain {candidate.domain_id!r}."
                            ),
                        }
                    )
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

        # Standardized ellipsoidal trust-region check (CORE_F04)
        if not is_exact_oracle and float(rule.max_z_radius) > 0.0 and rule.feature_means:
            sq_z: list[float] = []
            for fname, mean_v in rule.feature_means.items():
                std_v = float(rule.feature_stds.get(fname, 1.0))
                if std_v <= 1e-12:
                    continue
                found, val = _lookup_field(candidate, fname)
                if found and _is_num(val):
                    z = (float(val) - float(mean_v)) / std_v
                    sq_z.append(z * z)
            if sq_z:
                z_radius = math.sqrt(sum(sq_z) / float(len(sq_z)))
                if z_radius > float(rule.max_z_radius):
                    out_of_envelope = True
                    faults.append(
                        {
                            "code": CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
                            "rule_id": rule.rule_id,
                            "z_radius": round(z_radius, 4),
                            "max_z_radius": float(rule.max_z_radius),
                            "detail": (
                                f"Ellipsoidal trust-region radius {z_radius:.3f} exceeds "
                                f"certified limit {rule.max_z_radius:.3f}."
                            ),
                        }
                    )

        if rule_upper > float(rule.max_surrogate_discrepancy_rel):
            discrepancy_breach = True
            if is_exact_oracle:
                hard_physics_failed = True
            faults.append(
                {
                    "code": CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                    "rule_id": rule.rule_id,
                    "predicted_discrepancy_rel": round(rule_pred, 6),
                    "conformal_upper_bound": round(rule_upper, 6),
                    "limit": float(rule.max_surrogate_discrepancy_rel),
                    "detail": (
                        f"Conformal multi-fidelity upper bound {rule_upper:.3f} "
                        f"(pred={rule_pred:.3f}, q={rule.conformal_quantile:.3f}) exceeds "
                        f"envelope limit {rule.max_surrogate_discrepancy_rel:.3f}."
                    ),
                }
            )

    # Safe replacement of exact oracle `求`: ONLY when candidate came from a fast surrogate/low-fid
    # evaluator AND stayed cleanly inside all certified T1 trust envelopes with bounded conformal error.
    escalate_to_oracle = (not is_exact_oracle) and (not hard_physics_failed) and (
        out_of_envelope or discrepancy_breach
    )
    oracle_replaced = (not is_exact_oracle) and (not hard_physics_failed) and (not escalate_to_oracle)
    return faults, oracle_replaced, predicted_gap, conformal_upper, hard_physics_failed, escalate_to_oracle


def _score_t3_preference(
    candidate: CandidateRecord,
    pref: PreferenceWeights,
    soft_penalty_total: float,
) -> tuple[float, str, float]:
    """Compute calibrated preference score, feature trade-off summary, and epistemic uncertainty."""
    score = float(pref.bias)
    contributions: list[tuple[float, str]] = []
    weights_map, scales_map, unc_map = pref.weights_for_domain(candidate.domain_id)
    if not weights_map:
        score = float(candidate.primary_score) - soft_penalty_total
        # High default epistemic uncertainty before any pairwise human calibration
        unc = 1.0
        return (
            score,
            f"primary_score={candidate.primary_score:.4g}, soft_penalty={soft_penalty_total:.3g}",
            unc,
        )

    var_sum = 0.0
    n_active = 0
    for fname, weight in weights_map.items():
        found, val = _lookup_field(candidate, fname)
        if not found or not _is_num(val):
            continue
        scale = float(scales_map.get(fname, 1.0))
        if abs(scale) < 1e-12:
            scale = 1.0
        norm_v = float(val) / scale
        contrib = float(weight) * norm_v
        score += contrib
        contributions.append((abs(contrib), f"{fname}:{contrib:+.3f}"))
        f_var = float(unc_map.get(fname, 0.25))
        var_sum += f_var * (norm_v * norm_v)
        n_active += 1

    score -= soft_penalty_total
    contributions.sort(key=lambda item: item[0], reverse=True)
    top_terms = ", ".join(label for _, label in contributions[:4]) or "no_active_features"
    if soft_penalty_total > 0:
        top_terms += f", soft_taste_penalty:-{soft_penalty_total:.3f}"
    epistemic_unc = math.sqrt(var_sum / max(n_active, 1)) if n_active else 1.0
    return score, top_terms, epistemic_unc


class HybridVerifier:
    """Executes an immutable `VerifierSnapshot` (V_t) to emit `VerifierCertificate` signals."""

    def __init__(self, snapshot: VerifierSnapshot) -> None:
        self.snapshot = snapshot

    def evaluate(self, candidate: CandidateRecord) -> VerifierCertificate:
        """Evaluate candidate across T1 (Physics) -> T2 (Taste-Exec) -> T3 (Preference)."""
        t1_faults, oracle_replaced, pred_gap, conf_upper, hard_physics_failed, escalate = _evaluate_t1_physics(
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

        for checker in self.snapshot.t2_executable_checkers:
            ok, failure = evaluate_executable_taste_checker(checker, candidate)
            if not ok and failure is not None:
                failed_predicates.append(failure)
                if checker.severity == "hard_reject":
                    hard_taste_failed = True
                else:
                    soft_penalty_total += float(checker.penalty_weight)

        t3_score, t3_summary, t3_unc = _score_t3_preference(
            candidate, self.snapshot.t3_preference, soft_penalty_total
        )

        verdict: VerdictKind
        route: ActorRouteTarget

        # Principled tiered decision priority:
        # 1. Known hard physics failures reject immediately (never waste an oracle call).
        # 2. Deterministic zero-cost T2 human-taste failures reject BEFORE escalating surrogates.
        # 3. Out-of-envelope / high-conformal-bound surrogates escalate to exact oracle `求`.
        # 4. T3 preference threshold gate; otherwise ADMITTED.
        if hard_physics_failed:
            verdict = "REJECTED_T1_PHYSICS"
            route = "exec_tools"
        elif hard_taste_failed:
            verdict = "REJECTED_T2_TASTE"
            route = "exec_policy_feasible"
        elif escalate:
            verdict = "ESCALATE_TO_ORACLE"
            route = "exec_tools"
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
            t1_conformal_upper_bound=round(conf_upper, 6),
            epistemic_uncertainty=round(t3_unc, 6),
        )

    def pairwise_win_probability(
        self,
        cand_a: CandidateRecord,
        cand_b: CandidateRecord,
    ) -> float:
        """Calibrated Bradley-Terry probability P(cand_a preferred over cand_b)."""
        cert_a = self.evaluate(cand_a)
        cert_b = self.evaluate(cand_b)
        temp = max(float(self.snapshot.t3_preference.temperature), 1e-4)
        margin = (cert_a.composite_score - cert_b.composite_score) / temp
        clamped = max(-30.0, min(30.0, margin))
        return 1.0 / (1.0 + math.exp(-clamped))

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

    def select_active_human_queries(
        self,
        candidates: Sequence[CandidateRecord],
        *,
        k: int = 3,
        seen_pairs: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset(),
    ) -> list[dict[str, Any]]:
        """Actively select the `k` highest-information candidate pairs to query a human scientist.

        Balances:
          1. Predictive entropy H(p) of Bradley-Terry win probability (near 50/50 ambiguity).
          2. Epistemic posterior variance over normalized descriptor differences.
          3. Raw-score vs Verifier rank conflict (catches hidden taste / mirage disagreements!).
        """
        if k <= 0 or len(candidates) < 2:
            return []
        certs = {c.candidate_id: self.evaluate(c) for c in candidates}
        seen_norm = {tuple(sorted(pair)) for pair in seen_pairs}
        scored: list[dict[str, Any]] = []

        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                ca, cb = candidates[i], candidates[j]
                if ca.domain_id != cb.domain_id:
                    continue
                pair_key = tuple(sorted((ca.candidate_id, cb.candidate_id)))
                if pair_key in seen_norm:
                    continue
                cert_a, cert_b = certs[ca.candidate_id], certs[cb.candidate_id]
                # Skip pairs where both fail T1 hard physics identically
                if cert_a.verdict == "REJECTED_T1_PHYSICS" and cert_b.verdict == "REJECTED_T1_PHYSICS":
                    continue
                prob = self.pairwise_win_probability(ca, cb)
                p_clip = min(max(prob, 1e-6), 1.0 - 1e-6)
                entropy = -(p_clip * math.log(p_clip) + (1.0 - p_clip) * math.log(1.0 - p_clip))
                epistemic = 0.5 * (cert_a.epistemic_uncertainty + cert_b.epistemic_uncertainty)
                # Bonus when raw primary_score ordering disagrees with Verifier composite ordering
                raw_sign = ca.primary_score - cb.primary_score
                ver_sign = cert_a.composite_score - cert_b.composite_score
                conflict_bonus = 0.25 if (raw_sign * ver_sign < 0.0) else 0.0
                acq = entropy + 0.35 * min(epistemic, 2.0) + conflict_bonus
                scored.append(
                    {
                        "candidate_a": ca.candidate_id,
                        "candidate_b": cb.candidate_id,
                        "domain_id": ca.domain_id,
                        "acquisition_score": round(acq, 6),
                        "win_prob_a": round(prob, 4),
                        "entropy": round(entropy, 4),
                        "epistemic_uncertainty": round(epistemic, 4),
                        "raw_vs_verifier_conflict": conflict_bonus > 0.0,
                    }
                )

        scored.sort(key=lambda item: (-item["acquisition_score"], item["candidate_a"], item["candidate_b"]))
        return scored[:k]

    def select_oracle_escalations(
        self,
        candidates: Sequence[CandidateRecord],
        *,
        budget_k: int = 3,
        already_audited: set[str] | frozenset[str] = frozenset(),
    ) -> list[tuple[CandidateRecord, VerifierCertificate]]:
        """Select highest-value candidates requiring scarce exact oracle `求` evaluation."""
        if budget_k <= 0:
            return []
        ranked: list[tuple[float, CandidateRecord, VerifierCertificate]] = []
        for cand in candidates:
            if cand.candidate_id in already_audited:
                continue
            cert = self.evaluate(cand)
            if cert.t1_oracle_replaced:
                continue
            priority = (
                (2.0 if cert.verdict == "ESCALATE_TO_ORACLE" else 0.5)
                + float(cert.t1_conformal_upper_bound)
                + 0.25 * max(0.0, float(cand.primary_score))
            )
            ranked.append((priority, cand, cert))
        ranked.sort(key=lambda item: (-item[0], item[1].candidate_id))
        return [(c, cert) for _, c, cert in ranked[:budget_k]]

    def export_declarative_constraints(
        self,
        domain_id: str | None = None,
        *,
        include_expr: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Compile T2 hard taste predicates directly into Metron Core `spec.constraints`."""
        out: dict[str, dict[str, Any]] = {}
        for pred in self.snapshot.t2_predicates:
            if pred.severity != "hard_reject":
                continue
            if (not include_expr) and pred.op == "expr":
                continue
            if domain_id is not None and pred.domain_id not in ("*", domain_id):
                continue
            out[pred.predicate_id] = pred.to_declarative_constraint()
        return out


# Canonical v3 Layer 1 name distinguishing EvolvingVerifier (V_t) from static TaskOracle (O_x).
EvolvingVerifier = HybridVerifier

