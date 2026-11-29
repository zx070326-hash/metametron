"""Signal 1: Human Feedback -> Verifier Evolution (`VerifierEvolver`).

Implements the Distill-Verify-Compile pipeline:
  1. Factorizes sparse `HumanFeedback` (critique / pairwise / verdict) + physics
     multi-fidelity residuals into candidate updates across T1, T2, and T3.
  2. Compiles recurring/explicit human engineering intuition into deterministic
     T2 `TastePredicate` rules (`Distill-to-Code`), updates T1 trust-region
     envelopes / linear residual predictors, and fits T3 Bradley-Terry weights.
  3. Enforces the **Verifier Consistency Ratchet**: rejects any candidate V_{t+1}
     that regresses on previously agreed human verdicts H_{1:t-1} or fails to
     improve on newly ingested feedback.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
from typing import Any, Callable, Mapping, Sequence

from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import (
    ALLOWED_PREDICATE_OPS,
    CandidateRecord,
    HumanFeedback,
    PhysicsEnvelopeRule,
    PreferenceWeights,
    TastePredicate,
    VerifierDiffReport,
    VerifierSnapshot,
)


@dataclass(frozen=True)
class VerifierEvolutionResult:
    adopted: bool
    reason: str
    before_snapshot: VerifierSnapshot
    candidate_snapshot: VerifierSnapshot
    active_snapshot: VerifierSnapshot
    prior_consistency_before: float
    prior_consistency_after: float
    new_consistency_before: float
    new_consistency_after: float
    diff_report: VerifierDiffReport


def _extract_feature_value(cand: CandidateRecord, field: str) -> float | None:
    raw: Any = None
    if field in cand.descriptors:
        raw = cand.descriptors[field]
    elif field in cand.metrics:
        raw = cand.metrics[field]
    elif field == "primary_score":
        raw = cand.primary_score
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
        return float(raw)
    return None


def _parse_deterministic_critique_rules(fb: HumanFeedback) -> list[dict[str, Any]]:
    """Extract deterministic T2/T1 rule proposals from structured `extracted_rules` or text hints.

    This deterministic baseline parser guarantees reproducibility without requiring
    an LLM, while `VerifierEvolver` also accepts an optional pluggable LLM compiler hook.
    """
    rules: list[dict[str, Any]] = [dict(r) for r in fb.extracted_rules]
    if rules:
        return rules

    text = fb.rationale.lower()
    # Common numeric constraint expressions: e.g. "num_layers <= 6", "layers <= 5", "min_thickness >= 15"
    pattern = re.compile(r"\b([a-z][a-z0-9_]{1,40})\s*(<=|>=|<|>|==|!=)\s*(-?\d+(?:\.\d+)?)\b")
    for m in pattern.finditer(text):
        fname, op, num_s = m.group(1), m.group(2), m.group(3)
        val = float(num_s) if "." in num_s else int(num_s)
        rules.append(
            {
                "tier": "t2",
                "predicate_id": f"taste_{fname}_{fb.feedback_id}",
                "field": fname,
                "op": op,
                "value": val,
                "description": fb.rationale.strip(),
                "domain_id": fb.domain_id or "*",
            }
        )

    # Multi-fidelity / physics discrepancy mention
    if any(k in text for k in ("3d", "continuum", "rcwa", "full-wave", "full wave", "f06", "discrepancy", "mirage")):
        rules.append(
            {
                "tier": "t1",
                "rule_id": f"env_{fb.domain_id or 'global'}_fidelity",
                "domain_id": fb.domain_id or "*",
                "max_surrogate_discrepancy_rel": 0.10,
                "require_perturbed_feasibility": True,
            }
        )

    return rules


def _score_feedback_consistency(
    snapshot: VerifierSnapshot,
    feedbacks: Sequence[HumanFeedback],
    candidates: Mapping[str, CandidateRecord],
) -> tuple[float, int]:
    """Compute exact agreement rate of `snapshot` on labeled human feedback items."""
    verifier = HybridVerifier(snapshot)
    total = 0
    matched = 0

    for fb in feedbacks:
        if fb.kind == "pairwise" and len(fb.candidate_ids) >= 2 and fb.preferred_candidate_id:
            cid_a, cid_b = fb.candidate_ids[0], fb.candidate_ids[1]
            if cid_a not in candidates or cid_b not in candidates:
                continue
            total += 1
            pred_pref, _, _ = verifier.compare_pair(candidates[cid_a], candidates[cid_b])
            if pred_pref == fb.preferred_candidate_id:
                matched += 1
        elif fb.kind in ("verdict", "critique") and fb.human_approved is not None and fb.candidate_ids:
            cid = fb.candidate_ids[0]
            if cid not in candidates:
                continue
            total += 1
            cert = verifier.evaluate(candidates[cid])
            if cert.passed == bool(fb.human_approved):
                matched += 1

    if total == 0:
        return 1.0, 0
    return matched / float(total), total


def _fit_bradley_terry_weights(
    base_pref: PreferenceWeights,
    pairwise_feedbacks: Sequence[HumanFeedback],
    candidates: Mapping[str, CandidateRecord],
    *,
    lr: float = 0.25,
    steps: int = 80,
    l2: float = 1e-3,
) -> PreferenceWeights:
    """Fit calibrated linear Bradley-Terry weights on accumulated human pairwise comparisons."""
    pairs: list[tuple[CandidateRecord, CandidateRecord]] = []
    for fb in pairwise_feedbacks:
        if fb.kind != "pairwise" or len(fb.candidate_ids) < 2 or not fb.preferred_candidate_id:
            continue
        c0, c1 = fb.candidate_ids[0], fb.candidate_ids[1]
        if c0 not in candidates or c1 not in candidates:
            continue
        if fb.preferred_candidate_id == c0:
            pairs.append((candidates[c0], candidates[c1]))
        elif fb.preferred_candidate_id == c1:
            pairs.append((candidates[c1], candidates[c0]))

    if not pairs:
        return base_pref

    # Discover shared numeric features across pair candidates
    feature_names: set[str] = set(base_pref.feature_weights.keys())
    feature_names.add("primary_score")
    for w_cand, l_cand in pairs:
        for d in (w_cand.descriptors, l_cand.descriptors, w_cand.metrics, l_cand.metrics):
            for k, v in d.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    feature_names.add(k)

    # Compute stable feature scales (max absolute magnitude across seen candidates)
    scales: dict[str, float] = dict(base_pref.feature_scales)
    for fname in sorted(feature_names):
        vals: list[float] = []
        for w_cand, l_cand in pairs:
            for c in (w_cand, l_cand):
                fv = _extract_feature_value(c, fname)
                if fv is not None:
                    vals.append(abs(fv))
        max_abs = max(vals) if vals else 1.0
        scales[fname] = max(max_abs, 1e-6)

    weights: dict[str, float] = {
        fname: float(base_pref.feature_weights.get(fname, 1.0 if fname == "primary_score" else 0.0))
        for fname in sorted(feature_names)
    }

    for _ in range(steps):
        grads = {fname: 0.0 for fname in weights}
        for w_cand, l_cand in pairs:
            diff_vec: dict[str, float] = {}
            margin = 0.0
            for fname, w_val in weights.items():
                vw = _extract_feature_value(w_cand, fname)
                vl = _extract_feature_value(l_cand, fname)
                if vw is None or vl is None:
                    continue
                dv = (vw - vl) / scales[fname]
                diff_vec[fname] = dv
                margin += w_val * dv
            # Logistic loss gradient: d/dw log(1 + exp(-margin)) = -(1 - sigmoid(margin)) * dv
            clamped = max(-30.0, min(30.0, margin))
            prob = 1.0 / (1.0 + math.exp(-clamped))
            err = 1.0 - prob
            for fname, dv in diff_vec.items():
                grads[fname] += err * dv

        inv_n = 1.0 / float(len(pairs))
        for fname in weights:
            weights[fname] += lr * (grads[fname] * inv_n - l2 * weights[fname])

    # Prune near-zero weights for crisp interpretability
    clean_weights = {k: round(v, 5) for k, v in sorted(weights.items()) if abs(v) >= 1e-3 or k == "primary_score"}
    clean_scales = {k: round(scales[k], 6) for k in clean_weights}
    return PreferenceWeights(
        feature_weights=clean_weights,
        feature_scales=clean_scales,
        bias=base_pref.bias,
        min_preference_threshold=base_pref.min_preference_threshold,
        trained_pair_count=len(pairs),
    )


def _fit_t1_residual_model(
    base_rule: PhysicsEnvelopeRule,
    residual_samples: Sequence[Mapping[str, Any]],
) -> PhysicsEnvelopeRule:
    """Fit a simple bounded linear residual predictor from observed `(features, rel_discrepancy)` samples."""
    if not residual_samples:
        return base_rule
    # Collect numeric feature keys present in all samples
    feat_keys = sorted(
        k
        for k in residual_samples[0].get("features", {}).keys()
        if all(
            isinstance(s.get("features", {}).get(k), (int, float))
            and not isinstance(s.get("features", {}).get(k), bool)
            for s in residual_samples
        )
    )
    if not feat_keys:
        return base_rule

    # Coordinate-wise standardized linear regression (zero numpy dependency)
    ys = [float(s["rel_discrepancy"]) for s in residual_samples]
    n = float(len(ys))
    bias = sum(ys) / n
    weights = {k: float(base_rule.residual_weights.get(k, 0.0)) for k in feat_keys}
    scales = {
        k: max(max(abs(float(s["features"][k])) for s in residual_samples), 1e-6)
        for k in feat_keys
    }
    lr = 0.08
    for _ in range(120):
        gb = 0.0
        gw = {k: 0.0 for k in feat_keys}
        for s, y in zip(residual_samples, ys):
            pred = bias + sum(weights[k] * (float(s["features"][k]) / scales[k]) for k in feat_keys)
            err = pred - y
            gb += err
            for k in feat_keys:
                gw[k] += err * (float(s["features"][k]) / scales[k])
        bias -= lr * (gb / n)
        for k in feat_keys:
            weights[k] -= lr * (gw[k] / n + 1e-3 * weights[k])

    unscaled_w = {k: round(weights[k] / scales[k], 6) for k in feat_keys if abs(weights[k]) >= 1e-4}
    return replace(
        base_rule,
        residual_bias=round(bias, 6),
        residual_weights=unscaled_w,
    )


def diff_verifiers(before: VerifierSnapshot, after: VerifierSnapshot) -> VerifierDiffReport:
    """Emit a white-box structural diff between Verifier V_before and V_after."""
    b_t1 = {r.rule_id: r for r in before.t1_envelopes}
    a_t1 = {r.rule_id: r for r in after.t1_envelopes}
    added_t1 = tuple(sorted(k for k in a_t1 if k not in b_t1))
    updated_t1 = tuple(sorted(k for k in a_t1 if k in b_t1 and a_t1[k] != b_t1[k]))

    b_t2 = {p.predicate_id: p for p in before.t2_predicates}
    a_t2 = {p.predicate_id: p for p in after.t2_predicates}
    added_t2 = tuple(sorted(k for k in a_t2 if k not in b_t2))
    tightened_t2 = tuple(sorted(k for k in a_t2 if k in b_t2 and a_t2[k] != b_t2[k]))

    all_w_keys = sorted(
        set(before.t3_preference.feature_weights.keys())
        | set(after.t3_preference.feature_weights.keys())
    )
    w_deltas: dict[str, float] = {}
    for k in all_w_keys:
        delta = round(
            float(after.t3_preference.feature_weights.get(k, 0.0))
            - float(before.t3_preference.feature_weights.get(k, 0.0)),
            5,
        )
        if abs(delta) > 1e-6:
            w_deltas[k] = delta

    before_fb = set(before.distilled_feedback_ids)
    new_fb = tuple(fid for fid in after.distilled_feedback_ids if fid not in before_fb)

    return VerifierDiffReport(
        before_version=before.version_id,
        after_version=after.version_id,
        before_digest=before.digest,
        after_digest=after.digest,
        added_t1_rules=added_t1,
        updated_t1_rules=updated_t1,
        added_t2_predicates=added_t2,
        tightened_t2_predicates=tightened_t2,
        t3_weight_deltas=w_deltas,
        newly_absorbed_feedback_ids=new_fb,
    )


class VerifierEvolver:
    """Evolves `VerifierSnapshot` V_t -> V_{t+1} from sparse Human Feedback + physics residuals.

    Enforces:
      - Strict separation from held-out eval feedback (`is_held_out_eval=True` is NEVER used!).
      - Deterministic Distill-to-Code compilation into T2 `TastePredicate`s (optional LLM hook).
      - **Verifier Consistency Ratchet**: zero regression on previously aligned human consensus.
    """

    def __init__(
        self,
        *,
        rule_compiler: Callable[[HumanFeedback, Mapping[str, CandidateRecord]], Sequence[dict[str, Any]]] | None = None,
        max_prior_regression: float = 0.0,
    ) -> None:
        self._rule_compiler = rule_compiler
        self.max_prior_regression = float(max_prior_regression)

    def evolve(
        self,
        current: VerifierSnapshot,
        *,
        new_feedback: Sequence[HumanFeedback],
        prior_feedback: Sequence[HumanFeedback] = (),
        candidates: Mapping[str, CandidateRecord] = {},
        physics_residuals: Sequence[Mapping[str, Any]] = (),
    ) -> VerifierEvolutionResult:
        """Compile new human feedback + physics residuals into V_{t+1} under Consistency Ratchet."""
        # Anti-leakage guard: strictly strip any held-out evaluation feedback
        train_new = [fb for fb in new_feedback if not fb.is_held_out_eval]
        train_prior = [fb for fb in prior_feedback if not fb.is_held_out_eval]

        t1_map: dict[str, PhysicsEnvelopeRule] = {r.rule_id: r for r in current.t1_envelopes}
        t2_map: dict[str, TastePredicate] = {p.predicate_id: p for p in current.t2_predicates}
        distilled_ids: list[str] = list(current.distilled_feedback_ids)

        for fb in train_new:
            if fb.feedback_id not in distilled_ids:
                distilled_ids.append(fb.feedback_id)

            compiled_rules = (
                list(self._rule_compiler(fb, candidates))
                if self._rule_compiler is not None
                else _parse_deterministic_critique_rules(fb)
            )
            for rule in compiled_rules:
                tier = str(rule.get("tier", "t2")).strip().lower()
                if tier == "t2":
                    op = str(rule.get("op", "")).strip()
                    field_name = str(rule.get("field", "")).strip()
                    if op not in ALLOWED_PREDICATE_OPS or not field_name:
                        continue
                    pid = str(rule.get("predicate_id") or f"taste_{field_name}_{op}").strip()
                    existing = t2_map.get(pid)
                    src_ids = tuple(
                        dict.fromkeys(
                            (*(existing.source_feedback_ids if existing else ()), fb.feedback_id)
                        )
                    )
                    t2_map[pid] = TastePredicate(
                        predicate_id=pid,
                        field=field_name,
                        op=op,
                        value=rule["value"],
                        description=str(rule.get("description") or fb.rationale),
                        source_feedback_ids=src_ids,
                        domain_id=str(rule.get("domain_id") or fb.domain_id or "*"),
                        severity=str(rule.get("severity", "hard_reject")),  # type: ignore[arg-type]
                        penalty_weight=float(rule.get("penalty_weight", 0.25)),
                    )
                elif tier == "t1":
                    rid = str(rule.get("rule_id") or f"env_{fb.domain_id or 'global'}").strip()
                    prev = t1_map.get(rid)
                    merged_bounds = dict(prev.feature_bounds) if prev else {}
                    for bk, bv in (rule.get("feature_bounds") or {}).items():
                        if isinstance(bv, (list, tuple)) and len(bv) == 2:
                            merged_bounds[str(bk)] = (float(bv[0]), float(bv[1]))
                    src_ids = tuple(
                        dict.fromkeys((*(prev.source_feedback_ids if prev else ()), fb.feedback_id))
                    )
                    t1_map[rid] = PhysicsEnvelopeRule(
                        rule_id=rid,
                        domain_id=str(rule.get("domain_id") or fb.domain_id or "*"),
                        max_surrogate_discrepancy_rel=float(
                            rule.get(
                                "max_surrogate_discrepancy_rel",
                                prev.max_surrogate_discrepancy_rel if prev else 0.15,
                            )
                        ),
                        require_perturbed_feasibility=bool(
                            rule.get(
                                "require_perturbed_feasibility",
                                prev.require_perturbed_feasibility if prev else True,
                            )
                        ),
                        feature_bounds=merged_bounds,
                        residual_bias=prev.residual_bias if prev else 0.0,
                        residual_weights=dict(prev.residual_weights) if prev else {},
                        source_feedback_ids=src_ids,
                    )

        # Update T1 residual model if multi-fidelity residuals were observed
        if physics_residuals:
            dom = str(physics_residuals[0].get("domain_id", "*"))
            rid = f"env_{dom}_fidelity"
            base_r = t1_map.get(rid) or PhysicsEnvelopeRule(rule_id=rid, domain_id=dom)
            t1_map[rid] = _fit_t1_residual_model(base_r, physics_residuals)

        # Update T3 Bradley-Terry preference ranker over ALL accumulated non-held-out pairs
        all_pairs = [fb for fb in (*train_prior, *train_new) if fb.kind == "pairwise"]
        new_t3 = _fit_bradley_terry_weights(current.t3_preference, all_pairs, candidates)

        next_gen = current.generation + 1
        candidate_snap = VerifierSnapshot(
            version_id=f"V{next_gen}",
            generation=next_gen,
            parent_version_id=current.version_id,
            t1_envelopes=tuple(t1_map[k] for k in sorted(t1_map)),
            t2_predicates=tuple(t2_map[k] for k in sorted(t2_map)),
            t3_preference=new_t3,
            distilled_feedback_ids=tuple(distilled_ids),
        )

        prior_before, prior_n = _score_feedback_consistency(current, train_prior, candidates)
        prior_after, _ = _score_feedback_consistency(candidate_snap, train_prior, candidates)
        new_before, new_n = _score_feedback_consistency(current, train_new, candidates)
        new_after, _ = _score_feedback_consistency(candidate_snap, train_new, candidates)

        # Consistency Ratchet decision
        changed = candidate_snap.digest != current.digest
        prior_regressed = prior_n > 0 and (prior_before - prior_after) > self.max_prior_regression + 1e-9
        new_improved_or_maintained = (new_n == 0) or (new_after >= new_before - 1e-9)
        new_strictly_better = (new_n > 0) and (new_after > new_before + 1e-9)

        if not changed:
            adopted = False
            reason = "no_structural_verifier_change"
        elif prior_regressed:
            adopted = False
            reason = (
                f"consistency_ratchet_rejected_prior_regression "
                f"({prior_before:.3f} -> {prior_after:.3f})"
            )
        elif not new_improved_or_maintained:
            adopted = False
            reason = (
                f"consistency_ratchet_rejected_new_feedback_drop "
                f"({new_before:.3f} -> {new_after:.3f})"
            )
        elif new_strictly_better or bool(physics_residuals) or (new_n == 0 and changed):
            adopted = True
            reason = "adopted_verified_evolution"
        else:
            # Structural rules were compiled (e.g. from unlabeled critique text) without hurting accuracy
            adopted = True
            reason = "adopted_structural_rule_compilation"

        active_snap = replace(candidate_snap, consistency_score=round(new_after, 4)) if adopted else current
        diff_rep = diff_verifiers(current, active_snap)
        return VerifierEvolutionResult(
            adopted=adopted,
            reason=reason,
            before_snapshot=current,
            candidate_snapshot=candidate_snap,
            active_snapshot=active_snap,
            prior_consistency_before=round(prior_before, 4),
            prior_consistency_after=round(prior_after, 4),
            new_consistency_before=round(new_before, 4),
            new_consistency_after=round(new_after, 4),
            diff_report=diff_rep,
        )
