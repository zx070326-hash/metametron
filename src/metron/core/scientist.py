"""Scientist-in-the-Loop (3-Track) & Beat-the-Paper 5-Rule Verification Engine.

Tracks:
- Track A: Spec Amendment (creates new spec_digest with explicit EvidenceSource provenance)
- Track B: Diagnostic Critique (strictly locked inside diagnostic regime; never propagates admission)
- Track C: Blind Pairwise / Rejection Judgment (strips source labels & self-scores)

Beat-the-Paper Verifier enforces programmatically:
1. Reproduction Calibration Gate (reference oracle reproduced paper within tolerance).
2. Explicit Track S (Strict-Parity) vs Track E (Expanded-DOF) classification.
3. Zero-Waiver EXACT Admission under matching zone_c_digest.
4. Multi-dimensional Pareto Dominance + Perturbation Worst-Case Robustness >= paper baseline.
5. Explicit separation of Paper-Original (design beat) vs Paper-Twin (OOD generalization).
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

from metron.core.admission import compute_admission_view
from metron.core.digest import content_digest
from metron.core.journal import JournalStore
from metron.core.types import (
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    AdmissionStatus,
    AssessmentRole,
    Edge,
    EdgeKind,
    EvidenceSource,
    GenerationStamp,
    PaperBaselineAnchor,
    Spec,
    fidelity_tier_rank,
    utc_now_iso,
)


VALID_REJECTION_TAGS = frozenset(
    {
        "infeasible",
        "robustness_fragile",
        "missing_mechanism",
        "pareto_imbalanced",
        "acceptable",
    }
)


def _parse_nonneg_finite(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def _anchors_match(a: PaperBaselineAnchor, b: PaperBaselineAnchor) -> bool:
    if (
        a.paper_id != b.paper_id
        or a.task_kind != b.task_kind
        or a.zone_c_digest != b.zone_c_digest
    ):
        return False
    if abs(float(a.reported_primary) - float(b.reported_primary)) > 1e-9 * max(abs(b.reported_primary), 1.0):
        return False
    if abs(float(a.oracle_reproduced_primary) - float(b.oracle_reproduced_primary)) > 1e-9 * max(
        abs(b.oracle_reproduced_primary), 1.0
    ):
        return False
    if abs(float(a.reproduction_tol_rel) - float(b.reproduction_tol_rel)) > 1e-12:
        return False
    if abs(float(a.oracle_worst_case_primary) - float(b.oracle_worst_case_primary)) > 1e-9 * max(
        abs(b.oracle_worst_case_primary), 1.0
    ):
        return False
    a_stderr = _parse_nonneg_finite(getattr(a, "oracle_reproduced_stderr", 0.0))
    b_stderr = _parse_nonneg_finite(getattr(b, "oracle_reproduced_stderr", 0.0))
    if a_stderr is None or b_stderr is None:
        return False
    if abs(a_stderr - b_stderr) > 1e-9 * max(abs(b_stderr), 1.0):
        return False
    if set(a.oracle_secondary.keys()) != set(b.oracle_secondary.keys()):
        return False
    for k, bv in b.oracle_secondary.items():
        if abs(float(a.oracle_secondary[k]) - float(bv)) > 1e-9 * max(abs(bv), 1.0):
            return False
    return True


class ScientistBridge:
    def __init__(self, journal: JournalStore, zone_c_digest: str) -> None:
        self.journal = journal
        self.zone_c_digest = zone_c_digest

    # ---- Track A: Spec Amendment ----
    def amend_spec(
        self,
        *,
        base_spec_digest: str,
        scientist_id: str,
        new_constraints: dict[str, dict[str, Any]],
        new_robustness_spec: dict[str, Any] | None = None,
        rationale: str = "",
    ) -> Spec:
        base = self.journal.get_spec(base_spec_digest)
        merged_constraints = dict(base.constraints)
        for cname, cbody in new_constraints.items():
            if "source" not in cbody:
                raise ValueError(
                    f"Amended constraint '{cname}' must specify EvidenceSource (e.g., domain_hard_rule or scientist_pref)."
                )
            EvidenceSource(cbody["source"])
            merged_constraints[cname] = dict(cbody)

        merged_rob = dict(base.robustness_spec)
        if new_robustness_spec:
            merged_rob.update(new_robustness_spec)

        payload = {
            "spec_id": base.spec_id,
            "domain_pack_id": base.domain_pack_id,
            "title": base.title,
            "objectives": base.objectives,
            "constraints": merged_constraints,
            "robustness_spec": merged_rob,
            "budget_limits": base.budget_limits,
            "parent_spec_digest": base.spec_digest,
        }
        new_digest = content_digest(payload, prefix="spec")
        amended = Spec(
            spec_id=base.spec_id,
            domain_pack_id=base.domain_pack_id,
            title=base.title,
            objectives=base.objectives,
            constraints=merged_constraints,
            robustness_spec=merged_rob,
            budget_limits=base.budget_limits,
            parent_spec_digest=base.spec_digest,
            spec_digest=new_digest,
        )
        self.journal.put_spec(amended)

        ev_id = content_digest(
            {"track": "spec_amendment", "new_digest": new_digest, "scientist_id": scientist_id},
            prefix="sci",
        )
        self.journal.put_scientist_event(
            ev_id,
            "spec_amendment",
            {
                "scientist_id": scientist_id,
                "parent_spec_digest": base.spec_digest,
                "new_spec_digest": new_digest,
                "added_constraints": list(new_constraints.keys()),
                "rationale": rationale,
            },
        )
        return amended

    # ---- Track B: Diagnostic Critique (locked inside diagnostic membrane) ----
    def record_diagnostic_critique(
        self,
        *,
        scientist_id: str,
        target_record_id: str,
        critique_text: str,
        suspected_missing_mechanism: str = "",
        generation: GenerationStamp,
    ) -> dict[str, Any]:
        payload = {
            "scientist_id": scientist_id,
            "target_record_id": target_record_id,
            "critique_text": critique_text,
            "suspected_missing_mechanism": suspected_missing_mechanism,
        }
        ev_id = content_digest({"track": "diagnostic_critique", **payload}, prefix="sci")
        self.journal.put_scientist_event(ev_id, "diagnostic_critique", payload)
        # Write into journal STRICTLY under AssessmentRole.DIAGNOSTIC!
        self.journal.put_record(
            record_id=ev_id,
            kind="scientist_diagnostic_critique",
            assessment_role=AssessmentRole.DIAGNOSTIC,
            zone_c_digest=self.zone_c_digest,
            subject_digest=content_digest(payload, prefix="crit"),
            evidence_source=EvidenceSource.SCIENTIST_PREF,
            edges=[Edge(kind=EdgeKind.USED, target_id=target_record_id, rationale="critiqued")],
            payload=payload,
            generation=generation,
        )
        return {"event_id": ev_id, "assessment_role": AssessmentRole.DIAGNOSTIC.value, **payload}

    # ---- Track C: Blind Pairwise / Rejection Review ----
    def create_blind_review_packet(
        self,
        *,
        items: list[dict[str, Any]],
        salt: str = "metron-blind",
    ) -> dict[str, Any]:
        """Strip generator names, source tags, and agent self-scores; assign blind labels A, B, C..."""
        if len(items) < 2:
            raise ValueError("Blind review packet requires at least 2 items.")

        # Deterministic permutation from candidate digests + salt (independent of input order)
        ordered = sorted(
            items,
            key=lambda it: hashlib.sha256(
                f"{salt}:{it['candidate_digest']}".encode("utf-8")
            ).hexdigest(),
        )
        blind_cards: list[dict[str, Any]] = []
        sealed_key: dict[str, dict[str, Any]] = {}
        for idx, it in enumerate(ordered):
            label = chr(ord("A") + idx)
            blind_cards.append(
                {
                    "blind_label": label,
                    "candidate_digest": it["candidate_digest"],
                    "oracle_metrics": it["oracle_metrics"],
                    "worst_case_metrics": it.get("worst_case_metrics", {}),
                    "feasibility_summary": it.get("feasibility_summary", {}),
                }
            )
            sealed_key[label] = {
                "candidate_digest": it["candidate_digest"],
                "source_tag": it.get("source_tag", "unknown"),
                "record_id": it.get("record_id", ""),
            }

        packet_id = content_digest({"cards": blind_cards}, prefix="blind")
        return {"packet_id": packet_id, "blind_cards": blind_cards, "sealed_key": sealed_key}

    def record_blind_judgment(
        self,
        *,
        packet_id: str,
        scientist_id: str,
        preferred_label: str | None,
        rejection_tags: dict[str, str],
        rationale: str = "",
    ) -> dict[str, Any]:
        for label, tag in rejection_tags.items():
            if tag not in VALID_REJECTION_TAGS:
                raise ValueError(
                    f"Invalid rejection tag '{tag}' for '{label}'. Allowed: {sorted(VALID_REJECTION_TAGS)}"
                )
        payload = {
            "packet_id": packet_id,
            "scientist_id": scientist_id,
            "preferred_label": preferred_label,
            "rejection_tags": rejection_tags,
            "rationale": rationale,
            "recorded_at": utc_now_iso(),
        }
        ev_id = content_digest({"track": "blind_judgment", **payload}, prefix="sci")
        self.journal.put_scientist_event(ev_id, "blind_judgment", payload)
        return {"event_id": ev_id, **payload}

    # ---- Beat-the-Paper 5-Rule Programmatic Verifier ----
    def check_beat_the_paper(
        self,
        *,
        candidate_record_id: str,
        anchor: PaperBaselineAnchor | None = None,
        anchor_id: str | None = None,
        track: str,
        higher_is_better: bool = True,
        min_primary_margin: float = 0.0,
        secondary_directions: dict[str, str] | None = None,
        primary_metric_name: str | None = None,
        candidate_primary: float | None = None,
        candidate_secondary: dict[str, float] | None = None,
        candidate_worst_case_primary: float | None = None,
        require_sealed_anchor: bool = False,
    ) -> dict[str, Any]:
        """Verify all 5 Beat-the-Paper rules + P1 authenticity + multi-fidelity anti-cherry-picking.

        P1 Anti-Forgery Enforcement:
        - `candidate_record_id` MUST be a genuine Zone C `kind=='evaluation'` record minted by
          `REFERENCE_ORACLE` with a real Zone C `Ruling` and strict `ADMITTED` status
          (`ADMITTED_BOUNDED` from self-forged tools is explicitly forbidden).
        - Sealed `anchor_id` loaded from immutable SQLite `anchors` is verified (and mandatory when
          `require_sealed_anchor=True`, such as on `role="agent"` MCP).
        - Multi-fidelity anti-cherry-picking scans ALL evaluations for `(candidate_digest, spec_digest,
          zone_c_digest)` and blocks if any higher-fidelity evaluation is non-`ADMITTED` or any
          equal-or-higher-fidelity evaluation triggered `CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT`.
        """
        if track not in ("Track_S", "Track_E"):
            raise ValueError("track must be 'Track_S' (Strict-Parity) or 'Track_E' (Expanded-DOF).")
        if not math.isfinite(float(min_primary_margin)) or float(min_primary_margin) < 0.0:
            raise ValueError(
                f"min_primary_margin must be a finite float >= 0.0, got {min_primary_margin!r}."
            )
        min_primary_margin = float(min_primary_margin)

        sec_dirs = dict(secondary_directions or {})
        for skey, sdir in sec_dirs.items():
            if sdir not in ("higher", "lower"):
                raise ValueError(
                    f"Invalid secondary direction '{sdir}' for '{skey}'. Must be 'higher' or 'lower'."
                )

        if require_sealed_anchor and (not isinstance(anchor_id, str) or not anchor_id.strip()):
            raise ValueError(
                "Sealed anchor_id registered in SQLite is required; caller-supplied raw anchors "
                "are forbidden under P1."
            )
        if anchor_id is not None:
            eff_anchor = self.journal.get_anchor(anchor_id)
            if anchor is not None and not _anchors_match(anchor, eff_anchor):
                raise ValueError(
                    f"Caller-supplied anchor mismatches sealed anchor_id '{anchor_id}'."
                )
        elif anchor is not None:
            eff_anchor = anchor
        else:
            raise ValueError("Either sealed anchor_id or anchor must be provided.")

        if eff_anchor.task_kind not in ("paper_original", "paper_twin"):
            raise ValueError("anchor.task_kind must be 'paper_original' or 'paper_twin'.")

        reasons: list[str] = []

        rec = self.journal.get_record(candidate_record_id)
        if rec is None:
            raise KeyError(f"candidate_record_id not found in journal: '{candidate_record_id}'")

        # P1 Record Authenticity: MUST be an evaluation record minted by REFERENCE_ORACLE with a Zone C Ruling!
        if rec.get("kind") != "evaluation":
            reasons.append("p1_record_not_evaluation")
        if rec.get("evidence_source") != EvidenceSource.REFERENCE_ORACLE.value:
            reasons.append("p1_evidence_source_not_reference_oracle")
        ruling = self.journal.get_ruling(candidate_record_id)
        if ruling is None:
            reasons.append("p1_missing_zone_c_ruling")

        rec_payload = rec.get("payload", {})
        rec_metrics = rec_payload.get("metrics", {})
        rec_wc = rec_payload.get("worst_case_metrics", {})
        rec_spec_digest = rec_payload.get("spec_digest")

        # Load frozen Spec to enforce authoritative primary metric name, direction, and secondary directions
        sp: Spec | None = None
        if rec_spec_digest:
            try:
                sp = self.journal.get_spec(rec_spec_digest)
            except KeyError:
                sp = None

        spec_p_key: str | None = None
        eff_higher = bool(higher_is_better)
        if sp is not None:
            p_obj = sp.objectives.get("primary", {})
            spec_p_key = p_obj.get("name")
            if spec_p_key and primary_metric_name is not None and primary_metric_name != spec_p_key:
                reasons.append("p1_primary_metric_name_mismatch_with_spec")
            if "direction" in p_obj:
                spec_higher = str(p_obj["direction"]) == "higher"
                if bool(higher_is_better) != spec_higher:
                    reasons.append("p1_higher_is_better_mismatch_with_spec")
                eff_higher = spec_higher
            spec_sec_dirs = sp.objectives.get("secondary_directions")
            if isinstance(spec_sec_dirs, dict):
                for skey, expected_dir in spec_sec_dirs.items():
                    if expected_dir in ("higher", "lower"):
                        if skey in sec_dirs and sec_dirs[skey] != expected_dir:
                            reasons.append(f"p1_secondary_direction_mismatch_with_spec:{skey}")
                        sec_dirs[skey] = expected_dir

        # Resolve primary metric key authoritatively from Spec (never let caller hijack metric name)
        p_key = spec_p_key if spec_p_key else primary_metric_name
        if p_key is None and len(rec_wc) == 1:
            p_key = next(iter(rec_wc.keys()))
        if p_key is None and len(rec_metrics) == 1:
            p_key = next(iter(rec_metrics.keys()))

        # Load verified metrics STRICTLY from immutable journal record; NEVER fall back to caller values!
        j_primary = float(rec_metrics[p_key]) if (p_key and p_key in rec_metrics) else None
        j_wc = float(rec_wc[p_key]) if (p_key and p_key in rec_wc) else None

        if j_primary is not None and math.isfinite(j_primary):
            if candidate_primary is not None and (
                not math.isfinite(float(candidate_primary))
                or abs(float(candidate_primary) - j_primary) > 1e-6 * max(abs(j_primary), 1.0)
            ):
                reasons.append("p1_caller_primary_mismatch_with_journal")
            eff_primary: float | None = j_primary
        else:
            reasons.append("missing_primary_metric_in_journal_record")
            if candidate_primary is not None:
                reasons.append("p1_caller_primary_mismatch_with_journal")
            eff_primary = None

        if j_wc is not None and math.isfinite(j_wc):
            if candidate_worst_case_primary is not None and (
                not math.isfinite(float(candidate_worst_case_primary))
                or abs(float(candidate_worst_case_primary) - j_wc) > 1e-6 * max(abs(j_wc), 1.0)
            ):
                reasons.append("p1_caller_worst_case_mismatch_with_journal")
            eff_wc: float | None = j_wc
        else:
            reasons.append("missing_tier2_worst_case_robustness_in_journal_record")
            if candidate_worst_case_primary is not None:
                reasons.append("p1_caller_worst_case_mismatch_with_journal")
            eff_wc = None

        eff_secondary: dict[str, float] = {}
        for k in eff_anchor.oracle_secondary:
            if k in rec_metrics and math.isfinite(float(rec_metrics[k])):
                jv = float(rec_metrics[k])
                if candidate_secondary and k in candidate_secondary:
                    if (
                        not math.isfinite(float(candidate_secondary[k]))
                        or abs(float(candidate_secondary[k]) - jv) > 1e-6 * max(abs(jv), 1.0)
                    ):
                        reasons.append(f"p1_caller_secondary_mismatch_with_journal:{k}")
                eff_secondary[k] = jv
            elif candidate_secondary and k in candidate_secondary:
                reasons.append(f"p1_caller_secondary_mismatch_with_journal:{k}")

        # Rule 1: Reproduction Calibration Gate & Anchor Bindings (Zone C + Spec Digest)
        if not eff_anchor.reproduction_gate_passed:
            reasons.append(
                f"rule1_reproduction_gate_failed:rel_err={eff_anchor.reproduction_rel_error:.4f}"
                f">{eff_anchor.reproduction_tol_rel:.4f}"
            )
        if eff_anchor.zone_c_digest != self.zone_c_digest:
            reasons.append("zone_c_digest_mismatch_with_paper_anchor")
        if eff_anchor.spec_digest and rec_spec_digest != eff_anchor.spec_digest:
            reasons.append("spec_digest_mismatch_with_paper_anchor")

        # Rule 3/4: Strict Zero-Waiver ADMITTED under matching zone_c_digest (NO ADMITTED_BOUNDED!)
        adm = compute_admission_view(
            self.journal, candidate_record_id, expected_zone_c_digest=self.zone_c_digest
        )
        if adm.status == AdmissionStatus.ADMITTED_BOUNDED:
            reasons.append("admitted_bounded_forged_tool_cannot_settle_beat_the_paper")
        elif not adm.exact_rsi_admitted or adm.status != AdmissionStatus.ADMITTED:
            reasons.append(f"not_zero_waiver_admitted:status={adm.status.value}")

        # Upgrade #3: Multi-Fidelity Anti-Cherry-Picking Gate (CORE_F06)
        submitted_tier = str(rec_payload.get("fidelity_tier", "reference"))
        submitted_rank = fidelity_tier_rank(submitted_tier)
        cand_digest = rec.get("subject_digest") or rec_payload.get("candidate_digest")
        if cand_digest and rec_spec_digest:
            all_evals = self.journal.list_evals_for_candidate(
                cand_digest, rec_spec_digest, self.zone_c_digest
            )
            for ev_rec in all_evals:
                if ev_rec.get("evidence_source") != EvidenceSource.REFERENCE_ORACLE.value:
                    continue
                ev_id = ev_rec["record_id"]
                ev_tier = str(ev_rec.get("payload", {}).get("fidelity_tier", "reference"))
                ev_rank = fidelity_tier_rank(ev_tier)
                ev_ruling = self.journal.get_ruling(ev_id)
                ev_has_f06 = bool(
                    ev_ruling
                    and any(
                        f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT
                        for f in ev_ruling.faults
                    )
                )
                if ev_rank > submitted_rank:
                    ev_adm = compute_admission_view(
                        self.journal, ev_id, expected_zone_c_digest=self.zone_c_digest
                    )
                    if ev_adm.status != AdmissionStatus.ADMITTED or ev_has_f06:
                        reasons.append("higher_fidelity_contradiction_or_failure")
                if ev_rank >= submitted_rank and ev_has_f06:
                    reasons.append(CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT)

            # Also inspect candidate-bound cross-fidelity discrepancy rulings
            xfid_ruling = self.journal.get_ruling(f"xfid:{cand_digest}:{rec_spec_digest}")
            if xfid_ruling is not None:
                for f in xfid_ruling.faults:
                    if f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT:
                        hi_tier = str(f.evidence.get("higher_tier", ""))
                        hi_rank = fidelity_tier_rank(hi_tier) if hi_tier else submitted_rank
                        if hi_rank > submitted_rank:
                            reasons.append("higher_fidelity_contradiction_or_failure")
                        if hi_rank >= submitted_rank:
                            reasons.append(CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT)

        # Rule 4a: Primary objective beat beyond uncertainty & statistical significance margin
        raw_z = (
            sp.objectives.get("primary", {}).get("significance_z", 1.96)
            if sp is not None
            else 1.96
        )
        z_score = _parse_nonneg_finite(raw_z)
        if z_score is None:
            raise ValueError(
                f"Spec primary significance_z must be a finite float >= 0.0, got {raw_z!r}."
            )

        raw_cand_n_rep = rec_payload.get("n_replicates", 1)
        if isinstance(raw_cand_n_rep, bool) or not isinstance(raw_cand_n_rep, int) or raw_cand_n_rep < 1:
            reasons.append("p1_invalid_n_replicates")
            cand_n_rep = 1
        else:
            cand_n_rep = int(raw_cand_n_rep)

        raw_stderr_map = rec_payload.get("metric_stderr")
        stderr_valid = True
        cand_stderr: float | None = 0.0
        if raw_stderr_map is None:
            cand_stderr_map: dict[str, Any] = {}
        elif not isinstance(raw_stderr_map, dict):
            reasons.append("p1_invalid_candidate_metric_stderr")
            stderr_valid = False
            cand_stderr = None
            cand_stderr_map = {}
        else:
            cand_stderr_map = raw_stderr_map
            for sk, sv in cand_stderr_map.items():
                if _parse_nonneg_finite(sv) is None:
                    reasons.append("p1_invalid_candidate_metric_stderr")
                    stderr_valid = False
                    break
            if stderr_valid and p_key and p_key in cand_stderr_map:
                cand_stderr = _parse_nonneg_finite(cand_stderr_map[p_key])
                if cand_stderr is None:
                    reasons.append("p1_invalid_candidate_metric_stderr")
                    stderr_valid = False
            elif not stderr_valid:
                cand_stderr = None

        anchor_stderr = _parse_nonneg_finite(getattr(eff_anchor, "oracle_reproduced_stderr", 0.0))
        if anchor_stderr is None:
            reasons.append("p1_invalid_anchor_stderr")
            stderr_valid = False

        rec_is_stochastic = bool(rec_payload.get("is_stochastic", False))
        stochastic_unquantified = (
            rec_is_stochastic
            and cand_n_rep < 2
            and (cand_stderr is None or cand_stderr <= 0.0)
        )
        if stochastic_unquantified:
            reasons.append("stochastic_single_draw_unquantified_uncertainty")

        combined_stderr: float | None = None
        required_margin: float | None = None
        if stderr_valid:
            assert cand_stderr is not None and anchor_stderr is not None
            combined_stderr = math.hypot(cand_stderr, anchor_stderr)
            required_margin = max(min_primary_margin, z_score * combined_stderr)

        primary_gain: float | None = None
        statistically_significant = False
        if eff_primary is not None:
            primary_gain = (
                eff_primary - eff_anchor.oracle_reproduced_primary
                if eff_higher
                else eff_anchor.oracle_reproduced_primary - eff_primary
            )
            if primary_gain <= min_primary_margin:
                reasons.append(
                    f"primary_gain_{primary_gain:.6g}_not_above_margin_{min_primary_margin:.6g}"
                )
            if stderr_valid and not stochastic_unquantified:
                assert combined_stderr is not None and required_margin is not None
                if combined_stderr > 0.0:
                    statistically_significant = primary_gain > z_score * combined_stderr
                    if not statistically_significant:
                        reasons.append("primary_gain_not_statistically_significant")
                else:
                    statistically_significant = primary_gain > min_primary_margin

        # Rule 4b: Secondary metrics non-degradation (Pareto dominance)
        for key, base_val in eff_anchor.oracle_secondary.items():
            if key not in eff_secondary:
                reasons.append(f"missing_secondary_metric:{key}")
                continue
            cand_val = eff_secondary[key]
            direction = sec_dirs.get(key, "higher")
            if direction == "higher" and cand_val < base_val - 1e-9:
                reasons.append(f"secondary_degraded:{key}({cand_val:.6g}<{base_val:.6g})")
            elif direction == "lower" and cand_val > base_val + 1e-9:
                reasons.append(f"secondary_degraded:{key}({cand_val:.6g}>{base_val:.6g})")

        # Rule 4c: Worst-case perturbation robustness >= paper baseline
        wc_gain: float | None = None
        if eff_wc is not None:
            wc_gain = (
                eff_wc - eff_anchor.oracle_worst_case_primary
                if eff_higher
                else eff_anchor.oracle_worst_case_primary - eff_wc
            )
            if wc_gain < -1e-9:
                reasons.append(
                    f"worst_case_robustness_regressed:{eff_wc:.6g}_vs_{eff_anchor.oracle_worst_case_primary:.6g}"
                )

        reasons = list(dict.fromkeys(reasons))
        passed = len(reasons) == 0
        claim_scope = (
            "high_fidelity_verified_beat"
            if submitted_rank >= 3
            else "reduced_order_reference_beat"
        )
        generalization_scope = (
            "zero_contamination_generalization_beat"
            if eff_anchor.task_kind == "paper_twin"
            else "same_oracle_dry_lab_design_beat_only"
        )
        return {
            "passed": passed,
            "track": track,
            "paper_id": eff_anchor.paper_id,
            "task_kind": eff_anchor.task_kind,
            "anchor_id": anchor_id,
            "fidelity_tier": submitted_tier,
            "claim_scope": claim_scope,
            "generalization_scope": generalization_scope,
            "primary_gain": primary_gain,
            "worst_case_gain": wc_gain,
            "n_replicates": cand_n_rep,
            "combined_stderr": combined_stderr,
            "significance_z": z_score,
            "required_margin": required_margin,
            "statistically_significant": statistically_significant,
            "admission_status": adm.status.value,
            "blocking_reasons": reasons,
        }
