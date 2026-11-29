"""Bounded Tool-Forging & Method RSI Engine (Zone C contract enforcement).

Enforces:
- Every revision MUST be grounded in an existing problem_event_id from the Episodic Trace.
- Qualification-Before-Benchmark: if candidate_ref is a forged tool, it must already hold a
  TIER1_CALIBRATED certificate under the current zone_c_digest before paired trials begin.
- Exact-Only Admission Facet: only zero-waiver EXACT-admitted outcomes count as wins.
- Full Cost Accounting: tool forging & Tier 0/1 calibration costs are explicitly included,
  and cross-task amortization break-even count is computed honestly.
- Explicit scoped adopt / retain / rollback; rollback requires explicit counterevidence.
- Recording a resolution NEVER automatically triggers another revision cycle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from metron.core.admission import compute_admission_view
from metron.core.digest import content_digest
from metron.core.journal import JournalStore
from metron.core.types import (
    AssessmentRole,
    CostVector,
    Edge,
    EdgeKind,
    EvidenceSource,
    GenerationStamp,
    QualificationStatus,
    utc_now_iso,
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


@dataclass(frozen=True)
class PairedOutcome:
    trial_id: str
    task_id: str
    base_record_id: str
    candidate_record_id: str
    base_cost: CostVector
    candidate_cost: CostVector
    base_primary: float
    candidate_primary: float
    higher_is_better: bool = True
    failed: bool = False
    failure_reason: str = ""


class RSIEngine:
    def __init__(self, journal: JournalStore, zone_c_digest: str) -> None:
        self.journal = journal
        self.zone_c_digest = zone_c_digest

    def propose_revision(
        self,
        *,
        problem_event_id: str,
        base_ref: str,
        candidate_ref: str,
        candidate_is_tool_digest: bool,
        declared_scope: dict[str, Any],
        task_ids: list[str],
        min_oracle_cost_reduction: float = 0.0,
        require_non_degraded_quality: bool = True,
        rationale: str = "",
    ) -> dict[str, Any]:
        """Freeze an immutable paired comparison protocol grounded in an observed trace event."""
        if self.journal.get_trace_event(problem_event_id) is None:
            raise ValueError(
                f"problem_event_id '{problem_event_id}' not found in Episodic Trace. "
                "RSI revisions must be grounded in a real observed trace event."
            )
        if not task_ids:
            raise ValueError("RSI revision protocol must declare at least one paired task_id.")
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("RSI revision protocol task_ids must be unique (no duplicates).")
        if not declared_scope:
            raise ValueError("RSI revision protocol must declare an explicit applicability scope.")

        qual_cost = CostVector()
        if candidate_is_tool_digest:
            cert = self.journal.get_latest_certificate(
                candidate_ref, zone_c_digest=self.zone_c_digest
            )
            if cert is None or cert.status != QualificationStatus.TIER1_CALIBRATED:
                raise ValueError(
                    f"Qualification-Before-Benchmark gate refused proposal: tool '{candidate_ref}' "
                    f"does not hold a TIER1_CALIBRATED certificate under zone_c_digest '{self.zone_c_digest}'."
                )
            qual_cost = cert.calibration_cost

        # freeze_seq is the exact event_seq that will be allocated to this proposal event:
        # every pre-freeze record has event_seq < freeze_seq; every post-freeze record has event_seq > freeze_seq.
        freeze_seq = self.journal.current_seq() + 1
        protocol_body = {
            "problem_event_id": problem_event_id,
            "base_ref": base_ref,
            "candidate_ref": candidate_ref,
            "candidate_is_tool_digest": candidate_is_tool_digest,
            "declared_scope": declared_scope,
            "task_ids": list(task_ids),
            "min_oracle_cost_reduction": float(min_oracle_cost_reduction),
            "require_non_degraded_quality": bool(require_non_degraded_quality),
            "zone_c_digest": self.zone_c_digest,
            "freeze_seq": freeze_seq,
            "upfront_forge_and_qual_cost": {
                "oracle_calls": qual_cost.forge_and_qual_oracle_calls,
                "compute_sec": qual_cost.forge_and_qual_compute_sec,
            },
            "rationale": rationale,
        }
        revision_id = content_digest(protocol_body, prefix="rev")
        protocol_body["revision_id"] = revision_id
        self.journal.put_revision_event(revision_id, "proposal", problem_event_id, protocol_body)
        return protocol_body

    def resolve_revision(
        self,
        *,
        revision_id: str,
        disposition: str,
        paired_outcomes: list[PairedOutcome],
        generation: GenerationStamp,
        counterevidence_ref: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Verify paired outcomes under frozen zone_c_digest and record adopt/retain/rollback."""
        if disposition not in ("adopt", "retain", "rollback"):
            raise ValueError(f"Invalid disposition '{disposition}'. Must be adopt, retain, or rollback.")

        proposal = self.journal.get_revision_event(revision_id, "proposal")
        if proposal is None:
            raise KeyError(f"Unknown revision_id: '{revision_id}'. Propose revision first.")

        if proposal["zone_c_digest"] != self.zone_c_digest:
            raise ValueError(
                "Cannot resolve RSI revision across a Zone C digest change: "
                f"proposed under '{proposal['zone_c_digest']}', current '{self.zone_c_digest}'."
            )

        if disposition == "rollback":
            if not counterevidence_ref:
                raise ValueError("Rollback requires an explicit counterevidence_ref.")
            prior_adopt = self.journal.get_revision_event(revision_id, "resolution")
            if prior_adopt is None or prior_adopt.get("disposition") != "adopt":
                raise ValueError("Rollback requires an earlier 'adopt' resolution on this revision.")
            rollback_body = {
                "revision_id": revision_id,
                "disposition": "rollback",
                "candidate_ref": proposal["candidate_ref"],
                "base_ref": proposal["base_ref"],
                "counterevidence_ref": counterevidence_ref,
                "notes": notes,
                "zone_c_digest": self.zone_c_digest,
                "resolved_at": utc_now_iso(),
            }
            self.journal.put_revision_event(
                revision_id, "rollback", proposal["problem_event_id"], rollback_body
            )
            return rollback_body

        # Check exact 1-to-1 coverage of declared task_ids (no missing, extra, or duplicate padding).
        expected_tasks = set(proposal["task_ids"])
        seen_task_list = [o.task_id for o in paired_outcomes]
        seen_tasks = set(seen_task_list)
        missing_tasks = sorted(expected_tasks - seen_tasks)
        extra_tasks = sorted(seen_tasks - expected_tasks)
        duplicate_tasks = sorted({tid for tid in seen_task_list if seen_task_list.count(tid) > 1})
        any_failed = any(o.failed for o in paired_outcomes)
        freeze_seq = int(proposal["freeze_seq"])

        # Compute exact-only admission rates + P1 journal cross-verification
        base_exact_wins = 0
        cand_exact_wins = 0
        base_oracle_total = 0
        cand_oracle_total = 0
        base_compute_total = 0.0
        cand_compute_total = 0.0
        quality_degraded = False
        primary_deltas: list[float] = []
        task_combined_stderrs: list[float | None] = []
        z_scores: list[float] = []
        any_stochastic_record = False
        unquantified_stochastic_single_draw = False
        p1_blockers: list[str] = []
        per_task_summary: list[dict[str, Any]] = []

        def _extract_n_replicates(rec: dict[str, Any] | None) -> tuple[int, bool]:
            if rec is None:
                return 1, True
            raw_n = rec.get("payload", {}).get("n_replicates", 1)
            if isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n < 1:
                return 1, False
            return int(raw_n), True

        def _extract_metric_stderr(
            rec: dict[str, Any] | None, p_key: str | None
        ) -> tuple[float | None, bool]:
            if rec is None:
                return 0.0, True
            raw_map = rec.get("payload", {}).get("metric_stderr")
            if raw_map is None:
                return 0.0, True
            if not isinstance(raw_map, dict):
                return None, False
            for sv in raw_map.values():
                if _parse_nonneg_finite(sv) is None:
                    return None, False
            if p_key is not None and p_key in raw_map:
                return _parse_nonneg_finite(raw_map[p_key]), True
            if p_key is None and len(raw_map) == 1:
                return _parse_nonneg_finite(next(iter(raw_map.values()))), True
            return 0.0, True

        for o in paired_outcomes:
            base_rec = self.journal.get_record(o.base_record_id)
            cand_rec = self.journal.get_record(o.candidate_record_id)
            if base_rec is None:
                p1_blockers.append(f"base_record_missing:{o.base_record_id}")
            elif base_rec.get("kind") != "evaluation":
                p1_blockers.append(f"base_record_not_evaluation:{o.base_record_id}")
            if cand_rec is None:
                p1_blockers.append(f"candidate_record_missing:{o.candidate_record_id}")
            elif cand_rec.get("kind") != "evaluation":
                p1_blockers.append(f"candidate_record_not_evaluation:{o.candidate_record_id}")

            base_spec_digest = (
                base_rec.get("payload", {}).get("spec_digest") if base_rec is not None else None
            )
            cand_spec_digest = (
                cand_rec.get("payload", {}).get("spec_digest") if cand_rec is not None else None
            )
            if base_rec is not None and cand_rec is not None:
                if not base_spec_digest or not cand_spec_digest or base_spec_digest != cand_spec_digest:
                    p1_blockers.append(
                        f"spec_digest_mismatch:{base_spec_digest}!={cand_spec_digest}"
                    )

            base_view = compute_admission_view(
                self.journal, o.base_record_id, expected_zone_c_digest=self.zone_c_digest
            )
            cand_view = compute_admission_view(
                self.journal, o.candidate_record_id, expected_zone_c_digest=self.zone_c_digest
            )

            cand_post_freeze = True
            if cand_rec is None:
                cand_post_freeze = False
            else:
                # Reject any record created on or before freeze_seq (kills <= off-by-one!)
                if int(cand_rec["event_seq"]) <= freeze_seq:
                    cand_post_freeze = False
                    p1_blockers.append(f"candidate_record_predates_freeze:{o.candidate_record_id}")
                cand_subj = cand_rec.get("subject_digest")
                if cand_subj and self.journal.has_subject_digest_before(cand_subj, freeze_seq + 1):
                    cand_post_freeze = False
                    p1_blockers.append("pre_freeze_diagnostic_laundering")

            if base_view.exact_rsi_admitted:
                base_exact_wins += 1
            if cand_view.exact_rsi_admitted and cand_post_freeze:
                cand_exact_wins += 1

            # Verify oracle costs against trace_events where available (prevent under-reporting)
            eff_base_calls = int(o.base_cost.oracle_calls)
            eff_cand_calls = int(o.candidate_cost.oracle_calls)
            if eff_base_calls < 0 or eff_cand_calls < 0:
                p1_blockers.append("rsi_p1_negative_oracle_cost")
            base_trace = self.journal.find_trace_for_record(o.base_record_id)
            cand_trace = self.journal.find_trace_for_record(o.candidate_record_id)
            if base_trace is not None and eff_base_calls < int(base_trace["oracle_calls"]):
                p1_blockers.append("rsi_p1_base_cost_underreported_vs_trace")
                eff_base_calls = int(base_trace["oracle_calls"])
            if cand_trace is not None and eff_cand_calls < int(cand_trace["oracle_calls"]):
                p1_blockers.append("rsi_p1_candidate_cost_underreported_vs_trace")
                eff_cand_calls = int(cand_trace["oracle_calls"])

            base_oracle_total += eff_base_calls
            cand_oracle_total += eff_cand_calls
            base_compute_total += float(o.base_cost.compute_sec)
            cand_compute_total += float(o.candidate_cost.compute_sec)

            # Cross-check base_primary, candidate_primary, higher_is_better against immutable journal + Spec
            eff_higher = bool(o.higher_is_better)
            eff_base_primary = float(o.base_primary)
            eff_cand_primary = float(o.candidate_primary)
            primary_key: str | None = None
            task_z = 1.96
            if base_spec_digest:
                try:
                    sp = self.journal.get_spec(base_spec_digest)
                    p_obj = sp.objectives.get("primary", {})
                    primary_key = p_obj.get("name")
                    if "direction" in p_obj:
                        spec_higher = str(p_obj["direction"]) == "higher"
                        if eff_higher != spec_higher:
                            p1_blockers.append("rsi_p1_metric_mismatch_with_journal")
                        eff_higher = spec_higher
                    if "significance_z" in p_obj:
                        parsed_z = _parse_nonneg_finite(p_obj["significance_z"])
                        if parsed_z is None:
                            p1_blockers.append("rsi_p1_invalid_significance_z")
                        else:
                            task_z = parsed_z
                except KeyError:
                    pass
            z_scores.append(task_z)

            if primary_key is not None and base_rec is not None:
                b_metrics = base_rec.get("payload", {}).get("metrics", {})
                if primary_key in b_metrics:
                    j_base = float(b_metrics[primary_key])
                    if abs(eff_base_primary - j_base) > 1e-6 * max(abs(j_base), 1.0):
                        p1_blockers.append("rsi_p1_metric_mismatch_with_journal")
                    eff_base_primary = j_base
            if primary_key is not None and cand_rec is not None:
                c_metrics = cand_rec.get("payload", {}).get("metrics", {})
                if primary_key in c_metrics:
                    j_cand = float(c_metrics[primary_key])
                    if abs(eff_cand_primary - j_cand) > 1e-6 * max(abs(j_cand), 1.0):
                        p1_blockers.append("rsi_p1_metric_mismatch_with_journal")
                    eff_cand_primary = j_cand

            base_stderr, b_se_ok = _extract_metric_stderr(base_rec, primary_key)
            cand_stderr, c_se_ok = _extract_metric_stderr(cand_rec, primary_key)
            if not b_se_ok or not c_se_ok:
                p1_blockers.append("rsi_p1_invalid_metric_stderr")
                task_combined_stderr: float | None = None
            else:
                assert base_stderr is not None and cand_stderr is not None
                task_combined_stderr = math.hypot(base_stderr, cand_stderr)
            task_combined_stderrs.append(task_combined_stderr)

            base_is_stoch = bool(
                base_rec.get("payload", {}).get("is_stochastic", False)
            ) if base_rec is not None else False
            cand_is_stoch = bool(
                cand_rec.get("payload", {}).get("is_stochastic", False)
            ) if cand_rec is not None else False
            base_n_rep, b_n_ok = _extract_n_replicates(base_rec)
            cand_n_rep, c_n_ok = _extract_n_replicates(cand_rec)
            if not b_n_ok or not c_n_ok:
                p1_blockers.append("rsi_p1_invalid_n_replicates")
            if base_is_stoch or cand_is_stoch:
                any_stochastic_record = True
            if (
                base_is_stoch
                and base_n_rep < 2
                and (base_stderr is None or base_stderr <= 0.0)
            ) or (
                cand_is_stoch
                and cand_n_rep < 2
                and (cand_stderr is None or cand_stderr <= 0.0)
            ):
                unquantified_stochastic_single_draw = True

            delta_q = (
                eff_cand_primary - eff_base_primary
                if eff_higher
                else eff_base_primary - eff_cand_primary
            )
            primary_deltas.append(delta_q)
            if delta_q < -1e-9:
                quality_degraded = True

            per_task_summary.append(
                {
                    "task_id": o.task_id,
                    "base_status": base_view.status.value,
                    "cand_status": cand_view.status.value,
                    "base_exact_admitted": base_view.exact_rsi_admitted,
                    "cand_exact_admitted": cand_view.exact_rsi_admitted and cand_post_freeze,
                    "cand_post_freeze": cand_post_freeze,
                    "base_oracle_calls": eff_base_calls,
                    "cand_oracle_calls": eff_cand_calls,
                    "base_primary": eff_base_primary,
                    "cand_primary": eff_cand_primary,
                    "primary_gain": delta_q,
                    "base_stderr": base_stderr,
                    "cand_stderr": cand_stderr,
                    "combined_stderr": task_combined_stderr,
                    "failed": o.failed,
                }
            )

        n_trials = max(len(paired_outcomes), 1)
        base_exact_rate = base_exact_wins / n_trials
        cand_exact_rate = cand_exact_wins / n_trials
        mean_primary_delta = sum(primary_deltas) / n_trials if primary_deltas else 0.0

        eff_z = max(z_scores) if z_scores else 1.96
        valid_stderrs = [s for s in task_combined_stderrs if s is not None]
        mean_combined_stderr = (
            sum(valid_stderrs) / len(valid_stderrs) if valid_stderrs else 0.0
        )
        has_stochastic_stderr = any(s > 0.0 for s in valid_stderrs)
        is_stochastic_eval = has_stochastic_stderr or any_stochastic_record
        required_delta = eff_z * mean_combined_stderr
        quality_statistically_significant = (
            False
            if unquantified_stochastic_single_draw
            else (
                bool(mean_primary_delta > required_delta)
                if has_stochastic_stderr
                else bool(mean_primary_delta >= 1e-9)
            )
        )
        statistical_significance: dict[str, Any] = {
            "is_stochastic": is_stochastic_eval,
            "significance_z": eff_z,
            "mean_combined_stderr": mean_combined_stderr,
            "required_delta": required_delta,
            "mean_primary_delta": mean_primary_delta,
            "statistically_significant": quality_statistically_significant,
            "unquantified_stochastic_single_draw": unquantified_stochastic_single_draw,
            "per_task_combined_stderr": {
                o.task_id: s for o, s in zip(paired_outcomes, task_combined_stderrs)
            },
        }

        upfront_oracle = int(proposal["upfront_forge_and_qual_cost"]["oracle_calls"])
        upfront_compute = float(proposal["upfront_forge_and_qual_cost"]["compute_sec"])

        # Per-task marginal oracle savings vs upfront forging/calibration cost (honest amortization)
        marginal_oracle_saved = base_oracle_total - cand_oracle_total
        net_oracle_saved_including_qual = marginal_oracle_saved - upfront_oracle
        avg_saved_per_task = marginal_oracle_saved / n_trials
        if avg_saved_per_task > 0:
            amortization_tasks = math.ceil(upfront_oracle / avg_saved_per_task)
        else:
            amortization_tasks = None

        marginal_reduction_frac = (
            marginal_oracle_saved / base_oracle_total if base_oracle_total > 0 else 0.0
        )

        # Honest amortization classification (never masquerade zero-savings as amortized RSI)
        if marginal_oracle_saved > 0 and not quality_degraded:
            amortization_status = "amortized_efficiency_gain"
        elif cand_exact_rate > base_exact_rate or mean_primary_delta >= 1e-9:
            amortization_status = "unamortized_single_task_quality_only"
            if marginal_oracle_saved <= 0:
                amortization_tasks = None
        else:
            amortization_status = "unimproved"
            amortization_tasks = None

        adoption_blockers: list[str] = list(dict.fromkeys(p1_blockers))
        if missing_tasks:
            adoption_blockers.append(f"missing_paired_tasks:{missing_tasks}")
        if extra_tasks:
            adoption_blockers.append(f"extra_undeclared_tasks:{extra_tasks}")
        if duplicate_tasks:
            adoption_blockers.append(f"duplicate_paired_tasks:{duplicate_tasks}")
        if any_failed:
            adoption_blockers.append("failed_trial_present")
        if cand_exact_rate < base_exact_rate:
            adoption_blockers.append(
                f"exact_admission_rate_regressed:{cand_exact_rate:.3f}<{base_exact_rate:.3f}"
            )
        if cand_exact_wins == 0:
            adoption_blockers.append("candidate_has_zero_exact_admitted_outcomes")
        if proposal["require_non_degraded_quality"] and quality_degraded:
            adoption_blockers.append("primary_quality_degraded")
        if marginal_reduction_frac < proposal["min_oracle_cost_reduction"]:
            adoption_blockers.append(
                f"marginal_oracle_reduction_{marginal_reduction_frac:.3f}_below_{proposal['min_oracle_cost_reduction']:.3f}"
            )
        if (
            marginal_oracle_saved <= 0
            and mean_primary_delta < 1e-9
            and cand_exact_rate <= base_exact_rate
        ):
            adoption_blockers.append("no_efficiency_quality_or_exact_admission_improvement")
        if (
            amortization_status == "unamortized_single_task_quality_only"
            and cand_exact_rate <= base_exact_rate
            and unquantified_stochastic_single_draw
        ):
            adoption_blockers.append("rsi_stochastic_single_draw_unquantified_uncertainty")
        if (
            amortization_status == "unamortized_single_task_quality_only"
            and cand_exact_rate <= base_exact_rate
            and has_stochastic_stderr
            and mean_primary_delta <= required_delta
        ):
            adoption_blockers.append("rsi_quality_gain_not_statistically_significant")

        if disposition == "adopt" and adoption_blockers:
            raise ValueError(
                f"Adoption refused for revision '{revision_id}': {adoption_blockers}. "
                "Record 'retain' instead or resolve blockers in a new bounded revision."
            )

        resolution_body = {
            "revision_id": revision_id,
            "disposition": disposition,
            "declared_scope": proposal["declared_scope"],
            "base_ref": proposal["base_ref"],
            "candidate_ref": proposal["candidate_ref"],
            "zone_c_digest": self.zone_c_digest,
            "n_trials": len(paired_outcomes),
            "base_exact_admission_rate": base_exact_rate,
            "candidate_exact_admission_rate": cand_exact_rate,
            "base_oracle_calls": base_oracle_total,
            "candidate_oracle_calls": cand_oracle_total,
            "upfront_forge_and_qual_oracle_calls": upfront_oracle,
            "upfront_forge_and_qual_compute_sec": upfront_compute,
            "marginal_oracle_saved": marginal_oracle_saved,
            "marginal_oracle_reduction_frac": marginal_reduction_frac,
            "net_oracle_saved_including_qual": net_oracle_saved_including_qual,
            "amortization_break_even_tasks": amortization_tasks,
            "amortization_status": amortization_status,
            "mean_primary_delta": mean_primary_delta,
            "statistical_significance": statistical_significance,
            "base_compute_sec": base_compute_total,
            "candidate_compute_sec": cand_compute_total,
            "adoption_blockers": adoption_blockers,
            "per_task_summary": per_task_summary,
            "notes": notes,
            "resolved_at": utc_now_iso(),
        }
        self.journal.put_revision_event(
            revision_id, "resolution", proposal["problem_event_id"], resolution_body
        )

        # Also log a normal research-decision record referencing all evaluated records.
        edges = [
            Edge(kind=EdgeKind.RELIED_ON, target_id=o.candidate_record_id, rationale="paired_cand")
            for o in paired_outcomes
        ] + [
            Edge(kind=EdgeKind.USED, target_id=o.base_record_id, rationale="paired_base")
            for o in paired_outcomes
        ]
        self.journal.put_record(
            record_id=f"decision-{revision_id}",
            kind="rsi_resolution",
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            zone_c_digest=self.zone_c_digest,
            subject_digest=content_digest(resolution_body, prefix="res"),
            evidence_source=EvidenceSource.REFERENCE_ORACLE,
            edges=edges,
            payload={
                "revision_id": revision_id,
                "disposition": disposition,
                "candidate_ref": proposal["candidate_ref"],
                "amortization_break_even_tasks": amortization_tasks,
            },
            generation=generation,
        )
        return resolution_body
