"""Adapters bridging standalone open-world physics verifiers and scientist reviews into `metron.verifier`.

Provides:
  - `candidate_record_from_open_world(...)`: duck-typed adapter converting any
    standalone `verify(candidate)` dict into a `CandidateRecord` with zero coupling
    to `metron.generator`.
  - `feedback_from_scientist_events(...)`: converts structured blind-review or
    critique event payloads into `HumanFeedback` objects for Signal 1 Verifier evolution.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from metron.verifier.schema import CandidateRecord, HumanFeedback


def candidate_record_from_open_world(
    *,
    task_id: str,
    subdomain: str,
    candidate_id: str,
    candidate_params: Mapping[str, Any],
    verifier_output: Mapping[str, Any],
    fidelity_tier: str = "reference",
    oracle_discrepancy_rel: float = 0.0,
) -> CandidateRecord:
    """Adapt a standalone open-world task verification dict into a `CandidateRecord`."""
    faults: list[dict[str, Any]] = []
    passed = bool(verifier_output.get("passed", False))
    margins = verifier_output.get("margins") or verifier_output.get("constraint_margins") or {}
    if not passed:
        for cname, mval in (margins.items() if isinstance(margins, Mapping) else ()):
            if isinstance(mval, (int, float)) and float(mval) < 0.0:
                faults.append(
                    {
                        "code": f"CONSTRAINT_VIOLATION:{cname}",
                        "margin": float(mval),
                        "detail": f"Constraint {cname} violated with margin {float(mval):.4g}.",
                    }
                )
        if not faults:
            faults.append(
                {
                    "code": "OPEN_WORLD_VERIFIER_FAIL",
                    "detail": str(verifier_output.get("reason", "Candidate failed task verifier.")),
                }
            )

    raw_metrics = verifier_output.get("metrics") or {}
    metrics = {
        str(k): float(v)
        for k, v in (raw_metrics.items() if isinstance(raw_metrics, Mapping) else ())
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    descriptors = dict(candidate_params)
    if isinstance(verifier_output.get("descriptors"), Mapping):
        descriptors.update(dict(verifier_output["descriptors"]))

    return CandidateRecord(
        candidate_id=candidate_id,
        task_id=task_id,
        domain_id=subdomain,
        descriptors=descriptors,
        metrics=metrics,
        primary_score=float(verifier_output.get("primary_score", verifier_output.get("score", 0.0))),
        physics_faults=tuple(faults),
        oracle_fidelity_tier=fidelity_tier,
        oracle_discrepancy_rel=float(oracle_discrepancy_rel),
        perturbed_feasible=bool(verifier_output.get("perturbed_feasible", passed)),
        metadata={"open_world": True},
    )


def feedback_from_scientist_events(
    events: Sequence[Mapping[str, Any]],
    *,
    domain_id: str,
    round_index: int = 1,
    blind_label_to_candidate: Mapping[str, str] = {},
) -> list[HumanFeedback]:
    """Convert structured scientist blind-judgment / critique events into `HumanFeedback` signals."""
    out: list[HumanFeedback] = []
    for idx, ev in enumerate(events):
        kind_raw = str(ev.get("event_type") or ev.get("track") or "").lower()
        ev_id = str(ev.get("event_id") or f"sci_ev_{round_index}_{idx}")
        if "blind" in kind_raw or "rejection_tags" in ev:
            tags = ev.get("rejection_tags") or {}
            pref_label = ev.get("preferred_label")
            rationale = str(ev.get("rationale", ""))
            mapped_cids = [
                blind_label_to_candidate.get(lbl, lbl) for lbl in sorted(tags.keys())
            ]
            if pref_label and len(mapped_cids) >= 2:
                pref_cid = blind_label_to_candidate.get(str(pref_label), str(pref_label))
                out.append(
                    HumanFeedback(
                        feedback_id=f"{ev_id}_pair",
                        round_index=round_index,
                        domain_id=domain_id,
                        kind="pairwise",
                        candidate_ids=(mapped_cids[0], mapped_cids[1]),
                        preferred_candidate_id=pref_cid,
                        rationale=rationale or f"Scientist preferred {pref_label}.",
                    )
                )
            for lbl, tag in sorted(tags.items()):
                cid = blind_label_to_candidate.get(lbl, lbl)
                out.append(
                    HumanFeedback(
                        feedback_id=f"{ev_id}_{lbl}",
                        round_index=round_index,
                        domain_id=domain_id,
                        kind="verdict",
                        candidate_ids=(cid,),
                        human_approved=(str(tag) == "acceptable"),
                        rationale=rationale or f"Blind review tag: {tag}",
                        suggested_axes=(str(tag),),
                    )
                )
        elif "critique" in kind_raw or "critique_text" in ev:
            target = str(ev.get("target_record_id") or ev.get("candidate_id") or "")
            out.append(
                HumanFeedback(
                    feedback_id=ev_id,
                    round_index=round_index,
                    domain_id=domain_id,
                    kind="critique",
                    candidate_ids=(target,) if target else (),
                    human_approved=False,
                    rationale=str(ev.get("critique_text", "")),
                    suggested_axes=(
                        (str(ev["suspected_missing_mechanism"]),)
                        if ev.get("suspected_missing_mechanism")
                        else ()
                    ),
                )
            )
    return out
