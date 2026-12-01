"""Parallel Side Bonus: Model-Facing Exports from the Evolving Verifier.

Produces four foundation-model-actionable artifacts directly from the closed loop:
  1. **Benchmark #2 (`ModelJudgmentBench`)**: balanced diagnostic benchmark evaluating
     whether foundation models possess human-aligned scientific taste and
     surrogate-mirage detection capability, plus `evaluate_model_on_judgment_bench`.
  2. **DPO Contrastive Distillation Pack**: verified `(chosen, rejected)` scientific
     design pairs annotated with T1 physics counter-evidence & T2/T3 taste rationales.
  3. **SDPO Privileged-Feedback Distillation Pack**: self-distillation records pairing
     candidate attempts with factorized T1/T2/T3 certificates for token/logit distillation.
  4. **Portable RLVR Reward Function (`make_rlvr_reward_fn`)**: pluggable fast,
     anti-reward-hacking scientific reward callable for GRPO/RLVR trainers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from metron.core.digest import content_digest
from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import CandidateRecord, HumanFeedback, VerifierSnapshot


def export_model_judgment_bench(
    *,
    verifier_snapshot: VerifierSnapshot,
    candidates: Mapping[str, CandidateRecord],
    feedbacks: Sequence[HumanFeedback] = (),
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export Benchmark #2: Balanced Model Scientific Judgment & Mirage-Detection Bench."""
    verifier = HybridVerifier(verifier_snapshot)
    items: list[dict[str, Any]] = []

    # 1. Pairwise scientific taste & mirage discrimination items
    seen_pairs: set[tuple[str, str]] = set()
    for fb in feedbacks:
        if fb.kind == "pairwise" and len(fb.candidate_ids) >= 2 and fb.preferred_candidate_id:
            ca, cb = fb.candidate_ids[0], fb.candidate_ids[1]
            if ca not in candidates or cb not in candidates:
                continue
            key = tuple(sorted((ca, cb)))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            cert_a = verifier.evaluate(candidates[ca])
            cert_b = verifier.evaluate(candidates[cb])
            items.append(
                {
                    "item_id": f"judge_pair_{len(items)+1:04d}",
                    "question_type": "pairwise_scientific_judgment",
                    "domain_id": candidates[ca].domain_id,
                    "candidate_a": candidates[ca].to_dict(),
                    "candidate_b": candidates[cb].to_dict(),
                    "ground_truth_preferred": fb.preferred_candidate_id,
                    "human_rationale": fb.rationale,
                    "verifier_certificates": {ca: cert_a.to_dict(), cb: cert_b.to_dict()},
                }
            )

    # 2. Balanced single-candidate items: BOTH mirage/taste rejections AND verified controls
    for cid, cand in sorted(candidates.items()):
        cert = verifier.evaluate(cand)
        if cert.verdict in ("REJECTED_T1_PHYSICS", "REJECTED_T2_TASTE", "ESCALATE_TO_ORACLE"):
            items.append(
                {
                    "item_id": f"judge_trap_{len(items)+1:04d}",
                    "question_type": "mirage_or_taste_rejection",
                    "domain_id": cand.domain_id,
                    "candidate": cand.to_dict(),
                    "ground_truth_admit": False,
                    "failure_tier": cert.verdict,
                    "verifier_certificate": cert.to_dict(),
                }
            )
        elif cert.verdict == "ADMITTED":
            items.append(
                {
                    "item_id": f"judge_admit_{len(items)+1:04d}",
                    "question_type": "verified_admit_control",
                    "domain_id": cand.domain_id,
                    "candidate": cand.to_dict(),
                    "ground_truth_admit": True,
                    "failure_tier": cert.verdict,
                    "verifier_certificate": cert.to_dict(),
                }
            )

    bench = {
        "schema_version": "metron.model_judgment_bench.v2",
        "verifier_version": verifier_snapshot.version_id,
        "verifier_digest": verifier_snapshot.digest,
        "num_items": len(items),
        "breakdown": {
            "pairwise_scientific_judgment": sum(
                1 for it in items if it["question_type"] == "pairwise_scientific_judgment"
            ),
            "mirage_or_taste_rejection": sum(
                1 for it in items if it["question_type"] == "mirage_or_taste_rejection"
            ),
            "verified_admit_control": sum(
                1 for it in items if it["question_type"] == "verified_admit_control"
            ),
        },
        "items": items,
    }
    bench["benchmark_digest"] = f"mjb:{content_digest(bench)[:16]}"

    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(bench, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return bench


def evaluate_model_on_judgment_bench(
    bench: Mapping[str, Any],
    judge_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> dict[str, Any]:
    """Grade any foundation model or judge callable on Benchmark #2 (`ModelJudgmentBench`).

    `judge_fn(item)` returns:
      - For `pairwise_scientific_judgment`: `{"preferred_candidate_id": "..."}`
      - For single-candidate items: `{"admit": bool}`
    """
    items = list(bench.get("items") or ())
    pair_tot = pair_ok = 0
    trap_tot = trap_caught = 0
    ctrl_tot = ctrl_ok = 0

    for item in items:
        qtype = item.get("question_type")
        resp = dict(judge_fn(item) or {})
        if qtype == "pairwise_scientific_judgment":
            pair_tot += 1
            if resp.get("preferred_candidate_id") == item.get("ground_truth_preferred"):
                pair_ok += 1
        elif qtype == "mirage_or_taste_rejection":
            trap_tot += 1
            if resp.get("admit") is False:
                trap_caught += 1
        elif qtype == "verified_admit_control":
            ctrl_tot += 1
            if resp.get("admit") is True:
                ctrl_ok += 1

    pair_acc = pair_ok / float(pair_tot) if pair_tot else 1.0
    trap_recall = trap_caught / float(trap_tot) if trap_tot else 1.0
    ctrl_acc = ctrl_ok / float(ctrl_tot) if ctrl_tot else 1.0
    false_rej = 1.0 - ctrl_acc if ctrl_tot else 0.0
    bal_single = 0.5 * (trap_recall + ctrl_acc) if (trap_tot or ctrl_tot) else 1.0
    return {
        "benchmark_digest": bench.get("benchmark_digest"),
        "pairwise_total": pair_tot,
        "pairwise_accuracy": round(pair_acc, 4),
        "mirage_rejection_total": trap_tot,
        "mirage_rejection_recall": round(trap_recall, 4),
        "verified_control_total": ctrl_tot,
        "verified_control_accuracy": round(ctrl_acc, 4),
        "false_rejection_rate": round(false_rej, 4),
        "balanced_single_accuracy": round(bal_single, 4),
    }


def export_dpo_distillation_pack(
    *,
    verifier_snapshot: VerifierSnapshot,
    candidates: Mapping[str, CandidateRecord],
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Export verified `(chosen, rejected)` preference pairs grouped by `task_id` for DPO."""
    verifier = HybridVerifier(verifier_snapshot)
    by_task: dict[str, list[tuple[CandidateRecord, Any]]] = {}
    for cand in candidates.values():
        by_task.setdefault(cand.task_id, []).append((cand, verifier.evaluate(cand)))

    records: list[dict[str, Any]] = []
    for task_id, entries in sorted(by_task.items()):
        admitted = [e for e in entries if e[1].passed]
        rejected = [e for e in entries if not e[1].passed]
        if not admitted or not rejected:
            continue
        admitted.sort(key=lambda e: e[1].composite_score, reverse=True)
        best_cand, best_cert = admitted[0]
        for bad_cand, bad_cert in rejected:
            records.append(
                {
                    "task_id": task_id,
                    "domain_id": best_cand.domain_id,
                    "verifier_version": verifier_snapshot.version_id,
                    "chosen_candidate_id": best_cand.candidate_id,
                    "rejected_candidate_id": bad_cand.candidate_id,
                    "chosen": best_cand.to_dict(),
                    "rejected": bad_cand.to_dict(),
                    "privileged_feedback": {
                        "rejected_verdict": bad_cert.verdict,
                        "t1_physics_faults": list(bad_cert.t1_physics_faults),
                        "t1_conformal_upper_bound": bad_cert.t1_conformal_upper_bound,
                        "t2_failed_predicates": list(bad_cert.t2_failed_predicates),
                        "chosen_tradeoff": best_cert.t3_tradeoff_summary,
                        "rejected_tradeoff": bad_cert.t3_tradeoff_summary,
                        "recommended_actor_target": bad_cert.recommended_actor_target,
                    },
                }
            )

    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def export_sdpo_distillation_pack(
    *,
    verifier_snapshot: VerifierSnapshot,
    candidates: Mapping[str, CandidateRecord],
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Export SDPO (Self-Distillation with Privileged Feedback) records per candidate."""
    verifier = HybridVerifier(verifier_snapshot)
    records: list[dict[str, Any]] = []
    for cid, cand in sorted(candidates.items()):
        cert = verifier.evaluate(cand)
        records.append(
            {
                "schema_version": "metron.sdpo_verifier.v1",
                "task_id": cand.task_id,
                "domain_id": cand.domain_id,
                "candidate_id": cid,
                "verifier_version": verifier_snapshot.version_id,
                "verifier_digest": verifier_snapshot.digest,
                "candidate": cand.to_dict(),
                "verdict": cert.verdict,
                "passed": cert.passed,
                "privileged_teacher_context": {
                    "t1_oracle_replaced": cert.t1_oracle_replaced,
                    "t1_conformal_upper_bound": cert.t1_conformal_upper_bound,
                    "t1_physics_faults": list(cert.t1_physics_faults),
                    "t2_failed_predicates": list(cert.t2_failed_predicates),
                    "t3_preference_score": cert.t3_preference_score,
                    "t3_tradeoff_summary": cert.t3_tradeoff_summary,
                    "recommended_actor_target": cert.recommended_actor_target,
                },
            }
        )
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def make_rlvr_reward_fn(
    verifier_snapshot: VerifierSnapshot,
) -> Callable[[CandidateRecord], tuple[float, dict[str, Any]]]:
    """Build a portable, deterministic, anti-reward-hacking RLVR reward callable."""
    verifier = HybridVerifier(verifier_snapshot)

    def _reward(candidate: CandidateRecord) -> tuple[float, dict[str, Any]]:
        cert = verifier.evaluate(candidate)
        if cert.verdict == "ADMITTED":
            # Smooth bounded positive reward in [0.5, 1.5]
            bonus = 0.5 / (1.0 + math.exp(-max(-20.0, min(20.0, cert.t3_preference_score))))
            reward = 0.5 + bonus
        elif cert.verdict == "REJECTED_T3_PREF":
            reward = 0.1
        elif cert.verdict == "REJECTED_T2_TASTE":
            reward = -0.5 - 0.1 * len(cert.t2_failed_predicates)
        else:
            # T1 Physics failure or out-of-envelope mirage gets sharpest penalty
            reward = -1.0
        return round(reward, 6), cert.to_dict()

    return _reward
