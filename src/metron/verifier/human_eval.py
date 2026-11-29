"""Blind Mimic-Human Evaluation for Verifier Evolution (V_0 -> V_t).

Measures strictly on held-out human scientist judgments (`is_held_out_eval=True`
or explicitly passed blind test sets):
  - `pairwise_agreement`: agreement rate on held-out human pairwise rankings
  - `verdict_accuracy`: binary approve/reject agreement
  - `human_rejection_recall`: fraction of human-rejected "false optima" caught by Verifier
  - `false_rejection_rate`: fraction of human-approved designs erroneously rejected
  - `oracle_replacement_rate`: fraction of candidates safely judged inside T1 envelope
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import CandidateRecord, HumanFeedback, VerifierSnapshot


@dataclass(frozen=True)
class MimicHumanEvalReport:
    verifier_version: str
    verifier_digest: str
    pairwise_total: int
    pairwise_matched: int
    pairwise_agreement: float
    verdict_total: int
    verdict_matched: int
    verdict_accuracy: float
    human_rejected_total: int
    human_rejected_caught: int
    human_rejection_recall: float
    human_approved_total: int
    false_rejections: int
    false_rejection_rate: float
    oracle_replacement_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_mimic_human(
    snapshot: VerifierSnapshot,
    held_out_feedback: Sequence[HumanFeedback],
    candidates: Mapping[str, CandidateRecord],
) -> MimicHumanEvalReport:
    """Evaluate how faithfully `snapshot` mimics a real human scientist on blind data."""
    verifier = HybridVerifier(snapshot)

    pair_total = 0
    pair_matched = 0
    verdict_total = 0
    verdict_matched = 0
    rej_total = 0
    rej_caught = 0
    app_total = 0
    false_rej = 0

    evaluated_cids: set[str] = set()
    replaced_count = 0

    def _eval_once(cid: str) -> Any:
        nonlocal replaced_count
        cert = verifier.evaluate(candidates[cid])
        if cid not in evaluated_cids:
            evaluated_cids.add(cid)
            if cert.t1_oracle_replaced:
                replaced_count += 1
        return cert

    for fb in held_out_feedback:
        if fb.kind == "pairwise" and len(fb.candidate_ids) >= 2 and fb.preferred_candidate_id:
            ca, cb = fb.candidate_ids[0], fb.candidate_ids[1]
            if ca not in candidates or cb not in candidates:
                continue
            pair_total += 1
            cert_a = _eval_once(ca)
            cert_b = _eval_once(cb)
            pred = ca if cert_a.composite_score >= cert_b.composite_score else cb
            if pred == fb.preferred_candidate_id:
                pair_matched += 1
        elif fb.kind in ("verdict", "critique") and fb.human_approved is not None and fb.candidate_ids:
            cid = fb.candidate_ids[0]
            if cid not in candidates:
                continue
            verdict_total += 1
            cert = _eval_once(cid)
            human_ok = bool(fb.human_approved)
            if cert.passed == human_ok:
                verdict_matched += 1
            if not human_ok:
                rej_total += 1
                if not cert.passed:
                    rej_caught += 1
            else:
                app_total += 1
                if not cert.passed:
                    false_rej += 1

    n_eval = max(len(evaluated_cids), 1)
    return MimicHumanEvalReport(
        verifier_version=snapshot.version_id,
        verifier_digest=snapshot.digest,
        pairwise_total=pair_total,
        pairwise_matched=pair_matched,
        pairwise_agreement=round(pair_matched / pair_total, 4) if pair_total else 1.0,
        verdict_total=verdict_total,
        verdict_matched=verdict_matched,
        verdict_accuracy=round(verdict_matched / verdict_total, 4) if verdict_total else 1.0,
        human_rejected_total=rej_total,
        human_rejected_caught=rej_caught,
        human_rejection_recall=round(rej_caught / rej_total, 4) if rej_total else 1.0,
        human_approved_total=app_total,
        false_rejections=false_rej,
        false_rejection_rate=round(false_rej / app_total, 4) if app_total else 0.0,
        oracle_replacement_rate=round(replaced_count / n_eval, 4) if evaluated_cids else 0.0,
    )
