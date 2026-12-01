"""Blind Mimic-Human Evaluation for Verifier Evolution (V_0 -> V_t).

Measures strictly on held-out human scientist judgments (`is_held_out_eval=True`
or explicitly passed blind test sets):
  - `pairwise_agreement`: agreement rate on held-out human pairwise rankings
  - `pairwise_brier_score`: probabilistic calibration error on Bradley-Terry win probs
  - `verdict_accuracy` & `cohen_kappa`: binary approve/reject agreement & chance-adjusted kappa
  - `human_rejection_recall`: fraction of human-rejected "false optima" caught by Verifier
  - `false_rejection_rate`: fraction of human-approved designs erroneously rejected
  - `oracle_replacement_rate`: fraction of candidates safely judged inside T1 envelope
  - `false_replacement_rate`: safety audit — fraction of `oracle_replaced=True` candidates
    that actually failed exact physics (0.0 = zero mirage leakage!)
  - `escalation_precision`: fraction of `ESCALATE_TO_ORACLE` flags that truly failed exact physics
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import CandidateRecord, HumanFeedback, VerifierCertificate, VerifierSnapshot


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
    cohen_kappa: float = 0.0
    pairwise_brier_score: float = 0.0
    false_replacement_rate: float = 0.0
    escalation_precision: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_cohen_kappa(tp: int, tn: int, fp: int, fn: int) -> float:
    n = tp + tn + fp + fn
    if n == 0:
        return 0.0
    po = (tp + tn) / float(n)
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / float(n * n)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def evaluate_mimic_human(
    snapshot: VerifierSnapshot | Any,
    held_out_feedback: Sequence[HumanFeedback],
    candidates: Mapping[str, CandidateRecord],
    *,
    exact_physics_ok: Mapping[str, bool] | None = None,
) -> MimicHumanEvalReport:
    """Evaluate how faithfully `snapshot` (or compatible verifier object) mimics a scientist."""
    if isinstance(snapshot, VerifierSnapshot):
        verifier: Any = HybridVerifier(snapshot)
        v_ver = snapshot.version_id
        v_dig = snapshot.digest
    elif isinstance(snapshot, HybridVerifier):
        verifier = snapshot
        v_ver = snapshot.snapshot.version_id
        v_dig = snapshot.snapshot.digest
    else:
        # Duck-typed verifier (e.g., PromptJudgeVerifier) exposing `.evaluate(cand)`
        verifier = snapshot
        v_ver = str(getattr(snapshot, "version_id", type(snapshot).__name__))
        v_dig = str(getattr(snapshot, "digest", "ver:custom"))

    pair_total = 0
    pair_matched = 0
    brier_sum = 0.0
    verdict_total = 0
    verdict_matched = 0
    rej_total = 0
    rej_caught = 0
    app_total = 0
    false_rej = 0
    tp = tn = fp = fn = 0

    evaluated_certs: dict[str, VerifierCertificate] = {}
    replaced_cids: list[str] = []
    escalated_cids: list[str] = []

    def _eval_once(cid: str) -> VerifierCertificate:
        if cid in evaluated_certs:
            return evaluated_certs[cid]
        cert = verifier.evaluate(candidates[cid])
        evaluated_certs[cid] = cert
        if cert.t1_oracle_replaced:
            replaced_cids.append(cid)
        if cert.verdict == "ESCALATE_TO_ORACLE":
            escalated_cids.append(cid)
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
            if hasattr(verifier, "pairwise_win_probability"):
                p_a = float(verifier.pairwise_win_probability(candidates[ca], candidates[cb]))
            else:
                p_a = 1.0 if pred == ca else 0.0
            y_a = 1.0 if fb.preferred_candidate_id == ca else 0.0
            brier_sum += (p_a - y_a) ** 2
        elif fb.kind in ("verdict", "critique") and fb.human_approved is not None and fb.candidate_ids:
            cid = fb.candidate_ids[0]
            if cid not in candidates:
                continue
            verdict_total += 1
            cert = _eval_once(cid)
            human_ok = bool(fb.human_approved)
            pred_ok = bool(cert.passed)
            if pred_ok == human_ok:
                verdict_matched += 1
            if human_ok and pred_ok:
                tp += 1
            elif (not human_ok) and (not pred_ok):
                tn += 1
            elif (not human_ok) and pred_ok:
                fp += 1
            else:
                fn += 1

            if not human_ok:
                rej_total += 1
                if not pred_ok:
                    rej_caught += 1
            else:
                app_total += 1
                if not pred_ok:
                    false_rej += 1

    # Safety audit for T1 safe oracle replacement & escalation precision
    false_repl_rate = 0.0
    esc_prec = 0.0
    if exact_physics_ok is not None:
        audited_repl = [cid for cid in replaced_cids if cid in exact_physics_ok]
        if audited_repl:
            bad_repl = sum(1 for cid in audited_repl if not exact_physics_ok[cid])
            false_repl_rate = bad_repl / float(len(audited_repl))
        audited_esc = [cid for cid in escalated_cids if cid in exact_physics_ok]
        if audited_esc:
            true_esc = sum(1 for cid in audited_esc if not exact_physics_ok[cid])
            esc_prec = true_esc / float(len(audited_esc))

    n_eval = max(len(evaluated_certs), 1)
    return MimicHumanEvalReport(
        verifier_version=v_ver,
        verifier_digest=v_dig,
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
        oracle_replacement_rate=round(len(replaced_cids) / n_eval, 4) if evaluated_certs else 0.0,
        cohen_kappa=round(_compute_cohen_kappa(tp, tn, fp, fn), 4),
        pairwise_brier_score=round(brier_sum / pair_total, 4) if pair_total else 0.0,
        false_replacement_rate=round(false_repl_rate, 4),
        escalation_precision=round(esc_prec, 4),
    )


def evaluate_verifier_progression(
    snapshots: Sequence[VerifierSnapshot | Any],
    held_out_feedback: Sequence[HumanFeedback],
    candidates: Mapping[str, CandidateRecord],
    *,
    exact_physics_ok: Mapping[str, bool] | None = None,
) -> list[MimicHumanEvalReport]:
    """Evaluate a chronological sequence V_0 -> V_1 -> ... -> V_T on identical blind data."""
    return [
        evaluate_mimic_human(
            snap,
            held_out_feedback,
            candidates,
            exact_physics_ok=exact_physics_ok,
        )
        for snap in snapshots
    ]
