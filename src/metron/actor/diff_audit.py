"""White-Box Harness Diff Auditor & Aligned Regression Gate (FGT == 0 under V_t).

Answers the paper's Observable #1 with surgical precision:
  - What exact structural changes happened to Actor/Harness before vs after data?
  - Did the proposed Actor mutation strictly improve on frontier tasks while
    preserving zero forgetting (`FGT == 0`) on anchor tasks under the SAME V_t?
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from metron.actor.harness import ActorHarnessSnapshot
from metron.verifier.schema import VerifierCertificate


@dataclass(frozen=True)
class HarnessDiffReport:
    before_harness_id: str
    after_harness_id: str
    before_digest: str
    after_digest: str
    before_verifier_version: str
    after_verifier_version: str
    added_tools: tuple[str, ...]
    upgraded_tools: tuple[str, ...]
    stale_or_retired_tools: tuple[str, ...]
    added_policies: tuple[str, ...]
    upgraded_policies: tuple[str, ...]
    stale_or_retired_policies: tuple[str, ...]
    compiled_taste_predicates_added: tuple[str, ...]
    added_thin_mem_ids: tuple[str, ...]
    stale_thin_mem_ids: tuple[str, ...]
    thin_mem_char_delta: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def diff_actor_harnesses(
    before: ActorHarnessSnapshot,
    after: ActorHarnessSnapshot,
) -> HarnessDiffReport:
    """Produce a white-box structural diff between pre-data H_0 and post-data H_T."""
    added_tools = tuple(sorted(k for k in after.exec_tools if k not in before.exec_tools))
    upgraded_tools = tuple(
        sorted(
            k
            for k in after.exec_tools
            if k in before.exec_tools
            and after.exec_tools[k].code_digest != before.exec_tools[k].code_digest
        )
    )
    stale_tools = tuple(
        sorted(k for k, t in after.exec_tools.items() if t.status != "ACTIVE")
    )

    added_pol = tuple(sorted(k for k in after.exec_policy if k not in before.exec_policy))
    upgraded_pol = tuple(
        sorted(
            k
            for k in after.exec_policy
            if k in before.exec_policy
            and after.exec_policy[k].code_digest != before.exec_policy[k].code_digest
        )
    )
    stale_pol = tuple(
        sorted(k for k, p in after.exec_policy.items() if p.status != "ACTIVE")
    )

    before_preds = {
        pid
        for p in before.exec_policy.values()
        if p.status == "ACTIVE"
        for pid in p.compiled_predicate_ids
    }
    after_preds = {
        pid
        for p in after.exec_policy.values()
        if p.status == "ACTIVE"
        for pid in p.compiled_predicate_ids
    }

    before_mem_ids = {e.entry_id for e in before.thin_mem}
    added_mem = tuple(sorted(e.entry_id for e in after.thin_mem if e.entry_id not in before_mem_ids))
    stale_mem = tuple(sorted(e.entry_id for e in after.thin_mem if e.status != "ACTIVE"))

    return HarnessDiffReport(
        before_harness_id=before.harness_id,
        after_harness_id=after.harness_id,
        before_digest=before.digest,
        after_digest=after.digest,
        before_verifier_version=before.aligned_verifier_version,
        after_verifier_version=after.aligned_verifier_version,
        added_tools=added_tools,
        upgraded_tools=upgraded_tools,
        stale_or_retired_tools=stale_tools,
        added_policies=added_pol,
        upgraded_policies=upgraded_pol,
        stale_or_retired_policies=stale_pol,
        compiled_taste_predicates_added=tuple(sorted(after_preds - before_preds)),
        added_thin_mem_ids=added_mem,
        stale_thin_mem_ids=stale_mem,
        thin_mem_char_delta=after.active_thin_mem_chars - before.active_thin_mem_chars,
    )


@dataclass(frozen=True)
class AlignedGateDecision:
    adopted: bool
    reason: str
    frontier_pass_before: float
    frontier_pass_after: float
    frontier_score_before: float
    frontier_score_after: float
    anchor_pass_forgetting: float
    anchor_score_forgetting: float
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_aligned_regression_gate(
    *,
    base_frontier: Mapping[str, VerifierCertificate],
    cand_frontier: Mapping[str, VerifierCertificate],
    base_anchors: Mapping[str, VerifierCertificate] = {},
    cand_anchors: Mapping[str, VerifierCertificate] = {},
    max_pass_forgetting: float = 0.0,
    max_score_forgetting: float = 0.02,
) -> AlignedGateDecision:
    """Decide Actor adoption under the SAME Verifier V_t with hard zero-forgetting gate."""
    violations: list[str] = []

    # Ensure all certificates came from the exact same Verifier digest!
    digests = {
        c.verifier_digest
        for group in (base_frontier, cand_frontier, base_anchors, cand_anchors)
        for c in group.values()
    }
    if len(digests) > 1:
        violations.append(
            f"verifier_digest_mismatch_across_gate: {sorted(digests)} (must evaluate under same V_t)"
        )

    f_keys = sorted(set(base_frontier.keys()) & set(cand_frontier.keys()))
    if not f_keys:
        return AlignedGateDecision(
            adopted=False,
            reason="no_overlapping_frontier_tasks",
            frontier_pass_before=0.0,
            frontier_pass_after=0.0,
            frontier_score_before=0.0,
            frontier_score_after=0.0,
            anchor_pass_forgetting=0.0,
            anchor_score_forgetting=0.0,
            violations=tuple(violations),
        )

    fp_b = sum(1.0 for k in f_keys if base_frontier[k].passed) / len(f_keys)
    fp_a = sum(1.0 for k in f_keys if cand_frontier[k].passed) / len(f_keys)
    fs_b = sum(base_frontier[k].composite_score for k in f_keys) / len(f_keys)
    fs_a = sum(cand_frontier[k].composite_score for k in f_keys) / len(f_keys)

    a_keys = sorted(set(base_anchors.keys()) & set(cand_anchors.keys()))
    pass_fgt = 0.0
    score_fgt = 0.0
    if a_keys:
        dropped_pass = sum(
            1.0 for k in a_keys if base_anchors[k].passed and not cand_anchors[k].passed
        )
        pass_fgt = dropped_pass / len(a_keys)
        if pass_fgt > max_pass_forgetting + 1e-9:
            violations.append(
                f"anchor_pass_forgetting={pass_fgt:.3f} > limit {max_pass_forgetting:.3f}"
            )
        score_drops = [
            max(0.0, base_anchors[k].composite_score - cand_anchors[k].composite_score)
            for k in a_keys
            if base_anchors[k].passed and cand_anchors[k].passed
        ]
        if score_drops:
            score_fgt = max(score_drops)
            if score_fgt > max_score_forgetting + 1e-9:
                violations.append(
                    f"anchor_score_forgetting={score_fgt:.4f} > limit {max_score_forgetting:.4f}"
                )

    improved = (fp_a > fp_b + 1e-9) or (fp_a >= fp_b - 1e-9 and fs_a > fs_b + 1e-6)
    if violations:
        adopted = False
        reason = "; ".join(violations)
    elif not improved:
        adopted = False
        reason = (
            f"no_frontier_improvement (pass {fp_b:.3f}->{fp_a:.3f}, "
            f"score {fs_b:.3f}->{fs_a:.3f})"
        )
    else:
        adopted = True
        reason = (
            f"adopted_under_aligned_verifier (pass {fp_b:.3f}->{fp_a:.3f}, "
            f"score {fs_b:.3f}->{fs_a:.3f}, fgt={pass_fgt:.3f})"
        )

    return AlignedGateDecision(
        adopted=adopted,
        reason=reason,
        frontier_pass_before=round(fp_b, 4),
        frontier_pass_after=round(fp_a, 4),
        frontier_score_before=round(fs_b, 4),
        frontier_score_after=round(fs_a, 4),
        anchor_pass_forgetting=round(pass_fgt, 4),
        anchor_score_forgetting=round(score_fgt, 4),
        violations=tuple(violations),
    )
