"""Signal 2 Router: Factorized VerifierCertificate (T1/T2/T3) -> Actor Substrate.

Zero keyword guessing or brittle prose heuristics: routes strictly from the
typed failure tiers emitted by `HybridVerifier` (V_t):
  - T1 Physics / Envelope / Escalate -> `exec_tools` (forge/upgrade calibrated physics operator)
  - T2 Taste Predicate failure       -> `exec_policy` (`feasible_projection`: compile into search bounds)
  - T3 Preference / Search shortfall -> `exec_policy` (`search_strategy`)
  - Admitted yet T3-suboptimal/stale -> `exec_policy` (`search_strategy`) when `target_t3_score`
                                        or `has_uncompiled_t3_weights` signals headroom
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from metron.actor.harness import SubstrateKind
from metron.verifier.schema import VerifierCertificate


@dataclass(frozen=True)
class SignalRouteDecision:
    target_substrate: SubstrateKind | None
    policy_subkind: str  # feasible_projection | search_strategy | none
    dominant_verdict: str
    reason: str
    evidence_candidate_ids: tuple[str, ...]
    failed_predicate_ids: tuple[str, ...]
    physics_fault_codes: tuple[str, ...]
    counts_by_verdict: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def route_from_certificates(
    certificates: Sequence[VerifierCertificate],
    *,
    target_t3_score: float | None = None,
    has_uncompiled_t3_weights: bool = False,
) -> SignalRouteDecision:
    """Deterministically route observed `VerifierCertificate` batch to ONE Actor substrate."""
    verdict_counts = Counter(c.verdict for c in certificates)
    failed = [c for c in certificates if not c.passed]

    if not failed:
        # Check whether admitted designs still lag T3 preference weights or target trade-off
        if certificates and (
            has_uncompiled_t3_weights
            or (
                target_t3_score is not None
                and min(c.t3_preference_score for c in certificates) < float(target_t3_score)
            )
        ):
            return SignalRouteDecision(
                target_substrate="exec_policy",
                policy_subkind="search_strategy",
                dominant_verdict="ADMITTED_T3_HEADROOM",
                reason=(
                    "All candidates passed T1/T2, but Verifier T3 preference weights indicate "
                    "search-ranking headroom; compile T3 search_strategy in Exec-Policy."
                ),
                evidence_candidate_ids=tuple(c.candidate_id for c in certificates),
                failed_predicate_ids=(),
                physics_fault_codes=(),
                counts_by_verdict=dict(verdict_counts),
            )
        return SignalRouteDecision(
            target_substrate=None,
            policy_subkind="none",
            dominant_verdict="ADMITTED",
            reason="All evaluated candidates admitted under current Verifier V_t.",
            evidence_candidate_ids=(),
            failed_predicate_ids=(),
            physics_fault_codes=(),
            counts_by_verdict=dict(verdict_counts),
        )

    t1_fails = [c for c in failed if c.verdict in ("REJECTED_T1_PHYSICS", "ESCALATE_TO_ORACLE")]
    t2_fails = [c for c in failed if c.verdict == "REJECTED_T2_TASTE"]
    t3_fails = [c for c in failed if c.verdict == "REJECTED_T3_PREF"]

    # Priority 1: Hard physics / multi-fidelity / envelope gaps MUST be repaired in Exec-Tools
    if t1_fails:
        fault_codes = tuple(
            sorted(
                {
                    str(f.get("code", "PHYSICS_FAULT"))
                    for c in t1_fails
                    for f in c.t1_physics_faults
                }
            )
        )
        return SignalRouteDecision(
            target_substrate="exec_tools",
            policy_subkind="none",
            dominant_verdict=t1_fails[0].verdict,
            reason=(
                f"{len(t1_fails)}/{len(failed)} failures hit Tier-1 physics/envelope/discrepancy "
                f"({', '.join(fault_codes) or 'ESCALATE_TO_ORACLE'}); route to Exec-Tools."
            ),
            evidence_candidate_ids=tuple(c.candidate_id for c in t1_fails),
            failed_predicate_ids=(),
            physics_fault_codes=fault_codes,
            counts_by_verdict=dict(verdict_counts),
        )

    # Priority 2: Tier-2 distilled human taste predicate violations -> compile directly into Exec-Policy feasible space
    if t2_fails:
        pred_ids = tuple(
            sorted(
                {
                    str(p.get("predicate_id", ""))
                    for c in t2_fails
                    for p in c.t2_failed_predicates
                    if p.get("predicate_id")
                }
            )
        )
        return SignalRouteDecision(
            target_substrate="exec_policy",
            policy_subkind="feasible_projection",
            dominant_verdict="REJECTED_T2_TASTE",
            reason=(
                f"{len(t2_fails)}/{len(failed)} failures violated compiled human-taste predicates "
                f"({', '.join(pred_ids)}); compile feasible-space projection in Exec-Policy."
            ),
            evidence_candidate_ids=tuple(c.candidate_id for c in t2_fails),
            failed_predicate_ids=pred_ids,
            physics_fault_codes=(),
            counts_by_verdict=dict(verdict_counts),
        )

    # Priority 3: Tier-3 preference/trade-off shortfall -> refine search strategy in Exec-Policy
    return SignalRouteDecision(
        target_substrate="exec_policy",
        policy_subkind="search_strategy",
        dominant_verdict="REJECTED_T3_PREF",
        reason=(
            f"{len(t3_fails)}/{len(failed)} failures passed T1/T2 but fell short of T3 "
            "human preference trade-off; route to Exec-Policy search strategy."
        ),
        evidence_candidate_ids=tuple(c.candidate_id for c in t3_fails),
        failed_predicate_ids=(),
        physics_fault_codes=(),
        counts_by_verdict=dict(verdict_counts),
    )
