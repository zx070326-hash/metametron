"""Layer 3: Thin Emergent RSI Loop Coordinator (`metron.loop`).

NOT a heavyweight 3rd entity — a minimal (<200 LOC) closed-loop runner that
connects the 3 concrete artifacts:
  1. `Generator` (supplies evolving frontier tasks)
  2. `Verifier`  (evolves V_t -> V_{t+1} from sparse HumanFeedback + physics residuals)
  3. `Actor`     (re-certifies on V shift + evolves A_t -> A_{t+1} via Verifier signal routing)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

from metron.actor.diff_audit import (
    AlignedGateDecision,
    HarnessDiffReport,
    check_aligned_regression_gate,
    diff_actor_harnesses,
)
from metron.actor.harness import (
    ActorHarnessSnapshot,
    ActorMutation,
    apply_actor_mutation,
    compile_feasible_projection_policy,
)
from metron.actor.recertify import RecertificationReport, recertify_harness_on_verifier_shift
from metron.actor.router import SignalRouteDecision, route_from_certificates
from metron.verifier.evolver import VerifierEvolutionResult, VerifierEvolver, diff_verifiers
from metron.verifier.human_eval import MimicHumanEvalReport, evaluate_mimic_human
from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import (
    CandidateRecord,
    HumanFeedback,
    VerifierCertificate,
    VerifierDiffReport,
    VerifierSnapshot,
)

ActorSolveFn = Callable[[ActorHarnessSnapshot, Sequence[str]], Mapping[str, CandidateRecord]]
ActorProposerFn = Callable[
    [ActorHarnessSnapshot, VerifierSnapshot, SignalRouteDecision, Sequence[VerifierCertificate]],
    ActorMutation | None,
]


@dataclass(frozen=True)
class RSIRoundRecord:
    round_index: int
    verifier_before: str
    verifier_after: str
    verifier_adopted: bool
    verifier_reason: str
    verifier_diff: VerifierDiffReport
    recertification: RecertificationReport | None
    signal_route: SignalRouteDecision
    actor_before: str
    actor_after: str
    actor_adopted: bool
    actor_gate: AlignedGateDecision | None
    harness_diff: HarnessDiffReport
    blind_mimic_human: MimicHumanEvalReport | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "verifier_before": self.verifier_before,
            "verifier_after": self.verifier_after,
            "verifier_adopted": self.verifier_adopted,
            "verifier_reason": self.verifier_reason,
            "verifier_diff": self.verifier_diff.to_dict(),
            "recertification": self.recertification.to_dict() if self.recertification else None,
            "signal_route": self.signal_route.to_dict(),
            "actor_before": self.actor_before,
            "actor_after": self.actor_after,
            "actor_adopted": self.actor_adopted,
            "actor_gate": self.actor_gate.to_dict() if self.actor_gate else None,
            "harness_diff": self.harness_diff.to_dict(),
            "blind_mimic_human": self.blind_mimic_human.to_dict() if self.blind_mimic_human else None,
        }


@dataclass(frozen=True)
class DualEvolutionRunSummary:
    initial_verifier: VerifierSnapshot
    final_verifier: VerifierSnapshot
    initial_harness: ActorHarnessSnapshot
    final_harness: ActorHarnessSnapshot
    total_verifier_diff: VerifierDiffReport
    total_harness_diff: HarnessDiffReport
    rounds: tuple[RSIRoundRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_verifier": self.initial_verifier.version_id,
            "final_verifier": self.final_verifier.version_id,
            "initial_harness": self.initial_harness.harness_id,
            "final_harness": self.final_harness.harness_id,
            "total_verifier_diff": self.total_verifier_diff.to_dict(),
            "total_harness_diff": self.total_harness_diff.to_dict(),
            "rounds": [r.to_dict() for r in self.rounds],
        }


def default_feasible_policy_proposer(
    harness: ActorHarnessSnapshot,
    verifier: VerifierSnapshot,
    route: SignalRouteDecision,
    certificates: Sequence[VerifierCertificate],
) -> ActorMutation | None:
    """Built-in deterministic proposer for T2 taste failures: compiles Verifier T2 into Exec-Policy."""
    if route.target_substrate != "exec_policy" or route.policy_subkind != "feasible_projection":
        return None
    dom = certificates[0].domain_id if certificates else "*"
    pid = f"feasible_proj_{dom}"
    prev = harness.exec_policy.get(pid)
    pol = compile_feasible_projection_policy(
        policy_id=pid,
        domain_id=dom,
        predicates=verifier.t2_predicates,
        verifier_digest=verifier.digest,
        version=(prev.version + 1) if prev else 1,
    )
    return ActorMutation(
        substrate="exec_policy",
        target_id=pid,
        summary=f"Compile {len(pol.compiled_predicate_ids)} Verifier T2 taste predicates into feasible projection.",
        payload={
            "domain_id": dom,
            "policy_kind": "feasible_projection",
            "source_code": pol.source_code,
            "compiled_predicate_ids": list(pol.compiled_predicate_ids),
            "compiled_predicates": list(pol.compiled_predicates),
        },
        evidence_certificate_ids=route.evidence_candidate_ids,
    )


class DualEvolutionLoop:
    """Emergent RSI coordinator chaining Signal 1 (Human -> Verifier) and Signal 2 (Verifier -> Actor)."""

    def __init__(
        self,
        *,
        verifier_evolver: VerifierEvolver | None = None,
        actor_proposer: ActorProposerFn | None = None,
        auto_recompile_on_shift: bool = True,
    ) -> None:
        self.verifier_evolver = verifier_evolver or VerifierEvolver()
        self.actor_proposer = actor_proposer or default_feasible_policy_proposer
        self.auto_recompile_on_shift = bool(auto_recompile_on_shift)

    def run_round(
        self,
        *,
        round_index: int,
        frontier_task_ids: Sequence[str],
        anchor_task_ids: Sequence[str],
        harness: ActorHarnessSnapshot,
        verifier: VerifierSnapshot,
        solve_fn: ActorSolveFn,
        new_human_feedback: Sequence[HumanFeedback] = (),
        prior_human_feedback: Sequence[HumanFeedback] = (),
        feedback_candidates: Mapping[str, CandidateRecord] = {},
        physics_residuals: Sequence[Mapping[str, Any]] = (),
        blind_human_feedback: Sequence[HumanFeedback] = (),
        blind_candidates: Mapping[str, CandidateRecord] = {},
    ) -> tuple[ActorHarnessSnapshot, VerifierSnapshot, RSIRoundRecord]:
        """Execute ONE closed dual-evolution round (V_t -> V_{t+1}, recertify, A_t -> A_{t+1})."""
        # 1. Signal 1: Human Feedback (+ physics residuals) -> Verifier Evolution
        v_res: VerifierEvolutionResult = self.verifier_evolver.evolve(
            verifier,
            new_feedback=new_human_feedback,
            prior_feedback=prior_human_feedback,
            candidates=feedback_candidates,
            physics_residuals=physics_residuals,
        )
        active_v = v_res.active_snapshot

        # 2. Non-Stationary Verifier Shift: Re-certify existing Actor Harness capital
        recert_rep: RecertificationReport | None = None
        working_harness = harness
        if v_res.adopted:
            working_harness, recert_rep = recertify_harness_on_verifier_shift(
                harness,
                old_verifier=verifier,
                new_verifier=active_v,
                reference_candidates=feedback_candidates,
                auto_recompile_feasible_policy=self.auto_recompile_on_shift,
            )

        # 3. Evaluate working Actor under active Verifier V_{t+1}
        hyb = HybridVerifier(active_v)
        base_frontier_cands = solve_fn(working_harness, frontier_task_ids)
        base_frontier_certs = {tid: hyb.evaluate(c) for tid, c in base_frontier_cands.items()}

        # 4. Signal 2: Verifier Certificate Routing -> Actor Harness Evolution
        route = route_from_certificates(list(base_frontier_certs.values()))
        mutation = (
            self.actor_proposer(
                working_harness, active_v, route, list(base_frontier_certs.values())
            )
            if route.target_substrate is not None
            else None
        )

        active_harness = working_harness
        actor_adopted = False
        gate_decision: AlignedGateDecision | None = None

        if mutation is not None:
            cand_harness = apply_actor_mutation(
                working_harness,
                mutation,
                verifier_version=active_v.version_id,
                verifier_digest=active_v.digest,
            )
            cand_frontier_cands = solve_fn(cand_harness, frontier_task_ids)
            cand_frontier_certs = {tid: hyb.evaluate(c) for tid, c in cand_frontier_cands.items()}

            base_anchor_certs: dict[str, VerifierCertificate] = {}
            cand_anchor_certs: dict[str, VerifierCertificate] = {}
            if anchor_task_ids:
                for tid, c in solve_fn(working_harness, anchor_task_ids).items():
                    base_anchor_certs[tid] = hyb.evaluate(c)
                for tid, c in solve_fn(cand_harness, anchor_task_ids).items():
                    cand_anchor_certs[tid] = hyb.evaluate(c)

            gate_decision = check_aligned_regression_gate(
                base_frontier=base_frontier_certs,
                cand_frontier=cand_frontier_certs,
                base_anchors=base_anchor_certs,
                cand_anchors=cand_anchor_certs,
            )
            if gate_decision.adopted:
                active_harness = cand_harness
                actor_adopted = True

        blind_eval = (
            evaluate_mimic_human(active_v, blind_human_feedback, blind_candidates)
            if blind_human_feedback and blind_candidates
            else None
        )

        record = RSIRoundRecord(
            round_index=round_index,
            verifier_before=verifier.version_id,
            verifier_after=active_v.version_id,
            verifier_adopted=v_res.adopted,
            verifier_reason=v_res.reason,
            verifier_diff=v_res.diff_report,
            recertification=recert_rep,
            signal_route=route,
            actor_before=harness.harness_id,
            actor_after=active_harness.harness_id,
            actor_adopted=actor_adopted,
            actor_gate=gate_decision,
            harness_diff=diff_actor_harnesses(harness, active_harness),
            blind_mimic_human=blind_eval,
        )
        return active_harness, active_v, record
