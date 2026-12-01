"""Layer 3: Thin Emergent RSI Loop Coordinator (`metron.loop`, <= 250 lines).

NOT a heavyweight 3rd entity — a lean closed-loop scheduler connecting the 3 artifacts:
  1. `Generator` (supplies frontier tasks & receives `FrontierBlindspotSignal`)
  2. `Verifier`  (evolves V_t -> V_{t+1} from sparse HumanFeedback + physics residuals)
  3. `Actor`     (re-certifies on V shift + evolves A_t -> A_{t+1} via T1/T2/T3 routing)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

from metron.actor.diff_audit import (
    AlignedGateDecision, HarnessDiffReport, check_aligned_regression_gate, diff_actor_harnesses,
)
from metron.actor.evolver import SignalRoutedActorProposer
from metron.actor.harness import ActorHarnessSnapshot, ActorMutation, apply_actor_mutation
from metron.actor.recertify import RecertificationReport, recertify_harness_on_verifier_shift
from metron.actor.router import SignalRouteDecision, route_from_certificates
from metron.verifier.evolver import VerifierEvolutionResult, VerifierEvolver, diff_verifiers
from metron.verifier.human_eval import MimicHumanEvalReport, evaluate_mimic_human
from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import (
    CandidateRecord, HumanFeedback, VerifierCertificate, VerifierDiffReport, VerifierSnapshot,
)

ActorSolveFn = Callable[[ActorHarnessSnapshot, Sequence[str]], Mapping[str, CandidateRecord]]
ActorProposerFn = Callable[
    [ActorHarnessSnapshot, VerifierSnapshot, SignalRouteDecision, Sequence[VerifierCertificate]],
    ActorMutation | None,
]


def _opt_dict(obj: Any) -> dict[str, Any] | None:
    return obj.to_dict() if obj is not None else None


@dataclass(frozen=True)
class FrontierBlindspotSignal:
    """Layer 3 emergent feedback emitted back to Layer 1 Generator for next-round tasks."""

    round_index: int
    solved_task_ids: tuple[str, ...]
    unsolved_task_ids: tuple[str, ...]
    dominant_verdict: str
    recommended_generator_axes: tuple[str, ...]
    max_observed_discrepancy_rel: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    blindspot_signal: FrontierBlindspotSignal | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index, "verifier_before": self.verifier_before,
            "verifier_after": self.verifier_after, "verifier_adopted": self.verifier_adopted,
            "verifier_reason": self.verifier_reason, "verifier_diff": self.verifier_diff.to_dict(),
            "recertification": _opt_dict(self.recertification), "signal_route": self.signal_route.to_dict(),
            "actor_before": self.actor_before, "actor_after": self.actor_after,
            "actor_adopted": self.actor_adopted, "actor_gate": _opt_dict(self.actor_gate),
            "harness_diff": self.harness_diff.to_dict(), "blind_mimic_human": _opt_dict(self.blind_mimic_human),
            "blindspot_signal": _opt_dict(self.blindspot_signal),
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
            "initial_verifier": self.initial_verifier.version_id, "final_verifier": self.final_verifier.version_id,
            "initial_harness": self.initial_harness.harness_id, "final_harness": self.final_harness.harness_id,
            "total_verifier_diff": self.total_verifier_diff.to_dict(),
            "total_harness_diff": self.total_harness_diff.to_dict(),
            "rounds": [r.to_dict() for r in self.rounds],
        }


def default_feasible_policy_proposer(
    harness: ActorHarnessSnapshot, verifier: VerifierSnapshot,
    route: SignalRouteDecision, certificates: Sequence[VerifierCertificate],
) -> ActorMutation | None:
    """Built-in deterministic proposer for T2 taste failures."""
    if route.target_substrate != "exec_policy" or route.policy_subkind != "feasible_projection":
        return None
    return SignalRoutedActorProposer().propose(harness, verifier, route, certificates)


def _has_uncompiled_t3(h: ActorHarnessSnapshot, v: VerifierSnapshot, certs: Mapping[str, VerifierCertificate]) -> bool:
    for d in {c.domain_id for c in certs.values()}:
        if v.t3_preference.weights_for_domain(d)[0] and not any(
            p.policy_kind == "search_strategy" and p.domain_id in ("*", d) and p.aligned_verifier_digest == v.digest
            for p in h.active_policies()
        ):
            return True
    return False


def _build_blindspot_signal(round_index: int, certs: Mapping[str, VerifierCertificate]) -> FrontierBlindspotSignal:
    solved = tuple(sorted(tid for tid, c in certs.items() if c.passed))
    unsolved = tuple(sorted(tid for tid, c in certs.items() if not c.passed))
    max_disc = max((c.t1_conformal_upper_bound for c in certs.values()), default=0.0)
    if not unsolved:
        axes: tuple[str, ...] = ("envelope_extrapolation", "adversarial_counter_spec")
    else:
        found = []
        if any(c.verdict in ("REJECTED_T1_PHYSICS", "ESCALATE_TO_ORACLE") for c in certs.values()):
            found.append("physics_fidelity_trap")
        if any(c.verdict == "REJECTED_T2_TASTE" for c in certs.values()):
            found.append("human_taste_constraint")
        axes = tuple(found) if found else ("adversarial_counter_spec",)
    dom_v = next((c.verdict for c in certs.values() if not c.passed), "ADMITTED")
    return FrontierBlindspotSignal(round_index, solved, unsolved, dom_v, axes, round(max_disc, 4))


class DualEvolutionLoop:
    """Emergent RSI coordinator chaining Signal 1 (Human -> Verifier) and Signal 2 (Verifier -> Actor)."""

    def __init__(
        self, *, verifier_evolver: VerifierEvolver | None = None,
        actor_proposer: ActorProposerFn | None = None, auto_recompile_on_shift: bool = True,
        enable_recertification: bool = True, max_actor_steps_per_round: int = 1,
    ) -> None:
        self.verifier_evolver = verifier_evolver or VerifierEvolver()
        self.actor_proposer = actor_proposer or SignalRoutedActorProposer()
        self.auto_recompile_on_shift = bool(auto_recompile_on_shift)
        self.enable_recertification = bool(enable_recertification)
        self.max_actor_steps_per_round = max(1, int(max_actor_steps_per_round))

    def run_round(
        self, *, round_index: int, frontier_task_ids: Sequence[str], anchor_task_ids: Sequence[str],
        harness: ActorHarnessSnapshot, verifier: VerifierSnapshot, solve_fn: ActorSolveFn,
        new_human_feedback: Sequence[HumanFeedback] = (), prior_human_feedback: Sequence[HumanFeedback] = (),
        feedback_candidates: Mapping[str, CandidateRecord] = {}, physics_residuals: Sequence[Mapping[str, Any]] = (),
        blind_human_feedback: Sequence[HumanFeedback] = (), blind_candidates: Mapping[str, CandidateRecord] = {},
    ) -> tuple[ActorHarnessSnapshot, VerifierSnapshot, RSIRoundRecord]:
        """Execute ONE closed dual-evolution round (V_t -> V_{t+1}, recertify, A_t -> A_{t+1})."""
        v_res: VerifierEvolutionResult = self.verifier_evolver.evolve(
            verifier, new_feedback=new_human_feedback, prior_feedback=prior_human_feedback,
            candidates=feedback_candidates, physics_residuals=physics_residuals,
        )
        active_v, active_h, recert_rep = v_res.active_snapshot, harness, None
        if v_res.adopted and self.enable_recertification:
            active_h, recert_rep = recertify_harness_on_verifier_shift(
                harness, old_verifier=verifier, new_verifier=active_v,
                reference_candidates=feedback_candidates,
                auto_recompile_feasible_policy=self.auto_recompile_on_shift,
                auto_recompile_t1_tools=self.auto_recompile_on_shift,
            )

        hyb = HybridVerifier(active_v)
        actor_adopted, last_gate, last_route = False, None, route_from_certificates([])
        final_certs: dict[str, VerifierCertificate] = {}
        override_certs: list[VerifierCertificate] | None = None
        for _ in range(self.max_actor_steps_per_round):
            base_certs = {tid: hyb.evaluate(c) for tid, c in solve_fn(active_h, frontier_task_ids).items()}
            final_certs = base_certs
            route_input = override_certs if override_certs is not None else list(base_certs.values())
            override_certs = None
            last_route = route_from_certificates(route_input, has_uncompiled_t3_weights=_has_uncompiled_t3(active_h, active_v, base_certs))
            if last_route.target_substrate is None:
                break
            mutation = self.actor_proposer(active_h, active_v, last_route, route_input)
            if mutation is None:
                break
            cand_h = apply_actor_mutation(
                active_h, mutation, verifier_version=active_v.version_id, verifier_digest=active_v.digest
            )
            cand_certs = {tid: hyb.evaluate(c) for tid, c in solve_fn(cand_h, frontier_task_ids).items()}
            base_anc = {tid: hyb.evaluate(c) for tid, c in solve_fn(active_h, anchor_task_ids).items()} if anchor_task_ids else {}
            cand_anc = {tid: hyb.evaluate(c) for tid, c in solve_fn(cand_h, anchor_task_ids).items()} if anchor_task_ids else {}
            last_gate = check_aligned_regression_gate(
                base_frontier=base_certs, cand_frontier=cand_certs, base_anchors=base_anc, cand_anchors=cand_anc
            )
            if last_gate.adopted:
                active_h, actor_adopted, final_certs = cand_h, True, cand_certs
                continue
            # If a T2 policy uncovered hidden T1 mirages, route those T1 certs on the next step
            uncovered_t1 = [c for c in cand_certs.values() if c.verdict in ("REJECTED_T1_PHYSICS", "ESCALATE_TO_ORACLE")]
            if uncovered_t1 and last_route.target_substrate != "exec_tools":
                override_certs = uncovered_t1
                continue
            break

        blind_eval = (
            evaluate_mimic_human(active_v, blind_human_feedback, blind_candidates)
            if blind_human_feedback and blind_candidates else None
        )
        rec = RSIRoundRecord(
            round_index, verifier.version_id, active_v.version_id, v_res.adopted, v_res.reason,
            v_res.diff_report, recert_rep, last_route, harness.harness_id, active_h.harness_id,
            actor_adopted, last_gate, diff_actor_harnesses(harness, active_h), blind_eval,
            _build_blindspot_signal(round_index, final_certs),
        )
        return active_h, active_v, rec

    def run(
        self, *, rounds_spec: Sequence[Mapping[str, Any]], initial_harness: ActorHarnessSnapshot,
        initial_verifier: VerifierSnapshot, solve_fn: ActorSolveFn,
        blind_human_feedback: Sequence[HumanFeedback] = (), blind_candidates: Mapping[str, CandidateRecord] = {},
    ) -> DualEvolutionRunSummary:
        """Execute a full multi-round emergent RSI closed loop and return `DualEvolutionRunSummary`."""
        cur_h, cur_v, accum_fb, records = initial_harness, initial_verifier, [], []
        for idx, spec in enumerate(rounds_spec, start=1):
            new_fb = list(spec.get("new_human_feedback") or ())
            cur_h, cur_v, rec = self.run_round(
                round_index=int(spec.get("round_index", idx)),
                frontier_task_ids=list(spec.get("frontier_task_ids") or ()),
                anchor_task_ids=list(spec.get("anchor_task_ids") or ()),
                harness=cur_h, verifier=cur_v, solve_fn=solve_fn,
                new_human_feedback=new_fb, prior_human_feedback=tuple(accum_fb),
                feedback_candidates=spec.get("feedback_candidates") or {},
                physics_residuals=spec.get("physics_residuals") or (),
                blind_human_feedback=blind_human_feedback, blind_candidates=blind_candidates,
            )
            if rec.verifier_adopted:
                accum_fb.extend(fb for fb in new_fb if not fb.is_held_out_eval)
            records.append(rec)
        return DualEvolutionRunSummary(
            initial_verifier, cur_v, initial_harness, cur_h,
            diff_verifiers(initial_verifier, cur_v), diff_actor_harnesses(initial_harness, cur_h),
            tuple(records),
        )
