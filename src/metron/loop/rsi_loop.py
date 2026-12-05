"""Unified 4-Layer Emergent Harbor + Archive RSI Coordinator (`metron.loop.rsi_loop`, <= 250 lines)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from metron.actor.inner_harness import InnerSolveResult, init_base_inner_harness, load_inner_harness_instance, route_inner_harness
from metron.actor.router import SignalRouteDecision, route_from_certificates
from metron.core.harbor import HarborTaskSpec, harbor_report_to_candidate_record
from metron.evolution.outer_evolver import MetaEpisodeRecord, OuterEvolutionProposalResult, OuterHarnessEvolver
from metron.evolution.outer_harness import ArchiveRecertificationReport, OuterHarnessOptimizer, OuterProposalResult, reproject_and_recertify
from metron.evolution.outer_templates import init_outer_harness_v0, load_router_policy_module
from metron.kernel.archive import LineageRecord, MetronArchive, RatchetDecision, TraceView, check_inner_ratchet
from metron.verifier.evolver import VerifierEvolver, diff_verifiers
from metron.verifier.human_eval import MimicHumanEvalReport, evaluate_mimic_human
from metron.verifier.hybrid import EvolvingVerifier
from metron.verifier.schema import CandidateRecord, HumanFeedback, VerifierCertificate, VerifierDiffReport, VerifierSnapshot


def _opt_dict(obj: Any) -> dict[str, Any] | None:
    return obj.to_dict() if obj is not None and hasattr(obj, "to_dict") else None


@dataclass(frozen=True)
class FrontierBlindspotSignal:
    """Emergent feedback emitted back to the TaskOracle Generator for next-round tasks."""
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
    """Complete white-box record of one 4-layer Harbor + Archive RSI round."""
    round_index: int
    verifier_before: str
    verifier_after: str
    verifier_adopted: bool
    verifier_reason: str
    verifier_diff: VerifierDiffReport
    recertification: ArchiveRecertificationReport | None
    signal_route: SignalRouteDecision
    routed_branches: dict[str, str]
    inner_proposal: OuterProposalResult | None
    inner_ratchet: RatchetDecision | None
    active_inner_branch: str
    outer_proposal: OuterEvolutionProposalResult | None
    outer_ratchet: RatchetDecision | None
    active_outer_id: str
    blind_mimic_human: MimicHumanEvalReport | None
    blindspot_signal: FrontierBlindspotSignal

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index, "verifier_before": self.verifier_before, "verifier_after": self.verifier_after,
            "verifier_adopted": self.verifier_adopted, "verifier_reason": self.verifier_reason,
            "verifier_diff": self.verifier_diff.to_dict(), "recertification": _opt_dict(self.recertification),
            "signal_route": self.signal_route.to_dict(), "routed_branches": dict(self.routed_branches),
            "inner_proposal": _opt_dict(self.inner_proposal), "inner_ratchet": _opt_dict(self.inner_ratchet),
            "active_inner_branch": self.active_inner_branch, "outer_proposal": _opt_dict(self.outer_proposal),
            "outer_ratchet": _opt_dict(self.outer_ratchet), "active_outer_id": self.active_outer_id,
            "blind_mimic_human": _opt_dict(self.blind_mimic_human), "blindspot_signal": self.blindspot_signal.to_dict(),
        }


@dataclass(frozen=True)
class DualEvolutionRunSummary:
    initial_verifier: VerifierSnapshot
    final_verifier: VerifierSnapshot
    final_inner_branch: str
    final_outer_id: str
    total_verifier_diff: VerifierDiffReport
    rounds: tuple[RSIRoundRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_verifier": self.initial_verifier.version_id, "final_verifier": self.final_verifier.version_id,
            "final_inner_branch": self.final_inner_branch, "final_outer_id": self.final_outer_id,
            "total_verifier_diff": self.total_verifier_diff.to_dict(), "rounds": [r.to_dict() for r in self.rounds],
        }


def _cert_metrics(res: InnerSolveResult, cert: VerifierCertificate) -> dict[str, Any]:
    return {
        "passed": cert.passed, "composite_score": cert.composite_score,
        "primary_score": res.best_primary_score if res.best_primary_score is not None else cert.composite_score,
        "min_margin": res.best_min_margin, "oob_count": res.oob_count, "verifier_digest": cert.verifier_digest,
    }


def _build_blindspot(round_index: int, certs: Mapping[str, VerifierCertificate]) -> FrontierBlindspotSignal:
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
    return FrontierBlindspotSignal(round_index, solved, unsolved, next((c.verdict for c in certs.values() if not c.passed), "ADMITTED"), axes, round(max_disc, 4))


class DualEvolutionLoop:
    """Unified 4-layer Harbor + Archive RSI coordinator (Signal 1 Verifier + Signal 2 Inner + Optional Signal 3 Outer)."""

    def __init__(
        self, archive: MetronArchive, *, verifier_compiler: Callable[..., Any] | None = None,
        outer_optimizer: OuterHarnessOptimizer | None = None, outer_evolver: OuterHarnessEvolver | None = None,
        enable_recertification: bool = True, enable_metadecomp_router: bool = True,
        evolve_outer: bool = False, max_calls: int = 10, timeout_sec: float = 600.0,
    ) -> None:
        self.archive = archive
        self.verifier_evolver = VerifierEvolver(rule_compiler=verifier_compiler)
        self.outer_optimizer = outer_optimizer or OuterHarnessOptimizer(archive)
        self.outer_evolver = outer_evolver or OuterHarnessEvolver()
        self.enable_recertification = bool(enable_recertification)
        self.enable_metadecomp_router = bool(enable_metadecomp_router)
        self.evolve_outer = bool(evolve_outer)
        self.max_calls, self.timeout_sec = int(max_calls), float(timeout_sec)

    def _solve_and_archive(
        self, task: HarborTaskSpec, branch_id: str, verifier: EvolvingVerifier, run_tag: str,
        runner_fn: Callable[..., Mapping[str, Any]] | None,
    ) -> tuple[InnerSolveResult, VerifierCertificate, TraceView]:
        inst = load_inner_harness_instance(self.archive, branch_id)
        wdir = self.archive.root / "work" / run_tag / task.task_id
        res = inst.solve(task, work_dir=wdir, max_calls=self.max_calls, timeout_sec=self.timeout_sec, runner_fn=runner_fn)
        rep = res.best_report or {"passed": res.passed, "primary_score": res.best_primary_score, "min_margin": res.best_min_margin}
        cert = verifier.evaluate(harbor_report_to_candidate_record(task, res.best_candidate or {}, rep))
        tv = self.archive.save_trace(
            run_tag, task.task_id, trajectory_jsonl=res.trajectory_jsonl, mcp_ledger_jsonl=res.mcp_ledger_jsonl,
            certificate={**cert.to_dict(), "domain_id": task.domain_id, "oracle_report": rep}, workspace_dir=wdir,
            calls_used=res.calls_used, max_calls=self.max_calls, wall_sec=res.wall_sec, timed_out=res.timed_out,
        )
        return res, cert, tv

    def run_round(
        self, *, round_index: int, frontier_tasks: Sequence[HarborTaskSpec], verifier: VerifierSnapshot,
        anchor_tasks: Sequence[HarborTaskSpec] = (), active_outer_id: str = "outer_v0",
        new_human_feedback: Sequence[HumanFeedback] = (), prior_human_feedback: Sequence[HumanFeedback] = (),
        feedback_candidates: Mapping[str, CandidateRecord] = {}, physics_residuals: Sequence[Mapping[str, Any]] = (),
        blind_human_feedback: Sequence[HumanFeedback] = (), blind_candidates: Mapping[str, CandidateRecord] = {},
        runner_fn: Callable[..., Mapping[str, Any]] | None = None, propose_inner: bool = True,
        meta_train_episodes: Sequence[MetaEpisodeRecord] = (), meta_val_before: Sequence[MetaEpisodeRecord] = (),
        meta_val_after: Sequence[MetaEpisodeRecord] = (), meta_proposer_fn: Callable[..., str | None] | None = None,
    ) -> tuple[VerifierSnapshot, str, str, RSIRoundRecord]:
        """Run ONE closed 4-layer Harbor + Archive RSI round."""
        init_base_inner_harness(self.archive, aligned_verifier_digest=verifier.digest)
        init_outer_harness_v0(self.archive)
        v_res = self.verifier_evolver.evolve(verifier, new_feedback=new_human_feedback, prior_feedback=prior_human_feedback, candidates=feedback_candidates, physics_residuals=physics_residuals)
        active_v, recert_rep = v_res.active_snapshot, None
        if v_res.adopted:
            self.archive.save_verifier_snapshot(active_v, domain_cluster=frontier_tasks[0].domain_id if frontier_tasks else "*")
            if self.enable_recertification:
                recert_rep = reproject_and_recertify(self.archive, verifier, active_v, historical_candidates=feedback_candidates)

        ev, router_mod = EvolvingVerifier(active_v), load_router_policy_module(self.archive.outer_harnesses_dir / active_outer_id)
        routed, base_res, base_certs, base_tvs = {}, {}, {}, {}
        for t in frontier_tasks:
            if self.enable_metadecomp_router:
                bid = route_inner_harness(self.archive, t, active_verifier_digest=active_v.digest, router_policy_module=router_mod).selected_branch_id
            else:
                non_base = [p.name for p in sorted(self.archive.inner_harnesses_dir.iterdir()) if p.is_dir() and p.name != "base_v0"]
                bid = non_base[-1] if non_base else "base_v0"
            routed[t.task_id] = bid
            base_res[t.task_id], base_certs[t.task_id], base_tvs[t.task_id] = self._solve_and_archive(t, bid, ev, f"r{round_index}_base", runner_fn)

        sig_route = route_from_certificates(list(base_certs.values()))
        focus_t = next((t for t in frontier_tasks if not base_certs[t.task_id].passed), frontier_tasks[0])
        active_branch, inner_prop, inner_ratch, final_certs = routed[focus_t.task_id], None, None, dict(base_certs)

        if propose_inner and (sig_route.target_substrate is not None or not base_certs[focus_t.task_id].passed):
            sub_id = f"sub_r{round_index}_{focus_t.domain_id[:18]}"
            self.outer_optimizer.outer_id = active_outer_id
            self.outer_optimizer.outer_dir = self.archive.outer_harnesses_dir / active_outer_id
            inner_prop = self.outer_optimizer.propose_and_preverify(
                parent_branch_id=active_branch, sub_branch_id=sub_id, trace_view=base_tvs[focus_t.task_id],
                certificate=base_certs[focus_t.task_id], task_spec=focus_t, aligned_verifier_digest=active_v.digest, verifier_snapshot=active_v,
            )
            if inner_prop.pre_verified and inner_prop.branch_dir:
                c_res, c_cert, _ = self._solve_and_archive(focus_t, sub_id, ev, f"r{round_index}_cand", runner_fn)
                anc_b, anc_a = {}, {}
                for at in anchor_tasks:
                    rb, cb, _ = self._solve_and_archive(at, active_branch, ev, f"r{round_index}_anc_b", runner_fn)
                    ra, ca, _ = self._solve_and_archive(at, sub_id, ev, f"r{round_index}_anc_a", runner_fn)
                    anc_b[at.task_id], anc_a[at.task_id] = _cert_metrics(rb, cb), _cert_metrics(ra, ca)
                inner_ratch = check_inner_ratchet(_cert_metrics(base_res[focus_t.task_id], base_certs[focus_t.task_id]), _cert_metrics(c_res, c_cert), anc_b, anc_a)
                status = "ACTIVE" if inner_ratch.adopted else "REJECTED"
                mp = Path(inner_prop.branch_dir) / "meta.json"
                meta = {**json.loads(mp.read_text(encoding="utf-8")), "status": status}
                mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                self.archive.record_lineage(LineageRecord(sub_id, active_branch, "inner_harness", focus_t.domain_id, active_v.digest, c_cert.composite_score, float(c_res.calls_used), status, inner_ratch.reason, self.archive.rel_path(inner_prop.branch_dir)))
                if inner_ratch.adopted:
                    active_branch, final_certs[focus_t.task_id] = sub_id, c_cert

        outer_prop, outer_ratch, next_outer = None, None, active_outer_id
        if self.evolve_outer and meta_train_episodes:
            cand_oid = f"outer_v{round_index}"
            outer_prop = self.outer_evolver.evolve_outer(self.archive, active_outer_id, cand_oid, meta_train_episodes, proposer_fn=meta_proposer_fn)
            if outer_prop.integrity_passed and meta_val_before and meta_val_after:
                outer_ratch, _, _ = self.outer_evolver.evaluate_and_adopt_outer(self.archive, active_outer_id, cand_oid, meta_val_before, meta_val_after)
                if outer_ratch.adopted:
                    next_outer = cand_oid

        blind_eval = evaluate_mimic_human(active_v, blind_human_feedback, blind_candidates) if (blind_human_feedback and blind_candidates) else None
        rec = RSIRoundRecord(round_index, verifier.version_id, active_v.version_id, v_res.adopted, v_res.reason, v_res.diff_report, recert_rep, sig_route, routed, inner_prop, inner_ratch, active_branch, outer_prop, outer_ratch, next_outer, blind_eval, _build_blindspot(round_index, final_certs))
        return active_v, active_branch, next_outer, rec

    def run(
        self, *, rounds_spec: Sequence[Mapping[str, Any]], initial_verifier: VerifierSnapshot,
        initial_outer_id: str = "outer_v0", runner_fn: Callable[..., Mapping[str, Any]] | None = None,
        blind_human_feedback: Sequence[HumanFeedback] = (), blind_candidates: Mapping[str, CandidateRecord] = {},
    ) -> DualEvolutionRunSummary:
        """Execute a multi-round 4-layer Harbor + Archive RSI loop."""
        cur_v, cur_branch, cur_outer, accum_fb, records = initial_verifier, "base_v0", initial_outer_id, [], []
        for idx, spec in enumerate(rounds_spec, start=1):
            new_fb = list(spec.get("new_human_feedback") or ())
            cur_v, cur_branch, cur_outer, rec = self.run_round(
                round_index=int(spec.get("round_index", idx)), frontier_tasks=list(spec.get("frontier_tasks") or ()),
                anchor_tasks=list(spec.get("anchor_tasks") or ()), verifier=cur_v, active_outer_id=cur_outer,
                new_human_feedback=new_fb, prior_human_feedback=tuple(accum_fb), feedback_candidates=spec.get("feedback_candidates") or {},
                physics_residuals=spec.get("physics_residuals") or (), blind_human_feedback=blind_human_feedback,
                blind_candidates=blind_candidates, runner_fn=runner_fn, propose_inner=bool(spec.get("propose_inner", True)),
                meta_train_episodes=spec.get("meta_train_episodes") or (), meta_val_before=spec.get("meta_val_before") or (),
                meta_val_after=spec.get("meta_val_after") or (), meta_proposer_fn=spec.get("meta_proposer_fn"),
            )
            if rec.verifier_adopted:
                accum_fb.extend(fb for fb in new_fb if not fb.is_held_out_eval)
            records.append(rec)
        return DualEvolutionRunSummary(initial_verifier, cur_v, cur_branch, cur_outer, diff_verifiers(initial_verifier, cur_v), tuple(records))
