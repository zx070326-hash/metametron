"""Publication-Grade Dual-Evolution Benchmark & Ablation Protocol (`metron.loop.benchmark_protocol`).

Implements the complete evaluation suite from `DUAL_EVOLUTION_CONTRACT.md §6`:
  - **Experiment 1 (10-Arm Main Table)** under identical task stream, budget, and
    blind Exact-Oracle + Held-Out Human Ground Truth:
      `B0 (Cold-Start)`, `B1 (Memory)`, `B2 (Skill)`, `B3 (Tool)`, `B4 (Decomp)`,
      `B5 (Orchestrate)`, `Abl-V0 (Ours-Actor + Static V0)`,
      `Abl-PromptV (Ours-Actor + Prompt-Judge Vt)`,
      `Abl-NoRecert (Ours without Capital Re-Certification)`, and
      `Ours (Full Dual-Evolution)`.
  - **Experiment 2a**: White-Box `HarnessDiffReport` + 6-Cell Substrate Strip Ablation.
  - **Experiment 2b**: Verifier V_0 -> ... -> V_T blind `Mimic-Human` progression
    vs `PromptJudgeVerifier` + Causal Verifier Ablation ($A(V_0)$ vs $A(V_T)$ win rate).
  - **Experiment 3 (Side Bonus)**: Model Judgment Bench #2, DPO Pack, SDPO Pack, RLVR check.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import random
from typing import Any, Mapping, Sequence

from metron.actor.diff_audit import (
    ComponentStripAblationReport,
    diff_actor_harnesses,
    render_whitebox_diff_markdown,
    run_component_strip_ablation,
)
from metron.actor.evolver import SignalRoutedActorProposer
from metron.actor.harness import (
    ActorHarnessSnapshot,
    ActorMutation,
    apply_actor_mutation,
    create_empty_actor_harness,
)
from metron.actor.protocol import AgentSolveResult, DesignTask, EvolutionCost, VerifierLike
from metron.actor.runtime import DualEvolutionActor
from metron.baselines import (
    ColdStartBaseline,
    DecompEvolvingBaseline,
    MemoryEvolvingBaseline,
    OrchestrateEvolvingBaseline,
    PromptJudgeVerifier,
    SkillEvolvingBaseline,
    ToolEvolvingBaseline,
)
from metron.loop.rsi_loop import DualEvolutionLoop, DualEvolutionRunSummary
from metron.verifier.evolver import VerifierEvolver, diff_verifiers
from metron.verifier.human_eval import MimicHumanEvalReport, evaluate_mimic_human
from metron.verifier.hybrid import HybridVerifier
from metron.verifier.model_export import (
    export_dpo_distillation_pack,
    export_model_judgment_bench,
    export_sdpo_distillation_pack,
    make_rlvr_reward_fn,
)
from metron.verifier.schema import (
    CandidateRecord,
    HumanFeedback,
    VerifierSnapshot,
)


@dataclass(frozen=True)
class RoundCurriculum:
    """One chronological round of tasks, sparse human feedback, and physics residuals."""

    round_index: int
    frontier_tasks: tuple[DesignTask, ...]
    anchor_tasks: tuple[DesignTask, ...] = ()
    human_feedback: tuple[HumanFeedback, ...] = ()
    physics_residuals: tuple[dict[str, Any], ...] = ()
    feedback_candidates: Mapping[str, CandidateRecord] = field(default_factory=dict)


@dataclass(frozen=True)
class ArmBenchmarkResult:
    arm_id: str
    label: str
    actor_mechanism: str
    verifier_mechanism: str
    blind_true_pass_rate: float
    blind_mean_true_score: float
    internal_verifier_pass_rate: float
    surrogate_mirage_rate: float
    pass_forgetting_fgt: float
    forward_transfer_fwt: float
    post_shift_true_pass_rate: float
    evaluator_shift_resilience: float
    stale_assets_caught: int
    exact_oracle_calls: int
    total_cost_units: float
    cumulative_cpg: float
    final_context_chars: int
    round_true_pass_curve: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CausalVerifierAblationResult:
    """Fixed Actor architecture trained under V_0 vs V_T, judged on blind Ground Truth."""

    v0_true_pass_rate: float
    vt_true_pass_rate: float
    v0_mean_true_score: float
    vt_mean_true_score: float
    vt_head_to_head_wins: int
    v0_head_to_head_wins: int
    ties: int
    vt_win_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DualEvolutionBenchmarkReport:
    suite_name: str
    num_rounds: int
    num_blind_tasks: int
    eval_budget_per_task: int
    arm_results: tuple[ArmBenchmarkResult, ...]
    verifier_progression: tuple[MimicHumanEvalReport, ...]
    prompt_judge_mimic_human: MimicHumanEvalReport | None
    ours_run_summary: DualEvolutionRunSummary
    component_strip_ablation: ComponentStripAblationReport
    causal_verifier_ablation: CausalVerifierAblationResult
    side_bonus_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "num_rounds": self.num_rounds,
            "num_blind_tasks": self.num_blind_tasks,
            "eval_budget_per_task": self.eval_budget_per_task,
            "arm_results": [a.to_dict() for a in self.arm_results],
            "verifier_progression": [v.to_dict() for v in self.verifier_progression],
            "prompt_judge_mimic_human": (
                self.prompt_judge_mimic_human.to_dict() if self.prompt_judge_mimic_human else None
            ),
            "ours_run_summary": self.ours_run_summary.to_dict(),
            "component_strip_ablation": self.component_strip_ablation.to_dict(),
            "causal_verifier_ablation": self.causal_verifier_ablation.to_dict(),
            "side_bonus_summary": dict(self.side_bonus_summary),
        }


def _eval_agent_on_tasks(
    agent: Any,
    tasks: Sequence[DesignTask],
    verifier: VerifierLike,
    *,
    eval_budget: int,
    seed: int,
) -> tuple[list[AgentSolveResult], float, float, float, float, EvolutionCost]:
    """Run an agent across `tasks`, measuring both internal verdicts and blind Ground Truth."""
    results: list[AgentSolveResult] = []
    gt_pass = 0
    v_pass = 0
    mirages = 0
    gt_scores: list[float] = []
    tot_cost = EvolutionCost()

    for idx, task in enumerate(tasks):
        res = agent.solve_task(
            task,
            verifier,
            eval_budget=eval_budget,
            rng=random.Random(seed + idx * 17),
        )
        results.append(res)
        tot_cost = tot_cost + res.cost
        true_ok, true_sc = task.check_ground_truth(res.selected_candidate)
        if true_ok:
            gt_pass += 1
        if res.certificate.passed:
            v_pass += 1
            if not true_ok:
                mirages += 1
        gt_scores.append(true_sc)

    n = max(len(tasks), 1)
    return (
        results,
        gt_pass / float(n) if tasks else 0.0,
        sum(gt_scores) / float(n) if tasks else 0.0,
        v_pass / float(n) if tasks else 0.0,
        mirages / float(n) if tasks else 0.0,
        tot_cost,
    )


def _compute_anchor_forgetting(
    first_anchor_passes: Mapping[str, bool],
    final_anchor_passes: Mapping[str, bool],
) -> float:
    solved_early = [tid for tid, ok in first_anchor_passes.items() if ok and tid in final_anchor_passes]
    if not solved_early:
        return 0.0
    dropped = sum(1 for tid in solved_early if not final_anchor_passes[tid])
    return dropped / float(len(solved_early))


def _make_dual_evolution_solve_fn(
    task_map: Mapping[str, DesignTask],
    verifier_ref: list[VerifierLike],
    *,
    eval_budget: int,
    seed: int,
    cost_sink: list[EvolutionCost],
) -> Any:
    def _solve(harness: ActorHarnessSnapshot, task_ids: Sequence[str]) -> dict[str, CandidateRecord]:
        actor = DualEvolutionActor(harness)
        out: dict[str, CandidateRecord] = {}
        for idx, tid in enumerate(task_ids):
            task = task_map[tid]
            res = actor.solve_task(
                task,
                verifier_ref[0],
                eval_budget=eval_budget,
                rng=random.Random(seed + idx * 13),
            )
            cost_sink.append(res.cost)
            out[tid] = res.selected_candidate
        return out

    return _solve


class DualEvolutionBenchmarkSuite:
    """Runs the complete 10-arm Dual-Evolution, White-Box Strip, Causal & Side-Bonus Suite."""

    def __init__(
        self,
        *,
        suite_name: str = "metron_v2_dual_evolution_bench",
        eval_budget_per_task: int = 4,
        seed: int = 2026,
        fit_trust_ellipsoid: bool = False,
    ) -> None:
        self.suite_name = suite_name
        self.eval_budget_per_task = max(1, int(eval_budget_per_task))
        self.seed = int(seed)
        self.fit_trust_ellipsoid = bool(fit_trust_ellipsoid)

    def _run_static_or_evolving_baseline(
        self,
        *,
        arm_id: str,
        label: str,
        actor_mech: str,
        verifier_mech: str,
        agent: Any,
        rounds: Sequence[RoundCurriculum],
        blind_tasks: Sequence[DesignTask],
        eval_verifier: VerifierLike,
        cold_blind_pass: float | None,
    ) -> ArmBenchmarkResult:
        tot_cost = EvolutionCost()
        round_curve: list[float] = []
        first_anchor_pass: dict[str, bool] = {}
        final_anchor_pass: dict[str, bool] = {}
        stale_caught = 0

        for rd in rounds:
            f_res, gt_p, _, _, _, c_f = _eval_agent_on_tasks(
                agent,
                rd.frontier_tasks,
                eval_verifier,
                eval_budget=self.eval_budget_per_task,
                seed=self.seed + rd.round_index * 101,
            )
            tot_cost = tot_cost + c_f
            round_curve.append(round(gt_p, 4))

            if rd.anchor_tasks:
                a_res, _, _, _, _, c_a = _eval_agent_on_tasks(
                    agent,
                    rd.anchor_tasks,
                    eval_verifier,
                    eval_budget=self.eval_budget_per_task,
                    seed=self.seed + rd.round_index * 131,
                )
                tot_cost = tot_cost + c_a
                for task, res in zip(rd.anchor_tasks, a_res):
                    ok_gt, _ = task.check_ground_truth(res.selected_candidate)
                    if task.task_id not in first_anchor_pass:
                        first_anchor_pass[task.task_id] = ok_gt
                    final_anchor_pass[task.task_id] = ok_gt

            certs = [c for res in f_res for c in res.evaluated_certificates]
            cands = {c.candidate_id: c for res in f_res for c in res.evaluated_candidates}
            tr = agent.observe_and_evolve(
                round_index=rd.round_index,
                certificates=certs,
                candidates=cands,
            )
            stale_caught += tr.stale_assets_detected

        # Evaluate final evolved agent on held-out blind tasks
        b_res, b_gt_p, b_gt_s, b_v_p, b_mir, c_b = _eval_agent_on_tasks(
            agent,
            blind_tasks,
            eval_verifier,
            eval_budget=self.eval_budget_per_task,
            seed=self.seed + 9001,
        )
        tot_cost = tot_cost + c_b
        fgt = _compute_anchor_forgetting(first_anchor_pass, final_anchor_pass)
        fwt = (b_gt_p - cold_blind_pass) if cold_blind_pass is not None else 0.0
        post_shift = (
            sum(round_curve[1:]) / float(len(round_curve) - 1)
            if len(round_curve) > 1
            else (round_curve[0] if round_curve else b_gt_p)
        )
        esr = round(0.5 * (post_shift + b_gt_p) - fgt, 4)
        ctx_chars = max((r.context_chars for r in b_res), default=0)
        cpg = (
            (b_gt_p - (cold_blind_pass or 0.0)) / (1.0 + tot_cost.total_cost_units / 100.0)
            if cold_blind_pass is not None
            else 0.0
        )
        return ArmBenchmarkResult(
            arm_id=arm_id,
            label=label,
            actor_mechanism=actor_mech,
            verifier_mechanism=verifier_mech,
            blind_true_pass_rate=round(b_gt_p, 4),
            blind_mean_true_score=round(b_gt_s, 4),
            internal_verifier_pass_rate=round(b_v_p, 4),
            surrogate_mirage_rate=round(b_mir, 4),
            pass_forgetting_fgt=round(fgt, 4),
            forward_transfer_fwt=round(fwt, 4),
            post_shift_true_pass_rate=round(post_shift, 4),
            evaluator_shift_resilience=esr,
            stale_assets_caught=stale_caught,
            exact_oracle_calls=tot_cost.exact_oracle_calls,
            total_cost_units=round(tot_cost.total_cost_units, 2),
            cumulative_cpg=round(cpg, 4),
            final_context_chars=ctx_chars,
            round_true_pass_curve=tuple(round_curve),
        )

    def _run_dual_evolution_arm(
        self,
        *,
        arm_id: str,
        label: str,
        actor_mech: str,
        verifier_mech: str,
        initial_verifier: VerifierSnapshot,
        initial_harness: ActorHarnessSnapshot,
        rounds: Sequence[RoundCurriculum],
        blind_tasks: Sequence[DesignTask],
        blind_human_feedback: Sequence[HumanFeedback],
        blind_candidates: Mapping[str, CandidateRecord],
        cold_blind_pass: float,
        evolve_verifier: bool = True,
        enable_recertification: bool = True,
        auto_recompile_on_shift: bool = True,
    ) -> tuple[ArmBenchmarkResult, DualEvolutionRunSummary, list[VerifierSnapshot], ActorHarnessSnapshot | None]:
        task_map: dict[str, DesignTask] = {}
        for rd in rounds:
            for t in (*rd.frontier_tasks, *rd.anchor_tasks):
                task_map[t.task_id] = t

        loop = DualEvolutionLoop(
            verifier_evolver=VerifierEvolver(fit_trust_ellipsoid=self.fit_trust_ellipsoid),
            actor_proposer=SignalRoutedActorProposer(),
            auto_recompile_on_shift=auto_recompile_on_shift,
            enable_recertification=enable_recertification,
            max_actor_steps_per_round=6,
        )

        cur_h = initial_harness
        cur_v = initial_verifier
        v_history: list[VerifierSnapshot] = [cur_v]
        accum_fb: list[HumanFeedback] = []
        round_records = []
        round_curve: list[float] = []
        first_anchor_pass: dict[str, bool] = {}
        final_anchor_pass: dict[str, bool] = {}
        tot_cost = EvolutionCost()
        stale_caught = 0
        pre_round2_actor_h: ActorHarnessSnapshot | None = None

        for rd in rounds:
            new_fb = list(rd.human_feedback) if evolve_verifier else []
            phys_res = list(rd.physics_residuals) if evolve_verifier else []
            if new_fb:
                tot_cost = tot_cost + EvolutionCost(
                    human_queries=sum(1 for f in new_fb if not f.is_held_out_eval)
                )

            # Synchronize solve_fn's verifier reference with V_{t+1} without extra candidate evaluations
            v_active_preview = (
                loop.verifier_evolver.evolve(
                    cur_v,
                    new_feedback=new_fb,
                    prior_feedback=tuple(accum_fb),
                    candidates=rd.feedback_candidates,
                    physics_residuals=phys_res,
                ).active_snapshot
                if evolve_verifier
                else cur_v
            )
            verifier_ref: list[VerifierLike] = [HybridVerifier(v_active_preview)]
            step_costs: list[EvolutionCost] = []
            first_frontier_capture: list[tuple[ActorHarnessSnapshot, dict[str, CandidateRecord]]] = []

            base_solve_fn = _make_dual_evolution_solve_fn(
                task_map,
                verifier_ref,
                eval_budget=self.eval_budget_per_task,
                seed=self.seed + rd.round_index * 101,
                cost_sink=step_costs,
            )

            def _capturing_solve_fn(
                h_snap: ActorHarnessSnapshot, task_ids: Sequence[str]
            ) -> dict[str, CandidateRecord]:
                out = base_solve_fn(h_snap, task_ids)
                if not first_frontier_capture and list(task_ids) == [t.task_id for t in rd.frontier_tasks]:
                    first_frontier_capture.append((h_snap, dict(out)))
                return out

            cur_h, cur_v, rec = loop.run_round(
                round_index=rd.round_index,
                frontier_task_ids=[t.task_id for t in rd.frontier_tasks],
                anchor_task_ids=[t.task_id for t in rd.anchor_tasks],
                harness=cur_h,
                verifier=cur_v,
                solve_fn=_capturing_solve_fn,
                new_human_feedback=new_fb,
                prior_human_feedback=tuple(accum_fb),
                feedback_candidates=rd.feedback_candidates,
                physics_residuals=phys_res,
                blind_human_feedback=blind_human_feedback,
                blind_candidates=blind_candidates,
            )
            for sc in step_costs:
                tot_cost = tot_cost + sc
            if rec.verifier_adopted:
                accum_fb.extend(fb for fb in new_fb if not fb.is_held_out_eval)
            round_records.append(rec)
            v_history.append(cur_v)
            if rec.recertification is not None:
                stale_caught += (
                    rec.recertification.marked_stale_count
                    + rec.recertification.auto_recompiled_count
                )

            # Capture immediate post-shift online performance (BEFORE Round-2+ Actor mutations)
            if rd.round_index >= 2 and first_frontier_capture:
                pre_round2_actor_h = first_frontier_capture[0][0]
                first_picks = first_frontier_capture[0][1]
                online_gt_hits = sum(
                    1
                    for t in rd.frontier_tasks
                    if t.task_id in first_picks and t.check_ground_truth(first_picks[t.task_id])[0]
                )
                round_curve.append(round(online_gt_hits / float(max(len(rd.frontier_tasks), 1)), 4))

            # Evaluate post-round Actor on Round 1 frontier & anchors; record compact Thin-Mem exemplar
            active_actor = DualEvolutionActor(cur_h, name=arm_id)
            active_hyb = HybridVerifier(cur_v)
            if rd.round_index < 2:
                r1_res, r_gt_p, _, _, _, c_r1 = _eval_agent_on_tasks(
                    active_actor,
                    rd.frontier_tasks,
                    active_hyb,
                    eval_budget=self.eval_budget_per_task,
                    seed=self.seed + rd.round_index * 101,
                )
                tot_cost = tot_cost + c_r1
                round_curve.append(round(r_gt_p, 4))
                # Record compact Thin-Mem strategic prior citing each Round-1 admitted exemplar
                # (authentically tests Capital Re-Certification when Round 2 shifts V1 -> V2!)
                for res_item in r1_res:
                    if not res_item.certificate.passed:
                        continue
                    win_c = res_item.selected_candidate
                    desc_hint = " ".join(
                        f"{k}={v}"
                        for k, v in sorted(win_c.descriptors.items())
                        if isinstance(v, (int, float, str)) and not isinstance(v, bool)
                    )[:110]
                    note = f"Prefer {win_c.domain_id} exemplar ({desc_hint})."
                    if (
                        len(cur_h.active_thin_mem()) < 6
                        and cur_h.active_thin_mem_chars + len(note) <= 1200
                    ):
                        cur_h = apply_actor_mutation(
                            cur_h,
                            ActorMutation(
                                substrate="thin_mem",
                                target_id=f"mem_r{rd.round_index}_{win_c.domain_id}",
                                summary=f"Record Round-{rd.round_index} winning exemplar prior for {win_c.domain_id}",
                                payload={
                                    "domain_id": win_c.domain_id,
                                    "text": note,
                                    "supporting_candidate_ids": [win_c.candidate_id],
                                },
                            ),
                            verifier_version=cur_v.version_id,
                            verifier_digest=cur_v.digest,
                        )
            if rd.anchor_tasks:
                a_res, _, _, _, _, c_anc = _eval_agent_on_tasks(
                    DualEvolutionActor(cur_h, name=arm_id),
                    rd.anchor_tasks,
                    active_hyb,
                    eval_budget=self.eval_budget_per_task,
                    seed=self.seed + rd.round_index * 131,
                )
                tot_cost = tot_cost + c_anc
                for task, res in zip(rd.anchor_tasks, a_res):
                    ok_gt, _ = task.check_ground_truth(res.selected_candidate)
                    if task.task_id not in first_anchor_pass:
                        first_anchor_pass[task.task_id] = ok_gt
                    final_anchor_pass[task.task_id] = ok_gt

        final_actor = DualEvolutionActor(cur_h, name=arm_id)
        final_hyb = HybridVerifier(cur_v)
        b_res, b_gt_p, b_gt_s, b_v_p, b_mir, c_b = _eval_agent_on_tasks(
            final_actor,
            blind_tasks,
            final_hyb,
            eval_budget=self.eval_budget_per_task,
            seed=self.seed + 9001,
        )
        tot_cost = tot_cost + c_b
        fgt = _compute_anchor_forgetting(first_anchor_pass, final_anchor_pass)
        fwt = b_gt_p - cold_blind_pass
        post_shift = (
            sum(round_curve[1:]) / float(len(round_curve) - 1)
            if len(round_curve) > 1
            else (round_curve[0] if round_curve else b_gt_p)
        )
        esr = round(0.5 * (post_shift + b_gt_p) - fgt, 4)
        cpg = (b_gt_p - cold_blind_pass) / (1.0 + tot_cost.total_cost_units / 100.0)

        arm = ArmBenchmarkResult(
            arm_id=arm_id,
            label=label,
            actor_mechanism=actor_mech,
            verifier_mechanism=verifier_mech,
            blind_true_pass_rate=round(b_gt_p, 4),
            blind_mean_true_score=round(b_gt_s, 4),
            internal_verifier_pass_rate=round(b_v_p, 4),
            surrogate_mirage_rate=round(b_mir, 4),
            pass_forgetting_fgt=round(fgt, 4),
            forward_transfer_fwt=round(fwt, 4),
            post_shift_true_pass_rate=round(post_shift, 4),
            evaluator_shift_resilience=esr,
            stale_assets_caught=stale_caught,
            exact_oracle_calls=tot_cost.exact_oracle_calls,
            total_cost_units=round(tot_cost.total_cost_units, 2),
            cumulative_cpg=round(cpg, 4),
            final_context_chars=cur_h.active_thin_mem_chars,
            round_true_pass_curve=tuple(round_curve),
        )
        summary = DualEvolutionRunSummary(
            initial_verifier=initial_verifier,
            final_verifier=cur_v,
            initial_harness=initial_harness,
            final_harness=cur_h,
            total_verifier_diff=diff_verifiers(initial_verifier, cur_v),
            total_harness_diff=diff_actor_harnesses(initial_harness, cur_h),
            rounds=tuple(round_records),
        )
        return arm, summary, v_history, pre_round2_actor_h

    def _run_prompt_judge_ablation(
        self,
        *,
        initial_harness: ActorHarnessSnapshot,
        rounds: Sequence[RoundCurriculum],
        blind_tasks: Sequence[DesignTask],
        cold_blind_pass: float,
    ) -> tuple[ArmBenchmarkResult, PromptJudgeVerifier]:
        """Abl-PromptV: Ours-Actor paired with text-only PromptJudgeVerifier (no T1/T2 code compilation)."""
        pj = PromptJudgeVerifier(seed=self.seed)
        cur_h = initial_harness
        tot_cost = EvolutionCost()
        round_curve: list[float] = []
        first_anchor_pass: dict[str, bool] = {}
        final_anchor_pass: dict[str, bool] = {}

        for rd in rounds:
            pj.ingest_feedback(rd.human_feedback)
            tot_cost = tot_cost + EvolutionCost(
                human_queries=sum(1 for f in rd.human_feedback if not f.is_held_out_eval)
            )
            # PromptJudge only yields prose notes -> Actor can only append compact thin_mem priors
            actor = DualEvolutionActor(cur_h, name="Abl_PromptV")
            f_res, r_gt_p, _, _, _, c_f = _eval_agent_on_tasks(
                actor,
                rd.frontier_tasks,
                pj,
                eval_budget=self.eval_budget_per_task,
                seed=self.seed + rd.round_index * 101,
            )
            tot_cost = tot_cost + c_f
            round_curve.append(round(r_gt_p, 4))

            # Try recording a short note in thin_mem when prompt judge rejects (respecting cap)
            failed_res = [r for r in f_res if not r.certificate.passed]
            if failed_res and len(cur_h.active_thin_mem()) < 6:
                fr = failed_res[0]
                note = f"Avoid {fr.domain_id} pattern from {fr.selected_candidate.candidate_id} ({fr.certificate.verdict})."
                if cur_h.active_thin_mem_chars + len(note) <= 1200:
                    cur_h = apply_actor_mutation(
                        cur_h,
                        ActorMutation(
                            substrate="thin_mem",
                            target_id=f"pj_mem_r{rd.round_index}",
                            summary="Store prompt-judge rejection summary in thin_mem",
                            payload={"domain_id": fr.domain_id, "text": note},
                        ),
                        verifier_version=pj.version_id,
                        verifier_digest=pj.digest,
                    )

            if rd.anchor_tasks:
                a_res, _, _, _, _, c_a = _eval_agent_on_tasks(
                    DualEvolutionActor(cur_h, name="Abl_PromptV"),
                    rd.anchor_tasks,
                    pj,
                    eval_budget=self.eval_budget_per_task,
                    seed=self.seed + rd.round_index * 131,
                )
                tot_cost = tot_cost + c_a
                for task, res in zip(rd.anchor_tasks, a_res):
                    ok_gt, _ = task.check_ground_truth(res.selected_candidate)
                    if task.task_id not in first_anchor_pass:
                        first_anchor_pass[task.task_id] = ok_gt
                    final_anchor_pass[task.task_id] = ok_gt

        b_res, b_gt_p, b_gt_s, b_v_p, b_mir, c_b = _eval_agent_on_tasks(
            DualEvolutionActor(cur_h, name="Abl_PromptV"),
            blind_tasks,
            pj,
            eval_budget=self.eval_budget_per_task,
            seed=self.seed + 9001,
        )
        tot_cost = tot_cost + c_b
        fgt = _compute_anchor_forgetting(first_anchor_pass, final_anchor_pass)
        post_shift = (
            sum(round_curve[1:]) / float(len(round_curve) - 1)
            if len(round_curve) > 1
            else (round_curve[0] if round_curve else b_gt_p)
        )
        esr = round(0.5 * (post_shift + b_gt_p) - fgt, 4)
        cpg = (b_gt_p - cold_blind_pass) / (1.0 + tot_cost.total_cost_units / 100.0)
        prompt_chars = sum(len(n["rationale"]) for n in pj.prompt_notes) + cur_h.active_thin_mem_chars

        arm = ArmBenchmarkResult(
            arm_id="Abl_PromptV",
            label="Abl-PromptV: Ours-Actor + Prompt-Judge Vt",
            actor_mechanism="Signal-Routed Actor (no compiled T2)",
            verifier_mechanism="Text Prompt-Buffer Judge",
            blind_true_pass_rate=round(b_gt_p, 4),
            blind_mean_true_score=round(b_gt_s, 4),
            internal_verifier_pass_rate=round(b_v_p, 4),
            surrogate_mirage_rate=round(b_mir, 4),
            pass_forgetting_fgt=round(fgt, 4),
            forward_transfer_fwt=round(b_gt_p - cold_blind_pass, 4),
            post_shift_true_pass_rate=round(post_shift, 4),
            evaluator_shift_resilience=esr,
            stale_assets_caught=0,
            exact_oracle_calls=tot_cost.exact_oracle_calls,
            total_cost_units=round(tot_cost.total_cost_units, 2),
            cumulative_cpg=round(cpg, 4),
            final_context_chars=prompt_chars,
            round_true_pass_curve=tuple(round_curve),
        )
        return arm, pj

    def run_suite(
        self,
        *,
        initial_verifier: VerifierSnapshot,
        rounds: Sequence[RoundCurriculum],
        blind_tasks: Sequence[DesignTask],
        blind_human_feedback: Sequence[HumanFeedback] = (),
        blind_candidates: Mapping[str, CandidateRecord] = {},
        exact_physics_ok: Mapping[str, bool] | None = None,
        initial_harness: ActorHarnessSnapshot | None = None,
    ) -> DualEvolutionBenchmarkReport:
        """Execute ALL 10 arms, White-Box Strip Ablation, Causal Verifier Proof, and Side Bonus."""
        v0_hyb = HybridVerifier(initial_verifier)
        h0 = initial_harness or create_empty_actor_harness(
            verifier_version=initial_verifier.version_id,
            verifier_digest=initial_verifier.digest,
        )

        # 1. B0 Cold-Start (establishes FWT / CPG floor)
        arm_b0 = self._run_static_or_evolving_baseline(
            arm_id="B0",
            label="B0: Cold-Start",
            actor_mech="None (A0)",
            verifier_mech="Static V0",
            agent=ColdStartBaseline(),
            rounds=rounds,
            blind_tasks=blind_tasks,
            eval_verifier=v0_hyb,
            cold_blind_pass=None,
        )
        cold_pass = arm_b0.blind_true_pass_rate

        # 2. B1..B5 Academic Self-Evolving Baselines under static V0
        baseline_specs = [
            ("B1", "B1: Memory-Evolving (Reflexion/ExpeL)", "Episodic + Semantic Memory", MemoryEvolvingBaseline()),
            ("B2", "B2: Skill-Evolving (Voyager/AWM)", "Cached Executable Skills", SkillEvolvingBaseline()),
            ("B3", "B3: Tool-Evolving (CREATOR/ToolMaker)", "Uncalibrated Surrogate Tools", ToolEvolvingBaseline()),
            ("B4", "B4: Decomp-Evolving (ADaPT)", "Hierarchical Decomposition", DecompEvolvingBaseline()),
            ("B5", "B5: Orchestrate-Evolving (ADAS/AFlow)", "Multi-Role Workflow DAG Search", OrchestrateEvolvingBaseline()),
        ]
        arm_results: list[ArmBenchmarkResult] = [arm_b0]
        for aid, lbl, amech, agent in baseline_specs:
            arm_results.append(
                self._run_static_or_evolving_baseline(
                    arm_id=aid,
                    label=lbl,
                    actor_mech=amech,
                    verifier_mech="Static V0",
                    agent=agent,
                    rounds=rounds,
                    blind_tasks=blind_tasks,
                    eval_verifier=v0_hyb,
                    cold_blind_pass=cold_pass,
                )
            )

        # 3. Abl-V0: Ours-Actor + Static V0 (isolates Verifier evolution net contribution)
        arm_abl_v0, summary_v0, _, _ = self._run_dual_evolution_arm(
            arm_id="Abl_V0",
            label="Abl-V0: Ours-Actor + Static V0",
            actor_mech="Signal-Routed Actor (At)",
            verifier_mech="Static V0",
            initial_verifier=initial_verifier,
            initial_harness=h0,
            rounds=rounds,
            blind_tasks=blind_tasks,
            blind_human_feedback=blind_human_feedback,
            blind_candidates=blind_candidates,
            cold_blind_pass=cold_pass,
            evolve_verifier=False,
            enable_recertification=False,
        )
        arm_results.append(arm_abl_v0)

        # 4. Abl-PromptV: Ours-Actor + Prompt-Buffer Judge Vt
        arm_abl_pj, pj_verifier = self._run_prompt_judge_ablation(
            initial_harness=h0,
            rounds=rounds,
            blind_tasks=blind_tasks,
            cold_blind_pass=cold_pass,
        )
        arm_results.append(arm_abl_pj)

        # 5. Abl-NoRecert: Ours with Evolving Vt but Capital Re-Certification DISABLED
        arm_no_rc, summary_no_rc, _, pre_r2_no_rc = self._run_dual_evolution_arm(
            arm_id="Abl_NoRecert",
            label="Abl-NoRecert: Ours without Re-Certification",
            actor_mech="Signal-Routed Actor (no Recertify)",
            verifier_mech="3-Tier Compilable Vt",
            initial_verifier=initial_verifier,
            initial_harness=h0,
            rounds=rounds,
            blind_tasks=blind_tasks,
            blind_human_feedback=blind_human_feedback,
            blind_candidates=blind_candidates,
            cold_blind_pass=cold_pass,
            evolve_verifier=True,
            enable_recertification=False,
            auto_recompile_on_shift=False,
        )
        arm_results.append(arm_no_rc)

        # 6. Ours: Full Dual-Evolution (Signal 1 + Signal 2 + Capital Re-Certification)
        arm_ours, summary_ours, v_history, _ = self._run_dual_evolution_arm(
            arm_id="Ours",
            label="Ours: Full Dual-Evolution",
            actor_mech="Signal-Routed + Recertified Actor (At)",
            verifier_mech="3-Tier Compilable Vt",
            initial_verifier=initial_verifier,
            initial_harness=h0,
            rounds=rounds,
            blind_tasks=blind_tasks,
            blind_human_feedback=blind_human_feedback,
            blind_candidates=blind_candidates,
            cold_blind_pass=cold_pass,
            evolve_verifier=True,
            enable_recertification=True,
            auto_recompile_on_shift=True,
        )
        arm_results.append(arm_ours)

        # Experiment 2a: 6-Cell Component-Strip Ablation on Held-Out Blind Tasks
        strip_report = run_component_strip_ablation(
            full_harness=summary_ours.final_harness,
            tasks=blind_tasks,
            verifier=HybridVerifier(summary_ours.final_verifier),
            no_recert_harness=pre_r2_no_rc or summary_no_rc.final_harness,
            eval_budget=self.eval_budget_per_task,
            seed=self.seed + 9001,
        )

        # Experiment 2b: Verifier Progression V_0 -> ... -> V_T vs PromptJudge + Causal A(V0) vs A(VT)
        v_prog = tuple(
            evaluate_mimic_human(
                v_snap,
                blind_human_feedback,
                blind_candidates,
                exact_physics_ok=exact_physics_ok,
            )
            for v_snap in v_history
        ) if (blind_human_feedback and blind_candidates) else ()

        pj_mimic = (
            evaluate_mimic_human(
                pj_verifier,
                blind_human_feedback,
                blind_candidates,
                exact_physics_ok=exact_physics_ok,
            )
            if (blind_human_feedback and blind_candidates)
            else None
        )

        # Causal Verifier Ablation: A(V0) vs A(VT) head-to-head on blind tasks under blind Ground Truth
        a_v0 = DualEvolutionActor(summary_v0.final_harness, name="A_V0")
        a_vt = DualEvolutionActor(summary_ours.final_harness, name="A_VT")
        vt_wins = v0_wins = ties = 0
        v0_ok_cnt = vt_ok_cnt = 0
        v0_scores: list[float] = []
        vt_scores: list[float] = []
        for idx, task in enumerate(blind_tasks):
            r0 = a_v0.solve_task(
                task, v0_hyb, eval_budget=self.eval_budget_per_task, rng=random.Random(self.seed + 9001 + idx)
            )
            rt = a_vt.solve_task(
                task,
                HybridVerifier(summary_ours.final_verifier),
                eval_budget=self.eval_budget_per_task,
                rng=random.Random(self.seed + 9001 + idx),
            )
            ok0, sc0 = task.check_ground_truth(r0.selected_candidate)
            okt, sct = task.check_ground_truth(rt.selected_candidate)
            v0_ok_cnt += int(ok0)
            vt_ok_cnt += int(okt)
            v0_scores.append(sc0)
            vt_scores.append(sct)
            key0 = (1 if ok0 else 0, round(sc0, 6))
            keyt = (1 if okt else 0, round(sct, 6))
            if keyt > key0:
                vt_wins += 1
            elif key0 > keyt:
                v0_wins += 1
            else:
                ties += 1
        nb = max(len(blind_tasks), 1)
        decisive = vt_wins + v0_wins
        causal = CausalVerifierAblationResult(
            v0_true_pass_rate=round(v0_ok_cnt / float(nb), 4) if blind_tasks else 0.0,
            vt_true_pass_rate=round(vt_ok_cnt / float(nb), 4) if blind_tasks else 0.0,
            v0_mean_true_score=round(sum(v0_scores) / float(nb), 4) if blind_tasks else 0.0,
            vt_mean_true_score=round(sum(vt_scores) / float(nb), 4) if blind_tasks else 0.0,
            vt_head_to_head_wins=vt_wins,
            v0_head_to_head_wins=v0_wins,
            ties=ties,
            vt_win_rate=round(vt_wins / float(decisive), 4) if decisive > 0 else 0.5,
        )

        # Experiment 3: Side Bonus Verification (Bench #2 + DPO + SDPO + RLVR)
        all_cands: dict[str, CandidateRecord] = dict(blind_candidates)
        for task in blind_tasks:
            for c in task.candidate_pool:
                all_cands.setdefault(c.candidate_id, c)
        bench2 = export_model_judgment_bench(
            verifier_snapshot=summary_ours.final_verifier,
            candidates=all_cands,
            feedbacks=blind_human_feedback,
        )
        dpo_rows = export_dpo_distillation_pack(
            verifier_snapshot=summary_ours.final_verifier,
            candidates=all_cands,
        )
        sdpo_rows = export_sdpo_distillation_pack(
            verifier_snapshot=summary_ours.final_verifier,
            candidates=all_cands,
        )
        rlvr_fn = make_rlvr_reward_fn(summary_ours.final_verifier)
        admit_rewards: list[float] = []
        reject_rewards: list[float] = []
        for c in all_cands.values():
            rew, cert_d = rlvr_fn(c)
            if cert_d.get("passed"):
                admit_rewards.append(rew)
            else:
                reject_rewards.append(rew)
        side_bonus = {
            "model_judgment_bench_digest": bench2["benchmark_digest"],
            "model_judgment_bench_items": bench2["num_items"],
            "model_judgment_bench_breakdown": bench2["breakdown"],
            "dpo_pairs_exported": len(dpo_rows),
            "sdpo_records_exported": len(sdpo_rows),
            "rlvr_mean_admitted_reward": (
                round(sum(admit_rewards) / float(len(admit_rewards)), 4) if admit_rewards else 0.0
            ),
            "rlvr_mean_rejected_reward": (
                round(sum(reject_rewards) / float(len(reject_rewards)), 4) if reject_rewards else 0.0
            ),
        }

        return DualEvolutionBenchmarkReport(
            suite_name=self.suite_name,
            num_rounds=len(rounds),
            num_blind_tasks=len(blind_tasks),
            eval_budget_per_task=self.eval_budget_per_task,
            arm_results=tuple(arm_results),
            verifier_progression=v_prog,
            prompt_judge_mimic_human=pj_mimic,
            ours_run_summary=summary_ours,
            component_strip_ablation=strip_report,
            causal_verifier_ablation=causal,
            side_bonus_summary=side_bonus,
        )


def render_paper_report_markdown(report: DualEvolutionBenchmarkReport) -> str:
    """Render publication-grade Markdown tables for Experiments 1, 2a, 2b, and 3."""
    lines = [
        f"# Metron v2 Dual-Evolution Benchmark Report (`{report.suite_name}`)",
        "",
        f"- **Rounds**: `{report.num_rounds}` · **Held-Out Blind Tasks**: `{report.num_blind_tasks}` "
        f"· **Matched Budget / Task**: `{report.eval_budget_per_task}` evaluations",
        "",
        "## Experiment 1: 10-Arm Main Comparison (Static Baselines vs Ablations vs Full Dual-Evolution)",
        "",
        "| Arm | Blind True Pass | Blind Score | Mirage Rate | FGT | FWT | Post-Shift Pass | ESR | Stale Caught | Context Chars |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in report.arm_results:
        lines.append(
            f"| {a.label} | {a.blind_true_pass_rate:.1%} | {a.blind_mean_true_score:.3f} | "
            f"{a.surrogate_mirage_rate:.1%} | {a.pass_forgetting_fgt:.3f} | "
            f"{a.forward_transfer_fwt:+.1%} | {a.post_shift_true_pass_rate:.1%} | "
            f"{a.evaluator_shift_resilience:.3f} | {a.stale_assets_caught} | {a.final_context_chars} |"
        )

    lines.extend(
        [
            "",
            "## Experiment 2a: White-Box Diff & 6-Cell Substrate Strip Ablation",
            "",
            render_whitebox_diff_markdown(
                report.ours_run_summary.total_harness_diff,
                report.ours_run_summary.total_verifier_diff,
            ).strip(),
            "",
            "| Strip Cell | Blind True Pass | Blind Score | Mirage Rate | Mean Cost | Context Chars |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for cell in report.component_strip_ablation.cells:
        lines.append(
            f"| `{cell.label}` | {cell.blind_true_pass_rate:.1%} | {cell.blind_mean_true_score:.3f} | "
            f"{cell.mirage_rate:.1%} | {cell.mean_cost_units:.2f} | {cell.active_context_chars} |"
        )

    lines.extend(
        [
            "",
            "## Experiment 2b: Verifier Blind Mimic-Human Progression & Causal Proof A(V0) vs A(VT)",
            "",
            "| Verifier | Pairwise Agr. | Verdict Acc. | Kappa | Rej. Recall | False Rej. | Oracle Replaced | False Repl. |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rep in report.verifier_progression:
        lines.append(
            f"| `{rep.verifier_version}` | {rep.pairwise_agreement:.1%} | {rep.verdict_accuracy:.1%} | "
            f"{rep.cohen_kappa:.3f} | {rep.human_rejection_recall:.1%} | {rep.false_rejection_rate:.1%} | "
            f"{rep.oracle_replacement_rate:.1%} | {rep.false_replacement_rate:.1%} |"
        )
    if report.prompt_judge_mimic_human is not None:
        pj = report.prompt_judge_mimic_human
        lines.append(
            f"| `PromptJudge ({pj.verifier_version})` | {pj.pairwise_agreement:.1%} | {pj.verdict_accuracy:.1%} | "
            f"{pj.cohen_kappa:.3f} | {pj.human_rejection_recall:.1%} | {pj.false_rejection_rate:.1%} | "
            f"{pj.oracle_replacement_rate:.1%} | {pj.false_replacement_rate:.1%} |"
        )

    c = report.causal_verifier_ablation
    lines.extend(
        [
            "",
            f"- **Causal Verifier Proof**: Fixed Actor architecture guided by `V0` -> "
            f"Blind True Pass `{c.v0_true_pass_rate:.1%}` (`score={c.v0_mean_true_score:.3f}`) vs "
            f"guided by `VT` -> Blind True Pass `{c.vt_true_pass_rate:.1%}` (`score={c.vt_mean_true_score:.3f}`); "
            f"**Head-to-Head Wins**: `VT={c.vt_head_to_head_wins}`, `V0={c.v0_head_to_head_wins}`, `Ties={c.ties}` "
            f"(Decisive Win Rate: `{c.vt_win_rate:.1%}`).",
            "",
            "## Experiment 3: Side Bonus Model-Facing Exports",
            "",
            f"- **Benchmark #2 (`ModelJudgmentBench`)**: `{report.side_bonus_summary['model_judgment_bench_items']}` items "
            f"(`{report.side_bonus_summary['model_judgment_bench_digest']}`, breakdown={report.side_bonus_summary['model_judgment_bench_breakdown']})",
            f"- **DPO Pairs Exported**: `{report.side_bonus_summary['dpo_pairs_exported']}` · "
            f"**SDPO Records Exported**: `{report.side_bonus_summary['sdpo_records_exported']}`",
            f"- **RLVR Reward Separation**: admitted mean=`{report.side_bonus_summary['rlvr_mean_admitted_reward']:+.3f}` "
            f"vs rejected mean=`{report.side_bonus_summary['rlvr_mean_rejected_reward']:+.3f}`",
        ]
    )
    return "\n".join(lines) + "\n"
