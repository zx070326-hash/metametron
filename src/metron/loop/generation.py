"""Unified Cross-Generation Evolution Coordinator (`metron.loop.generation`, <= 275 lines)."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
import hashlib, inspect, json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import metron.actor.memory_hooks as _mh  # noqa: F401
from metron.actor.inner_harness import InnerSolveResult, init_base_inner_harness, load_inner_harness_instance, route_inner_harness
from metron.actor.memory_hooks import post_solve_memory_hook, pre_oracle_hook, pre_solve_hook
from metron.actor.router import route_from_certificates
from metron.core.harbor import HarborTaskSpec, harbor_report_to_candidate_record
from metron.dualpack.laws import commons_hash
from metron.evolution.outer_evolver import MetaEpisodeRecord, save_meta_episode
from metron.evolution.outer_harness import OuterHarnessOptimizer, OuterProposalResult, classify_recurring_problem, reproject_and_recertify
from metron.evolution.outer_templates import init_outer_harness_v0, load_router_policy_module
from metron.kernel.archive import MetronArchive, RatchetDecision, TraceView, check_incubation_stepping_stone, check_inner_ratchet
from metron.kernel.qd_pool import check_sequential_paired_ratchet, compute_behavioral_niche, select_orthogonal_focus_tasks
from metron.loop.oracle_cascade import RedLineGuardedOracle, attempt_qd_crossover as _attempt_qd_crossover, build_batch_cluster_brief_map as _cluster_briefs, build_task_context as _task_ctx, collect_uncompiled_clusters as _collect_uncompiled_clusters, evaluate_heterogeneity_and_challenger as _eval_het  # noqa: E501
from metron.loop.oracle_cascade import commons_fingerprint as _commons_fp, invoke_substrate_recorder as _call_substrate_recorder, paired_task_metrics as _paired_metrics, record_generation_telemetry as _record_telemetry, sync_lawbook_disk as _sync_lawbook  # noqa: E501
from metron.loop.sleep_consolidation import SleepTriggerConfig, compact_anchor_tasks, record_generation_sleep_signals, run_sleep_consolidation
from metron.verifier.evolver import VerifierEvolver
from metron.verifier.hybrid import EvolvingVerifier
from metron.verifier.schema import CandidateRecord, HumanFeedback, VerifierCertificate, VerifierSnapshot

@dataclass(frozen=True)
class GenerationConfig:
    """Configuration & role-isolated substrate callbacks for `run_generation` / `run_generations`."""
    domain_id: str = "metamaterials"; max_calls: int = 10; timeout_sec: float = 600.0; eval_seed: int = 0  # noqa: E702
    codex_model: str = "gpt-6.2-sol"; reasoning_effort: str = "high"; codex_bin: str | None = None  # noqa: E702
    min_incubation_margin_gain: float = 0.25; max_incubating: int = 3; ttl_generations: int = 2; scratch_compile_min_occurrences: int = 3  # noqa: E702
    propose_outer: bool = True; evolve_outer: bool = False; enable_recertification: bool = True; enable_metadecomp_router: bool = True; enable_sleep: bool = True  # noqa: E702
    max_outer_proposals_per_gen: int = 1; paired_confirm_min_tasks: int = 1; enable_lf_cascade: bool = True; enable_crossover: bool = True; enable_telemetry: bool = True  # noqa: E702
    low_fid_fn: Callable[..., dict[str, Any]] | None = None; fidelity_router: Any | None = None; conformal_calibrator: Any | None = None  # noqa: E702
    sandbox_policy: Any | None = None; agent_backend: Any | None = None; enable_compute_routing: bool = False; fast_model: str | None = None; heterogeneity_config: Any | None = None; challenger_backend: Any | None = None  # noqa: E702
    sleep_config: SleepTriggerConfig = SleepTriggerConfig(); commons_dir: Path | None = None; lawbook: Any | None = None  # noqa: E702
    rescale_verify_fn: Callable[..., dict[str, Any]] | None = None; task_generator_fn: Callable[[int], Sequence[HarborTaskSpec]] | None = None  # noqa: E702
    substrate_recorder_fn: Callable[..., Mapping[str, Any]] | None = None; s_star_committer_fn: Callable[[Sequence[Mapping[str, Any]], int], Sequence[Mapping[str, Any]]] | None = None  # noqa: E702
    claim_committer_fn: Callable[[Sequence[Mapping[str, Any]], int], Sequence[Mapping[str, Any]]] | None = None; view_exporter_fn: Callable[[int], Any] | None = None  # noqa: E702
    sleep_governance_fn: Callable[[int, MetronArchive, Any], Mapping[str, Any] | None] | None = None; meta_proposer_fn: Callable[..., str | None] | None = None  # noqa: E702

@dataclass(frozen=True)
class GenerationRecord:
    """Complete white-box record of one phase-locked generation (`Gen g`)."""
    generation_index: int; verifier_before: str; verifier_after: str; verifier_digest: str; verifier_adopted: bool  # noqa: E702
    verifier_phase_locked: bool; commons_phase_locked: bool; task_ids: tuple[str, ...]; short_circuited_task_ids: tuple[str, ...]  # noqa: E702
    warm_started_task_ids: tuple[str, ...]; red_line_blocked_count: int; total_oracle_calls: int  # noqa: E702
    active_skills_selected: dict[str, str | None]; skill_attributions: dict[str, str]; compilable_scratch_clusters: tuple[dict[str, Any], ...]  # noqa: E702
    substrate_witnesses_added: int; substrate_s_star_updates: tuple[dict[str, Any], ...]; outer_parent_branch: str | None  # noqa: E702
    outer_proposal: OuterProposalResult | None; trunk_ratchet: RatchetDecision | None; incubation_decision: RatchetDecision | None  # noqa: E702
    branch_outcome: str; active_trunk_branch: str; incubating_branches: tuple[str, ...]; expired_incubating_branches: tuple[str, ...]  # noqa: E702
    casebook_change_id: str | None; casebook_verdict: str | None; exported_view_path: str | None  # noqa: E702
    sleep_governance_report: dict[str, Any] | None = field(default=None); active_outer_id: str = "outer_v0"  # noqa: E702
    lf_calls_saved: int = 0; substrate_claims_heard: tuple[dict[str, Any], ...] = (); signal_route_verdict: str = "ADMITTED"; heterogeneity_regime: str = "NORMAL_SCIENCE"  # noqa: E702
    def to_dict(self) -> dict[str, Any]:
        _d = lambda x: x.to_dict() if x is not None else None  # noqa: E731
        return {**asdict(self), "outer_proposal": _d(self.outer_proposal), "trunk_ratchet": _d(self.trunk_ratchet), "incubation_decision": _d(self.incubation_decision)}

def _solve_task(archive: MetronArchive, task: HarborTaskSpec, branch_id: str, ev: EvolvingVerifier, cfg: GenerationConfig, run_tag: str, runner_fn: Callable[..., Mapping[str, Any]] | None, *, use_memory_short_circuit: bool = True) -> tuple[InnerSolveResult, VerifierCertificate, TraceView, int, int]:
    _sync_lawbook(cfg.lawbook)
    inst, wdir = load_inner_harness_instance(archive, branch_id), archive.root / "work" / run_tag / task.task_id
    guarded = RedLineGuardedOracle(task, cfg.lawbook, max_calls=cfg.max_calls, commons_dir=cfg.commons_dir, fidelity_router=cfg.fidelity_router, low_fid_fn=cfg.low_fid_fn, enable_lf_cascade=cfg.enable_lf_cascade, conformal_calibrator=cfg.conformal_calibrator)
    eff_runner = runner_fn
    if runner_fn is not None:
        params = inspect.signature(runner_fn).parameters; var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())  # noqa: E702
        if var_kw or "guarded_oracle" in params or "eval_seed" in params:
            eff_runner = lambda **kw: runner_fn(**kw, **{k: v for k, v in (("guarded_oracle", guarded), ("eval_seed", cfg.eval_seed)) if var_kw or k in params})  # noqa: E731
    s_params = inspect.signature(inst.solve).parameters; s_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in s_params.values()); has_asc = s_varkw or "allow_short_circuit" in s_params  # noqa: E702
    if not use_memory_short_circuit and not has_asc and cfg.lawbook is not None:
        pre_solve_hook(task, cfg.lawbook, wdir, **({"allow_short_circuit": False} if "allow_short_circuit" in inspect.signature(pre_solve_hook).parameters else {}))
    cf_path = getattr(cfg.conformal_calibrator, "path", None)
    opt_kw = {k: v for k, v in (("allow_short_circuit", use_memory_short_circuit), ("eval_seed", cfg.eval_seed), ("sandbox_policy", cfg.sandbox_policy), ("agent_backend", cfg.agent_backend), ("conformal_state_path", cf_path), ("enable_compute_routing", cfg.enable_compute_routing), ("fast_model", cfg.fast_model)) if (s_varkw or k in s_params) and (k != "allow_short_circuit" or has_asc)}
    res = inst.solve(task, work_dir=wdir, max_calls=cfg.max_calls, timeout_sec=cfg.timeout_sec, codex_model=cfg.codex_model, reasoning_effort=cfg.reasoning_effort, codex_bin=cfg.codex_bin, runner_fn=eff_runner, lawbook=cfg.lawbook if (use_memory_short_circuit or has_asc) else None, rescale_verify_fn=cfg.rescale_verify_fn if use_memory_short_circuit else None, **opt_kw)
    rep = dict(res.best_report or {})
    if res.best_candidate is not None and not res.metadata.get("short_circuited"):
        gate = pre_oracle_hook(res.best_candidate, _task_ctx(task, cfg.lawbook, cfg.commons_dir), cfg.lawbook)
        if not gate["allowed"] and not rep.get("blocked_by_red_line"):
            guarded.red_line_blocks += 1; rep = {"passed": False, "blocked_by_red_line": True, "primary_score": 0.0, "min_margin": -1.0, "reasons": [gate["reason"]]}  # noqa: E702
            res = InnerSolveResult(**{**res.__dict__, "passed": False, "best_min_margin": -1.0, "best_primary_score": 0.0, "best_report": rep})
        elif not rep:
            rep = guarded.evaluate(res.best_candidate)
            res = InnerSolveResult(**{**res.__dict__, "passed": bool(rep.get("passed")), "calls_used": guarded.oracle.calls_used, "best_min_margin": rep.get("min_margin"), "best_primary_score": rep.get("primary_score"), "best_report": rep})
    rep = rep or {"passed": res.passed, "primary_score": res.best_primary_score, "min_margin": res.best_min_margin}
    cand_map = res.best_candidate if isinstance(res.best_candidate, Mapping) else ({"design": res.best_candidate} if res.best_candidate is not None else {})
    cert = ev.evaluate(harbor_report_to_candidate_record(task, cand_map, rep))
    tv = archive.save_trace(run_tag, task.task_id, trajectory_jsonl=res.trajectory_jsonl, mcp_ledger_jsonl=res.mcp_ledger_jsonl, certificate={**cert.to_dict(), "domain_id": task.domain_id, "oracle_report": rep}, workspace_dir=wdir, calls_used=res.calls_used, max_calls=cfg.max_calls, wall_sec=res.wall_sec, timed_out=res.timed_out)
    return res, cert, tv, max(guarded.red_line_blocks, int(res.metadata.get("red_line_blocks", 0) or 0)), guarded.lf_calls_saved

def run_generation(
    archive: MetronArchive, config: GenerationConfig, *, generation_index: int, verifier: VerifierSnapshot,
    active_branch_id: str = "base_v0", active_outer_id: str = "outer_v0", frontier_tasks: Sequence[HarborTaskSpec] | None = None,
    anchor_tasks: Sequence[HarborTaskSpec] = (), new_human_feedback: Sequence[HumanFeedback] = (),
    prior_human_feedback: Sequence[HumanFeedback] = (), feedback_candidates: Mapping[str, CandidateRecord] = {},
    physics_residuals: Sequence[Mapping[str, Any]] = (), outer_optimizer: OuterHarnessOptimizer | None = None,
    verifier_compiler: Callable[..., Any] | None = None, runner_fn: Callable[..., Mapping[str, Any]] | None = None,
) -> tuple[VerifierSnapshot, str, GenerationRecord]:
    """Execute ONE complete phase-locked generation (`Gen g`: Phase 1..6)."""
    init_base_inner_harness(archive, aligned_verifier_digest=verifier.digest); init_outer_harness_v0(archive)  # noqa: E702
    v_adopted, active_v = False, verifier
    if new_human_feedback or physics_residuals:
        v_res = VerifierEvolver(rule_compiler=verifier_compiler).evolve(verifier, new_feedback=new_human_feedback, prior_feedback=prior_human_feedback, candidates=feedback_candidates, physics_residuals=physics_residuals)
        active_v, v_adopted = v_res.active_snapshot, v_res.adopted
        if v_adopted:
            archive.save_verifier_snapshot(active_v, domain_cluster=config.domain_id)
            if config.enable_recertification: reproject_and_recertify(archive, verifier, active_v, historical_candidates=feedback_candidates)  # noqa: E701
    if active_branch_id != "base_v0" and (lin_act := archive.latest_node_states(kind="inner_harness").get(active_branch_id)) is not None and lin_act.status.upper() == "STALE":
        active_branch_id = "base_v0"
    lock_reg = (config.s_star_committer_fn is not None) or (config.claim_committer_fn is not None)
    locked_v_digest, locked_c_fp = active_v.digest, _commons_fp(config.commons_dir, lock_frontier=lock_reg)
    ev, router_mod = EvolvingVerifier(active_v), load_router_policy_module(archive.outer_harnesses_dir / active_outer_id)
    if not (tasks := list(frontier_tasks if frontier_tasks is not None else (config.task_generator_fn(generation_index) if config.task_generator_fn else ()))):
        raise ValueError(f"Generation {generation_index} received zero frontier tasks.")

    base_res, base_certs, base_tvs, sel_skills, skill_attrs, short_ids, warm_ids, s_updates, pending_s, pending_claims, used_bids = {}, {}, {}, {}, {}, [], [], [], [], [], [active_branch_id]
    rl_blocks = lf_saved = oracle_calls = witnesses_added = 0
    for t in tasks:
        bid = route_inner_harness(archive, t, active_verifier_digest=locked_v_digest, router_policy_module=router_mod).selected_branch_id if config.enable_metadecomp_router else active_branch_id
        used_bids.append(bid)
        res, cert, tv, rlb, lfs = _solve_task(archive, t, bid, ev, config, f"g{generation_index}_base", runner_fn, use_memory_short_circuit=True)
        base_res[t.task_id], base_certs[t.task_id], base_tvs[t.task_id] = res, cert, tv
        rl_blocks, lf_saved, oracle_calls = rl_blocks + rlb, lf_saved + lfs, oracle_calls + res.calls_used
        short_ids.extend([t.task_id] if res.metadata.get("short_circuited") else []); warm_ids.extend([t.task_id] if "warm_start.json" in res.workspace_files else [])  # noqa: E702
        sel_skills[t.task_id], skill_attrs[t.task_id] = res.metadata.get("active_skill_id"), str(res.metadata.get("skill_outcome") or "not_triggered")
        if config.substrate_recorder_fn is not None and not res.metadata.get("short_circuited"):
            rep_sub = {**dict(res.best_report or {}), **({"falsified_skills": [sel_skills[t.task_id]]} if (not res.passed and sel_skills[t.task_id]) else {})}
            sub_out = _call_substrate_recorder(config.substrate_recorder_fn, t, res.best_candidate, rep_sub, generation_index, archive.root / "work" / f"g{generation_index}_base" / t.task_id)
            witnesses_added += int(bool(sub_out.get("witness_added", False)))
            s_updates.extend(dict(u) for u in (sub_out.get("s_star_updates") or ())); pending_s.extend(dict(u) for u in (sub_out.get("pending_s_star") or ())); pending_claims.extend(dict(u) for u in (sub_out.get("pending_claims") or ()))  # noqa: E702
    post_solve_memory_hook(_sync_lawbook(config.lawbook))
    clusters = _collect_uncompiled_clusters(archive, used_bids, min_occurrences=config.scratch_compile_min_occurrences)
    sig_route = route_from_certificates(list(base_certs.values()))

    uncovered = [t for t in tasks if t.task_id not in short_ids]
    outer_parent, outer_prop, trunk_ratch, inc_dec, outcome, next_trunk, cb_id, cb_verdict, het_regime = None, None, None, None, "SKIPPED", active_branch_id, None, None, "NORMAL_SCIENCE"
    opt = outer_optimizer or OuterHarnessOptimizer(archive, outer_id=active_outer_id, model=config.codex_model, reasoning_effort=config.reasoning_effort, codex_bin=config.codex_bin)
    if opt.outer_id != active_outer_id and (archive.outer_harnesses_dir / active_outer_id).is_dir():
        opt.outer_id, opt.outer_dir = active_outer_id, archive.outer_harnesses_dir / active_outer_id
    if config.propose_outer and uncovered and (any(not base_certs[t.task_id].passed for t in uncovered) or clusters or sig_route.target_substrate is not None):
        prob_map = {t.task_id: classify_recurring_problem(base_certs[t.task_id].to_dict(), skill_attribution={"state": skill_attrs[t.task_id], "skill_id": sel_skills[t.task_id]}, compilable_clusters=clusters) for t in uncovered}
        cluster_briefs, focus_list = _cluster_briefs(tasks, base_res, base_certs, skill_attributions=skill_attrs, selected_skills=sel_skills, prob_map=prob_map), select_orthogonal_focus_tasks(uncovered, base_certs, problem_by_task=prob_map, max_k=config.max_outer_proposals_per_gen)
        het_out = _eval_het(archive, generation_index=generation_index, aligned_verifier_digest=locked_v_digest, focus_task=focus_list[0], incumbent_branch_id=next_trunk, incumbent_res=base_res[focus_list[0].task_id], incumbent_cert=base_certs[focus_list[0].task_id], solve_challenger_fn=lambda cb, bk, cm: _solve_task(archive, focus_list[0], cb, ev, GenerationConfig(**{**config.__dict__, "agent_backend": (bk if bk is not None else config.agent_backend), "codex_model": (cm or config.codex_model)}), f"g{generation_index}_challenger", (None if bk is not None else runner_fn), use_memory_short_circuit=False), cfg=config)
        het_regime, oracle_calls, rl_blocks, lf_saved = str(het_out["regime"]), oracle_calls + int(het_out["oracle_calls"]), rl_blocks + int(het_out["red_line_blocks"]), lf_saved + int(het_out["lf_calls_saved"])
        for f_idx, focus_t in enumerate(focus_list):
            f_sp = focus_t.metadata.get("spec") if isinstance(focus_t.metadata.get("spec"), Mapping) else None
            niche_k = compute_behavioral_niche(focus_t.domain_id, prob_map.get(focus_t.task_id, ""), f_sp)
            cur_parent = (het_out["escape_parent"] if (f_idx == 0 and het_out["challenger_won"] and het_out["escape_parent"]) else archive.select_outer_parent_branch(next_trunk, domain_cluster=focus_t.domain_id, aligned_verifier_digest=locked_v_digest, niche_key=(niche_k if len(focus_list) > 1 else "")))
            p_skills = len(load_inner_harness_instance(archive, cur_parent).collect_active_skills())
            attr_info = {"state": skill_attrs[focus_t.task_id], "skill_id": sel_skills[focus_t.task_id], "available_skills": p_skills, "had_skills": p_skills > 0}
            sub_id, cand_tag = (f"sub_g{generation_index}_{focus_t.domain_id[:16]}" if f_idx == 0 else f"sub_g{generation_index}_{focus_t.domain_id[:13]}_n{f_idx}"), (f"g{generation_index}_cand" if f_idx == 0 else f"g{generation_index}_n{f_idx}_cand")
            prop_i = opt.propose_and_preverify(parent_branch_id=cur_parent, sub_branch_id=sub_id, trace_view=(het_out["escape_tv"] if (f_idx == 0 and het_out["challenger_won"] and het_out["escape_tv"] is not None) else base_tvs[focus_t.task_id]), certificate=(het_out["escape_cert"] if (f_idx == 0 and het_out["challenger_won"] and het_out["escape_cert"] is not None) else base_certs[focus_t.task_id]), task_spec=focus_t, aligned_verifier_digest=locked_v_digest, verifier_snapshot=active_v, skill_attribution=attr_info, compilable_clusters=clusters, single_task_episode=True, batch_cluster_brief=cluster_briefs.get(focus_t.task_id, ""), heterogeneity_directive=str(het_out.get("directive") or ""))
            b_sc, b_mg, t2_b = base_certs[focus_t.task_id].composite_score, base_res[focus_t.task_id].best_min_margin, not bool(base_certs[focus_t.task_id].t2_failed_predicates)
            if f_idx == 0 or outcome != "PROMOTED_ACTIVE":
                outer_parent, outer_prop = cur_parent, prop_i
            if prop_i.pre_verified and prop_i.branch_dir:
                c_res, c_cert, _, rlb_c, lfs_c = _solve_task(archive, focus_t, sub_id, ev, config, cand_tag, runner_fn, use_memory_short_circuit=False)
                rl_blocks, lf_saved, oracle_calls, anc_b, anc_a = rl_blocks + rlb_c, lf_saved + lfs_c, oracle_calls + c_res.calls_used, {}, {}
                for at in anchor_tasks:
                    rb, cb, _, rlb_ab, lfs_ab = _solve_task(archive, at, next_trunk, ev, config, f"g{generation_index}_anc_b", runner_fn, use_memory_short_circuit=False)
                    ra, ca, _, rlb_aa, lfs_aa = _solve_task(archive, at, sub_id, ev, config, f"g{generation_index}_anc_a", runner_fn, use_memory_short_circuit=False)
                    oracle_calls, rl_blocks, lf_saved = oracle_calls + rb.calls_used + ra.calls_used, rl_blocks + rlb_ab + rlb_aa, lf_saved + lfs_ab + lfs_aa
                    anc_b[at.task_id], anc_a[at.task_id] = _paired_metrics(rb, cb, config), _paired_metrics(ra, ca, config)
                t_base_m, cand_m = _paired_metrics(base_res[focus_t.task_id], base_certs[focus_t.task_id], config), _paired_metrics(c_res, c_cert, config)
                if config.paired_confirm_min_tasks > 1 and len(uncovered) > 1:
                    extra_ts = [ut for ut in uncovered if ut.task_id != focus_t.task_id][: max(1, config.paired_confirm_min_tasks)]
                    pairs = [(t_base_m, cand_m)]
                    for ut in extra_ts:
                        ur, uc, _, urlb, ulfs = _solve_task(archive, ut, sub_id, ev, config, f"{cand_tag}_cf", runner_fn, use_memory_short_circuit=False)
                        oracle_calls, rl_blocks, lf_saved = oracle_calls + ur.calls_used, rl_blocks + urlb, lf_saved + ulfs
                        pairs.append((_paired_metrics(base_res[ut.task_id], base_certs[ut.task_id], config), _paired_metrics(ur, uc, config)))
                    ratch_i = check_sequential_paired_ratchet(pairs, anc_b, anc_a, min_confirm_tasks=config.paired_confirm_min_tasks)
                else:
                    ratch_i = check_inner_ratchet(t_base_m, cand_m, anc_b, anc_a)
                if ratch_i.adopted:
                    archive.promote_trunk_branch(sub_id, generation=generation_index, score=c_cert.composite_score, cost=float(c_res.calls_used), summary=ratch_i.reason)
                    next_trunk, outcome, trunk_ratch, outer_parent, outer_prop = sub_id, "PROMOTED_ACTIVE", ratch_i, cur_parent, prop_i
                    if config.substrate_recorder_fn is not None and c_res.passed:
                        sub_out = _call_substrate_recorder(config.substrate_recorder_fn, focus_t, c_res.best_candidate, c_res.best_report, generation_index, archive.root / "work" / cand_tag / focus_t.task_id)
                        witnesses_added += int(bool(sub_out.get("witness_added", False)))
                        s_updates.extend(dict(u) for u in (sub_out.get("s_star_updates") or ())); pending_s.extend(dict(u) for u in (sub_out.get("pending_s_star") or ())); pending_claims.extend(dict(u) for u in (sub_out.get("pending_claims") or ()))  # noqa: E702
                    out_i = "PROMOTED_ACTIVE"
                else:
                    if trunk_ratch is None: trunk_ratch = ratch_i  # noqa: E701
                    ref_m = dict(t_base_m)
                    if cur_parent != next_trunk:
                        p_res, p_cert, _, rlb_p, lfs_p = _solve_task(archive, focus_t, cur_parent, ev, config, f"g{generation_index}_inc_p", runner_fn, use_memory_short_circuit=False)
                        rl_blocks, lf_saved, oracle_calls = rl_blocks + rlb_p, lf_saved + lfs_p, oracle_calls + p_res.calls_used
                        if p_res.best_min_margin is not None: ref_m = _paired_metrics(p_res, p_cert, config)  # noqa: E701
                    inc_i = check_incubation_stepping_stone(ref_m, cand_m, min_margin_gain=config.min_incubation_margin_gain)
                    if inc_dec is None or inc_i.adopted: inc_dec = inc_i  # noqa: E701
                    if inc_i.adopted and ratch_i.fgt_count == 0:
                        archive.admit_incubating_branch(sub_id, generation=generation_index, min_margin=c_res.best_min_margin, margin_gain=float(inc_i.details.get("margin_gain") or 0.0), ttl_generations=config.ttl_generations, max_incubating=config.max_incubating, cost=float(c_res.calls_used), summary=inc_i.reason, aligned_verifier_digest=locked_v_digest, niche_key=niche_k)
                        out_i = "ADMITTED_INCUBATING"
                        if outcome != "PROMOTED_ACTIVE": outcome = "ADMITTED_INCUBATING"  # noqa: E701
                    else:
                        archive._set_inner_branch_status(sub_id, "REJECTED", score=c_cert.composite_score, cost=float(c_res.calls_used), summary=ratch_i.reason)
                        out_i = "REJECTED"
                        if outcome == "SKIPPED": outcome = "REJECTED"  # noqa: E701
                d_mg, d_sc, adopted = (round(c_res.best_min_margin - b_mg, 6) if (c_res.best_min_margin is not None and b_mg is not None) else 0.0), round(c_cert.composite_score - b_sc, 6), out_i == "PROMOTED_ACTIVE"
                ch, out_rec = opt.record_casebook_evaluation(prop_i, adopted_trunk=adopted, admitted_incubating=(out_i == "ADMITTED_INCUBATING"), ratchet_reason=(inc_i.reason if out_i == "ADMITTED_INCUBATING" else ratch_i.reason), delta_margin=d_mg, delta_score=d_sc, run_id=f"gen_{generation_index}")
                save_meta_episode(archive, MetaEpisodeRecord(opt.outer_id, f"meta_g{generation_index}_{focus_t.task_id}", focus_t.task_id, focus_t.domain_id, sub_id, True, prop_i.repair_attempts, prop_i.caught_errors, adopted, b_sc, c_cert.composite_score, d_sc, b_mg, c_res.best_min_margin, d_mg, t2_b, not bool(c_cert.t2_failed_predicates), c_res.calls_used, config.max_calls, c_res.timed_out, round(prop_i.outer_wall_sec + c_res.wall_sec, 2), MetaEpisodeRecord.compute_phantom_edit(pre_verify_passed=True, calls_used=c_res.calls_used, delta_score=d_sc, inner_adopted=adopted), oob_count=c_res.oob_count, notes=out_i))
                cb_id, cb_verdict = str(ch["id"]), str(out_rec["verdict"])
            else:
                if outcome == "SKIPPED": outcome = "REJECTED"  # noqa: E701
                ch, out_rec = opt.record_casebook_evaluation(prop_i, adopted_trunk=False, admitted_incubating=False, ratchet_reason=prop_i.error or "verse_rejected", run_id=f"gen_{generation_index}")
                save_meta_episode(archive, MetaEpisodeRecord(opt.outer_id, f"meta_g{generation_index}_{focus_t.task_id}", focus_t.task_id, focus_t.domain_id, sub_id, False, prop_i.repair_attempts, prop_i.caught_errors, False, b_sc, b_sc, 0.0, b_mg, b_mg, 0.0, t2_b, False, 0, config.max_calls, False, round(prop_i.outer_wall_sec, 2), False, notes="VERSE_REJECTED"))
                cb_id, cb_verdict = str(ch["id"]), str(out_rec["verdict"])

    if config.propose_outer and config.enable_crossover and uncovered and outcome != "PROMOTED_ACTIVE":
        xo = _attempt_qd_crossover(archive, opt, generation_index=generation_index, domain_id=config.domain_id, aligned_verifier_digest=locked_v_digest, active_trunk=next_trunk, focus_task=uncovered[0], uncovered_tasks=uncovered, anchor_tasks=anchor_tasks, base_tvs=base_tvs, base_certs=base_certs, verifier_snapshot=active_v, solve_fn=lambda t, b, tag: _solve_task(archive, t, b, ev, config, tag, runner_fn, use_memory_short_circuit=False), cfg=config)
        oracle_calls, rl_blocks, lf_saved = oracle_calls + xo["oracle_calls"], rl_blocks + xo["red_line_blocks"], lf_saved + xo["lf_calls_saved"]
        if xo["adopted"]: next_trunk, outcome, trunk_ratch = xo["branch_id"], "PROMOTED_ACTIVE", xo["ratchet"]  # noqa: E701
    v_locked = (ev.snapshot.digest == locked_v_digest) and all(c.verifier_digest == locked_v_digest for c in base_certs.values())
    c_locked = (_commons_fp(config.commons_dir, lock_frontier=lock_reg) == locked_c_fp) if config.commons_dir is not None else True
    if config.s_star_committer_fn is not None and (pending_s or s_updates):
        s_updates = [dict(u) for u in (config.s_star_committer_fn(pending_s or s_updates, generation_index) or ())]
    claims_heard = tuple(dict(u) for u in (config.claim_committer_fn(pending_claims, generation_index) or ())) if (config.claim_committer_fn is not None and pending_claims) else ()
    if claims_heard: _sync_lawbook(config.lawbook)  # noqa: E701
    expired = archive.expire_incubating_branches(generation_index, default_ttl_generations=config.ttl_generations)
    record_generation_sleep_signals(generation_index, archive, active_branch_id=active_branch_id, next_trunk_id=next_trunk, uncovered_task_ids=[t.task_id for t in uncovered], base_results=base_res, selected_skills=sel_skills, skill_attributions=skill_attrs, max_calls=config.max_calls, aligned_verifier_digest=locked_v_digest, active_outer_id=active_outer_id, evolve_outer=config.evolve_outer, cfg=config.sleep_config)
    view_out = config.view_exporter_fn(generation_index) if config.view_exporter_fn is not None else None

    def _anc_eval(bid: str, anc_ts: Sequence[HarborTaskSpec]) -> dict[str, dict[str, Any]]:
        nonlocal oracle_calls, rl_blocks, lf_saved
        out_m: dict[str, dict[str, Any]] = {}
        for at in anc_ts:
            ra, ca, _, rlb_a, lfs_a = _solve_task(archive, at, bid, ev, config, f"g{generation_index}_sleep_{bid[:12]}", runner_fn, use_memory_short_circuit=False)
            oracle_calls, rl_blocks, lf_saved, out_m[at.task_id] = oracle_calls + ra.calls_used, rl_blocks + rlb_a, lf_saved + lfs_a, _paired_metrics(ra, ca, config)
        return out_m

    def _mval_eval(cand_oid: str, mv_before: Sequence[MetaEpisodeRecord]) -> list[MetaEpisodeRecord]:
        nonlocal oracle_calls, rl_blocks, lf_saved
        vt = next((t for t in (*uncovered, *tasks, *anchor_tasks) if mv_before and t.task_id == mv_before[0].task_id), (uncovered[-1] if uncovered else tasks[-1]))
        b_r, b_c, b_tv = (base_res[vt.task_id], base_certs[vt.task_id], base_tvs[vt.task_id]) if vt.task_id in base_res else _solve_task(archive, vt, active_branch_id, ev, config, f"g{generation_index}_mval_b", runner_fn, use_memory_short_circuit=False)[:3]
        c_opt, m_sub = OuterHarnessOptimizer(archive, outer_id=cand_oid, model=config.codex_model, reasoning_effort=config.reasoning_effort, codex_bin=config.codex_bin, proposer_fn=opt.proposer_fn), f"mval_{cand_oid}_g{generation_index}"
        mp = c_opt.propose_and_preverify(parent_branch_id=active_branch_id, sub_branch_id=m_sub, trace_view=b_tv, certificate=b_c, task_spec=vt, aligned_verifier_digest=locked_v_digest, verifier_snapshot=active_v, single_task_episode=True)
        if not (mp.pre_verified and mp.branch_dir):
            ep_f = MetaEpisodeRecord(cand_oid, m_sub, vt.task_id, vt.domain_id, m_sub, False, mp.repair_attempts, mp.caught_errors, False, b_c.composite_score, b_c.composite_score, 0.0, b_r.best_min_margin, b_r.best_min_margin, 0.0, not bool(b_c.t2_failed_predicates), False, 0, config.max_calls, False, round(mp.outer_wall_sec, 2), False, split="meta_val")
            save_meta_episode(archive, ep_f); return [ep_f]  # noqa: E702
        mr, mc, _, rlb_m, lfs_m = _solve_task(archive, vt, m_sub, ev, config, f"g{generation_index}_mval_{cand_oid}", runner_fn, use_memory_short_circuit=False)
        oracle_calls, rl_blocks, lf_saved, mratch = oracle_calls + mr.calls_used, rl_blocks + rlb_m, lf_saved + lfs_m, check_inner_ratchet(_paired_metrics(b_r, b_c, config), _paired_metrics(mr, mc, config))
        archive._set_inner_branch_status(m_sub, "STALE", extra_meta={"stale_reason": "meta_val_ephemeral_probe"})
        dsc, dmg = round(mc.composite_score - b_c.composite_score, 6), (round(mr.best_min_margin - b_r.best_min_margin, 6) if (mr.best_min_margin is not None and b_r.best_min_margin is not None) else 0.0)
        ep_a = MetaEpisodeRecord(cand_oid, m_sub, vt.task_id, vt.domain_id, m_sub, True, mp.repair_attempts, mp.caught_errors, mratch.adopted, b_c.composite_score, mc.composite_score, dsc, b_r.best_min_margin, mr.best_min_margin, dmg, not bool(b_c.t2_failed_predicates), not bool(mc.t2_failed_predicates), mr.calls_used, config.max_calls, mr.timed_out, round(mp.outer_wall_sec + mr.wall_sec, 2), MetaEpisodeRecord.compute_phantom_edit(pre_verify_passed=True, calls_used=mr.calls_used, delta_score=dsc, inner_adopted=mratch.adopted), oob_count=mr.oob_count, split="meta_val")
        save_meta_episode(archive, ep_a); return [ep_a]  # noqa: E702

    raw_sleep = config.sleep_governance_fn(generation_index, archive, config.lawbook) if config.sleep_governance_fn is not None else (run_sleep_consolidation(generation_index, archive, config.lawbook, active_branch_id=next_trunk, active_outer_id=active_outer_id, anchor_tasks=anchor_tasks, anchor_eval_fn=_anc_eval if anchor_tasks else None, evolve_outer=config.evolve_outer, meta_proposer_fn=config.meta_proposer_fn, meta_val_eval_fn=_mval_eval if config.evolve_outer else None, codex_model=config.codex_model, reasoning_effort=config.reasoning_effort, codex_bin=config.codex_bin, cfg=config.sleep_config) if config.enable_sleep else None)
    sleep_out, next_outer = (dict(raw_sleep) if raw_sleep is not None else None), active_outer_id
    if sleep_out and sleep_out.get("triggered"):
        if sleep_out.get("consolidated_branch_id"): next_trunk = str(sleep_out["consolidated_branch_id"])  # noqa: E701
        if sleep_out.get("active_outer_id"): next_outer = str(sleep_out["active_outer_id"])  # noqa: E701
    inc_now = tuple(str(m["branch_id"]) for m in archive.list_incubating_branches(aligned_verifier_digest=locked_v_digest))
    rec = GenerationRecord(generation_index, verifier.version_id, active_v.version_id, locked_v_digest, v_adopted, v_locked, c_locked, tuple(t.task_id for t in tasks), tuple(short_ids), tuple(warm_ids), rl_blocks, oracle_calls, sel_skills, skill_attrs, tuple(clusters), witnesses_added, tuple(s_updates), outer_parent, outer_prop, trunk_ratch, inc_dec, outcome, next_trunk, inc_now, expired, cb_id, cb_verdict, str(view_out) if view_out is not None else None, sleep_out, next_outer, lf_saved, claims_heard, sig_route.dominant_verdict, het_regime)
    if config.enable_telemetry: _record_telemetry(archive, rec, domain_id=config.domain_id, model=config.codex_model, base_certs=base_certs, wall_sec=sum(float(r.wall_sec or 0.0) for r in base_res.values()))  # noqa: E701
    return active_v, next_trunk, rec

def run_generations(archive: MetronArchive, config: GenerationConfig, *, num_generations: int = 2, initial_verifier: VerifierSnapshot | None = None, initial_active_branch: str = "base_v0", active_outer_id: str = "outer_v0", outer_optimizer: OuterHarnessOptimizer | None = None, verifier_compiler: Callable[..., Any] | None = None, runner_fn: Callable[..., Mapping[str, Any]] | None = None, per_generation_inputs: Mapping[int, Mapping[str, Any]] | None = None) -> tuple[GenerationRecord, ...]:
    """Drive multi-generation closed-loop evolution (`Gen 1 -> Gen 2 -> ... -> Gen G`)."""
    cur_v, cur_branch, cur_outer, accum_fb, records, auto_anc, comp_ids = (initial_verifier or VerifierSnapshot("V0", 0, None)), initial_active_branch, active_outer_id, [], [], [], None
    for g in range(1, max(1, int(num_generations)) + 1):
        gin = dict((per_generation_inputs or {}).get(g) or {})
        ft = list(gin["frontier_tasks"]) if gin.get("frontier_tasks") is not None else list(config.task_generator_fn(g) if config.task_generator_fn else ())
        new_fb, raw_anc = list(gin.get("new_human_feedback") or ()), tuple(gin["anchor_tasks"] if gin.get("anchor_tasks") is not None else auto_anc)
        eff_anc = (tuple(t for t in raw_anc if t.task_id in comp_ids) or raw_anc) if (comp_ids and raw_anc) else raw_anc
        cur_v, cur_branch, rec = run_generation(archive, config, generation_index=g, verifier=cur_v, active_branch_id=cur_branch, active_outer_id=cur_outer, frontier_tasks=ft, anchor_tasks=eff_anc, new_human_feedback=new_fb, prior_human_feedback=tuple(accum_fb), feedback_candidates=gin.get("feedback_candidates") or {}, physics_residuals=tuple(gin.get("physics_residuals") or ()), outer_optimizer=outer_optimizer, verifier_compiler=verifier_compiler, runner_fn=runner_fn)
        cur_outer = rec.active_outer_id
        for t in ft:
            if t.task_id not in rec.short_circuited_task_ids and any((archive.traces_dir / rt / t.task_id / "certificate.json").is_file() and bool(json.loads((archive.traces_dir / rt / t.task_id / "certificate.json").read_text("utf-8")).get("passed")) for rt in (f"g{g}_base", *([f"g{g}_cand", *(f"g{g}_n{i}_cand" for i in range(1, 5))] if rec.branch_outcome == "PROMOTED_ACTIVE" else []))):
                auto_anc.append(t)
        _, auto_anc = compact_anchor_tasks(auto_anc, config.lawbook, max_anchors=config.sleep_config.max_anchors)
        if rec.sleep_governance_report and rec.sleep_governance_report.get("triggered") and rec.sleep_governance_report.get("compacted_anchor_ids"):
            comp_ids = set(rec.sleep_governance_report["compacted_anchor_ids"])
        if rec.verifier_adopted: accum_fb.extend(fb for fb in new_fb if not fb.is_held_out_eval)  # noqa: E701
        records.append(rec)
    return tuple(records)
