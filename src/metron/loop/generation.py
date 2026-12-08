"""Unified Cross-Generation Evolution Coordinator (`metron.loop.generation`, <= 275 lines)."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
import hashlib, inspect, json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import metron.actor.memory_hooks as _mh
from metron.actor.inner_harness import InnerSolveResult, init_base_inner_harness, load_inner_harness_instance, route_inner_harness
from metron.actor.memory_hooks import post_solve_memory_hook, pre_oracle_hook, pre_solve_hook
from metron.actor.skill_contract import detect_compilable_scratch_cluster
from metron.core.harbor import BudgetedHarborOracle, HarborTaskSpec, harbor_report_to_candidate_record
from metron.dualpack.laws import commons_hash
from metron.evolution.outer_evolver import MetaEpisodeRecord, save_meta_episode
from metron.evolution.outer_harness import OuterHarnessOptimizer, OuterProposalResult, reproject_and_recertify
from metron.evolution.outer_templates import init_outer_harness_v0, load_router_policy_module
from metron.kernel.archive import MetronArchive, RatchetDecision, TraceView, check_incubation_stepping_stone, check_inner_ratchet
from metron.loop.sleep_consolidation import SleepTriggerConfig, _is_aux_run, _promoted_gens, _tgen, compact_anchor_tasks, record_generation_sleep_signals, run_sleep_consolidation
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
    sleep_config: SleepTriggerConfig = SleepTriggerConfig(); commons_dir: Path | None = None; lawbook: Any | None = None  # noqa: E702
    rescale_verify_fn: Callable[..., dict[str, Any]] | None = None; task_generator_fn: Callable[[int], Sequence[HarborTaskSpec]] | None = None  # noqa: E702
    substrate_recorder_fn: Callable[[HarborTaskSpec, Any, Mapping[str, Any], int], Mapping[str, Any]] | None = None
    s_star_committer_fn: Callable[[Sequence[Mapping[str, Any]], int], Sequence[Mapping[str, Any]]] | None = None
    view_exporter_fn: Callable[[int], Any] | None = None; sleep_governance_fn: Callable[[int, MetronArchive, Any], Mapping[str, Any] | None] | None = None  # noqa: E702
    meta_proposer_fn: Callable[..., str | None] | None = None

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
    def to_dict(self) -> dict[str, Any]:
        _d = lambda x: x.to_dict() if x is not None else None  # noqa: E731
        return {**asdict(self), "outer_proposal": _d(self.outer_proposal), "trunk_ratchet": _d(self.trunk_ratchet), "incubation_decision": _d(self.incubation_decision)}

def _task_ctx(task: HarborTaskSpec, lawbook: Any | None = None, commons_dir: Path | None = None) -> dict[str, Any]:
    coord_fn = getattr(_mh, "compute_local_task_coordinates", None)
    coords = dict(coord_fn(task, lawbook=lawbook, commons_dir=commons_dir)) if callable(coord_fn) else {}
    return {"domain_id": task.domain_id, "track": task.track, "metadata": dict(task.metadata), "spec": task.metadata.get("spec"), "coords": coords, "commons_dir": commons_dir}

def _commons_fp(commons_dir: Path | None, *, lock_frontier: bool = False) -> str:
    if commons_dir is None: return ""  # noqa: E701
    reg = commons_dir / "laws" / "REGISTRY.json"
    return f"{commons_hash(commons_dir)}:{hashlib.sha256(reg.read_bytes()).hexdigest()[:16] if (lock_frontier and reg.is_file()) else ''}"

class RedLineGuardedOracle:
    """Phase 3c `pre_oracle_hook` gate wrapping `BudgetedHarborOracle` (`0` Oracle cost on `red_line` violation)."""
    def __init__(self, task: HarborTaskSpec, lawbook: Any | None, *, max_calls: int = 10, commons_dir: Path | None = None) -> None:
        self.task, self.lawbook, self.commons_dir, self.red_line_blocks, self.oracle = task, lawbook, commons_dir, 0, BudgetedHarborOracle(task, max_oracle_calls=max_calls)
    def evaluate(self, candidate: Any) -> dict[str, Any]:
        gate = pre_oracle_hook(candidate, _task_ctx(self.task, self.lawbook, self.commons_dir), self.lawbook)
        if not gate["allowed"]:
            self.red_line_blocks += 1
            return {"passed": False, "blocked_by_red_line": True, "reason": gate["reason"], "counterexample": gate["counterexample"], "primary_score": 0.0, "min_margin": -1.0, "reasons": [str(gate["reason"])]}
        return self.oracle.evaluate(candidate if isinstance(candidate, Mapping) else {"design": candidate})

def _paired_metrics(res: InnerSolveResult, cert: VerifierCertificate, cfg: GenerationConfig) -> dict[str, Any]:
    return {"passed": cert.passed, "composite_score": cert.composite_score, "primary_score": res.best_primary_score if res.best_primary_score is not None else cert.composite_score, "min_margin": res.best_min_margin, "oob_count": res.oob_count, "verifier_digest": cert.verifier_digest, "eval_seed": int(res.metadata.get("eval_seed", cfg.eval_seed)), "max_calls": cfg.max_calls, "sample_count": int(res.metadata.get("sample_count", 1)), "is_pass_at_n": bool(res.metadata.get("is_pass_at_n", False))}

def _collect_uncompiled_clusters(archive: MetronArchive, branch_ids: Sequence[str], *, min_occurrences: int = 3) -> list[dict[str, Any]]:
    wr, pg = archive.root / "work", _promoted_gens(archive)
    if not wr.is_dir(): return []  # noqa: E701
    scripts: list[Path] = []
    for p in sorted(wr.rglob("*.py")):
        rel = p.relative_to(wr).parts
        if not p.is_file() or "scratch" not in rel or "__pycache__" in rel or len(rel) < 3 or _is_aux_run(rtag := rel[0]) or (rtag.endswith("_cand") and _tgen(rtag, {}) not in pg): continue  # noqa: E701
        if (cp := archive.traces_dir / rtag / rel[1] / "certificate.json").is_file() and not bool((c := json.loads(cp.read_text("utf-8"))).get("passed") or (c.get("oracle_report") or {}).get("passed")): continue  # noqa: E701
        scripts.append(p)
    t_paths = list({tp.resolve() for bid in dict.fromkeys(branch_ids) for tp in load_inner_harness_instance(archive, bid).collect_active_files("tools").values()})
    comp = detect_compilable_scratch_cluster(t_paths, min_occurrences=1) if t_paths else []
    c_fps, c_nms = {c["fingerprint"] for c in comp}, ({n for c in comp for n in c["function_names"]} | {p.stem for p in t_paths})
    return [c for c in detect_compilable_scratch_cluster(scripts, min_occurrences=min_occurrences) if c["fingerprint"] not in c_fps and c["suggested_tool_name"] not in c_nms]

def _sync_lawbook(lb: Any) -> Any:
    if isinstance(p := getattr(lb, "path", None), Path) and p.is_file() and isinstance(getattr(lb, "_cards", None), list):
        lb._cards = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lb

def _solve_task(archive: MetronArchive, task: HarborTaskSpec, branch_id: str, ev: EvolvingVerifier, cfg: GenerationConfig, run_tag: str, runner_fn: Callable[..., Mapping[str, Any]] | None, *, use_memory_short_circuit: bool = True) -> tuple[InnerSolveResult, VerifierCertificate, TraceView, int]:
    _sync_lawbook(cfg.lawbook)
    inst, wdir = load_inner_harness_instance(archive, branch_id), archive.root / "work" / run_tag / task.task_id
    guarded, eff_runner = RedLineGuardedOracle(task, cfg.lawbook, max_calls=cfg.max_calls, commons_dir=cfg.commons_dir), runner_fn
    if runner_fn is not None:
        params = inspect.signature(runner_fn).parameters; var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())  # noqa: E702
        if var_kw or "guarded_oracle" in params or "eval_seed" in params:
            eff_runner = lambda **kw: runner_fn(**kw, **{k: v for k, v in (("guarded_oracle", guarded), ("eval_seed", cfg.eval_seed)) if var_kw or k in params})  # noqa: E731
    s_params = inspect.signature(inst.solve).parameters; s_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in s_params.values()); has_asc = s_varkw or "allow_short_circuit" in s_params  # noqa: E702
    if not use_memory_short_circuit and not has_asc and cfg.lawbook is not None:
        pre_solve_hook(task, cfg.lawbook, wdir, **({"allow_short_circuit": False} if "allow_short_circuit" in inspect.signature(pre_solve_hook).parameters else {}))
    extra_kw = {**({"allow_short_circuit": use_memory_short_circuit} if has_asc else {}), **({"eval_seed": cfg.eval_seed} if (s_varkw or "eval_seed" in s_params) else {})}
    res = inst.solve(task, work_dir=wdir, max_calls=cfg.max_calls, timeout_sec=cfg.timeout_sec, codex_model=cfg.codex_model, reasoning_effort=cfg.reasoning_effort, codex_bin=cfg.codex_bin, runner_fn=eff_runner, lawbook=cfg.lawbook if (use_memory_short_circuit or has_asc) else None, rescale_verify_fn=cfg.rescale_verify_fn if use_memory_short_circuit else None, **extra_kw)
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
    return res, cert, tv, max(guarded.red_line_blocks, int(res.metadata.get("red_line_blocks", 0) or 0))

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
    locked_v_digest, locked_c_fp = active_v.digest, _commons_fp(config.commons_dir, lock_frontier=(config.s_star_committer_fn is not None))
    ev, router_mod = EvolvingVerifier(active_v), load_router_policy_module(archive.outer_harnesses_dir / active_outer_id)
    if not (tasks := list(frontier_tasks if frontier_tasks is not None else (config.task_generator_fn(generation_index) if config.task_generator_fn else ()))):
        raise ValueError(f"Generation {generation_index} received zero frontier tasks.")

    base_res, base_certs, base_tvs, sel_skills, skill_attrs, short_ids, warm_ids, s_updates, pending_s, used_bids = {}, {}, {}, {}, {}, [], [], [], [], [active_branch_id]
    rl_blocks = oracle_calls = witnesses_added = 0
    for t in tasks:
        bid = route_inner_harness(archive, t, active_verifier_digest=locked_v_digest, router_policy_module=router_mod).selected_branch_id if config.enable_metadecomp_router else active_branch_id
        used_bids.append(bid)
        res, cert, tv, rlb = _solve_task(archive, t, bid, ev, config, f"g{generation_index}_base", runner_fn, use_memory_short_circuit=True)
        base_res[t.task_id], base_certs[t.task_id], base_tvs[t.task_id] = res, cert, tv
        rl_blocks, oracle_calls = rl_blocks + rlb, oracle_calls + res.calls_used
        short_ids.extend([t.task_id] if res.metadata.get("short_circuited") else []); warm_ids.extend([t.task_id] if "warm_start.json" in res.workspace_files else [])  # noqa: E702
        sel_skills[t.task_id], skill_attrs[t.task_id] = res.metadata.get("active_skill_id"), str(res.metadata.get("skill_outcome") or "not_triggered")
        if config.substrate_recorder_fn is not None and not res.metadata.get("short_circuited"):
            rep_sub = {**dict(res.best_report or {}), **({"falsified_skills": [sel_skills[t.task_id]]} if (not res.passed and sel_skills[t.task_id]) else {})}
            sub_out = dict(config.substrate_recorder_fn(t, res.best_candidate, rep_sub, generation_index) or {})
            witnesses_added += int(bool(sub_out.get("witness_added", False)))
            s_updates.extend(dict(u) for u in (sub_out.get("s_star_updates") or ())); pending_s.extend(dict(u) for u in (sub_out.get("pending_s_star") or ()))  # noqa: E702
    post_solve_memory_hook(_sync_lawbook(config.lawbook))
    clusters = _collect_uncompiled_clusters(archive, used_bids, min_occurrences=config.scratch_compile_min_occurrences)

    uncovered = [t for t in tasks if t.task_id not in short_ids]
    outer_parent, outer_prop, trunk_ratch, inc_dec, outcome, next_trunk, cb_id, cb_verdict = None, None, None, None, "SKIPPED", active_branch_id, None, None
    opt = outer_optimizer or OuterHarnessOptimizer(archive, outer_id=active_outer_id, model=config.codex_model, reasoning_effort=config.reasoning_effort, codex_bin=config.codex_bin)
    if opt.outer_id != active_outer_id and (archive.outer_harnesses_dir / active_outer_id).is_dir():
        opt.outer_id, opt.outer_dir = active_outer_id, archive.outer_harnesses_dir / active_outer_id
    if config.propose_outer and uncovered and (any(not base_certs[t.task_id].passed for t in uncovered) or clusters):
        focus_t = next((t for t in uncovered if not base_certs[t.task_id].passed), uncovered[0])
        outer_parent = archive.select_outer_parent_branch(next_trunk, domain_cluster=focus_t.domain_id, aligned_verifier_digest=locked_v_digest)
        p_skills = len(load_inner_harness_instance(archive, outer_parent).collect_active_skills())
        attr_info, sub_id = {"state": skill_attrs[focus_t.task_id], "skill_id": sel_skills[focus_t.task_id], "available_skills": p_skills, "had_skills": p_skills > 0}, f"sub_g{generation_index}_{focus_t.domain_id[:16]}"
        outer_prop = opt.propose_and_preverify(parent_branch_id=outer_parent, sub_branch_id=sub_id, trace_view=base_tvs[focus_t.task_id], certificate=base_certs[focus_t.task_id], task_spec=focus_t, aligned_verifier_digest=locked_v_digest, verifier_snapshot=active_v, skill_attribution=attr_info, compilable_clusters=clusters, single_task_episode=True)
        b_sc, b_mg, t2_b = base_certs[focus_t.task_id].composite_score, base_res[focus_t.task_id].best_min_margin, not bool(base_certs[focus_t.task_id].t2_failed_predicates)
        if outer_prop.pre_verified and outer_prop.branch_dir:
            c_res, c_cert, _, rlb_c = _solve_task(archive, focus_t, sub_id, ev, config, f"g{generation_index}_cand", runner_fn, use_memory_short_circuit=False)
            rl_blocks, oracle_calls, anc_b, anc_a = rl_blocks + rlb_c, oracle_calls + c_res.calls_used, {}, {}
            for at in anchor_tasks:
                rb, cb, _, rlb_ab = _solve_task(archive, at, next_trunk, ev, config, f"g{generation_index}_anc_b", runner_fn, use_memory_short_circuit=False)
                ra, ca, _, rlb_aa = _solve_task(archive, at, sub_id, ev, config, f"g{generation_index}_anc_a", runner_fn, use_memory_short_circuit=False)
                oracle_calls, rl_blocks = oracle_calls + rb.calls_used + ra.calls_used, rl_blocks + rlb_ab + rlb_aa
                anc_b[at.task_id], anc_a[at.task_id] = _paired_metrics(rb, cb, config), _paired_metrics(ra, ca, config)
            t_base_m, cand_m = _paired_metrics(base_res[focus_t.task_id], base_certs[focus_t.task_id], config), _paired_metrics(c_res, c_cert, config)
            trunk_ratch = check_inner_ratchet(t_base_m, cand_m, anc_b, anc_a)
            if trunk_ratch.adopted:
                archive.promote_trunk_branch(sub_id, generation=generation_index, score=c_cert.composite_score, cost=float(c_res.calls_used), summary=trunk_ratch.reason)
                next_trunk, outcome = sub_id, "PROMOTED_ACTIVE"
                if config.substrate_recorder_fn is not None and c_res.passed:
                    sub_out = dict(config.substrate_recorder_fn(focus_t, c_res.best_candidate, c_res.best_report, generation_index) or {})
                    witnesses_added += int(bool(sub_out.get("witness_added", False)))
                    s_updates.extend(dict(u) for u in (sub_out.get("s_star_updates") or ())); pending_s.extend(dict(u) for u in (sub_out.get("pending_s_star") or ()))  # noqa: E702
            else:
                ref_m = dict(t_base_m)
                if outer_parent != next_trunk:
                    p_res, p_cert, _, rlb_p = _solve_task(archive, focus_t, outer_parent, ev, config, f"g{generation_index}_inc_p", runner_fn, use_memory_short_circuit=False)
                    rl_blocks, oracle_calls = rl_blocks + rlb_p, oracle_calls + p_res.calls_used
                    if p_res.best_min_margin is not None: ref_m = _paired_metrics(p_res, p_cert, config)  # noqa: E701
                inc_dec = check_incubation_stepping_stone(ref_m, cand_m, min_margin_gain=config.min_incubation_margin_gain)
                if inc_dec.adopted and trunk_ratch.fgt_count == 0:
                    archive.admit_incubating_branch(sub_id, generation=generation_index, min_margin=c_res.best_min_margin, margin_gain=float(inc_dec.details.get("margin_gain") or 0.0), ttl_generations=config.ttl_generations, max_incubating=config.max_incubating, cost=float(c_res.calls_used), summary=inc_dec.reason, aligned_verifier_digest=locked_v_digest)
                    outcome = "ADMITTED_INCUBATING"
                else: archive._set_inner_branch_status(sub_id, "REJECTED", score=c_cert.composite_score, cost=float(c_res.calls_used), summary=trunk_ratch.reason); outcome = "REJECTED"  # noqa: E701,E702
            d_mg, d_sc, adopted = (round(c_res.best_min_margin - b_mg, 6) if (c_res.best_min_margin is not None and b_mg is not None) else 0.0), round(c_cert.composite_score - b_sc, 6), outcome == "PROMOTED_ACTIVE"
            ch, out_rec = opt.record_casebook_evaluation(outer_prop, adopted_trunk=adopted, admitted_incubating=(outcome == "ADMITTED_INCUBATING"), ratchet_reason=(inc_dec.reason if outcome == "ADMITTED_INCUBATING" and inc_dec else trunk_ratch.reason), delta_margin=d_mg, delta_score=d_sc, run_id=f"gen_{generation_index}")
            save_meta_episode(archive, MetaEpisodeRecord(opt.outer_id, f"meta_g{generation_index}_{focus_t.task_id}", focus_t.task_id, focus_t.domain_id, sub_id, True, outer_prop.repair_attempts, outer_prop.caught_errors, adopted, b_sc, c_cert.composite_score, d_sc, b_mg, c_res.best_min_margin, d_mg, t2_b, not bool(c_cert.t2_failed_predicates), c_res.calls_used, config.max_calls, c_res.timed_out, round(outer_prop.outer_wall_sec + c_res.wall_sec, 2), MetaEpisodeRecord.compute_phantom_edit(pre_verify_passed=True, calls_used=c_res.calls_used, delta_score=d_sc, inner_adopted=adopted), oob_count=c_res.oob_count, notes=outcome))
            cb_id, cb_verdict = str(ch["id"]), str(out_rec["verdict"])
        else:
            outcome = "REJECTED"
            ch, out_rec = opt.record_casebook_evaluation(outer_prop, adopted_trunk=False, admitted_incubating=False, ratchet_reason=outer_prop.error or "verse_rejected", run_id=f"gen_{generation_index}")
            save_meta_episode(archive, MetaEpisodeRecord(opt.outer_id, f"meta_g{generation_index}_{focus_t.task_id}", focus_t.task_id, focus_t.domain_id, sub_id, False, outer_prop.repair_attempts, outer_prop.caught_errors, False, b_sc, b_sc, 0.0, b_mg, b_mg, 0.0, t2_b, False, 0, config.max_calls, False, round(outer_prop.outer_wall_sec, 2), False, notes="VERSE_REJECTED"))
            cb_id, cb_verdict = str(ch["id"]), str(out_rec["verdict"])

    v_locked = (ev.snapshot.digest == locked_v_digest) and all(c.verifier_digest == locked_v_digest for c in base_certs.values())
    c_locked = (_commons_fp(config.commons_dir, lock_frontier=(config.s_star_committer_fn is not None)) == locked_c_fp) if config.commons_dir is not None else True
    if config.s_star_committer_fn is not None and (pending_s or s_updates):
        s_updates = [dict(u) for u in (config.s_star_committer_fn(pending_s or s_updates, generation_index) or ())]
    expired = archive.expire_incubating_branches(generation_index, default_ttl_generations=config.ttl_generations)
    record_generation_sleep_signals(generation_index, archive, active_branch_id=active_branch_id, next_trunk_id=next_trunk, uncovered_task_ids=[t.task_id for t in uncovered], base_results=base_res, selected_skills=sel_skills, skill_attributions=skill_attrs, max_calls=config.max_calls, aligned_verifier_digest=locked_v_digest, active_outer_id=active_outer_id, evolve_outer=config.evolve_outer, cfg=config.sleep_config)
    view_out = config.view_exporter_fn(generation_index) if config.view_exporter_fn is not None else None

    def _anc_eval(bid: str, anc_ts: Sequence[HarborTaskSpec]) -> dict[str, dict[str, Any]]:
        nonlocal oracle_calls, rl_blocks
        out_m: dict[str, dict[str, Any]] = {}
        for at in anc_ts:
            ra, ca, _, rlb_a = _solve_task(archive, at, bid, ev, config, f"g{generation_index}_sleep_{bid[:12]}", runner_fn, use_memory_short_circuit=False)
            oracle_calls, rl_blocks, out_m[at.task_id] = oracle_calls + ra.calls_used, rl_blocks + rlb_a, _paired_metrics(ra, ca, config)
        return out_m

    def _mval_eval(cand_oid: str, mv_before: Sequence[MetaEpisodeRecord]) -> list[MetaEpisodeRecord]:
        nonlocal oracle_calls, rl_blocks
        vt = next((t for t in (*uncovered, *tasks, *anchor_tasks) if mv_before and t.task_id == mv_before[0].task_id), (uncovered[-1] if uncovered else tasks[-1]))
        b_r, b_c, b_tv = (base_res[vt.task_id], base_certs[vt.task_id], base_tvs[vt.task_id]) if vt.task_id in base_res else _solve_task(archive, vt, active_branch_id, ev, config, f"g{generation_index}_mval_b", runner_fn, use_memory_short_circuit=False)[:3]
        c_opt, m_sub = OuterHarnessOptimizer(archive, outer_id=cand_oid, model=config.codex_model, reasoning_effort=config.reasoning_effort, codex_bin=config.codex_bin, proposer_fn=opt.proposer_fn), f"mval_{cand_oid}_g{generation_index}"
        mp = c_opt.propose_and_preverify(parent_branch_id=active_branch_id, sub_branch_id=m_sub, trace_view=b_tv, certificate=b_c, task_spec=vt, aligned_verifier_digest=locked_v_digest, verifier_snapshot=active_v, single_task_episode=True)
        if not (mp.pre_verified and mp.branch_dir):
            ep_f = MetaEpisodeRecord(cand_oid, m_sub, vt.task_id, vt.domain_id, m_sub, False, mp.repair_attempts, mp.caught_errors, False, b_c.composite_score, b_c.composite_score, 0.0, b_r.best_min_margin, b_r.best_min_margin, 0.0, not bool(b_c.t2_failed_predicates), False, 0, config.max_calls, False, round(mp.outer_wall_sec, 2), False, split="meta_val")
            save_meta_episode(archive, ep_f); return [ep_f]  # noqa: E702
        mr, mc, _, rlb_m = _solve_task(archive, vt, m_sub, ev, config, f"g{generation_index}_mval_{cand_oid}", runner_fn, use_memory_short_circuit=False)
        oracle_calls, rl_blocks, mratch = oracle_calls + mr.calls_used, rl_blocks + rlb_m, check_inner_ratchet(_paired_metrics(b_r, b_c, config), _paired_metrics(mr, mc, config))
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
    return active_v, next_trunk, GenerationRecord(generation_index, verifier.version_id, active_v.version_id, locked_v_digest, v_adopted, v_locked, c_locked, tuple(t.task_id for t in tasks), tuple(short_ids), tuple(warm_ids), rl_blocks, oracle_calls, sel_skills, skill_attrs, tuple(clusters), witnesses_added, tuple(s_updates), outer_parent, outer_prop, trunk_ratch, inc_dec, outcome, next_trunk, inc_now, expired, cb_id, cb_verdict, str(view_out) if view_out is not None else None, sleep_out, next_outer)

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
            if t.task_id not in rec.short_circuited_task_ids and any((archive.traces_dir / rt / t.task_id / "certificate.json").is_file() and bool(json.loads((archive.traces_dir / rt / t.task_id / "certificate.json").read_text("utf-8")).get("passed")) for rt in (f"g{g}_base", *([f"g{g}_cand"] if rec.branch_outcome == "PROMOTED_ACTIVE" else []))):
                auto_anc.append(t)
        _, auto_anc = compact_anchor_tasks(auto_anc, config.lawbook, max_anchors=config.sleep_config.max_anchors)
        if rec.sleep_governance_report and rec.sleep_governance_report.get("triggered") and rec.sleep_governance_report.get("compacted_anchor_ids"):
            comp_ids = set(rec.sleep_governance_report["compacted_anchor_ids"])
        if rec.verifier_adopted: accum_fb.extend(fb for fb in new_fb if not fb.is_held_out_eval)  # noqa: E701
        records.append(rec)
    return tuple(records)
