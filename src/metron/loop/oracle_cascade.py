"""Layer 4 Three-Stage Speculative Verification Cascade (`metron.loop.oracle_cascade`, <= 190 lines).

Cascades every candidate evaluation through three cost-ordered epistemic gates:
  - Stage 1 (0 sim, 0 Oracle calls): Deductive `pre_oracle_hook` (`LawBook` `red_line` physical bounds).
  - Stage 2 (ms LF sim, 0 Oracle calls): Conformal `HarborFidelityRouter` (`SAFE_REJECT_LF` when provably
    infeasible `lf_margin + U_conformal < -safety_buffer`).
  - Stage 3 (1 metered Oracle call): Frozen high-fidelity `BudgetedHarborOracle`, with online `(LF, HF)`
    conformal residual calibration and exportable `physics_residuals` for Phase-1 `VerifierEvolver`.
"""
from __future__ import annotations

import hashlib, inspect, json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import metron.actor.memory_hooks as _mh
from metron.actor.inner_harness import InnerSolveResult, load_inner_harness_instance
from metron.actor.live_probes import PersistentConformalCalibrator
from metron.actor.memory_hooks import pre_oracle_hook
from metron.actor.skill_contract import detect_compilable_scratch_cluster
from metron.core.harbor import BudgetedHarborOracle, HarborTaskSpec
from metron.dualpack.casebook import Casebook
from metron.dualpack.laws import commons_hash
from metron.evolution.crossover import (
    check_crossover_joint_ratchet,
    select_crossover_parents,
    synthesize_batch_failure_clusters,
)
from metron.evolution.heterogeneity import (
    HeterogeneityConfig,
    detect_heterogeneity_trigger,
    run_challenger_duel,
)
from metron.kernel.archive import MetronArchive
from metron.loop.sleep_consolidation import _is_aux_run, _promoted_gens, _tgen
from metron.loop.telemetry import EvolutionTelemetryLedger, compute_generation_economics
from metron.verifier.fidelity_router import EvaluatorFn, HarborFidelityRouter
from metron.verifier.schema import VerifierCertificate


def commons_fingerprint(commons_dir: Path | None, *, lock_frontier: bool = False) -> str:
    if commons_dir is None: return ""  # noqa: E701
    reg = commons_dir / "laws" / "REGISTRY.json"
    return f"{commons_hash(commons_dir)}:{hashlib.sha256(reg.read_bytes()).hexdigest()[:16] if (lock_frontier and reg.is_file()) else ''}"


def paired_task_metrics(res: InnerSolveResult, cert: VerifierCertificate, cfg: Any) -> dict[str, Any]:
    return {"passed": cert.passed, "composite_score": cert.composite_score, "primary_score": res.best_primary_score if res.best_primary_score is not None else cert.composite_score, "min_margin": res.best_min_margin, "oob_count": res.oob_count, "verifier_digest": cert.verifier_digest, "eval_seed": int(res.metadata.get("eval_seed", cfg.eval_seed)), "max_calls": cfg.max_calls, "sample_count": int(res.metadata.get("sample_count", 1)), "is_pass_at_n": bool(res.metadata.get("is_pass_at_n", False))}


def sync_lawbook_disk(lb: Any) -> Any:
    if isinstance(p := getattr(lb, "path", None), Path) and p.is_file() and isinstance(getattr(lb, "_cards", None), list):
        lb._cards = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lb


def invoke_substrate_recorder(fn: Callable[..., Mapping[str, Any]], t: HarborTaskSpec, cand: Any, rep: Mapping[str, Any], g: int, wdir: Path) -> dict[str, Any]:
    try:
        ps = inspect.signature(fn).parameters
        if "work_dir" in ps or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ps.values()):
            return dict(fn(t, cand, rep, g, work_dir=wdir) or {})
    except (TypeError, ValueError): pass  # noqa: E701
    return dict(fn(t, cand, rep, g) or {})


def build_task_context(task: HarborTaskSpec, lawbook: Any | None = None, commons_dir: Path | None = None) -> dict[str, Any]:
    coord_fn = getattr(_mh, "compute_local_task_coordinates", None)
    coords = dict(coord_fn(task, lawbook=lawbook, commons_dir=commons_dir)) if callable(coord_fn) else {}
    return {
        "domain_id": task.domain_id,
        "track": task.track,
        "metadata": dict(task.metadata),
        "spec": task.metadata.get("spec"),
        "coords": coords,
        "commons_dir": commons_dir,
        "task_spec": task,
    }


class RedLineGuardedOracle:
    """Three-Stage Speculative Oracle Cascade: Deductive `red_line` -> Conformal LF Gate -> Metered `TaskOracle`."""

    def __init__(
        self,
        task: HarborTaskSpec,
        lawbook: Any | None,
        *,
        max_calls: int = 10,
        commons_dir: Path | None = None,
        fidelity_router: HarborFidelityRouter | None = None,
        low_fid_fn: EvaluatorFn | None = None,
        enable_lf_cascade: bool = True,
        conformal_calibrator: PersistentConformalCalibrator | None = None,
    ) -> None:
        self.task = task
        self.lawbook = lawbook
        self.commons_dir = commons_dir
        self.conformal_calibrator = conformal_calibrator
        self.red_line_blocks: int = 0
        self.lf_calls_saved: int = 0
        self.observed_residuals: list[dict[str, Any]] = []
        self.oracle = BudgetedHarborOracle(task, max_oracle_calls=max_calls)

        if fidelity_router is not None:
            self.fidelity_router: HarborFidelityRouter | None = fidelity_router
        elif enable_lf_cascade and low_fid_fn is not None:
            self.fidelity_router = HarborFidelityRouter(
                low_fid_fn=low_fid_fn, allow_safe_admit=False, min_calibration_samples=3
            )
        elif enable_lf_cascade and getattr(task, "task_dir", None) is not None and Path(task.task_dir).is_dir():
            self.fidelity_router = HarborFidelityRouter.from_harbor_task_dir(
                task.task_dir, allow_safe_admit=False, min_calibration_samples=3
            )
        else:
            self.fidelity_router = None

        if self.fidelity_router is not None and self.conformal_calibrator is not None:
            self.conformal_calibrator.hydrate_router(self.fidelity_router)

    def evaluate(self, candidate: Any) -> dict[str, Any]:
        cand_map = dict(candidate) if isinstance(candidate, Mapping) else {"design": candidate}

        # Stage 1: Deductive 0-cost physical red-line gate
        gate = pre_oracle_hook(candidate, build_task_context(self.task, self.lawbook, self.commons_dir), self.lawbook)
        if not gate["allowed"]:
            self.red_line_blocks += 1
            return {
                "passed": False,
                "blocked_by_red_line": True,
                "reason": gate["reason"],
                "counterexample": gate["counterexample"],
                "primary_score": 0.0,
                "min_margin": -1.0,
                "reasons": [str(gate["reason"])],
            }

        # Stage 2: Conformal Low-Fidelity Surrogate Gate (`SAFE_REJECT_LF` costs 0 Oracle calls)
        if self.fidelity_router is not None:
            dec = self.fidelity_router.route(
                cand_map, high_fid_fn=self.oracle.evaluate, invoke_oracle_on_escalate=True
            )
            if dec.oracle_replaced and dec.action == "SAFE_REJECT_LF":
                self.lf_calls_saved += 1
                return {
                    **dict(dec.effective_report),
                    "passed": False,
                    "blocked_by_low_fidelity": True,
                    "reason": dec.reason,
                    "reasons": [dec.reason],
                }
            rep = dict(dec.hf_report if dec.hf_report is not None else dec.effective_report)
            if self.conformal_calibrator is not None and dec.lf_report is not None and dec.hf_report is not None:
                self.conformal_calibrator.record_pair(
                    dec.lf_report, dec.hf_report, domain_id=self.task.domain_id, task_id=self.task.task_id
                )
            if self.fidelity_router.samples:
                s = self.fidelity_router.samples[-1]
                self.observed_residuals.append({
                    "domain_id": self.task.domain_id,
                    "task_id": self.task.task_id,
                    "margin_residual": s.margin_residual,
                    "score_residual": s.score_residual,
                    "rel_discrepancy": s.rel_discrepancy,
                    "features": dict(s.features),
                })
            return rep

        # Stage 3: Direct High-Fidelity Metered TaskOracle
        return self.oracle.evaluate(cand_map)


def collect_uncompiled_clusters(
    archive: MetronArchive,
    branch_ids: Sequence[str],
    *,
    min_occurrences: int = 3,
) -> list[dict[str, Any]]:
    """Scan accepted workspace `scratch/*.py` episodes and deduct already-compiled `tools/*.py` AST skeletons."""
    wr, pg = archive.root / "work", _promoted_gens(archive)
    if not wr.is_dir():
        return []
    scripts: list[Path] = []
    for p in sorted(wr.rglob("*.py")):
        rel = p.relative_to(wr).parts
        if (
            not p.is_file()
            or "scratch" not in rel
            or "__pycache__" in rel
            or len(rel) < 3
            or _is_aux_run(rtag := rel[0])
            or (rtag.endswith("_cand") and _tgen(rtag, {}) not in pg)
        ):
            continue
        cp = archive.traces_dir / rtag / rel[1] / "certificate.json"
        if cp.is_file():
            c = json.loads(cp.read_text("utf-8"))
            if not bool(c.get("passed") or (c.get("oracle_report") or {}).get("passed")):
                continue
        scripts.append(p)
    t_paths = list({
        tp.resolve()
        for bid in dict.fromkeys(branch_ids)
        for tp in load_inner_harness_instance(archive, bid).collect_active_files("tools").values()
    })
    comp = detect_compilable_scratch_cluster(t_paths, min_occurrences=1) if t_paths else []
    c_fps = {c["fingerprint"] for c in comp}
    c_nms = {n for c in comp for n in c["function_names"]} | {p.stem for p in t_paths}
    return [
        c for c in detect_compilable_scratch_cluster(scripts, min_occurrences=min_occurrences)
        if c["fingerprint"] not in c_fps and c["suggested_tool_name"] not in c_nms
    ]


def build_batch_cluster_brief_map(
    tasks: Sequence[HarborTaskSpec],
    results: Mapping[str, Any],
    certificates: Mapping[str, Any],
    *,
    skill_attributions: Mapping[str, str] = {},
    selected_skills: Mapping[str, str | None] = {},
    prob_map: Mapping[str, str] = {},
) -> dict[str, str]:
    """Synthesize cross-task failure-cluster Markdown briefs mapped by `task_id`."""
    clusters = synthesize_batch_failure_clusters(
        tasks, results, certificates,
        skill_attributions=skill_attributions, selected_skills=selected_skills, prob_map=prob_map,
    )
    out: dict[str, str] = {}
    for cl in clusters:
        md = cl.to_prompt_markdown()
        for tid in cl.failed_task_ids:
            out[tid] = md
    return out


def attempt_qd_crossover(
    archive: MetronArchive,
    optimizer: Any,
    *,
    generation_index: int,
    domain_id: str,
    aligned_verifier_digest: str,
    active_trunk: str,
    focus_task: HarborTaskSpec,
    uncovered_tasks: Sequence[HarborTaskSpec],
    anchor_tasks: Sequence[HarborTaskSpec],
    base_tvs: Mapping[str, Any],
    base_certs: Mapping[str, VerifierCertificate],
    verifier_snapshot: Any,
    solve_fn: Callable[..., tuple[InnerSolveResult, VerifierCertificate, Any, int, int]],
    cfg: Any,
) -> dict[str, Any]:
    """Attempt semantic QD crossover across >= 2 distinct incubating niches with joint ratchet."""
    plan = select_crossover_parents(
        archive, domain_id=domain_id, aligned_verifier_digest=aligned_verifier_digest, active_trunk=active_trunk
    )
    if plan is None:
        return {"attempted": False, "adopted": False, "oracle_calls": 0, "red_line_blocks": 0, "lf_calls_saved": 0}
    sub_id = f"sub_g{generation_index}_{domain_id[:12]}_xover"
    prop = optimizer.propose_and_preverify(
        parent_branch_id=plan.parent_a, sub_branch_id=sub_id,
        trace_view=base_tvs[focus_task.task_id], certificate=base_certs[focus_task.task_id],
        task_spec=focus_task, aligned_verifier_digest=aligned_verifier_digest,
        verifier_snapshot=verifier_snapshot, single_task_episode=True, crossover_plan=plan,
    )
    if not (prop.pre_verified and prop.branch_dir):
        return {"attempted": True, "adopted": False, "proposal": prop, "plan": plan, "oracle_calls": 0, "red_line_blocks": 0, "lf_calls_saved": 0}
    eval_ts = list(uncovered_tasks[:2]) or [focus_task]
    pa_m, pb_m, ch_m, anc_b, anc_a = {}, {}, {}, {}, {}
    oc = rlb = lfs = 0
    for t in eval_ts:
        ra, ca, _, ra_b, ra_l = solve_fn(t, plan.parent_a, f"g{generation_index}_xo_pa")
        rb, cb, _, rb_b, rb_l = solve_fn(t, plan.parent_b, f"g{generation_index}_xo_pb")
        rc, cc, _, rc_b, rc_l = solve_fn(t, sub_id, f"g{generation_index}_xo_ch")
        oc += ra.calls_used + rb.calls_used + rc.calls_used
        rlb += ra_b + rb_b + rc_b
        lfs += ra_l + rb_l + rc_l
        pa_m[t.task_id], pb_m[t.task_id], ch_m[t.task_id] = paired_task_metrics(ra, ca, cfg), paired_task_metrics(rb, cb, cfg), paired_task_metrics(rc, cc, cfg)
    for at in anchor_tasks:
        rab, cab, _, b1, l1 = solve_fn(at, active_trunk, f"g{generation_index}_xo_anc_b")
        raa, caa, _, b2, l2 = solve_fn(at, sub_id, f"g{generation_index}_xo_anc_a")
        oc, rlb, lfs = oc + rab.calls_used + raa.calls_used, rlb + b1 + b2, lfs + l1 + l2
        anc_b[at.task_id], anc_a[at.task_id] = paired_task_metrics(rab, cab, cfg), paired_task_metrics(raa, caa, cfg)
    ratch = check_crossover_joint_ratchet(pa_m, pb_m, ch_m, anchor_before=anc_b, anchor_after=anc_a)
    if ratch.adopted:
        best_sc = max((float(m.get("composite_score", 0.0)) for m in ch_m.values()), default=0.0)
        archive.promote_trunk_branch(sub_id, generation=generation_index, score=best_sc, cost=float(oc), summary=ratch.reason)
    else:
        archive._set_inner_branch_status(sub_id, "REJECTED", score=0.0, cost=float(oc), summary=ratch.reason)
    return {"attempted": True, "adopted": ratch.adopted, "branch_id": sub_id, "ratchet": ratch, "proposal": prop, "plan": plan, "oracle_calls": oc, "red_line_blocks": rlb, "lf_calls_saved": lfs}


def record_generation_telemetry(
    archive: MetronArchive,
    rec: Any,
    *,
    domain_id: str,
    model: str = "default",
    base_certs: Mapping[str, VerifierCertificate] = {},
    wall_sec: float = 0.0,
) -> dict[str, Any]:
    """Compute and append `GenerationEconomics` into `archive/telemetry.jsonl`."""
    passed_cnt = sum(1 for c in base_certs.values() if getattr(c, "passed", False))
    econ = compute_generation_economics(rec, domain_id=domain_id, model=model, wall_sec=wall_sec, passed_tasks=passed_cnt)
    EvolutionTelemetryLedger(archive).append(econ)
    return econ.to_dict()


def evaluate_heterogeneity_and_challenger(
    archive: MetronArchive,
    *,
    generation_index: int,
    aligned_verifier_digest: str,
    focus_task: HarborTaskSpec,
    incumbent_branch_id: str,
    incumbent_res: InnerSolveResult,
    incumbent_cert: VerifierCertificate,
    solve_challenger_fn: Callable[[str, Any, str | None], tuple[InnerSolveResult, VerifierCertificate, Any, int, int]],
    cfg: Any,
) -> dict[str, Any]:
    """Detect epistemic stagnation/monoculture and optionally run a tabula-rasa/alternate-backend Challenger duel."""
    het_cfg = cfg.heterogeneity_config if getattr(cfg, "heterogeneity_config", None) is not None else HeterogeneityConfig()
    econ_hist = EvolutionTelemetryLedger(archive).load()
    cb_recs = Casebook(archive.casebook_path).records()
    inc_list = archive.list_incubating_branches(aligned_verifier_digest=aligned_verifier_digest)
    sig = detect_heterogeneity_trigger(econ_hist, casebook_records=cb_recs, incubating_branches=inc_list, cfg=het_cfg)
    out: dict[str, Any] = {
        "signal": sig, "regime": sig.regime, "directive": sig.to_outer_directive(),
        "duel": None, "challenger_won": False, "escape_parent": None,
        "escape_tv": None, "escape_cert": None, "oracle_calls": 0, "red_line_blocks": 0, "lf_calls_saved": 0,
    }
    if not sig.challenger_spawn_recommended:
        return out
    extra_oc = extra_rl = extra_lf = 0

    def _run_ch(ch_branch: str, ch_bk: Any, ch_model: str | None) -> tuple[Any, Any, Any, dict[str, Any]]:
        nonlocal extra_oc, extra_rl, extra_lf
        r, c, tv, rlb, lfs = solve_challenger_fn(ch_branch, ch_bk, ch_model)
        extra_oc += r.calls_used
        extra_rl += rlb
        extra_lf += lfs
        return r, c, tv, paired_task_metrics(r, c, cfg)

    duel = run_challenger_duel(
        archive, task_spec=focus_task, incumbent_branch_id=incumbent_branch_id,
        incumbent_metrics=paired_task_metrics(incumbent_res, incumbent_cert, cfg),
        signal=sig, solve_challenger_fn=_run_ch, cfg=het_cfg,
        challenger_backend=getattr(cfg, "challenger_backend", None),
    )
    out.update({
        "duel": duel, "challenger_won": duel.challenger_won,
        "oracle_calls": extra_oc, "red_line_blocks": extra_rl, "lf_calls_saved": extra_lf,
    })
    if duel.challenger_won:
        out["escape_parent"] = duel.challenger_branch_id
        out["escape_tv"] = duel.challenger_trace_view
        out["escape_cert"] = duel.challenger_certificate
        out["directive"] = (
            out["directive"]
            + f"\n- **Challenger Agent Escape (`{duel.challenger_backend_id}`)**: Fresh `{duel.challenger_branch_id}` trajectory outperformed stagnant `{incumbent_branch_id}` ({duel.reason}); distill its orthogonal strategy."
        ).strip()
    return out
