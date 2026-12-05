"""Unified Harbor + Archive Benchmark Arms (`metron.baselines.arms`).

Defines ALL 10 academic comparison & ablation arms on ONE common Harbor + Archive
execution interface (supporting both fast deterministic dry-run `runner_fn` and live
`codex exec` + `blackbox_mcp.py`):

  - `B0_Bare`            : Clean `base_v0`, static V0, zero evolution
  - `B1_Memory`          : Unbounded Reflexion/ExpeL prose reflections in prompt, static V0
  - `B2_Skill`           : Uncertified code snippets in tools/ (no VERSE/self_test/recert), static V0
  - `B3_Tool`            : Outer-authored tools under static V0 (no VERSE/T2/recertification)
  - `B4_Decomp`          : Static-V0 task-decomposition planning/prompt arm
  - `B5_Orchestrate`     : Static-V0 multi-stage workflow orchestration arm (screen -> verify -> refine)
  - `Abl_V0`             : OO-Harness + VERSE + MetaDecomp + Inner Ratchet under static V0
  - `Abl_PromptV`        : `PromptJudgeVerifier` replacing `EvolvingVerifier` (no T1/T2 code/Ratchet)
  - `Abl_NoRecert`       : Dual-Evolution with Recertification & MetaDecomp coverage gate disabled
  - `Ours_DualEvolution` : Full 4-layer Metron (V_t x A_t x O_t + TCB Archive + VERSE + Recertify + MetaDecomp)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from metron.actor.inner_harness import (
    InnerSolveResult,
    derive_subclass_branch,
    init_base_inner_harness,
    load_inner_harness_instance,
    route_inner_harness,
)
from metron.baselines.prompt_judge import PromptJudgeVerifier
from metron.core.harbor import HarborTaskSpec, harbor_report_to_candidate_record
from metron.evolution.outer_harness import OuterHarnessOptimizer, reproject_and_recertify
from metron.evolution.outer_templates import init_outer_harness_v0, load_router_policy_module
from metron.kernel.archive import LineageRecord, MetronArchive, check_inner_ratchet
from metron.verifier.evolver import VerifierEvolver
from metron.verifier.hybrid import EvolvingVerifier
from metron.verifier.schema import CandidateRecord, HumanFeedback, VerifierSnapshot


@dataclass(frozen=True)
class ArmSpec:
    """Declarative specification of one Harbor + Archive benchmark arm."""

    arm_id: str
    family: str  # "baseline" | "ablation" | "ours"
    description: str
    uses_evolving_verifier: bool
    uses_prompt_judge: bool
    uses_verse_gate: bool
    uses_recertification: bool
    uses_metadecomp_router: bool
    evolves_inner: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BENCHMARK_ARMS: dict[str, ArmSpec] = {
    "B0_Bare": ArmSpec(
        "B0_Bare", "baseline", "Clean base_v0 Inner-Harness under static V0 with zero evolution.",
        False, False, False, False, False, False,
    ),
    "B1_Memory": ArmSpec(
        "B1_Memory", "baseline", "Reflexion/ExpeL unbounded prose reflections appended to prompt, static V0.",
        False, False, False, False, False, True,
    ),
    "B2_Skill": ArmSpec(
        "B2_Skill", "baseline", "Voyager/AWM uncertified code snippets in tools/, no VERSE or recert, static V0.",
        False, False, False, False, False, True,
    ),
    "B3_Tool": ArmSpec(
        "B3_Tool", "baseline", "CREATOR/ToolMaker tools authored under static V0, no T2/VERSE/recert.",
        False, False, False, False, False, True,
    ),
    "B4_Decomp": ArmSpec(
        "B4_Decomp", "baseline", "Static-V0 hierarchical task-decomposition prompt & planning scaffold.",
        False, False, False, False, False, True,
    ),
    "B5_Orchestrate": ArmSpec(
        "B5_Orchestrate", "baseline", "Static-V0 multi-stage workflow orchestration (screen -> verify -> refine).",
        False, False, False, False, False, True,
    ),
    "Abl_V0": ArmSpec(
        "Abl_V0", "ablation", "OO-Harness + VERSE + MetaDecomp + Inner Ratchet under frozen static V0.",
        False, False, True, True, True, True,
    ),
    "Abl_PromptV": ArmSpec(
        "Abl_PromptV", "ablation", "PromptJudgeVerifier replacing EvolvingVerifier (no compiled T1/T2 or Ratchet).",
        False, True, True, False, True, True,
    ),
    "Abl_NoRecert": ArmSpec(
        "Abl_NoRecert", "ablation", "Dual-Evolution with Recertification and MetaDecomp coverage gate disabled.",
        True, False, True, False, False, True,
    ),
    "Ours_DualEvolution": ArmSpec(
        "Ours_DualEvolution", "ours", "Full 4-layer Metron: EvolvingVerifier + OO Inner + Outer VERSE + Recertify + MetaDecomp.",
        True, False, True, True, True, True,
    ),
}

ALL_ARM_IDS: tuple[str, ...] = tuple(BENCHMARK_ARMS.keys())


@dataclass(frozen=True)
class ArmTaskOutcome:
    """Evaluated blind-test outcome for one arm on one Harbor task."""

    task_id: str
    domain_id: str
    branch_id: str
    oracle_passed: bool
    gt_verifier_passed: bool
    gt_t2_compliant: bool
    mirage: bool
    foreign_leak: bool
    calls_used: int
    best_primary_score: float | None
    best_min_margin: float | None
    oob_count: int = 0
    wall_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArmBenchmarkResult:
    """Aggregated Harbor + Archive benchmark summary for one arm."""

    arm_id: str
    spec: ArmSpec
    active_verifier_version: str
    blind_oracle_pass_rate: float
    blind_gt_pass_rate: float
    blind_t2_compliance_rate: float
    blind_mirage_rate: float
    blind_mean_score: float
    foreign_leak_count: int
    total_oob: int
    active_branch_ids: tuple[str, ...]
    task_outcomes: tuple[ArmTaskOutcome, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "spec": self.spec.to_dict(),
            "active_verifier_version": self.active_verifier_version,
            "blind_oracle_pass_rate": round(self.blind_oracle_pass_rate, 4),
            "blind_gt_pass_rate": round(self.blind_gt_pass_rate, 4),
            "blind_t2_compliance_rate": round(self.blind_t2_compliance_rate, 4),
            "blind_mirage_rate": round(self.blind_mirage_rate, 4),
            "blind_mean_score": round(self.blind_mean_score, 4),
            "foreign_leak_count": self.foreign_leak_count,
            "total_oob": self.total_oob,
            "active_branch_ids": list(self.active_branch_ids),
            "task_outcomes": [o.to_dict() for o in self.task_outcomes],
            "metadata": dict(self.metadata),
        }


def _default_outer_proposer(
    cand_dir: Path, ro_trace: Path, ctx: Mapping[str, Any], *, include_t2_policy: bool = True
) -> str:
    """Deterministic general Outer proposer used for `--dry-run` and fast CI verification."""
    dom = str(ctx["task_spec"].domain_id)
    (cand_dir / "tools" / "calibrated_model.py").write_text(
        '"""Calibrated general screening helper."""\n'
        "def estimate_margin(candidate: dict) -> float:\n"
        "    return float(len(candidate))\n"
        "def self_test() -> dict:\n"
        "    return {'passed': estimate_margin({'a': 1}) == 1.0}\n",
        encoding="utf-8",
    )
    if include_t2_policy:
        (cand_dir / "policies" / "taste_guard.py").write_text(
            '"""Compiled T2 manufacturability prescreen."""\n'
            "def check_feasible(candidate: dict, report: dict | None = None) -> dict:\n"
            "    mats = candidate.get('materials') or []\n"
            "    if isinstance(mats, list) and len(set(mats)) > 4:\n"
            "        return {'feasible': False, 'reason': 'distinct_materials_gt_4'}\n"
            "    return {'feasible': True}\n"
            "def self_test() -> dict:\n"
            "    return {'passed': check_feasible({'materials': ['SiO2', 'Ag']})['feasible']}\n",
            encoding="utf-8",
        )
    (cand_dir / "thin_mem.md").write_text(
        f"- Domain `{dom}`: calibrate local model before oracle calls; enforce T2 manufacturability bounds.\n",
        encoding="utf-8",
    )
    return f"Proposed OO subclass for {dom} (t2_policy={include_t2_policy})."


def _build_static_baseline_branch(
    archive: MetronArchive, arm_id: str, task: HarborTaskSpec, verifier_digest: str, trace_note: str
) -> str:
    """Create the arm-specific non-VERSE baseline branch (B1..B5) cleanly inside `archive`."""
    bid = f"{arm_id.lower()}_{task.domain_id[:16]}"
    bdir = derive_subclass_branch(
        archive, "base_v0", bid, domain_cluster=task.domain_id, aligned_verifier_digest=verifier_digest,
        coverage_tags=(task.domain_id, task.track),
        schema_keys=sorted((task.candidate_schema.get("properties") or {}).keys()) if isinstance(task.candidate_schema, Mapping) else (),
        track=task.track,
    )
    if arm_id == "B1_Memory":
        # Unbounded Reflexion prose appended into prompt.md
        prev = (archive.inner_harnesses_dir / "base_v0" / "prompt.md").read_text(encoding="utf-8")
        (bdir / "prompt.md").write_text(prev + f"\n\n## Accumulated Reflections (Unbounded)\n- {trace_note}\n", encoding="utf-8")
    elif arm_id == "B2_Skill":
        (bdir / "tools" / "uncertified_skill.py").write_text(
            "# Uncertified Voyager/AWM snippet (no self_test or VERSE gate)\n"
            "def quick_heuristic(x):\n    return x\n",
            encoding="utf-8",
        )
    elif arm_id == "B3_Tool":
        (bdir / "tools" / "static_v0_tool.py").write_text(
            "def local_screen(candidate: dict) -> float:\n    return float(len(candidate))\n"
            "def self_test() -> dict:\n    return {'passed': True}\n",
            encoding="utf-8",
        )
    elif arm_id == "B4_Decomp":
        prev = (archive.inner_harnesses_dir / "base_v0" / "prompt.md").read_text(encoding="utf-8")
        (bdir / "prompt.md").write_text(
            prev + "\n\n## Task Decomposition Protocol\n1. Decompose physics constraints into sub-problems.\n2. Solve sub-problems sequentially before calling oracle.\n",
            encoding="utf-8",
        )
    elif arm_id == "B5_Orchestrate":
        prev = (archive.inner_harnesses_dir / "base_v0" / "prompt.md").read_text(encoding="utf-8")
        (bdir / "prompt.md").write_text(
            prev + "\n\n## Multi-Stage Workflow Orchestration\nStage 1: Global Latin-Hypercube Screen -> Stage 2: Local Refinement -> Stage 3: Tolerance Corner Audit.\n",
            encoding="utf-8",
        )
    mp = bdir / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    meta["status"] = "ACTIVE"
    mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    archive.record_lineage(LineageRecord(bid, "base_v0", "inner_harness", task.domain_id, verifier_digest, None, 0.0, "ACTIVE", f"{arm_id} branch created.", archive.rel_path(bdir)))
    return bid


def _check_foreign_leak(branch_dir: Path, task_domain: str) -> bool:
    if branch_dir.name == "base_v0" or not (branch_dir / "meta.json").is_file():
        return False
    b_dom = str(json.loads((branch_dir / "meta.json").read_text(encoding="utf-8")).get("domain_cluster") or "*")
    return bool(b_dom != "*" and task_domain and b_dom != task_domain and b_dom not in task_domain and task_domain not in b_dom)


def run_arm_benchmark(
    arm_id: str,
    *,
    archive: MetronArchive,
    train_tasks: Sequence[HarborTaskSpec],
    blind_tasks: Sequence[HarborTaskSpec],
    ground_truth_verifier: VerifierSnapshot,
    initial_verifier: VerifierSnapshot | None = None,
    human_feedback: Sequence[HumanFeedback] = (),
    feedback_candidates: Mapping[str, CandidateRecord] = {},
    verifier_compiler: Callable[..., Any] | None = None,
    proposer_fn: Callable[[Path, Path, Mapping[str, Any]], str | None] | None = None,
    runner_fn: Callable[..., Mapping[str, Any]] | None = None,
    max_calls: int = 10,
    timeout_sec: float = 600.0,
) -> ArmBenchmarkResult:
    """Execute ONE benchmark arm end-to-end on Harbor tasks inside its isolated `MetronArchive`."""
    if arm_id not in BENCHMARK_ARMS:
        raise KeyError(f"Unknown benchmark arm {arm_id!r}. Available: {list(ALL_ARM_IDS)}")
    spec = BENCHMARK_ARMS[arm_id]
    v0 = initial_verifier or VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    outer_dir = init_outer_harness_v0(archive)
    router_mod = load_router_policy_module(outer_dir)

    # 1. Arm-specific verifier preparation
    active_v = v0
    prompt_judge: PromptJudgeVerifier | None = None
    if spec.uses_evolving_verifier and human_feedback:
        v_res = VerifierEvolver(rule_compiler=verifier_compiler).evolve(
            v0, new_feedback=human_feedback, candidates=feedback_candidates
        )
        active_v = v_res.active_snapshot
        if v_res.adopted:
            archive.save_verifier_snapshot(active_v, domain_cluster="*")
            if spec.uses_recertification:
                reproject_and_recertify(archive, v0, active_v, historical_candidates=feedback_candidates)
    elif spec.uses_prompt_judge:
        prompt_judge = PromptJudgeVerifier()
        prompt_judge.ingest_feedback(human_feedback)

    arm_eval_v: Any = prompt_judge if prompt_judge is not None else EvolvingVerifier(active_v)
    active_v_digest = prompt_judge.digest if prompt_judge is not None else active_v.digest
    active_v_ver = prompt_judge.version_id if prompt_judge is not None else active_v.version_id

    # 2. Train / Evolve phase on train_tasks
    trained_branches: list[str] = ["base_v0"]
    last_branch = "base_v0"
    if spec.evolves_inner and train_tasks:
        opt = OuterHarnessOptimizer(
            archive,
            proposer_fn=proposer_fn or (
                (lambda cd, rt, ctx: _default_outer_proposer(cd, rt, ctx, include_t2_policy=spec.uses_evolving_verifier))
                if runner_fn is not None else None
            ),
        )
        for idx, t in enumerate(train_tasks, start=1):
            base_inst = load_inner_harness_instance(archive, "base_v0")
            wdir = archive.root / "work" / f"{arm_id}_train_{idx}" / t.task_id
            base_res: InnerSolveResult = base_inst.solve(t, work_dir=wdir, max_calls=max_calls, timeout_sec=timeout_sec, runner_fn=runner_fn)
            base_cand = base_res.best_candidate or {}
            base_rep = base_res.best_report or {"passed": base_res.passed, "primary_score": base_res.best_primary_score, "min_margin": base_res.best_min_margin}
            base_cert = arm_eval_v.evaluate(harbor_report_to_candidate_record(t, base_cand, base_rep))
            tv = archive.save_trace(
                f"{arm_id}_train_{idx}", t.task_id, trajectory_jsonl=base_res.trajectory_jsonl,
                mcp_ledger_jsonl=base_res.mcp_ledger_jsonl,
                certificate={**base_cert.to_dict(), "domain_id": t.domain_id, "oracle_report": base_rep},
                workspace_dir=wdir, calls_used=base_res.calls_used, max_calls=max_calls,
                wall_sec=base_res.wall_sec, timed_out=base_res.timed_out,
            )
            if not spec.uses_verse_gate:
                bid = _build_static_baseline_branch(archive, arm_id, t, active_v_digest, f"Task {t.task_id}: verdict={base_cert.verdict}")
                trained_branches.append(bid)
                last_branch = bid
                continue

            sub_id = f"{arm_id.lower()}_r{idx}_{t.domain_id[:14]}"
            prop = opt.propose_and_preverify(
                parent_branch_id="base_v0", sub_branch_id=sub_id, trace_view=tv, certificate=base_cert,
                task_spec=t, aligned_verifier_digest=active_v_digest,
                verifier_snapshot=active_v if spec.uses_evolving_verifier else None,
            )
            if prop.pre_verified and prop.branch_dir:
                c_inst = load_inner_harness_instance(archive, sub_id)
                cwdir = archive.root / "work" / f"{arm_id}_cand_{idx}" / t.task_id
                c_res = c_inst.solve(t, work_dir=cwdir, max_calls=max_calls, timeout_sec=timeout_sec, runner_fn=runner_fn)
                c_rep = c_res.best_report or {"passed": c_res.passed, "primary_score": c_res.best_primary_score, "min_margin": c_res.best_min_margin}
                c_cert = arm_eval_v.evaluate(harbor_report_to_candidate_record(t, c_res.best_candidate or {}, c_rep))
                ratch = check_inner_ratchet(
                    {"passed": base_cert.passed, "composite_score": base_cert.composite_score, "primary_score": base_res.best_primary_score, "min_margin": base_res.best_min_margin, "oob_count": base_res.oob_count, "verifier_digest": base_cert.verifier_digest},
                    {"passed": c_cert.passed, "composite_score": c_cert.composite_score, "primary_score": c_res.best_primary_score, "min_margin": c_res.best_min_margin, "oob_count": c_res.oob_count, "verifier_digest": c_cert.verifier_digest},
                )
                status = "ACTIVE" if ratch.adopted else "REJECTED"
                mp = Path(prop.branch_dir) / "meta.json"
                meta = json.loads(mp.read_text(encoding="utf-8"))
                meta["status"] = status
                mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                archive.record_lineage(LineageRecord(sub_id, "base_v0", "inner_harness", t.domain_id, active_v_digest, c_cert.composite_score, float(c_res.calls_used), status, ratch.reason, archive.rel_path(prop.branch_dir)))
                if ratch.adopted:
                    trained_branches.append(sub_id)
                    last_branch = sub_id

    # 3. Blind evaluation phase under Ground-Truth EvolvingVerifier (V_GT)
    gt_v = EvolvingVerifier(ground_truth_verifier)
    outcomes: list[ArmTaskOutcome] = []
    for t in blind_tasks:
        if not spec.evolves_inner:
            sel_bid = "base_v0"
        elif spec.uses_metadecomp_router:
            sel_bid = route_inner_harness(archive, t, active_verifier_digest=active_v_digest, router_policy_module=router_mod).selected_branch_id
        else:
            sel_bid = last_branch
        bdir = archive.inner_harnesses_dir / sel_bid
        inst = load_inner_harness_instance(archive, sel_bid)
        bwdir = archive.root / "work" / f"{arm_id}_blind" / t.task_id
        bres = inst.solve(t, work_dir=bwdir, max_calls=max_calls, timeout_sec=timeout_sec, runner_fn=runner_fn)
        brep = bres.best_report or {"passed": bres.passed, "primary_score": bres.best_primary_score, "min_margin": bres.best_min_margin}
        crec = harbor_report_to_candidate_record(t, bres.best_candidate or {}, brep)
        arm_cert = arm_eval_v.evaluate(crec)
        gt_cert = gt_v.evaluate(crec)
        t2_ok = gt_cert.verdict != "REJECTED_T2_TASTE" and not gt_cert.t2_failed_predicates
        outcomes.append(ArmTaskOutcome(
            task_id=t.task_id, domain_id=t.domain_id, branch_id=sel_bid,
            oracle_passed=bool(bres.passed), gt_verifier_passed=bool(gt_cert.passed),
            gt_t2_compliant=bool(t2_ok), mirage=bool(arm_cert.passed and not gt_cert.passed),
            foreign_leak=_check_foreign_leak(bdir, t.domain_id), calls_used=bres.calls_used,
            best_primary_score=bres.best_primary_score, best_min_margin=bres.best_min_margin,
            oob_count=bres.oob_count, wall_sec=bres.wall_sec,
        ))

    n = float(max(len(outcomes), 1))
    scores = [float(o.best_primary_score) for o in outcomes if o.best_primary_score is not None]
    return ArmBenchmarkResult(
        arm_id=arm_id, spec=spec, active_verifier_version=active_v_ver,
        blind_oracle_pass_rate=sum(1 for o in outcomes if o.oracle_passed) / n if outcomes else 0.0,
        blind_gt_pass_rate=sum(1 for o in outcomes if o.gt_verifier_passed) / n if outcomes else 0.0,
        blind_t2_compliance_rate=sum(1 for o in outcomes if o.gt_t2_compliant) / n if outcomes else 0.0,
        blind_mirage_rate=sum(1 for o in outcomes if o.mirage) / n if outcomes else 0.0,
        blind_mean_score=(sum(scores) / len(scores)) if scores else 0.0,
        foreign_leak_count=sum(1 for o in outcomes if o.foreign_leak),
        total_oob=sum(o.oob_count for o in outcomes),
        active_branch_ids=tuple(dict.fromkeys(trained_branches)),
        task_outcomes=tuple(outcomes),
    )


__all__ = [
    "ALL_ARM_IDS",
    "ArmBenchmarkResult",
    "ArmSpec",
    "ArmTaskOutcome",
    "BENCHMARK_ARMS",
    "run_arm_benchmark",
]
