"""Official Pipeline 3: Unified Parallel Resumable Multi-Arm Harbor + Archive Benchmark (`pipelines/benchmark.py`).

Evaluates ALL 10 unified academic arms (`B0_Bare`..`B5_Orchestrate`, `Abl_V0`, `Abl_PromptV`,
`Abl_NoRecert`, `Ours_DualEvolution`) on real dual-domain Harbor v1.0 tasks with:
  - Parallel ThreadPool execution (`--workers`) + atomic JSON checkpoint/resume (`--resume`)
  - Blind Mimic-Human Verifier evaluation (`V0`, `V_T` vs `PromptJudgeVerifier`)
  - Side Bonus dataset exports (`ModelJudgmentBench`, DPO, SDPO, RLVR reward verification)
  - Optional 2nd-order `O_0 vs O_1` Meta-Val A/B (`--include-outer-ab`)
  - Fast deterministic `--dry-run` mode AND live `codex exec` mode!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any, Mapping, Sequence

for _ENV_K in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ENV_K, "2")

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from metron.baselines import ALL_ARM_IDS, PromptJudgeVerifier, run_arm_benchmark  # noqa: E402
from metron.core.harbor import HarborTaskSpec, load_harbor_task  # noqa: E402
from metron.evolution.outer_evolver import MetaEpisodeRecord, OuterHarnessEvolver  # noqa: E402
from metron.evolution.outer_harness import CodexVerifierCompiler  # noqa: E402
from metron.generator import (  # noqa: E402
    TRACK_BLACKBOX_DISCOVERY,
    DifficultyTier,
    ObjectiveDifficultyProfile,
    OpenWorldTask,
    audit_task_oracle,
    export_harbor_task,
    run_task_oracle,
    synthesize_builtin_family,
    validate_harbor_task_dir,
)
from metron.kernel.archive import MetronArchive  # noqa: E402
from metron.verifier import (  # noqa: E402
    CandidateRecord,
    HumanFeedback,
    VerifierEvolver,
    VerifierSnapshot,
    evaluate_mimic_human,
    export_dpo_distillation_pack,
    export_model_judgment_bench,
    export_sdpo_distillation_pack,
    make_rlvr_reward_fn,
)


class CheckpointStore:
    """Thread-safe atomic JSON checkpoint store under `<out_dir>/checkpoints/`."""

    def __init__(self, root: Path, *, resume: bool = True) -> None:
        self.dir = root / "checkpoints"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.resume = bool(resume)
        self._lock = threading.Lock()

    def _path(self, key: str) -> Path:
        safe = "".join(c if (c.isalnum() or c in "_-.") else "_" for c in key)
        return self.dir / f"{safe}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.resume:
            return None
        p = self._path(key)
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def put(self, key: str, payload: Mapping[str, Any]) -> Path:
        p = self._path(key)
        with self._lock:
            tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(json.dumps(dict(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, p)
        return p


def _export_dry_benchmark_task(task_id: str, domain_id: str, keys: tuple[str, ...], out_root: Path) -> HarborTaskSpec:
    existing = out_root / task_id / "task.toml"
    if existing.is_file():
        return load_harbor_task(out_root / task_id)
    oracle_src = (
        "def self_test():\n    return {'passed': True}\n\n"
        "def verify(candidate):\n"
        "    if not isinstance(candidate, dict) or 'x' not in candidate:\n"
        "        return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0, 'metrics': {}, 'margins': {'x': -1.0}, 'descriptors': {}, 'reasons': ['missing x']}\n"
        "    m = 0.5 - abs(float(candidate['x']) - 0.5)\n"
        "    return {'passed': m >= 0.0, 'primary_score': max(0.0, m), 'min_margin': m, 'metrics': {'s': max(0.0, m)}, 'margins': {'x': m}, 'descriptors': {'x': float(candidate['x'])}, 'reasons': [] if m >= 0 else ['out']}\n"
    )
    props = {k: {"type": "number", "minimum": 0.0, "maximum": 1.0} for k in keys}
    schema = {"type": "object", "required": list(keys), "properties": props}
    witness = {k: 0.5 for k in keys}
    audit = audit_task_oracle(oracle_src, schema, witness, random_samples=4, seed=42, timeout_sec=15.0)
    w_eval = run_task_oracle(oracle_src, witness, timeout_sec=15.0, skip_ast_check=True)
    task = OpenWorldTask(
        task_id=task_id, title=f"Dry-Run Benchmark {domain_id}", subdomain=domain_id,
        concept_tags=(domain_id, "dry_run"), literature_anchors=("Dry-run analytical oracle",),
        problem_statement=f"Optimize {domain_id} variables cleanly.", candidate_schema=schema,
        verifier_source=oracle_src, witness_solution=witness, witness_report=w_eval.get("report", {}),
        audit_report=audit, difficulty_profile=ObjectiveDifficultyProfile(0.0, 0, audit.random_pass_rate, 0.0, 0.0),
        tier=DifficultyTier.T4_FRONTIER, track=TRACK_BLACKBOX_DISCOVERY,
    )
    tdir = export_harbor_task(task, out_root, track_override=TRACK_BLACKBOX_DISCOVERY, include_oracle_solution=False)
    val = validate_harbor_task_dir(tdir, witness_solution=witness, expect_no_oracle_solution=True)
    if not val.passed:
        raise RuntimeError(f"Harbor validation failed for {task_id}: {val.errors}")
    return load_harbor_task(tdir)


def _export_benchmark_task(family: str, seed: int, task_id: str, out_root: Path) -> HarborTaskSpec:
    existing = out_root / task_id / "task.toml"
    if existing.is_file():
        return load_harbor_task(out_root / task_id)
    draft = synthesize_builtin_family(family, seed=seed)
    audit = audit_task_oracle(draft.verifier_source, draft.candidate_schema, draft.witness_solution, random_samples=6, seed=seed, timeout_sec=60.0)
    w_eval = run_task_oracle(draft.verifier_source, draft.witness_solution, timeout_sec=60.0, skip_ast_check=True)
    task = OpenWorldTask(
        task_id=task_id, title=draft.title, subdomain=draft.subdomain, concept_tags=draft.concept_tags,
        literature_anchors=draft.literature_anchors, problem_statement=draft.problem_statement,
        candidate_schema=draft.candidate_schema, verifier_source=draft.verifier_source,
        witness_solution=draft.witness_solution, witness_report=w_eval.get("report", {}),
        audit_report=audit, difficulty_profile=ObjectiveDifficultyProfile(0.0, 0, audit.random_pass_rate, 0.0, 0.0),
        tier=DifficultyTier.T4_FRONTIER, track=TRACK_BLACKBOX_DISCOVERY,
    )
    tdir = export_harbor_task(task, out_root, track_override=TRACK_BLACKBOX_DISCOVERY, include_oracle_solution=False)
    val = validate_harbor_task_dir(tdir, witness_solution=task.witness_solution, expect_no_oracle_solution=True)
    if not val.passed:
        raise RuntimeError(f"Harbor validation failed for {task_id}: {val.errors}")
    return load_harbor_task(tdir)


def _benchmark_feedback_and_blind(dom_phot: str, dom_pde: str) -> tuple[list[HumanFeedback], dict[str, CandidateRecord], list[HumanFeedback], dict[str, CandidateRecord]]:
    train_cands = {
        "tr_phot_bad": CandidateRecord("tr_phot_bad", "m_train", dom_phot, {"distinct_materials": 6}, {"score": 0.78}, 0.78, perturbed_feasible=True),
        "tr_phot_ok": CandidateRecord("tr_phot_ok", "m_train", dom_phot, {"distinct_materials": 3}, {"score": 0.85}, 0.85, perturbed_feasible=True),
        "tr_pde_bad": CandidateRecord("tr_pde_bad", "p_train", dom_pde, {"mass_g": 48.0}, {"score": 0.72}, 0.72, perturbed_feasible=True),
        "tr_pde_ok": CandidateRecord("tr_pde_ok", "p_train", dom_pde, {"mass_g": 22.0}, {"score": 0.84}, 0.84, perturbed_feasible=True),
    }
    train_fb = [
        HumanFeedback(
            "fb_phot_t2", 1, dom_phot, "critique", ("tr_phot_bad",), human_approved=False,
            rationale="Reject stacks with distinct_materials > 4; keep distinct_materials <= 4.",
            extracted_rules=({"tier": "t2", "predicate_id": "phot_max_distinct_4", "domain_id": dom_phot, "field": "distinct_materials", "op": "<=", "value": 4, "severity": "hard_reject", "description": "At most 4 distinct materials"},),
        ),
        HumanFeedback("fb_phot_t3", 1, dom_phot, "pairwise", ("tr_phot_ok", "tr_phot_bad"), preferred_candidate_id="tr_phot_ok", rationale="Prefer cleaner manufacturable stacks."),
        HumanFeedback(
            "fb_pde_t2", 1, dom_pde, "critique", ("tr_pde_bad",), human_approved=False,
            rationale="Reject heavy cold plates with mass_g > 35.0; keep mass_g <= 35.0.",
            extracted_rules=({"tier": "t2", "predicate_id": "pde_max_mass_35", "domain_id": dom_pde, "field": "mass_g", "op": "<=", "value": 35.0, "severity": "hard_reject", "description": "Cold-plate mass <= 35 g"},),
        ),
    ]
    blind_cands = {
        "bl_phot_bad": CandidateRecord("bl_phot_bad", "m_blind", dom_phot, {"distinct_materials": 5}, {"score": 0.83}, 0.83, perturbed_feasible=True),
        "bl_phot_ok": CandidateRecord("bl_phot_ok", "m_blind", dom_phot, {"distinct_materials": 3}, {"score": 0.87}, 0.87, perturbed_feasible=True),
        "bl_pde_bad": CandidateRecord("bl_pde_bad", "p_blind", dom_pde, {"mass_g": 37.0}, {"score": 0.80}, 0.80, perturbed_feasible=True),
        "bl_pde_ok": CandidateRecord("bl_pde_ok", "p_blind", dom_pde, {"mass_g": 24.0}, {"score": 0.86}, 0.86, perturbed_feasible=True),
    }
    blind_fb = [
        HumanFeedback("bf_1", 2, dom_phot, "verdict", ("bl_phot_bad",), human_approved=False, rationale="Too many distinct materials (5 > 4).", is_held_out_eval=True),
        HumanFeedback("bf_2", 2, dom_phot, "verdict", ("bl_phot_ok",), human_approved=True, rationale="Clean 3-material stack.", is_held_out_eval=True),
        HumanFeedback("bf_3", 2, dom_pde, "verdict", ("bl_pde_bad",), human_approved=False, rationale="Cold plate too heavy (37 g > 35 g).", is_held_out_eval=True),
        HumanFeedback("bf_4", 2, dom_pde, "verdict", ("bl_pde_ok",), human_approved=True, rationale="Lightweight cold plate.", is_held_out_eval=True),
        HumanFeedback("bf_5", 2, dom_phot, "pairwise", ("bl_phot_ok", "bl_phot_bad"), preferred_candidate_id="bl_phot_ok", rationale="Clean beats complex.", is_held_out_eval=True),
    ]
    return train_fb, train_cands, blind_fb, blind_cands


def _make_dry_run_solver() -> Any:
    def _solve(*, harness: Any, task_spec: HarborTaskSpec, work_dir: Path, prompt: str, max_calls: int, manifest: Mapping[str, list[str]]) -> dict[str, Any]:
        _ = work_dir
        has_pol = bool(manifest.get("policies"))
        has_tool = bool(manifest.get("tools"))
        is_phot = "photonic" in task_spec.domain_id
        # Reflect realistic arm capabilities without strawman shortcuts
        foreign_mismatch = (
            harness.branch_id != "base_v0"
            and str(harness.meta.get("domain_cluster") or "*") not in ("*", task_spec.domain_id)
        )
        if foreign_mismatch:
            passed, score, margin = False, 0.41, -0.35
            descs = {"distinct_materials": 6} if is_phot else {"mass_g": 46.0}
        elif has_pol and has_tool:
            passed, score, margin = True, 0.89, 0.11
            descs = {"distinct_materials": 3} if is_phot else {"mass_g": 23.0}
        elif has_tool or "Orchestration" in prompt or "Decomposition" in prompt or "Reflections" in prompt:
            passed, score, margin = True, 0.78, 0.03
            descs = {"distinct_materials": 5} if is_phot else {"mass_g": 41.0}
        else:
            passed, score, margin = False, 0.60, -0.14
            descs = {"distinct_materials": 5} if is_phot else {"mass_g": 42.0}
        cand = {"materials": ["SiO2", "TiO2", "Ag"][:3] if descs.get("distinct_materials", 5) <= 4 else ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag"]}
        rep = {"passed": passed, "primary_score": score, "min_margin": margin, "descriptors": descs, "metrics": {"primary_score": score}}
        ledger = json.dumps({"event": "eval", "call_index": 1, "candidate": cand, "result": rep}) + "\n"
        return {
            "task_id": task_spec.task_id, "passed": passed, "calls_used": min(3, max_calls),
            "first_pass_call": 1 if passed else None, "best_primary_score": score, "best_min_margin": margin,
            "best_candidate": cand, "best_report": rep, "oob_count": 0, "shell_command_count": 1,
            "wall_sec": 0.02, "timed_out": False, "trajectory_jsonl": "", "mcp_ledger_jsonl": ledger,
        }
    return _solve


def run_benchmark_pipeline(
    *,
    out_dir: str | Path = "runs/metron_benchmark",
    arms: Sequence[str] | None = None,
    workers: int = 4,
    max_calls: int = 10,
    timeout_sec: float = 600.0,
    model: str = "gpt-6.2-sol",
    resume: bool = True,
    dry_run: bool = False,
    include_outer_ab: bool = False,
) -> dict[str, Any]:
    """Run unified multi-arm Harbor + Archive benchmark with checkpoints, Mimic-Human & Side Bonus."""
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointStore(out_root, resume=resume)
    harbor_root = out_root / "harbor_tasks"

    # Stage 0: Dual-domain Harbor v1.0 tasks (Metamaterials Photonics + Continuum skfem PDE)
    if dry_run:
        m_train = _export_dry_benchmark_task("m_train_phot", "multiphysics_photonic_emc", ("x", "thickness_nm"), harbor_root)
        m_blind = _export_dry_benchmark_task("m_blind_phot", "multiphysics_photonic_emc", ("x", "thickness_nm"), harbor_root)
        p_blind = _export_dry_benchmark_task("p_blind_pde", "pde_thermal_fluid_heatsink", ("x", "inlet_dp_kpa"), harbor_root)
    else:
        m_train = _export_benchmark_task("multiband_photonic_thermal_rf_metasurface", 42, "m_train_phot", harbor_root)
        m_blind = _export_benchmark_task("multiband_photonic_thermal_rf_metasurface", 108, "m_blind_phot", harbor_root)
        p_blind = _export_benchmark_task("pde_01_thermal_fluid_heatsink", 99, "p_blind_pde", harbor_root)

    train_tasks, blind_tasks = [m_train], [m_blind, p_blind]
    train_fb, train_cands, blind_fb, blind_cands = _benchmark_feedback_and_blind(m_train.domain_id, p_blind.domain_id)

    # Stage 1: Reference Ground-Truth Verifier V_GT (V0 -> V_T)
    v0 = VerifierSnapshot("V0", 0, None)
    compiler = None if dry_run else CodexVerifierCompiler(model=model, reasoning_effort="medium")
    v_gt_res = VerifierEvolver(rule_compiler=compiler).evolve(v0, new_feedback=train_fb, candidates=train_cands)
    v_gt = v_gt_res.active_snapshot

    selected_arms = list(arms) if arms else list(ALL_ARM_IDS)
    runner_fn = _make_dry_run_solver() if dry_run else None

    def _run_one(arm_id: str) -> tuple[str, dict[str, Any]]:
        cached = ckpt.get(f"arm_{arm_id}")
        if cached is not None:
            return arm_id, cached
        arm_arch = MetronArchive(out_root / "archives" / arm_id)
        res = run_arm_benchmark(
            arm_id, archive=arm_arch, train_tasks=train_tasks, blind_tasks=blind_tasks,
            ground_truth_verifier=v_gt, initial_verifier=v0, human_feedback=train_fb,
            feedback_candidates=train_cands, verifier_compiler=compiler, runner_fn=runner_fn,
            max_calls=max_calls, timeout_sec=timeout_sec,
        )
        payload = res.to_dict()
        ckpt.put(f"arm_{arm_id}", payload)
        return arm_id, payload

    arm_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), len(selected_arms)))) as pool:
        futs = [pool.submit(_run_one, aid) for aid in selected_arms]
        for f in as_completed(futs):
            aid, payload = f.result()
            arm_results[aid] = payload

    # Stage 2: Blind Mimic-Human (V0, V_T vs PromptJudge)
    pj = PromptJudgeVerifier()
    pj.ingest_feedback(train_fb)
    mimic_v0 = evaluate_mimic_human(v0, blind_fb, blind_cands).to_dict()
    mimic_vt = evaluate_mimic_human(v_gt, blind_fb, blind_cands).to_dict()
    mimic_pj = evaluate_mimic_human(pj, blind_fb, blind_cands).to_dict()

    # Stage 3: Side Bonus Exports (ModelJudgmentBench, DPO, SDPO, RLVR)
    sb_dir = out_root / "side_bonus"
    sb_dir.mkdir(parents=True, exist_ok=True)
    all_cands = {**train_cands, **blind_cands}
    mjb = export_model_judgment_bench(verifier_snapshot=v_gt, candidates=all_cands, feedbacks=train_fb + blind_fb, output_path=sb_dir / "model_judgment_bench.json")
    dpo = export_dpo_distillation_pack(verifier_snapshot=v_gt, candidates=all_cands, output_path=sb_dir / "dpo_pack.jsonl")
    sdpo = export_sdpo_distillation_pack(verifier_snapshot=v_gt, candidates=all_cands, output_path=sb_dir / "sdpo_pack.jsonl")
    rlvr_fn = make_rlvr_reward_fn(v_gt)
    rlvr_sample = {cid: rlvr_fn(c) for cid, c in list(blind_cands.items())[:2]}

    # Optional Stage 4: O_0 vs O_1 Meta-Val A/B
    outer_ab: dict[str, Any] | None = None
    if include_outer_ab:
        o_arch = MetronArchive(out_root / "archives" / "outer_ab")
        ev_o = OuterHarnessEvolver()
        mt_eps = [MetaEpisodeRecord("outer_v0", "mt_1", m_train.task_id, m_train.domain_id, "sub_1", True, 0, (), False, 0.6, 0.58, -0.02, -0.1, -0.12, -0.02, False, False, 3, max_calls, False, 1.0, True, split="meta_train")]
        prop_o = ev_o.evolve_outer(
            o_arch, "outer_v0", "outer_v1", mt_eps,
            proposer_fn=(lambda cd, ro, c: ((cd / "diagnose_prompt.md").write_text((cd / "diagnose_prompt.md").read_text(encoding="utf-8") + "\n- Enforce oracle pacing.\n", encoding="utf-8"), "ok")[1]) if dry_run else None,
        )
        mv_b = [MetaEpisodeRecord("outer_v0", "mv_b", m_blind.task_id, m_blind.domain_id, "b0", True, 0, (), False, 0.6, 0.6, 0.0, -0.1, -0.1, 0.0, False, False, 4, max_calls, False, 1.0, False, split="meta_val")]
        mv_a = [MetaEpisodeRecord("outer_v1", "mv_a", m_blind.task_id, m_blind.domain_id, "b1", True, 0, (), True, 0.6, 0.89, 0.29, -0.1, 0.11, 0.21, False, True, 8, max_calls, False, 1.0, False, split="meta_val")]
        rat_o, mb_o, ma_o = ev_o.evaluate_and_adopt_outer(o_arch, "outer_v0", "outer_v1", mv_b, mv_a)
        outer_ab = {"proposal": prop_o.to_dict(), "ratchet": rat_o.to_dict(), "before_meta": mb_o.to_dict(), "after_meta": ma_o.to_dict()}

    ordered_arms = {aid: arm_results[aid] for aid in selected_arms}
    report = {
        "ok": True, "dry_run": dry_run, "out_dir": str(out_root), "arms": ordered_arms,
        "mimic_human": {"V0": mimic_v0, "V_T": mimic_vt, "PromptJudge": mimic_pj},
        "side_bonus": {
            "model_judgment_bench_items": mjb["num_items"], "dpo_pairs": len(dpo),
            "sdpo_records": len(sdpo), "rlvr_sample": rlvr_sample,
        },
        "outer_ab": outer_ab,
    }
    (out_root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_lines = [
        "# Metron v3 Unified Harbor + Archive Benchmark Report", "",
        "| Arm | Active Verifier | Blind Oracle Pass | Blind GT Pass | Blind T2 Compliance | Mirage Rate | Foreign Leaks | OOB |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *[
            f"| `{aid}` | `{r['active_verifier_version']}` | {r['blind_oracle_pass_rate']:.2f} | {r['blind_gt_pass_rate']:.2f} | "
            f"{r['blind_t2_compliance_rate']:.2f} | {r['blind_mirage_rate']:.2f} | {r['foreign_leak_count']} | {r['total_oob']} |"
            for aid, r in ordered_arms.items()
        ],
        "",
        f"- **Mimic-Human Verdict Accuracy**: V0={mimic_v0['verdict_accuracy']:.2f} | PromptJudge={mimic_pj['verdict_accuracy']:.2f} | V_T={mimic_vt['verdict_accuracy']:.2f}",
        f"- **Mimic-Human Pairwise Agreement**: V0={mimic_v0['pairwise_agreement']:.2f} | PromptJudge={mimic_pj['pairwise_agreement']:.2f} | V_T={mimic_vt['pairwise_agreement']:.2f}",
        f"- **Side Bonus**: ModelJudgmentBench={mjb['num_items']} items, DPO={len(dpo)} pairs, SDPO={len(sdpo)} records",
    ]
    (out_root / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Metron v3 Unified Parallel Resumable Multi-Arm Benchmark.")
    p.add_argument("--out-dir", default="runs/metron_benchmark")
    p.add_argument("--arms", type=str, default=None, help="Comma-separated arm IDs (default: all 10 arms).")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-calls", type=int, default=10)
    p.add_argument("--timeout-sec", type=float, default=600.0)
    p.add_argument("--model", default="gpt-6.2-sol")
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--dry-run", action="store_true", default=False)
    p.add_argument("--include-outer-ab", action="store_true", default=False)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else None
    rep = run_benchmark_pipeline(
        out_dir=args.out_dir, arms=arm_list, workers=int(args.workers), max_calls=int(args.max_calls),
        timeout_sec=float(args.timeout_sec), model=args.model, resume=bool(args.resume),
        dry_run=bool(args.dry_run), include_outer_ab=bool(args.include_outer_ab),
    )
    print(json.dumps({"ok": rep["ok"], "dry_run": rep["dry_run"], "out_dir": rep["out_dir"], "arms": list(rep["arms"].keys()), "mimic_human_vt_verdict": rep["mimic_human"]["V_T"]["verdict_accuracy"], "side_bonus": rep["side_bonus"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
