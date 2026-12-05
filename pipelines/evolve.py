"""Official Pipeline 2: Unified 4-Layer Metron Closed-Loop Evolution (`pipelines/evolve.py`).

Executes all 4 layers on real Harbor v1.0 tasks inside an immutable `MetronArchive`:
  - Signal 1: `EvolvingVerifier` ($V_0 \to V_1$) + `reproject_and_recertify`
  - Signal 2: `OuterHarnessOptimizer` ($O_0$) -> OO `Inner-Harness` ($A_0 \to A_1$) + VERSE + `check_inner_ratchet`
  - Optional Signal 3 (`--evolve-outer`): 2nd-order `OuterHarnessEvolver` ($O_0 \to O_1$)
    + 5-canary Anti-Vacuous-VERSE gate + `check_outer_meta_ratchet`!
Supports both fast deterministic `--dry-run` (for CI/smoke tests) and live `codex exec`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from metron.core.harbor import HarborTaskSpec, load_harbor_task  # noqa: E402
from metron.evolution.outer_evolver import MetaEpisodeRecord, OuterHarnessEvolver, save_meta_episode  # noqa: E402
from metron.evolution.outer_harness import CodexVerifierCompiler, OuterHarnessOptimizer  # noqa: E402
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
from metron.loop.rsi_loop import DualEvolutionLoop  # noqa: E402
from metron.verifier.schema import CandidateRecord, HumanFeedback, VerifierSnapshot  # noqa: E402


def _export_dry_run_task(task_id: str, domain_id: str, track: str, root: Path) -> HarborTaskSpec:
    """Export a fast, real, leakage-free Harbor v1.0 task for deterministic `--dry-run` testing."""
    oracle_src = (
        "def self_test():\n    return {'passed': True}\n\n"
        "def verify(candidate):\n"
        "    if not isinstance(candidate, dict) or not isinstance(candidate.get('materials'), list) or not candidate['materials']:\n"
        "        return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0, 'metrics': {}, 'margins': {'valid': -1.0}, 'descriptors': {}, 'reasons': ['missing materials']}\n"
        "    x = float(candidate.get('thickness_nm', 0.0))\n"
        "    m = 1.0 - abs(x - 100.0) / 50.0\n"
        "    ok = m >= 0.0\n"
        "    return {'passed': ok, 'primary_score': max(0.0, m), 'min_margin': m, 'metrics': {'score': max(0.0, m)}, 'margins': {'thick': m}, 'descriptors': {'distinct_materials': len(set(candidate['materials']))}, 'reasons': [] if ok else ['off target']}\n"
    )
    schema = {"type": "object", "required": ["materials", "thickness_nm"], "properties": {"materials": {"type": "array", "items": {"type": "string"}}, "thickness_nm": {"type": "number", "minimum": 10.0, "maximum": 300.0}}}
    witness = {"materials": ["SiO2", "TiO2", "Ag"], "thickness_nm": 100.0}
    audit = audit_task_oracle(oracle_src, schema, witness, random_samples=4, seed=42, timeout_sec=15.0)
    w_eval = run_task_oracle(oracle_src, witness, timeout_sec=15.0, skip_ast_check=True)
    task = OpenWorldTask(
        task_id=task_id, title=f"Dry-Run {domain_id} Task", subdomain=domain_id,
        concept_tags=(domain_id, "dry_run"), literature_anchors=("Dry-run analytical oracle",),
        problem_statement="Find a valid candidate with finite thickness near 100 nm.",
        candidate_schema=schema, verifier_source=oracle_src, witness_solution=witness,
        witness_report=w_eval.get("report", {}), audit_report=audit,
        difficulty_profile=ObjectiveDifficultyProfile(0.0, 0, audit.random_pass_rate, 0.0, 0.0),
        tier=DifficultyTier.T3_HARD, track=track,
    )
    tdir = export_harbor_task(task, root, track_override=track, include_oracle_solution=False)
    val = validate_harbor_task_dir(tdir, witness_solution=witness, expect_no_oracle_solution=True)
    if not val.passed:
        raise RuntimeError(f"Dry-run Harbor validation failed for {task_id}: {val.errors}")
    return load_harbor_task(tdir)


def _export_task(family: str, seed: int, task_id: str, track: str, root: Path) -> HarborTaskSpec:
    draft = synthesize_builtin_family(family, seed=seed)
    audit = audit_task_oracle(draft.verifier_source, draft.candidate_schema, draft.witness_solution, random_samples=8, seed=seed, timeout_sec=60.0)
    w_eval = run_task_oracle(draft.verifier_source, draft.witness_solution, timeout_sec=60.0, skip_ast_check=True)
    task = OpenWorldTask(
        task_id=task_id, title=draft.title, subdomain=draft.subdomain, concept_tags=draft.concept_tags,
        literature_anchors=draft.literature_anchors, problem_statement=draft.problem_statement,
        candidate_schema=draft.candidate_schema, verifier_source=draft.verifier_source,
        witness_solution=draft.witness_solution, witness_report=w_eval.get("report", {}),
        audit_report=audit, difficulty_profile=ObjectiveDifficultyProfile(0.0, 0, audit.random_pass_rate, 0.0, 0.0),
        tier=DifficultyTier.T4_FRONTIER, track=track,
    )
    tdir = export_harbor_task(task, root, track_override=track, include_oracle_solution=False)
    val = validate_harbor_task_dir(tdir, witness_solution=task.witness_solution, expect_no_oracle_solution=True)
    if not val.passed:
        raise RuntimeError(f"Harbor validation failed for {task_id}: {val.errors}")
    return load_harbor_task(tdir)


def _default_feedback(domain_id: str, task_id: str) -> tuple[list[HumanFeedback], dict[str, CandidateRecord]]:
    bad = CandidateRecord(
        candidate_id="proto_unmfg", task_id=task_id, domain_id=domain_id,
        descriptors={"distinct_materials": 6, "min_layer_thickness_nm": 7.0},
        metrics={"primary_score": 0.80}, primary_score=0.80, oracle_fidelity_tier="reference", perturbed_feasible=True,
    )
    good = CandidateRecord(
        candidate_id="proto_clean", task_id=task_id, domain_id=domain_id,
        descriptors={"distinct_materials": 3, "min_layer_thickness_nm": 18.0},
        metrics={"primary_score": 0.82}, primary_score=0.82, oracle_fidelity_tier="reference", perturbed_feasible=True,
    )
    fb = [
        HumanFeedback(
            feedback_id="fb_t2_distinct_mats", round_index=1, domain_id=domain_id, kind="critique",
            candidate_ids=("proto_unmfg",), human_approved=False,
            rationale="Reject stacks with distinct_materials > 4; keep distinct_materials <= 4 for lab sputtering.",
            extracted_rules=({"tier": "t2", "predicate_id": "max_distinct_4", "domain_id": domain_id, "field": "distinct_materials", "op": "<=", "value": 4, "severity": "hard_reject", "description": "At most 4 distinct materials"},),
        ),
        HumanFeedback(
            feedback_id="fb_t3_pair", round_index=1, domain_id=domain_id, kind="pairwise",
            candidate_ids=("proto_clean", "proto_unmfg"), preferred_candidate_id="proto_clean",
            rationale="Prefer parsimonious clean manufacturable stacks.",
        ),
    ]
    return fb, {"proto_unmfg": bad, "proto_clean": good}


def _dry_run_solver(*, harness: Any, task_spec: HarborTaskSpec, work_dir: Path, prompt: str, max_calls: int, manifest: Mapping[str, list[str]]) -> dict[str, Any]:
    _ = work_dir, prompt
    has_policy = bool(manifest.get("policies"))
    distinct = 3 if has_policy else 6
    passed = has_policy
    score = 0.86 if has_policy else 0.62
    margin = 0.08 if has_policy else -0.14
    cand = {"materials": ["SiO2", "TiO2", "Ag"] if has_policy else ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag", "Al"]}
    rep = {"passed": passed, "primary_score": score, "min_margin": margin, "descriptors": {"distinct_materials": distinct}, "metrics": {"primary_score": score}}
    ledger = json.dumps({"event": "eval", "call_index": 1, "candidate": cand, "result": rep}) + "\n"
    return {
        "task_id": task_spec.task_id, "passed": passed, "calls_used": min(3, max_calls),
        "first_pass_call": 1 if passed else None, "best_primary_score": score, "best_min_margin": margin,
        "best_candidate": cand, "best_report": rep, "oob_count": 0, "shell_command_count": 1,
        "wall_sec": 0.05, "timed_out": False, "trajectory_jsonl": "", "mcp_ledger_jsonl": ledger,
    }


def _dry_run_inner_proposer(cand_dir: Path, ro_trace: Path, ctx: Mapping[str, Any]) -> str:
    _ = ro_trace, ctx
    (cand_dir / "tools" / "local_calibrator.py").write_text("def self_test():\n    return {'passed': True}\n", encoding="utf-8")
    (cand_dir / "policies" / "taste_guard.py").write_text(
        "def check_feasible(c, r=None):\n    return {'feasible': len(set(c.get('materials') or [])) <= 4}\n"
        "def self_test():\n    return {'passed': check_feasible({'materials': ['SiO2', 'Ag']})['feasible']}\n",
        encoding="utf-8",
    )
    (cand_dir / "thin_mem.md").write_text("- Enforce distinct_materials <= 4 before calling oracle.\n", encoding="utf-8")
    return "Dry-run OO Inner-Harness proposal applied."


def _dry_run_meta_proposer(cand_outer: Path, ro_meta: Path, ctx: Mapping[str, Any]) -> str:
    _ = ro_meta, ctx
    p = cand_outer / "diagnose_prompt.md"
    p.write_text(p.read_text(encoding="utf-8") + "\n5. Always audit oracle call pacing and T2 compliance before proposing edits.\n", encoding="utf-8")
    return "Dry-run 2nd-order Outer-Harness proposal applied."


def run_evolve_pipeline(
    *,
    out_dir: str | Path = "runs/metron_evolve",
    family: str = "multiband_photonic_thermal_rf_metasurface",
    track: str = TRACK_BLACKBOX_DISCOVERY,
    train_seed: int = 42,
    heldout_seed: int = 108,
    train_task_dir: str | Path | None = None,
    heldout_task_dir: str | Path | None = None,
    max_calls: int = 10,
    timeout_sec: float = 600.0,
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "high",
    evolve_outer: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute unified 4-layer Metron evolution (`Signal 1 + Signal 2 + Optional Signal 3`)."""
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    archive = MetronArchive(out_root / "archive")
    harbor_root = out_root / "harbor_tasks"

    if train_task_dir:
        train_t = load_harbor_task(train_task_dir)
    elif dry_run:
        train_t = _export_dry_run_task(f"train_dry_s{train_seed}", "multiphysics_photonic_emc", track, harbor_root)
    else:
        train_t = _export_task(family, train_seed, f"train_{family[:20]}_s{train_seed}", track, harbor_root)

    if heldout_task_dir:
        heldout_t = load_harbor_task(heldout_task_dir)
    elif dry_run:
        heldout_t = _export_dry_run_task(f"heldout_dry_s{heldout_seed}", "multiphysics_photonic_emc", track, harbor_root)
    else:
        heldout_t = _export_task(family, heldout_seed, f"heldout_{family[:20]}_s{heldout_seed}", track, harbor_root)

    fb, fb_cands = _default_feedback(train_t.domain_id, train_t.task_id)
    compiler = None if dry_run else CodexVerifierCompiler(model=model, reasoning_effort="medium")
    opt = OuterHarnessOptimizer(
        archive, model=model, reasoning_effort=reasoning_effort, timeout_sec=min(420.0, timeout_sec),
        proposer_fn=_dry_run_inner_proposer if dry_run else None,
    )
    loop = DualEvolutionLoop(
        archive, verifier_compiler=compiler, outer_optimizer=opt, outer_evolver=OuterHarnessEvolver(),
        evolve_outer=evolve_outer, max_calls=max_calls, timeout_sec=timeout_sec,
    )
    meta_train = meta_val_b = meta_val_a = ()
    if evolve_outer:
        ep0 = MetaEpisodeRecord("outer_v0", "ep_mt_1", train_t.task_id, train_t.domain_id, "sub_r1", True, 0, (), False, 0.60, 0.58, -0.02, -0.15, -0.18, -0.03, False, False, 3, max_calls, False, 1.0, True, split="meta_train")
        save_meta_episode(archive, ep0)
        meta_train = (ep0,)
        meta_val_b = (MetaEpisodeRecord("outer_v0", "ep_mv_0", heldout_t.task_id, heldout_t.domain_id, "sub_mv0", True, 0, (), False, 0.62, 0.62, 0.0, -0.12, -0.12, 0.0, False, False, 4, max_calls, False, 1.0, False, split="meta_val"),)
        meta_val_a = (MetaEpisodeRecord("outer_v1", "ep_mv_1", heldout_t.task_id, heldout_t.domain_id, "sub_mv1", True, 0, (), True, 0.62, 0.86, 0.24, -0.12, 0.08, 0.20, False, True, 8, max_calls, False, 1.0, False, split="meta_val"),)

    summary = loop.run(
        initial_verifier=VerifierSnapshot("V0", 0, None),
        runner_fn=_dry_run_solver if dry_run else None,
        rounds_spec=[{
            "round_index": 1, "frontier_tasks": [train_t], "anchor_tasks": [],
            "new_human_feedback": fb, "feedback_candidates": fb_cands,
            "meta_train_episodes": meta_train, "meta_val_before": meta_val_b, "meta_val_after": meta_val_a,
            "meta_proposer_fn": _dry_run_meta_proposer if dry_run else None,
        }],
    )
    report = {
        "ok": True, "dry_run": dry_run, "out_dir": str(out_root), "archive_dir": str(archive.root),
        "train_task": train_t.task_id, "heldout_task": heldout_t.task_id,
        "evolve_outer": evolve_outer, "summary": summary.to_dict(),
    }
    (out_root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Metron v3 Unified 4-Layer Closed-Loop Evolution Pipeline.")
    p.add_argument("--out-dir", default="runs/metron_evolve")
    p.add_argument("--family", default="multiband_photonic_thermal_rf_metasurface")
    p.add_argument("--track", choices=("blackbox_discovery", "whitebox_multifidelity"), default="blackbox_discovery")
    p.add_argument("--train-seed", type=int, default=42)
    p.add_argument("--heldout-seed", type=int, default=108)
    p.add_argument("--train-task-dir", default=None)
    p.add_argument("--heldout-task-dir", default=None)
    p.add_argument("--max-calls", type=int, default=10)
    p.add_argument("--timeout-sec", type=float, default=600.0)
    p.add_argument("--model", default="gpt-6.2-sol")
    p.add_argument("--reasoning-effort", default="high")
    p.add_argument("--evolve-outer", action="store_true", help="Enable Signal 3 2nd-order Outer-Harness evolution.")
    p.add_argument("--dry-run", action="store_true", help="Run fast deterministic dry-run without external LLM API calls.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rep = run_evolve_pipeline(
        out_dir=args.out_dir, family=args.family, track=args.track,
        train_seed=int(args.train_seed), heldout_seed=int(args.heldout_seed),
        train_task_dir=args.train_task_dir, heldout_task_dir=args.heldout_task_dir,
        max_calls=int(args.max_calls), timeout_sec=float(args.timeout_sec),
        model=args.model, reasoning_effort=args.reasoning_effort,
        evolve_outer=bool(args.evolve_outer), dry_run=bool(args.dry_run),
    )
    print(json.dumps({"ok": rep["ok"], "dry_run": rep["dry_run"], "out_dir": rep["out_dir"], "final_verifier": rep["summary"]["final_verifier"], "final_inner_branch": rep["summary"]["final_inner_branch"], "final_outer_id": rep["summary"]["final_outer_id"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
