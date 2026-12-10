"""Official Pipeline: Cross-Generation Unified Loop (`v3 Engine x v4.4/v5 Substrate`, <= 105 lines)."""
from __future__ import annotations

import argparse, importlib.util, json, shutil, sys, tempfile
from pathlib import Path
from typing import Any, Mapping
import numpy as np
from scipy.optimize import minimize

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from metron.actor.live_probes import PersistentConformalCalibrator  # noqa: E402
from metron.core.agent_runtime import SandboxPolicy  # noqa: E402
from metron.core.codex_utils import eval_rank_key  # noqa: E402
from metron.core.external_tasks import ActiveCurriculumSampler, infer_stream_domain_id, load_external_harbor_stream  # noqa: E402
from metron.core.harbor import HarborTaskSpec  # noqa: E402
from metron.dualpack.harbor_bridge import (  # noqa: E402
    commit_commons_claims,
    commit_frontier_updates,
    generate_frontier_harbor_tasks,
    make_rescale_verifier,
    record_episode_to_substrate,
    refresh_solver_view,
    seed_red_lines_from_commons,
)
from metron.dualpack.laws import LawBook  # noqa: E402
from metron.evolution.outer_harness import OuterHarnessOptimizer  # noqa: E402
from metron.kernel.archive import MetronArchive  # noqa: E402
from metron.loop.generation import GenerationConfig, RedLineGuardedOracle, run_generations  # noqa: E402
from metron.loop.telemetry import (  # noqa: E402
    DEFAULT_V52_ABLATION_ARMS,
    EvolutionTelemetryLedger,
    export_evolution_dashboard_html,
    run_ablation_matrix,
)


def _dry_pde_runner(harness: Any, task_spec: HarborTaskSpec, work_dir: Path, guarded_oracle: RedLineGuardedOracle) -> dict[str, Any]:
    props = dict((task_spec.candidate_schema or {}).get("properties") or {})
    evolved = harness.branch_id != "base_v0" or (work_dir / "skills").is_dir()
    n_probes = min(max(1, guarded_oracle.oracle.max_oracle_calls), 4 if evolved else 1)
    fav = {"solid_material": "Cu_OFHC", "coolant_fluid": "Water_300K", "k_r_ratio": 0.5, "k_theta_ratio": 2.0}
    fracs = (0.55, 0.78, 0.35, 0.66)[:n_probes] if evolved else (0.22,)
    best_cand, best_rep, led_lines, first_pass = {}, {}, [], None
    for idx, frac in enumerate(fracs, start=1):
        cand: dict[str, Any] = {}
        for k, sc in props.items():
            if "enum" in sc: cand[k] = fav[k] if fav.get(k) in sc["enum"] else sc["enum"][0]  # noqa: E701
            elif k in fav and sc.get("minimum", -1e9) <= fav[k] <= sc.get("maximum", 1e9): cand[k] = fav[k]  # noqa: E701
            else:
                lo, hi = float(sc.get("minimum", -1.0)), float(sc.get("maximum", 1.0))
                cand[k] = round(lo + (hi - lo) * (0.85 if k in ("inlet_dp_kpa", "channel_height_mm", "baseplate_mm") and evolved else frac), 5)
        rep = guarded_oracle.evaluate(cand)
        led_lines.append(json.dumps({"event": "eval", "call_index": idx, "candidate": cand, "result": rep}))
        if rep.get("passed") and first_pass is None: first_pass = idx  # noqa: E701
        if not best_rep or eval_rank_key(rep) > eval_rank_key(best_rep): best_cand, best_rep = cand, rep  # noqa: E701
    return {"task_id": task_spec.task_id, "passed": bool(best_rep.get("passed")), "calls_used": guarded_oracle.oracle.calls_used, "first_pass_call": first_pass,
            "best_primary_score": best_rep.get("primary_score"), "best_min_margin": best_rep.get("min_margin"), "best_candidate": best_cand, "best_report": best_rep,
            "oob_count": 0, "trajectory_jsonl": "python3 tools/planar_matcher.py probe\n", "mcp_ledger_jsonl": "\n".join(led_lines) + "\n"}


def _dry_physics_runner(*, harness: Any, task_spec: HarborTaskSpec, work_dir: Path, guarded_oracle: RedLineGuardedOracle, **_: Any) -> dict[str, Any]:
    ca_path = work_dir / "domain_pack" / "scripts" / "court_adapter.py"
    if task_spec.domain_id == "pde_topology" or not ca_path.is_file():
        return _dry_pde_runner(harness, task_spec, work_dir, guarded_oracle)
    spec_mod = importlib.util.spec_from_file_location("_ca", ca_path)
    A = importlib.util.module_from_spec(spec_mod); spec_mod.loader.exec_module(A)  # type: ignore[union-attr]
    sp = dict(task_spec.metadata.get("spec") or task_spec.metadata)
    em, f_lo, f_hi, r_db, d_al = (task_spec.domain_id == "metamaterials"), float(sp["f_lo"]), float(sp["f_hi"]), float(sp["r_db_max"]), float(sp["d_allowed"])
    setting = {"theta_deg": float(sp.get("incidence_angle_deg", 0.0)), "pol": str(sp.get("polarization", "TE")), "exit": str(sp.get("backing") or ("pec" if em else "rigid"))}
    fg = np.linspace(f_lo, f_hi, 81)
    d_of = lambda x: round(float(np.clip(np.exp(x), 0.02, max(1.0, d_al * 0.8))), 5)  # noqa: E731
    mk = (lambda v: [{"sheet_g": round(float(np.clip(np.exp(v[0]), 0.08, 5.5)), 5)}, {"material": "foam", "d": d_of(v[1])}, {"material": "ferrite_B", "d": d_of(v[2])}, {"material": "ferrite_A", "d": d_of(v[3])}]) if em else (lambda v: [{"mpp_r": round(float(np.clip(np.exp(v[0]), 0.15, 5.5)), 5), "mpp_m": round(float(np.clip(np.exp(v[1]), 0.02, 18.0)), 5)}, {"material": "air", "d": d_of(v[2])}, {"material": "foam_A", "d": d_of(v[3])}])  # noqa: E731
    iters = 240 if (harness.branch_id != "base_v0" or (work_dir / "skills").is_dir()) else 12
    res = minimize(lambda v: max(0.0, float(np.max(A.quantity("R_db", setting, mk(v), fg))) - (r_db - 0.5)) * 60.0 + max(0.0, A._thick(mk(v)) - d_al) * 60.0, [-0.2, 0.8, 0.0, 0.8] if em else [-0.1, 0.0, 2.2, 3.4], method="Nelder-Mead", options={"maxiter": iters})
    cand = {"layers": mk(res.x)}
    rep = guarded_oracle.evaluate(cand)
    led = json.dumps({"event": "eval", "call_index": 1, "candidate": cand, "result": rep}) + "\n"
    return {"task_id": task_spec.task_id, "passed": bool(rep.get("passed")), "calls_used": guarded_oracle.oracle.calls_used, "first_pass_call": 1 if rep.get("passed") else None,
            "best_primary_score": rep.get("primary_score"), "best_min_margin": rep.get("min_margin"), "best_candidate": cand, "best_report": rep,
            "oob_count": 0, "trajectory_jsonl": "python3 tools/planar_matcher.py probe\n", "mcp_ledger_jsonl": led}


def _dry_outer_proposer(cand_dir: Path, _ro_trace: Path, ctx: Mapping[str, Any]) -> str:
    dom = getattr(ctx.get("task_spec"), "domain_id", "metamaterials")
    when_ex = "k == 0 and eta > eta_cov" if dom in ("metamaterials", "acoustics") else f"domain_id == {dom!r}"
    (cand_dir / "tools" / "planar_matcher.py").write_text("def self_test() -> dict:\n    return {'passed': True}\n", encoding="utf-8")
    sk_dir = cand_dir / "skills" / "planar_ring_probe"; sk_dir.mkdir(parents=True, exist_ok=True)
    (sk_dir / "SKILL.md").write_text(f"---\nskill_id: planar_ring_probe\ntitle: Planar Frontier Matcher\nwhen: {when_ex}\nfalsify_if: min_margin < -50.0\nprovenance: [trace_g1_00]\ntools_used: [tools/planar_matcher.py]\n---\n## Hypothesis\nRun `tools/planar_matcher.py` multi-layer impedance match; unbind on `falsify_if`.\n", encoding="utf-8")
    return f"Synthesized planar_ring_probe skill + planar_matcher tool for {ctx['recurring_problem']}"


def _dry_meta_proposer(cand_outer: Path, _ro_meta: Path, _ctx: Mapping[str, Any]) -> str:
    p = cand_outer / "diagnose_prompt.md"
    p.write_text(p.read_text("utf-8").rstrip() + "\n5. Audit T1/T2 margin bottlenecks and local coordinate regimes before editing.\n", encoding="utf-8")
    return "Evolved Outer-Harness diagnosis protocol with coordinate regime audit."


def run_generation_pipeline(*, domain: str = "metamaterials", generations: int = 2, tasks_per_gen: int = 2, seed: int = 0, max_calls: int = 8, timeout_sec: float = 600.0, model: str = "gpt-6.2-sol", reasoning_effort: str = "high", codex_bin: str | None = None, evolve_outer: bool = False, out_dir: str | Path | None = None, dry_run: bool = False, sandbox_mode: str = "host_strict", export_dashboard: str | Path | None = None, config_overrides: Mapping[str, Any] | None = None, task_stream: str | Path | None = None, runner_fn: Any | None = None, proposer_fn: Any | None = None) -> dict[str, Any]:
    tmp_ctx = tempfile.TemporaryDirectory(prefix="metron_gen_dry_") if (out_dir is None and dry_run) else None
    try:
        root = Path(tmp_ctx.name if tmp_ctx else (out_dir or "runs/metron_generation")).resolve()
        archive = MetronArchive(root / "archive")
        sampler: ActiveCurriculumSampler | None = None
        if task_stream is not None:
            ext_tasks = load_external_harbor_stream(task_stream)
            if not ext_tasks:
                raise ValueError(f"No valid Harbor v1.0 tasks discovered in --task-stream: {task_stream}")
            eff_domain = infer_stream_domain_id(ext_tasks, default=domain)
            sampler = ActiveCurriculumSampler(ext_tasks, archive=archive)
            commons_dst = None
            lawbook = None
            solver_dir = root / "external_solver"
            calibrator = PersistentConformalCalibrator(root / f"conformal_calibration_{eff_domain}.json")
            cfg_kw: dict[str, Any] = {
                "domain_id": eff_domain, "max_calls": max_calls, "timeout_sec": timeout_sec, "eval_seed": seed,
                "codex_model": model, "reasoning_effort": reasoning_effort, "codex_bin": codex_bin, "evolve_outer": evolve_outer,
                "commons_dir": None, "lawbook": None, "conformal_calibrator": calibrator,
                "sandbox_policy": SandboxPolicy(mode=sandbox_mode),
                "task_generator_fn": sampler.as_task_generator_fn(n_tasks=tasks_per_gen),
                "meta_proposer_fn": _dry_meta_proposer if (dry_run and evolve_outer) else None,
            }
        else:
            eff_domain = domain
            packs_stage = root / "packs"; commons_dst = packs_stage / domain / "public"; solver_dir = packs_stage / domain / "solver"
            if not commons_dst.exists():
                shutil.copytree(_REPO_ROOT / "packs" / domain / "public", commons_dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            lawbook = LawBook(solver_dir, commons_dst)
            seed_red_lines_from_commons(commons_dst, lawbook)
            calibrator = PersistentConformalCalibrator(root / f"conformal_calibration_{domain}.json")
            cfg_kw = {
                "domain_id": domain, "max_calls": max_calls, "timeout_sec": timeout_sec, "eval_seed": seed,
                "codex_model": model, "reasoning_effort": reasoning_effort, "codex_bin": codex_bin, "evolve_outer": evolve_outer,
                "commons_dir": commons_dst, "lawbook": lawbook, "conformal_calibrator": calibrator,
                "sandbox_policy": SandboxPolicy(mode=sandbox_mode),
                "rescale_verify_fn": make_rescale_verifier(domain, packs_root=packs_stage),
                "task_generator_fn": lambda g: generate_frontier_harbor_tasks(domain, root / "harbor_tasks" / f"gen_{g}", n_tasks=tasks_per_gen, seed=seed + g * 17, solver_dir=solver_dir, packs_root=packs_stage),
                "substrate_recorder_fn": lambda t, c, r, g, work_dir=None: record_episode_to_substrate(domain, t, c, r, solver_dir=solver_dir, packs_root=packs_stage, provenance={"generation": g}, defer_s_star=True, work_dir=work_dir),
                "s_star_committer_fn": lambda pending, _g: commit_frontier_updates(domain, pending, packs_root=packs_stage),
                "claim_committer_fn": lambda pending, _g: commit_commons_claims(domain, pending, solver_dir=solver_dir, packs_root=packs_stage),
                "view_exporter_fn": lambda _g: refresh_solver_view(domain, solver_dir=solver_dir, packs_root=packs_stage),
                "meta_proposer_fn": _dry_meta_proposer if (dry_run and evolve_outer) else None,
            }
        if config_overrides:
            cfg_kw.update(config_overrides)
        cfg = GenerationConfig(**cfg_kw)
        eff_proposer = proposer_fn if proposer_fn is not None else (_dry_outer_proposer if dry_run else None)
        eff_runner = runner_fn if runner_fn is not None else (_dry_physics_runner if dry_run else None)
        opt = OuterHarnessOptimizer(archive, model=model, reasoning_effort=reasoning_effort, timeout_sec=min(420.0, timeout_sec), codex_bin=codex_bin, proposer_fn=eff_proposer)
        recs = run_generations(archive, cfg, num_generations=generations, outer_optimizer=opt, runner_fn=eff_runner)
        view_data = json.loads((solver_dir / "VIEW.json").read_text("utf-8")) if (solver_dir / "VIEW.json").is_file() else {}
        sleep_gens = [r.generation_index for r in recs if (r.sleep_governance_report or {}).get("triggered")]
        ledger = EvolutionTelemetryLedger(archive)
        econ_rows = ledger.load()
        econ_summary = ledger.aggregate_summary()
        dash_path: str | None = None
        if export_dashboard is not None:
            dash_path = str(export_evolution_dashboard_html(econ_rows, out_path=Path(export_dashboard), domain_id=eff_domain))
        report = {"ok": True, "domain": eff_domain, "dry_run": dry_run, "external_task_stream": (str(Path(task_stream).resolve()) if task_stream is not None else None), "num_generations": len(recs), "commons_phase_locked": all(r.commons_phase_locked and r.verifier_phase_locked for r in recs), "generations": [r.to_dict() for r in recs], "final_trunk_branch": recs[-1].active_trunk_branch, "final_outer_id": recs[-1].active_outer_id, "sleep_triggered_generations": sleep_gens, "coverage_boundary": view_data.get("coverage_boundary", {}), "economics_summary": econ_summary, "empirical_summary": (sampler.empirical_summary() if sampler is not None else None), "dashboard_path": dash_path}
        if tmp_ctx is None:
            (root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Metron v5.2 Cross-Generation Unified Evolution Entrypoint.")
    ap.add_argument("--domain", choices=("metamaterials", "acoustics", "pde_topology"), default="metamaterials")
    ap.add_argument("--task-stream", default=None, help="Optional path to an external BYO Harbor v1.0 task directory (LawCourt-free)")
    ap.add_argument("--generations", type=int, default=2); ap.add_argument("--tasks-per-gen", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--max-calls", type=int, default=8)
    ap.add_argument("--timeout-sec", type=float, default=600.0); ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning-effort", default="high"); ap.add_argument("--codex-bin", default=None)
    ap.add_argument("--evolve-outer", action="store_true"); ap.add_argument("--out-dir", default=None); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sandbox-mode", choices=("auto", "docker", "seatbelt", "bwrap", "host_strict"), default="host_strict")
    ap.add_argument("--export-dashboard", default=None); ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args(argv)
    if a.ablation:
        def _run_arm(arm: Any) -> tuple[list[Any], list[Any]]:
            arm_dir = (Path(a.out_dir) / arm.arm_id) if a.out_dir else None
            r = run_generation_pipeline(domain=a.domain, generations=a.generations, tasks_per_gen=a.tasks_per_gen, seed=a.seed, max_calls=a.max_calls, timeout_sec=a.timeout_sec, model=a.model, reasoning_effort=a.reasoning_effort, codex_bin=a.codex_bin, evolve_outer=a.evolve_outer, out_dir=arm_dir, dry_run=a.dry_run, sandbox_mode=a.sandbox_mode, config_overrides=arm.config_overrides, task_stream=a.task_stream)
            from metron.loop.telemetry import compute_generation_economics
            return r["generations"], [compute_generation_economics(g, domain_id=r["domain"], model=a.model) for g in r["generations"]]
        ab_rep = run_ablation_matrix(DEFAULT_V52_ABLATION_ARMS, _run_arm)
        if a.export_dashboard:
            export_evolution_dashboard_html([], out_path=Path(a.export_dashboard), domain_id=a.domain, ablation_report=ab_rep)
        print(json.dumps(ab_rep, indent=2))
        return 0
    rep = run_generation_pipeline(domain=a.domain, generations=a.generations, tasks_per_gen=a.tasks_per_gen, seed=a.seed, max_calls=a.max_calls, timeout_sec=a.timeout_sec, model=a.model, reasoning_effort=a.reasoning_effort, codex_bin=a.codex_bin, evolve_outer=a.evolve_outer, out_dir=a.out_dir, dry_run=a.dry_run, sandbox_mode=a.sandbox_mode, export_dashboard=a.export_dashboard, task_stream=a.task_stream)
    print(json.dumps({k: rep[k] for k in ("ok", "domain", "dry_run", "num_generations", "commons_phase_locked", "final_trunk_branch", "final_outer_id", "sleep_triggered_generations", "coverage_boundary", "economics_summary", "empirical_summary")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
