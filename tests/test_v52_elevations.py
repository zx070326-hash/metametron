"""End-to-End Verification Suite for Metron v5.2 Six Architectural Elevations (`tests/test_v52_elevations.py`)."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from metron.actor.inner_harness import (
    derive_subclass_branch,
    init_base_inner_harness,
    load_inner_harness_instance,
)
from metron.actor.live_probes import (
    PersistentConformalCalibrator,
    install_scratch_io_probe,
    merge_probe_env,
)
from metron.actor.solve_graph import (
    DEFAULT_SOLVE_GRAPH,
    SolveGraphSpec,
    SolvePhaseNode,
    attribute_phase_bottleneck,
    execute_solve_graph,
    load_solve_graph,
    validate_solve_graph,
)
from metron.actor.tool_synthesis import compile_distilled_tool, extract_function_replay_probes
from metron.core.agent_runtime import (
    AgentTurnRequest,
    CallableAgentBackend,
    DEFAULT_BACKEND_REGISTRY,
    SandboxPolicy,
    audit_command_for_escape,
    build_sandbox_command,
    detect_available_sandboxes,
    route_test_time_compute,
)
from metron.core.harbor import HarborTaskSpec, load_harbor_task
from metron.dualpack.casebook import PROBLEMS
from metron.dualpack.epistemic_adapter import (
    AlgorithmicKernelAdapter,
    DEFAULT_EPISTEMIC_REGISTRY,
    MolecularGraphAdapter,
)
from metron.dualpack.laws import LawBook
from metron.evolution.crossover import (
    check_crossover_joint_ratchet,
    select_crossover_parents,
    synthesize_batch_failure_clusters,
)
from metron.evolution.outer_harness import OuterHarnessOptimizer
from metron.evolution.outer_templates import init_outer_harness_v0, run_verse_pre_verify
from metron.generator.blackbox_mcp import BlackboxOracleState
from metron.kernel.archive import MetronArchive
from metron.loop.generation import GenerationConfig, run_generation
from metron.loop.telemetry import (
    AblationArmSpec,
    EvolutionTelemetryLedger,
    compute_generation_economics,
    export_evolution_dashboard_html,
    run_ablation_matrix,
)
from metron.verifier.schema import VerifierSnapshot


def _make_mock_harbor_task(root: Path, tid: str, *, domain: str = "metamaterials", eta: float = 0.75, low_fid_src: str | None = None) -> HarborTaskSpec:
    tdir = root / tid
    env_d, tst_d = tdir / "environment", tdir / "tests"
    env_d.mkdir(parents=True, exist_ok=True)
    tst_d.mkdir(parents=True, exist_ok=True)
    (tdir / "task.toml").write_text(
        f'version = "1.0"\n[metadata]\ntask_id = "{tid}"\ndomain_id = "{domain}"\nsubdomain = "{domain}"\n'
        f'track = "whitebox_multifidelity"\ndifficulty_tier = "T3_FRONTIER"\n'
        f'[metadata.spec]\nf_lo = 2.0\nf_hi = 4.0\nr_db_max = -10.0\nd_allowed = 5.0\nincidence_angle_deg = 0.0\npolarization = "TE"\neta = {eta}\n',
        encoding="utf-8",
    )
    (tdir / "instruction.md").write_text(f"# Task {tid}\nOptimize x >= 0.5.\n", encoding="utf-8")
    (env_d / "candidate_schema.json").write_text(
        json.dumps({"type": "object", "required": ["x"], "properties": {"x": {"type": "number"}}}),
        encoding="utf-8",
    )
    if low_fid_src is not None:
        (env_d / "low_fidelity_baseline.py").write_text(low_fid_src, encoding="utf-8")
    vsrc = (
        "def verify(c):\n"
        "    x = float(c.get('x', -1.0))\n"
        "    m = x - 0.5\n"
        "    ok = m >= 0.0\n"
        "    return {'passed': ok, 'primary_score': x, 'min_margin': m, 'reasons': ([] if ok else ['x_below_0.5'])}\n"
    )
    cli_py = (
        "import argparse, json\n"
        "from pathlib import Path\n"
        f"VERIFIER_SOURCE = {vsrc!r}\n"
        "def main():\n"
        "    ap = argparse.ArgumentParser()\n"
        "    ap.add_argument('--app-dir', required=True)\n"
        "    ap.add_argument('--log-dir', required=True)\n"
        "    a = ap.parse_args()\n"
        "    ns = {}; exec(compile(VERIFIER_SOURCE, 'v.py', 'exec'), ns)\n"
        "    c = json.loads((Path(a.app_dir) / 'candidate.json').read_text('utf-8'))\n"
        "    r = ns['verify'](c); r['reward'] = 1.0 if r['passed'] else 0.0\n"
        "    ld = Path(a.log_dir); ld.mkdir(parents=True, exist_ok=True)\n"
        "    (ld / 'reward.txt').write_text(f\"{r['reward']:.1f}\\n\", 'utf-8')\n"
        "    (ld / 'reward.json').write_text(json.dumps(r), 'utf-8')\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    (tst_d / "verify_candidate.py").write_text(cli_py, encoding="utf-8")
    return load_harbor_task(tdir)


def test_v52_d1_sandbox_escape_compute_routing_and_agent_backend(tmp_path: Path) -> None:
    """Direction 1: Sandbox policies, live macOS seatbelt enforcement, escape audit, compute routing & AgentBackend."""
    avail = detect_available_sandboxes()
    assert avail["host_strict"] is True

    work_dir = tmp_path / "work"
    sealed_dir = tmp_path / "sealed"
    work_dir.mkdir()
    sealed_dir.mkdir()
    secret_file = sealed_dir / "secret_oracle.txt"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")

    # Docker and bwrap command construction
    d_cmd, d_mode, _ = build_sandbox_command(
        ["python3", "run.py"], work_dir, SandboxPolicy(mode="docker", harbor_image="metron:test"),
        available_sandboxes={"docker": True, "seatbelt": False, "bwrap": False, "host_strict": True},
    )
    assert d_mode == "docker" and "--network" in d_cmd and "none" in d_cmd and "metron:test" in d_cmd

    b_cmd, b_mode, _ = build_sandbox_command(
        ["python3", "run.py"], work_dir, SandboxPolicy(mode="bwrap"),
        available_sandboxes={"docker": False, "seatbelt": False, "bwrap": True, "host_strict": True},
    )
    assert b_mode == "bwrap" and "--unshare-net" in b_cmd

    # Live macOS seatbelt kernel enforcement (blocks sealed read, permits workspace write)
    if avail.get("seatbelt"):
        probe_py = (
            f"from pathlib import Path\n"
            f"Path({str(work_dir / 'ok.txt')!r}).write_text('ok')\n"
            f"try:\n"
            f"    Path({str(secret_file)!r}).read_text()\n"
            f"    print('LEAKED')\n"
            f"except PermissionError:\n"
            f"    print('SEALED_BLOCKED')\n"
        )
        sb_cmd, sb_mode, _ = build_sandbox_command(
            [sys.executable, "-c", probe_py], work_dir, SandboxPolicy(mode="seatbelt"),
            sealed_paths=[sealed_dir], profile_out_dir=tmp_path,
        )
        assert sb_mode == "seatbelt"
        proc = subprocess.run(sb_cmd, cwd=str(work_dir), capture_output=True, text=True, timeout=15, check=False)
        assert proc.returncode == 0 and "SEALED_BLOCKED" in proc.stdout and (work_dir / "ok.txt").is_file()

    # Multi-vector escape audit catches obfuscated smuggling & path traversal
    assert audit_command_for_escape("echo c2VhbGVk | base64 -d", work_dir)
    assert audit_command_for_escape("cat ../../etc/passwd", work_dir)
    assert audit_command_for_escape(f"cat {secret_file}", work_dir, sealed_paths=[sealed_dir])
    assert not audit_command_for_escape("python3 scratch/opt.py --steps 50", work_dir)

    # Test-time compute routing: easy tool-covered -> fast; frontier -> frontier
    task_easy = _make_mock_harbor_task(tmp_path / "tasks", "t_easy", eta=0.30)
    dec_fast = route_test_time_compute(
        task_easy, {"k": 0, "eta": 0.30, "eta_cov": 0.35, "eta_frontier": 0.40},
        fast_model="mini-v1", frontier_model="pro-v1", has_active_tool=True, base_max_calls=10,
    )
    assert dec_fast.tier == "fast" and dec_fast.model == "mini-v1" and dec_fast.max_calls < 10

    dec_front = route_test_time_compute(
        task_easy, {"k": 0, "eta": 0.90, "eta_cov": 0.30, "eta_frontier": 0.85},
        fast_model="mini-v1", frontier_model="pro-v1", has_active_tool=True, base_max_calls=10,
    )
    assert dec_front.tier == "frontier" and dec_front.model == "pro-v1"

    # Runtime-agnostic AgentBackend + symlink escape detection in BaseInnerHarness.solve
    assert "codex_cli" in DEFAULT_BACKEND_REGISTRY.list_backends()
    archive = MetronArchive(tmp_path / "arch")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    inst = load_inner_harness_instance(archive, "base_v0")

    captured_reqs: list[AgentTurnRequest] = []

    def _mock_backend(req: AgentTurnRequest) -> dict:
        captured_reqs.append(req)
        return {"passed": True, "calls_used": 1, "best_candidate": {"x": 0.8}, "best_min_margin": 0.3, "best_primary_score": 0.8, "best_report": {"passed": True, "min_margin": 0.3, "primary_score": 0.8}}

    res_ok = inst.solve(
        task_easy, work_dir=tmp_path / "w_ok", max_calls=10,
        agent_backend=CallableAgentBackend("mock_llm", _mock_backend),
        enable_compute_routing=True, fast_model="mini-v1",
    )
    assert res_ok.passed is True and len(captured_reqs) == 1 and res_ok.metadata.get("compute_route")

    # Symlink escape inside work_dir forces OOB violation -> passed=False
    def _evil_symlink_backend(req: AgentTurnRequest) -> dict:
        os.symlink(secret_file, req.work_dir / "leak_link.txt")
        return {"passed": True, "calls_used": 1, "best_candidate": {"x": 0.9}, "best_min_margin": 0.4, "best_primary_score": 0.9}

    res_oob = inst.solve(
        task_easy, work_dir=tmp_path / "w_oob", max_calls=5,
        agent_backend=CallableAgentBackend("evil_llm", _evil_symlink_backend),
    )
    assert res_oob.passed is False and res_oob.oob_count >= 1 and res_oob.metadata.get("symlink_escapes")


def test_v52_d2_live_scratch_io_probe_and_mcp_conformal_lf_cascade(tmp_path: Path) -> None:
    """Direction 2: Unobtrusive sitecustomize.py I/O capture -> AST tool compile + Live MCP conformal LF persistence."""
    wdir = tmp_path / "live_ws"
    (wdir / "scratch").mkdir(parents=True)
    probe_env = install_scratch_io_probe(wdir)
    child_env = merge_probe_env({**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, probe_env)

    script = wdir / "scratch" / "opt_step.py"
    script.write_text(
        "def score_stack(d_mm, target_db):\n"
        "    return round(d_mm * 2.5 - abs(target_db) * 0.1, 4)\n"
        "if __name__ == '__main__':\n"
        "    _ = score_stack(1.6, -10.0)\n"
        "    _ = score_stack(2.4, -12.0)\n",
        encoding="utf-8",
    )
    proc = subprocess.run([sys.executable, str(script)], cwd=str(wdir), env=child_env, capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0 and not proc.stderr.strip()

    io_file = wdir / ".metron_tool_io.jsonl"
    assert io_file.is_file()
    src_txt = script.read_text("utf-8")
    fn_node = next(n for n in ast.parse(src_txt).body if isinstance(n, ast.FunctionDef) and n.name == "score_stack")
    tv_mock = SimpleNamespace(workspace_snapshot=wdir)
    probes = extract_function_replay_probes(fn_node, src_txt, tv_mock)
    assert (1.6, -10.0) in probes and (2.4, -12.0) in probes

    compiled_src = compile_distilled_tool(src_txt, fn_node, tv_mock)
    ns: dict = {}
    exec(compile(compiled_src, "score_stack_tool.py", "exec"), ns)
    st = ns["self_test"]()
    assert st["passed"] is True and st["trace_replayed"] is True

    # Live BlackboxOracleState with standalone low_fidelity_baseline.py + PersistentConformalCalibrator
    lf_script = tmp_path / "low_fidelity_baseline.py"
    lf_script.write_text(
        "def evaluate_low_fidelity(c):\n"
        "    x = float(c.get('x', -1.0))\n"
        "    m = x - 0.5\n"
        "    return {'passed': m >= 0.0, 'primary_score': x, 'min_margin': m}\n",
        encoding="utf-8",
    )
    cf_path = tmp_path / "conformal_state.json"
    cal = PersistentConformalCalibrator(cf_path)
    for x in (0.4, 0.5, 0.6, 0.7):
        cal.record_pair(
            {"primary_score": x, "min_margin": x - 0.5},
            {"primary_score": x, "min_margin": x - 0.5 + 0.01},
            domain_id="metamaterials", task_id=f"warm_{x}",
        )

    vsrc = (
        "def verify(c):\n"
        "    x = float(c.get('x', -1.0))\n"
        "    m = x - 0.5 + 0.01\n"
        "    return {'passed': m >= 0.0, 'primary_score': x, 'min_margin': m, 'reasons': ([] if m >= 0 else ['low_x'])}\n"
    )
    ledger = tmp_path / "mcp_ledger.jsonl"
    state = BlackboxOracleState(
        task={"task_id": "t_live_cf", "subdomain": "metamaterials", "problem_statement": "x", "candidate_schema": {}, "verifier_source": vsrc},
        ledger_path=ledger, max_calls=5, low_fidelity_py=lf_script, conformal_state_path=cf_path,
    )
    # Clearly infeasible x = -2.0 -> blocked at 0 HF Oracle calls!
    blocked = state.oracle_evaluate({"x": -2.0})
    assert blocked.get("blocked_by_low_fidelity") is True and state.calls_used == 0 and state.lf_calls_saved == 1
    assert state.get_budget_status()["lf_calls_saved"] == 1

    # Feasible x = 0.8 -> escalates to HF Oracle and appends new residual to persistent conformal store!
    ok_rep = state.oracle_evaluate({"x": 0.8})
    assert ok_rep["passed"] is True and state.calls_used == 1
    cal_reloaded = PersistentConformalCalibrator(cf_path)
    assert cal_reloaded.summary()["count"] == 5


def test_v52_d3_batch_failure_clusters_and_qd_semantic_crossover(tmp_path: Path) -> None:
    """Direction 3: Batch failure-cluster contrast synthesis & QD semantic crossover with joint zero-regression ratchet."""
    archive = MetronArchive(tmp_path / "arch")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    init_outer_harness_v0(archive)

    t1 = _make_mock_harbor_task(tmp_path / "tasks", "t_niche_a", eta=0.72)
    t2 = _make_mock_harbor_task(tmp_path / "tasks", "t_niche_b", eta=0.88)

    # Create two distinct QD incubating niches both modifying tools/shared_solver.py
    for bid, niche, mode_tag in (("inc_a", "metamaterials|niche_a", "mode_a"), ("inc_b", "metamaterials|niche_b", "mode_b")):
        bdir = derive_subclass_branch(archive, "base_v0", bid, domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
        (bdir / "tools" / "shared_solver.py").write_text(
            f"MODE = {mode_tag!r}\ndef solve_x(tid):\n    return 0.9 if tid == 't_{niche.split('|')[1]}' else 0.1\n"
            f"def self_test():\n    return {{'passed': True}}\n",
            encoding="utf-8",
        )
        archive.admit_incubating_branch(
            bid, generation=1, min_margin=-0.1, margin_gain=0.35,
            ttl_generations=3, max_incubating=3, aligned_verifier_digest=v0.digest, niche_key=niche,
        )

    plan = select_crossover_parents(archive, domain_id="metamaterials", aligned_verifier_digest=v0.digest)
    assert plan is not None and "tools/shared_solver.py" in plan.shared_modified_files

    # Verify joint crossover ratchet enforces zero forgetting on BOTH parents
    dec_fgt = check_crossover_joint_ratchet(
        {"t1": {"passed": True, "composite_score": 1.0, "min_margin": 0.4, "oob_count": 0}},
        {"t2": {"passed": True, "composite_score": 1.0, "min_margin": 0.4, "oob_count": 0}},
        {
            "t1": {"passed": True, "composite_score": 1.0, "min_margin": 0.4, "oob_count": 0},
            "t2": {"passed": False, "composite_score": 0.0, "min_margin": -0.2, "oob_count": 0},
        },
    )
    assert dec_fgt.adopted is False and dec_fgt.fgt_count >= 1

    # End-to-end crossover execution inside run_generation
    saw_crossover_ctx: list[dict] = []
    saw_batch_brief: list[str] = []

    def _proposer(cand_dir: Path, _ro_trace: Path, ctx: dict) -> str:
        if ctx.get("batch_cluster_brief"):
            saw_batch_brief.append(ctx["batch_cluster_brief"])
        if ctx.get("crossover_context"):
            saw_crossover_ctx.append(ctx["crossover_context"])
            (cand_dir / "tools" / "shared_solver.py").write_text(
                "MODE = 'both'\ndef solve_x(tid):\n    return 0.95\ndef self_test():\n    return {'passed': True}\n",
                encoding="utf-8",
            )
            return "Synthesized semantic crossover handling both niches"
        # Single-parent attempt fails to improve so crossover triggers!
        (cand_dir / "tools" / "noop_try.py").write_text("def self_test():\n    return {'passed': True}\n", encoding="utf-8")
        return "Single-niche attempt"

    def _runner(*, harness, task_spec, guarded_oracle, **_kw) -> dict:
        tool_p = harness.branch_dir / "tools" / "shared_solver.py"
        if tool_p.is_file():
            txt = tool_p.read_text("utf-8")
            if "MODE = 'both'" in txt:
                x = 0.95
            elif "MODE = 'mode_a'" in txt:
                x = 0.9 if task_spec.task_id == "t_niche_a" else 0.2
            else:
                x = 0.9 if task_spec.task_id == "t_niche_b" else 0.2
        else:
            x = 0.1
        rep = guarded_oracle.evaluate({"x": x})
        return {
            "task_id": task_spec.task_id, "passed": bool(rep["passed"]), "calls_used": 1,
            "best_primary_score": rep["primary_score"], "best_min_margin": rep["min_margin"],
            "best_candidate": {"x": x}, "best_report": rep, "oob_count": 0,
        }

    opt = OuterHarnessOptimizer(archive, proposer_fn=_proposer)
    cfg = GenerationConfig(
        domain_id="metamaterials", max_calls=4, enable_sleep=False,
        enable_crossover=True, enable_telemetry=True, enable_metadecomp_router=False,
    )
    _, next_trunk, rec = run_generation(
        archive, cfg, generation_index=2, verifier=v0, active_branch_id="base_v0",
        frontier_tasks=[t1, t2], outer_optimizer=opt, runner_fn=_runner,
    )
    assert saw_batch_brief and saw_crossover_ctx
    assert rec.branch_outcome == "PROMOTED_ACTIVE" and next_trunk.endswith("_xover")


def test_v52_d4_evolvable_solve_graph_verse_gate_and_phase_attribution(tmp_path: Path) -> None:
    """Direction 4: SolverGraph TCB validation, VERSE gate rejection/acceptance, multi-phase execution & attribution."""
    ok_def, errs_def = validate_solve_graph(DEFAULT_SOLVE_GRAPH)
    assert ok_def and not errs_def

    bad_graph = SolveGraphSpec(
        graph_id="cyclic_overflow",
        entry_phase="p1",
        nodes=(
            SolvePhaseNode("p1", "coarse_explore", 0.7, 0.7, next_phase="p2", parallel_fanout=5),
            SolvePhaseNode("p2", "local_refine", 0.6, 0.6, next_phase="p1"),
        ),
    )
    ok_bad, errs_bad = validate_solve_graph(bad_graph)
    assert not ok_bad and len(errs_bad) >= 2

    # VERSE pre-verify rejects invalid policies/solve_graph.json and accepts valid one
    archive = MetronArchive(tmp_path / "arch")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    outer_dir = init_outer_harness_v0(archive)
    parent_dir = archive.inner_harnesses_dir / "base_v0"

    bad_cand = derive_subclass_branch(archive, "base_v0", "sub_bad_sg", aligned_verifier_digest=v0.digest, record_in_lineage=False)
    (bad_cand / "policies" / "solve_graph.json").write_text(json.dumps(bad_graph.to_dict()), encoding="utf-8")
    vr_bad = run_verse_pre_verify(outer_dir, candidate_dir=bad_cand, parent_dir=parent_dir, inner_root=archive.inner_harnesses_dir)
    assert not vr_bad.passed and any("solve_graph_invalid" in e for e in vr_bad.errors)

    good_cand = derive_subclass_branch(archive, "base_v0", "sub_good_sg", aligned_verifier_digest=v0.digest, record_in_lineage=False)
    (good_cand / "policies" / "solve_graph.json").write_text(json.dumps(DEFAULT_SOLVE_GRAPH.to_dict()), encoding="utf-8")
    vr_good = run_verse_pre_verify(outer_dir, candidate_dir=good_cand, parent_dir=parent_dir, inner_root=archive.inner_harnesses_dir)
    assert vr_good.passed and vr_good.checks.get("solve_graph", {}).get("ok") is True

    # Prompt rendering includes compact solve-graph directive when custom graph exists
    inst = load_inner_harness_instance(good_cand, extra_roots=[archive.inner_harnesses_dir])
    loaded_sg, load_errs = load_solve_graph(good_cand)
    assert not load_errs and loaded_sg.graph_id == DEFAULT_SOLVE_GRAPH.graph_id
    t_mock = _make_mock_harbor_task(tmp_path / "tasks", "t_sg")
    prompt = inst.build_prompt(t_mock, tmp_path / "ws_sg", 10, manifest=inst.prepare_workspace(t_mock, tmp_path / "ws_sg"))
    assert "coarse_explore" in prompt and "local_refine" in prompt

    # Execute multi-phase graph with early stop & bottleneck attribution
    def _early_stop_runner(node: SolvePhaseNode, call_budget: int, _wall: float, _state: dict) -> dict:
        if node.phase_id == "local_refine":
            return {"passed": True, "calls_used": 1, "min_margin": 0.4, "primary_score": 1.4, "candidate": {"x": 0.9}, "report": {"passed": True}}
        return {"passed": False, "calls_used": min(call_budget, 1), "min_margin": -0.2, "primary_score": 0.3}

    out = execute_solve_graph(DEFAULT_SOLVE_GRAPH, max_calls=10, max_wall_sec=60.0, phase_runner=_early_stop_runner)
    assert out["passed"] is True and out["calls_used"] <= 3
    assert out["phase_attribution"]["bottleneck_kind"] == "balanced_convergence"
    assert out["phase_attribution"]["casebook_problem"] in PROBLEMS

    # Failing coarse search maps to coarse_missed_basin
    out_fail = execute_solve_graph(
        DEFAULT_SOLVE_GRAPH, max_calls=6, max_wall_sec=60.0,
        phase_runner=lambda n, b, w, s: {"passed": False, "calls_used": b, "min_margin": -2.5, "primary_score": -2.0},
    )
    assert out_fail["passed"] is False and out_fail["phase_attribution"]["casebook_problem"] in PROBLEMS
    assert out_fail["phase_attribution"]["bottleneck_kind"] in ("coarse_missed_basin", "phase_budget_starved")


def test_v52_d5_nonparametric_epistemic_adapters_and_verified_lemmas(tmp_path: Path) -> None:
    """Direction 5: AlgorithmicKernel & MolecularGraph non-parametric adapters, Poset dominance & VerifiedLemma gating."""
    alg = AlgorithmicKernelAdapter()
    w_alg = {"problem_class": "comparison_sort", "exact_precision": True, "input_size_n": 1024, "max_ops_budget": 12000, "memory_kb": 64}
    t_alg_easier = {"problem_class": "comparison_sort", "exact_precision": True, "input_size_n": 512, "max_ops_budget": 15000, "memory_kb": 128}
    t_alg_harder = {"problem_class": "comparison_sort", "exact_precision": True, "input_size_n": 2048, "max_ops_budget": 12000, "memory_kb": 64}
    t_alg_incomp = {"problem_class": "comparison_sort", "exact_precision": True, "input_size_n": 1024, "max_ops_budget": 10000, "memory_kb": 128}
    assert alg.dominates(w_alg, t_alg_easier) is True
    assert alg.dominates(w_alg, t_alg_harder) is False
    assert len(alg.antichain([w_alg, t_alg_easier, t_alg_harder])) == 1
    assert len(alg.antichain([w_alg, t_alg_easier, t_alg_harder, t_alg_incomp])) == 2

    # Information-theoretic n log2 n red-line blocks impossible comparison sort at 0 Oracle calls
    imp_sort = {"problem_class": "comparison_sort", "input_size_n": 1024, "max_ops_budget": 5000, "premises": ["comparison_model", "general_order"]}
    scr_imp = alg.screen_lemmas(imp_sort)
    assert scr_imp["allowed"] is False and scr_imp["action"] == "red_line_block"

    # Small integer key reduction triggers verified_reduction
    red_sort = {"problem_class": "comparison_sort", "input_size_n": 1024, "max_ops_budget": 5000, "key_range": 256, "premises": ["small_integer_keys"]}
    scr_red = alg.screen_lemmas(red_sort)
    assert scr_red["allowed"] is True and scr_red["action"] == "verified_reduction"

    # MolecularGraphAdapter SMILES parsing + valence red-line + LawBook integration
    mol = MolecularGraphAdapter()
    assert DEFAULT_EPISTEMIC_REGISTRY.resolve_for_spec({"smiles": "c1ccccc1"}) is not None
    assert DEFAULT_EPISTEMIC_REGISTRY.resolve_for_spec(w_alg) is not None

    bad_mol = {"smiles": "C(C)(C)(C)(C)C", "premises": ["neutral_closed_shell"]}  # pentavalent carbon!
    scr_mol_bad = mol.screen_lemmas(bad_mol)
    assert scr_mol_bad["allowed"] is False and scr_mol_bad["action"] == "red_line_block"

    pub_dir = tmp_path / "mol_commons"
    pub_dir.mkdir()
    (pub_dir / "PACK.md").write_text("# Molecular Commons\n", encoding="utf-8")
    lb = LawBook(tmp_path / "mol_solver", pub_dir)
    seeded = mol.seed_lawbook(lb)
    assert seeded >= 2
    scr_lb = mol.screen_lemmas({"mw_da": 620.0, "h_bond_donors": 7, "premises": ["oral_drug_like"]}, lawbook=lb)
    assert scr_lb["allowed"] is False and scr_lb["action"] == "red_line_block"


def test_v52_d6_economic_telemetry_ablation_matrix_and_dashboard_html(tmp_path: Path) -> None:
    """Direction 6: Persistent economic ledger, reproducible ablation matrix, and zero-CDN SVG/HTML dashboard."""
    from pipelines.run_generation import run_generation_pipeline

    run_dir = tmp_path / "ac_run"
    dash_path = tmp_path / "dashboard.html"
    rep = run_generation_pipeline(
        domain="acoustics", generations=2, tasks_per_gen=2, seed=1,
        max_calls=4, out_dir=run_dir, dry_run=True, export_dashboard=dash_path,
    )
    assert rep["ok"] is True and rep["commons_phase_locked"] is True
    assert "economics_summary" in rep and rep["economics_summary"]["generations"] == 2
    assert (run_dir / "archive" / "telemetry.jsonl").is_file()
    assert dash_path.is_file()

    html_txt = dash_path.read_text("utf-8")
    assert "http://" not in html_txt and "https://" not in html_txt and "<script" not in html_txt.lower()
    assert html_txt.count("<svg") >= 2

    # Verify inline SVG blocks parse as valid XML
    pos = 0
    svgs = []
    while (start := html_txt.find("<svg", pos)) != -1:
        end = html_txt.find("</svg>", start) + len("</svg>")
        svgs.append(html_txt[start:end])
        pos = end
    assert len(svgs) >= 2
    for svg_xml in svgs:
        ET.fromstring(svg_xml)

    # Run 2-arm ablation matrix & verify comparative deltas + ablation dashboard export
    arms = (
        AblationArmSpec("Full_v52", "All upgrades enabled", {"enable_lf_cascade": True, "enable_sleep": True}),
        AblationArmSpec("Abl_NoSleep", "Sleep disabled", {"enable_lf_cascade": True, "enable_sleep": False}),
    )

    def _run_arm(arm: AblationArmSpec):
        r = run_generation_pipeline(
            domain="acoustics", generations=1, tasks_per_gen=2, seed=3,
            max_calls=4, out_dir=tmp_path / f"ab_{arm.arm_id}", dry_run=True,
            config_overrides=arm.config_overrides,
        )
        econs = [compute_generation_economics(g, domain_id="acoustics") for g in r["generations"]]
        return r["generations"], econs

    ab_rep = run_ablation_matrix(arms, _run_arm)
    assert "arms" in ab_rep and "Full_v52" in ab_rep["arms"] and "Abl_NoSleep" in ab_rep["arms"]
    ab_dash = export_evolution_dashboard_html(
        EvolutionTelemetryLedger(MetronArchive(run_dir / "archive")).load(),
        out_path=tmp_path / "ab_dashboard.html", domain_id="acoustics", ablation_report=ab_rep,
    )
    assert "Abl_NoSleep" in ab_dash.read_text("utf-8")
