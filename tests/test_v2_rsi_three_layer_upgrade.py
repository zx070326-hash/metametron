"""Comprehensive Verification Suite for Metron v2 3-Layer RSI Upgrade & Academic Baselines.

Covers:
  1. Strict AST domain-isolation across `verifier/`, `actor/`, `baselines/`, `loop/`, `metrology/`
     plus the <= 250-line architectural bound on `loop/rsi_loop.py`.
  2. Artifact 3 (`verifier`): AST-safe multi-field `expr` predicates, sandbox security blocking
     malicious code, Mondrian conformal T1 envelopes, ellipsoidal trust regions, multi-domain
     residual isolation, NL & LLM rule compilers, active pairwise human querying, exact conflict
     attribution in Consistency Ratchet, JSON round-trip, and balanced Model Judgment Bench grading.
  3. Artifact 2 (`actor`): sandboxed execution of `Exec-Tools` / `Exec-Policy`, AST security gate,
     T1/T2/T3 signal-routed compilation, empirical behavioral `Recertify` across all 3 substrates,
     `thin_mem -> exec_policy` metabolism sinking, and snapshot serialization.
  4. All 5 academic Self-Evolving Baselines (`memory`, `skill`, `tool`, `decomp`, `orchestrate`)
     + `ColdStartBaseline` + `PromptJudgeVerifier` (live solving, budget adherence, evolution).
  5. Layer 3 (`loop`) multi-round `DualEvolutionLoop.run(...)`, `FrontierBlindspotSignal`,
     10-arm real-physics dual-domain benchmark (`multiband_photonic_emc` + `sponge_lattice_nm2021`),
     6-cell substrate strip ablation, causal A(V0) vs A(VT) proof, Side Bonus exports, and CLI.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import random
import pytest

from pipelines.run_rsi_benchmark import run_dual_domain_benchmark
from metron.actor import (
    ActorHarnessSnapshot,
    ActorMutation,
    ActorRuntime,
    DesignTask,
    ExecToolAsset,
    SandboxedAssetExecutor,
    SignalRoutedActorProposer,
    apply_actor_mutation,
    compile_feasible_projection_policy,
    compile_t1_residual_tool,
    compile_t3_search_policy,
    create_empty_actor_harness,
    pre_gate_verify_asset,
    recertify_harness_on_verifier_shift,
    route_from_certificates,
    sink_thin_mem_to_policy,
)
from metron.baselines import (
    PromptJudgeVerifier,
    build_all_baselines,
)
from metron.cli import main as cli_main
from metron.loop import DualEvolutionLoop
from metron.verifier import (
    CandidateRecord,
    HumanFeedback,
    HybridVerifier,
    LLMDistillRuleCompiler,
    PhysicsEnvelopeRule,
    PreferenceWeights,
    TastePredicate,
    VerifierEvolver,
    VerifierSnapshot,
    candidate_record_from_open_world,
    eval_safe_expression,
    evaluate_model_on_judgment_bench,
    feedback_from_scientist_events,
    verify_predicate_sandbox,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_DOMAIN_TOKENS = (
    "structural_truss",
    "fem_reference",
    "sponge_lattice",
    "truss_3d",
    "scale_rich",
    "difflex",
    "calculix",
    "gdstk",
    "meep",
    "smiles",
    "rdkit",
)


def test_v2_rsi_modules_strictly_domain_isolated_and_loop_lean() -> None:
    rsi_dirs = [
        REPO_ROOT / "src" / "metron" / "core",
        REPO_ROOT / "src" / "metron" / "verifier",
        REPO_ROOT / "src" / "metron" / "actor",
        REPO_ROOT / "src" / "metron" / "baselines",
        REPO_ROOT / "src" / "metron" / "loop",
    ]
    violations: list[str] = []
    for d in rsi_dirs:
        pyfiles = sorted(d.rglob("*.py"))
        assert pyfiles, f"Expected Python files under {d}"
        for pyf in pyfiles:
            src = pyf.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pyf))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("metron.domains"):
                            violations.append(f"{pyf.relative_to(REPO_ROOT)}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith("metron.domains"):
                        violations.append(f"{pyf.relative_to(REPO_ROOT)}: from {node.module}")
            low = src.lower()
            for tok in FORBIDDEN_DOMAIN_TOKENS:
                if tok in low:
                    violations.append(f"{pyf.relative_to(REPO_ROOT)}: token {tok!r}")
    assert not violations, f"Domain coupling leaked into v2 RSI modules: {violations}"

    # Verify Figure 1 architectural constraint: loop/rsi_loop.py <= 250 lines
    rsi_loop_lines = (REPO_ROOT / "src" / "metron" / "loop" / "rsi_loop.py").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(rsi_loop_lines) <= 250, f"rsi_loop.py grew to {len(rsi_loop_lines)} > 250 lines!"


def test_safe_expr_and_t2_sandbox_blocks_malicious_payloads() -> None:
    # Legitimate multi-field derived taste expressions
    assert eval_safe_expression("(max_w / max(min_w, 1e-9)) <= 4.5", {"max_w": 0.18, "min_w": 0.05}) is True
    assert eval_safe_expression("(max_w / max(min_w, 1e-9)) <= 4.5", {"max_w": 0.25, "min_w": 0.05}) is False
    assert eval_safe_expression("len(materials) <= 3", {"materials": ["A", "B", "C"]}) is True

    # Malicious / unsafe AST constructs MUST be rejected
    unsafe_exprs = [
        "__import__('os').system('echo pwn')",
        "open('/etc/passwd').read()",
        "().__class__.__bases__[0].__subclasses__()",
        "eval('1+1')",
        "[x for x in range(10)]",
        "2 ** 100",
        "[0] * 1000000",
        "_private_var <= 5",
    ]
    for bad in unsafe_exprs:
        with pytest.raises(ValueError):
            eval_safe_expression(bad, {"_private_var": 1})

    # TastePredicate with op='expr' validates AST at construction & passes sandbox gate
    pred = TastePredicate(
        predicate_id="aspect_cap",
        field="__expr__",
        op="expr",
        value="(max_w / max(min_w, 1e-9)) <= 4.5",
        expression="(max_w / max(min_w, 1e-9)) <= 4.5",
        margin_expr="4.5 - (max_w / max(min_w, 1e-9))",
        description="Limit feature aspect ratio <= 4.5",
    )
    probe = CandidateRecord("c1", "t1", "dom_a", descriptors={"max_w": 0.25, "min_w": 0.05})
    ok_sb, errs = verify_predicate_sandbox(pred, [probe])
    assert ok_sb is True and not errs

    with pytest.raises(ValueError):
        TastePredicate(
            predicate_id="evil_pred",
            field="__expr__",
            op="expr",
            value="__import__('os')",
            description="Malicious injection",
        )


def test_t1_mondrian_conformal_ellipsoid_multidomain_and_json_roundtrip(tmp_path: Path) -> None:
    v0 = VerifierSnapshot(
        version_id="V0",
        generation=0,
        parent_version_id=None,
        t1_envelopes=(
            PhysicsEnvelopeRule(
                rule_id="env_dom_a_fidelity",
                domain_id="dom_a",
                max_surrogate_discrepancy_rel=0.10,
                feature_bounds={"pitch": (0.0, 0.65)},
            ),
            PhysicsEnvelopeRule(
                rule_id="env_dom_b_fidelity",
                domain_id="dom_b",
                max_surrogate_discrepancy_rel=0.10,
                feature_bounds={"thickness": (0.02, 0.22)},
            ),
        ),
    )

    residuals = [
        # Domain A: clean inside pitch <= 0.65 + OOD mirage at pitch=0.92
        {"domain_id": "dom_a", "features": {"pitch": 0.20}, "rel_discrepancy": 0.015},
        {"domain_id": "dom_a", "features": {"pitch": 0.30}, "rel_discrepancy": 0.018},
        {"domain_id": "dom_a", "features": {"pitch": 0.40}, "rel_discrepancy": 0.020},
        {"domain_id": "dom_a", "features": {"pitch": 0.50}, "rel_discrepancy": 0.024},
        {"domain_id": "dom_a", "features": {"pitch": 0.92}, "rel_discrepancy": 0.350},
        # Domain B: completely separate physics features
        {"domain_id": "dom_b", "features": {"thickness": 0.08}, "rel_discrepancy": 0.012},
        {"domain_id": "dom_b", "features": {"thickness": 0.12}, "rel_discrepancy": 0.016},
        {"domain_id": "dom_b", "features": {"thickness": 0.16}, "rel_discrepancy": 0.019},
        {"domain_id": "dom_b", "features": {"thickness": 0.30}, "rel_discrepancy": 0.400},
    ]
    evolver = VerifierEvolver(fit_trust_ellipsoid=True)
    res = evolver.evolve(v0, new_feedback=(), physics_residuals=residuals)
    assert res.adopted is True
    v1 = res.active_snapshot

    # Verify both domains updated independently with tight conformal quantiles (< 0.05)
    by_id = {e.rule_id: e for e in v1.t1_envelopes}
    assert by_id["env_dom_a_fidelity"].conformal_quantile < 0.05
    assert by_id["env_dom_b_fidelity"].conformal_quantile < 0.05
    assert by_id["env_dom_a_fidelity"].max_z_radius > 0.0

    hyb = HybridVerifier(v1)
    in_env_a = CandidateRecord("ca_ok", "t1", "dom_a", descriptors={"pitch": 0.35}, primary_score=0.9, oracle_discrepancy_rel=0.02)
    ood_a = CandidateRecord("ca_ood", "t1", "dom_a", descriptors={"pitch": 0.88}, primary_score=0.99, oracle_discrepancy_rel=0.30)
    cert_ok = hyb.evaluate(in_env_a)
    cert_ood = hyb.evaluate(ood_a)
    assert cert_ok.passed is True and cert_ok.t1_oracle_replaced is True
    assert cert_ood.verdict == "ESCALATE_TO_ORACLE" and cert_ood.t1_oracle_replaced is False

    # JSON serialization round-trip preserves exact content digest
    snap_path = v1.save_json(tmp_path / "v1.json")
    loaded = VerifierSnapshot.load_json(snap_path)
    assert loaded.digest == v1.digest
    assert loaded.version_id == v1.version_id


def test_nl_llm_distillation_active_queries_and_ratchet_conflict_attribution() -> None:
    cands = {
        "c_big": CandidateRecord("c_big", "t1", "dom_x", descriptors={"num_layers": 10, "max_t": 200.0, "min_t": 20.0}, primary_score=0.95),
        "c_ok": CandidateRecord("c_ok", "t1", "dom_x", descriptors={"num_layers": 5, "max_t": 100.0, "min_t": 30.0}, primary_score=0.88),
        "c_mid": CandidateRecord("c_mid", "t1", "dom_x", descriptors={"num_layers": 6, "max_t": 110.0, "min_t": 28.0}, primary_score=0.87),
    }
    v0 = VerifierSnapshot(version_id="V0", generation=0, parent_version_id=None)

    # 1. Deterministic NL + ratio expression parsing (no extracted_rules needed!)
    fb_nl = [
        HumanFeedback(
            feedback_id="fb_nl_1",
            round_index=1,
            domain_id="dom_x",
            kind="verdict",
            candidate_ids=("c_big",),
            human_approved=False,
            rationale="Require at most 6 num_layers and keep max_t / min_t <= 5.0.",
        ),
        HumanFeedback(
            feedback_id="fb_ok_1",
            round_index=1,
            domain_id="dom_x",
            kind="verdict",
            candidate_ids=("c_ok",),
            human_approved=True,
            rationale="5 layers with low ratio is approved.",
        ),
    ]
    evolver = VerifierEvolver()
    r1 = evolver.evolve(v0, new_feedback=fb_nl, candidates=cands)
    assert r1.adopted is True
    hyb1 = HybridVerifier(r1.active_snapshot)
    assert hyb1.evaluate(cands["c_big"]).verdict == "REJECTED_T2_TASTE"
    assert hyb1.evaluate(cands["c_ok"]).passed is True

    # 2. Active pairwise human query selection excludes seen pairs & returns ranked candidates
    queries = hyb1.select_active_human_queries(list(cands.values()), k=2, seen_pairs={("c_big", "c_ok")})
    assert len(queries) >= 1
    assert all({q["candidate_a"], q["candidate_b"]} != {"c_big", "c_ok"} for q in queries)

    # 3. Consistency Ratchet blocks noisy rule breaking prior consensus & names exact broken ID!
    fb_bad = [
        HumanFeedback(
            feedback_id="fb_noisy",
            round_index=2,
            domain_id="dom_x",
            kind="verdict",
            candidate_ids=("c_big",),
            human_approved=False,
            rationale="Oops require num_layers <= 2.",
        )
    ]
    r_bad = evolver.evolve(r1.active_snapshot, new_feedback=fb_bad, prior_feedback=fb_nl, candidates=cands)
    assert r_bad.adopted is False
    assert "fb_ok_1" in r_bad.conflicting_feedback_ids

    # 4. LLMDistillRuleCompiler rejects unsafe LLM output and handles valid JSON cleanly
    compiler = LLMDistillRuleCompiler(
        llm_fn=lambda _p: json.dumps(
            {
                "rules": [
                    {
                        "tier": "t2",
                        "predicate_id": "llm_unsafe",
                        "op": "expr",
                        "expression": "__import__('os').system('ls')",
                        "value": "__import__('os').system('ls')",
                    },
                    {
                        "tier": "t2",
                        "predicate_id": "llm_clean_cap",
                        "field": "num_layers",
                        "op": "<=",
                        "value": 6,
                    },
                ]
            }
        )
    )
    r_llm = VerifierEvolver(rule_compiler=compiler).evolve(
        v0, new_feedback=[fb_nl[0]], candidates=cands
    )
    assert compiler.calls_made == 1
    assert r_llm.adopted is True
    assert any("llm_unsafe" in msg for msg in r_llm.sandbox_rejected_rules)
    assert "llm_clean_cap" in r_llm.diff_report.added_t2_predicates


def test_actor_sandbox_t1_t2_t3_routing_metabolism_and_serialization(tmp_path: Path) -> None:
    # 1. Sandbox blocks dangerous Actor code assets (imports, reflection, dunders)
    for bad_src in (
        "import os\ndef run(x): return os.getcwd()\n",
        "def run(x): return getattr((), '__class__')\n",
        "def run(x): return __builtins__\n",
    ):
        bad_tool = ExecToolAsset(
            tool_id="evil",
            domain_id="dom_x",
            tool_kind="surrogate",
            source_code=bad_src,
            certified_verifier_digest="ver:1",
        )
        ok_bad, errs_bad = pre_gate_verify_asset(bad_tool)
        assert ok_bad is False and errs_bad

    # 2. Compile T1 Exec-Tool, T2 Feasible Projection (with `expr` & `project_params`), T3 Search
    v1 = VerifierSnapshot(
        version_id="V1",
        generation=1,
        parent_version_id="V0",
        t1_envelopes=(
            PhysicsEnvelopeRule(
                rule_id="env_dom_x",
                domain_id="dom_x",
                max_surrogate_discrepancy_rel=0.10,
                feature_bounds={"pitch": (0.0, 0.65)},
                conformal_quantile=0.02,
            ),
        ),
        t2_predicates=(
            TastePredicate("cap_layers", "num_layers", "<=", 6, "Max 6 layers", domain_id="dom_x"),
            TastePredicate(
                "ratio_expr",
                "__expr__",
                "expr",
                "(max_t / max(min_t, 1e-9)) <= 4.0",
                "Max thickness ratio 4.0",
                domain_id="dom_x",
                expression="(max_t / max(min_t, 1e-9)) <= 4.0",
            ),
        ),
        t3_preference=PreferenceWeights(
            feature_weights={"primary_score": 1.0, "num_layers": -0.5},
            feature_scales={"primary_score": 1.0, "num_layers": 10.0},
            trained_pair_count=3,
        ),
    )

    tool = compile_t1_residual_tool(tool_id="rg_x", domain_id="dom_x", envelopes=v1.t1_envelopes, verifier_digest=v1.digest)
    pol_f = compile_feasible_projection_policy(policy_id="fp_x", domain_id="dom_x", predicates=v1.t2_predicates, verifier_digest=v1.digest)
    pol_s = compile_t3_search_policy(policy_id="t3_x", domain_id="dom_x", preference=v1.t3_preference, verifier_digest=v1.digest)

    for asset in (tool, pol_f, pol_s):
        ok, errs = pre_gate_verify_asset(
            asset, probe_descriptors=[{"num_layers": 5, "max_t": 80.0, "min_t": 30.0, "pitch": 0.3}]
        )
        assert ok is True, f"Pre-gate failed for {asset}: {errs}"

    # Test `project_params` clips numeric parameters into compiled T2 feasible bounds!
    ns = SandboxedAssetExecutor().compile_namespace(pol_f.source_code, "fp_x")
    projected = ns["project_params"]({"num_layers": 12, "min_t": 30.0})
    assert projected["num_layers"] == 6

    # Verify SignalRoutedActorProposer handles ALL 3 tiers (T1, T2, T3)
    h0 = create_empty_actor_harness(verifier_version="V1", verifier_digest=v1.digest)
    proposer = SignalRoutedActorProposer()
    hyb = HybridVerifier(v1)
    c_t1 = CandidateRecord("c_t1", "t1", "dom_x", descriptors={"num_layers": 4, "max_t": 80.0, "min_t": 30.0, "pitch": 0.9}, primary_score=0.95, oracle_discrepancy_rel=0.3)
    c_t2 = CandidateRecord("c_t2", "t1", "dom_x", descriptors={"num_layers": 9, "max_t": 80.0, "min_t": 30.0, "pitch": 0.3}, primary_score=0.92, oracle_discrepancy_rel=0.02)
    c_ok = CandidateRecord("c_ok", "t1", "dom_x", descriptors={"num_layers": 5, "max_t": 80.0, "min_t": 30.0, "pitch": 0.3}, primary_score=0.88, oracle_discrepancy_rel=0.02)

    m1 = proposer.propose(h0, v1, route_from_certificates([hyb.evaluate(c_t1)]), [hyb.evaluate(c_t1)])
    assert m1 is not None and m1.substrate == "exec_tools"
    h1 = apply_actor_mutation(h0, m1)

    m2 = proposer.propose(h1, v1, route_from_certificates([hyb.evaluate(c_t2)]), [hyb.evaluate(c_t2)])
    assert m2 is not None and m2.substrate == "exec_policy" and m2.payload["policy_kind"] == "feasible_projection"
    h2 = apply_actor_mutation(h1, m2)

    r3 = route_from_certificates([hyb.evaluate(c_ok)], has_uncompiled_t3_weights=True)
    m3 = proposer.propose(h2, v1, r3, [hyb.evaluate(c_ok)])
    assert m3 is not None and m3.substrate == "exec_policy" and m3.payload["policy_kind"] == "search_strategy"
    h3 = apply_actor_mutation(h2, m3)

    # Metabolism: sink thin_mem -> exec_policy strictly reduces active_thin_mem_chars
    h_mem = apply_actor_mutation(
        h3,
        ActorMutation("thin_mem", "mem_cap", "temp prior", {"domain_id": "dom_x", "text": "Keep layers <= 6 for lab coating."}),
    )
    assert h_mem.active_thin_mem_chars > 0
    h_sunk = sink_thin_mem_to_policy(h_mem, entry_id="mem_cap", policy_asset=pol_f)
    assert h_sunk.active_thin_mem_chars == 0

    # Serialization round-trip preserves exact content digest
    h_path = h_sunk.save_json(tmp_path / "harness.json")
    assert ActorHarnessSnapshot.load_json(h_path).digest == h_sunk.digest


def test_behavioral_recertification_audits_search_policy_and_preserves_physics() -> None:
    v0 = VerifierSnapshot(version_id="V0", generation=0, parent_version_id=None)
    v1 = VerifierSnapshot(
        version_id="V1",
        generation=1,
        parent_version_id="V0",
        t2_predicates=(
            TastePredicate("cap_layers", "num_layers", "<=", 6, "Max 6 layers", domain_id="dom_x"),
        ),
    )
    cands = {
        "c_12L": CandidateRecord("c_12L", "t1", "dom_x", descriptors={"num_layers": 12}, primary_score=0.98),
        "c_5L": CandidateRecord("c_5L", "t1", "dom_x", descriptors={"num_layers": 5}, primary_score=0.85),
    }
    h0 = create_empty_actor_harness(verifier_version="V0", verifier_digest=v0.digest)
    h1 = apply_actor_mutation(
        h0,
        ActorMutation(
            "exec_tools",
            "exact_forward_physics",
            "Orthogonal forward solver",
            {"domain_id": "dom_x", "tool_kind": "forward_solver", "source_code": "def solve(x): return 1.0\n"},
        ),
    )
    # Search strategy favoring high num_layers (aligned with V0, poisoned under V1!)
    h2 = apply_actor_mutation(
        h1,
        ActorMutation(
            "exec_policy",
            "old_search",
            "Prefer higher num_layers",
            {
                "domain_id": "dom_x",
                "policy_kind": "search_strategy",
                "source_code": "def score_candidate(desc, ps=0.0): return float(desc.get('num_layers', 0)) + ps\n",
            },
        ),
    )
    h3 = apply_actor_mutation(
        h2,
        ActorMutation(
            "thin_mem",
            "old_mem",
            "Exemplar 12L",
            {"domain_id": "dom_x", "text": "12L scores highest.", "supporting_candidate_ids": ["c_12L"]},
        ),
    )

    h_rc, rep = recertify_harness_on_verifier_shift(
        h3,
        old_verifier=v0,
        new_verifier=v1,
        reference_candidates=cands,
        auto_recompile_feasible_policy=False,
    )
    assert rep.orthogonal_physics_preserved == 1
    assert h_rc.exec_tools["exact_forward_physics"].status == "ACTIVE"
    assert rep.stale_policies_flagged == 1
    assert h_rc.exec_policy["old_search"].status == "STALE"
    assert rep.stale_memories_flagged == 1
    assert h_rc.thin_mem[0].status == "STALE"


def test_all_five_academic_baselines_and_prompt_judge_solve_and_evolve() -> None:
    pool = tuple(
        CandidateRecord(
            candidate_id=f"c_{i}",
            task_id="task_1",
            domain_id="dom_x",
            descriptors={"x": float(i), "num_layers": 12 - i},
            primary_score=round(0.5 + 0.05 * i, 3),
            oracle_discrepancy_rel=0.35 if i >= 7 else 0.02,
            perturbed_feasible=(i % 3 != 0),
        )
        for i in range(10)
    )
    task = DesignTask(
        task_id="task_1",
        domain_id="dom_x",
        title="Synthetic Benchmark Task",
        prompt="Find high-score robust design.",
        candidate_pool=pool,
        ground_truth_admit={c.candidate_id: (c.perturbed_feasible and c.oracle_discrepancy_rel <= 0.1) for c in pool},
    )
    v0 = VerifierSnapshot(
        version_id="V0",
        generation=0,
        parent_version_id=None,
        t1_envelopes=(PhysicsEnvelopeRule("e0", "*", max_surrogate_discrepancy_rel=0.6, require_perturbed_feasibility=True),),
    )
    hyb0 = HybridVerifier(v0)

    agents = build_all_baselines()
    assert set(agents.keys()) == {"cold_start", "memory", "skill", "tool", "decomp", "orchestrate"}
    for fname, agent in agents.items():
        res1 = agent.solve_task(task, hyb0, eval_budget=3, rng=random.Random(7))
        assert len(res1.evaluated_candidates) <= 3
        assert res1.cost.verifier_evals <= 3
        cands_map = {c.candidate_id: c for c in res1.evaluated_candidates}
        tr = agent.observe_and_evolve(
            round_index=1,
            certificates=res1.evaluated_certificates,
            candidates=cands_map,
        )
        assert tr.family == fname
        assert tr.stale_assets_detected == 0
        # Solve again after evolution to verify compiled skills/tools/workflows actually execute!
        res2 = agent.solve_task(task, hyb0, eval_budget=3, rng=random.Random(8))
        assert len(res2.evaluated_candidates) <= 3
        assert isinstance(agent.compile_prompt_context(task), str)

    # Verify PromptJudgeVerifier supports BOTH pluggable LLM judge hook AND rubric evaluation
    pj_llm = PromptJudgeVerifier(llm_judge_fn=lambda _p, c: {"passed": c.descriptors["num_layers"] <= 6, "score": c.primary_score})
    cert_llm = pj_llm.evaluate(pool[0])  # num_layers=12 -> rejected
    assert cert_llm.passed is False and cert_llm.t1_oracle_replaced is False

    pj_rubric = PromptJudgeVerifier(seed=42)
    pj_rubric.ingest_feedback(
        [HumanFeedback("hf1", 1, "dom_x", "critique", ("c_0",), "Avoid exotic designs and num_layers <= 6.")]
    )
    cert_r = pj_rubric.evaluate(pool[0])
    assert cert_r.t1_oracle_replaced is False  # Prompt judge can NEVER certify exact oracle replacement!


def test_real_physics_dual_domain_10_arm_benchmark_and_side_bonus(tmp_path: Path) -> None:
    report = run_dual_domain_benchmark(seed=2026, eval_budget=3, output_dir=tmp_path)
    by_arm = {a.arm_id: a for a in report.arm_results}

    # All 10 arms present
    expected_arms = {"B0", "B1", "B2", "B3", "B4", "B5", "Abl_V0", "Abl_PromptV", "Abl_NoRecert", "Ours"}
    assert set(by_arm.keys()) == expected_arms

    # Ours dominates all static-verifier baselines & ablations on blind true pass, score, & zero mirage!
    ours = by_arm["Ours"]
    assert ours.blind_true_pass_rate == 1.0
    assert ours.surrogate_mirage_rate == 0.0
    assert ours.pass_forgetting_fgt == 0.0
    assert ours.stale_assets_caught >= 2
    assert ours.post_shift_true_pass_rate > by_arm["Abl_NoRecert"].post_shift_true_pass_rate
    assert ours.evaluator_shift_resilience > by_arm["Abl_NoRecert"].evaluator_shift_resilience
    for stronger_static in ("B1", "B2", "B4", "B5"):
        assert by_arm[stronger_static].blind_true_pass_rate > by_arm["B0"].blind_true_pass_rate
    for weaker in ("B0", "B1", "B2", "B3", "B4", "B5", "Abl_V0", "Abl_PromptV"):
        assert ours.blind_true_pass_rate > by_arm[weaker].blind_true_pass_rate
        assert ours.blind_mean_true_score > by_arm[weaker].blind_mean_true_score

    # Verifier blind Mimic-Human progression strictly climbs V0 -> V1 -> V2 with 0% false replacement
    v_prog = report.verifier_progression
    assert len(v_prog) == 3  # V0, V1, V2
    assert v_prog[0].verdict_accuracy < v_prog[1].verdict_accuracy < v_prog[2].verdict_accuracy
    assert v_prog[2].verdict_accuracy == 1.0
    assert v_prog[2].pairwise_agreement == 1.0
    assert v_prog[2].false_rejection_rate == 0.0
    assert v_prog[2].false_replacement_rate == 0.0
    assert v_prog[2].oracle_replacement_rate > 0.5
    assert report.prompt_judge_mimic_human is not None
    # Fair non-strawman PromptJudge genuinely catches explicit rules, yet lags V2 & never replaces oracle
    assert report.prompt_judge_mimic_human.human_rejection_recall > 0.35
    assert report.prompt_judge_mimic_human.oracle_replacement_rate == 0.0
    assert v_prog[2].verdict_accuracy > report.prompt_judge_mimic_human.verdict_accuracy

    # 6-Cell Component Strip Ablation proves orthogonal value of Exec-Tools, Exec-Policy, and Recertify
    cells = {c.label: c for c in report.component_strip_ablation.cells}
    assert cells["full_HT"].blind_true_pass_rate == 1.0
    assert cells["H0_cold_start"].blind_true_pass_rate < cells["full_HT"].blind_true_pass_rate
    assert cells["exec_tools_only"].blind_true_pass_rate < cells["full_HT"].blind_true_pass_rate
    assert cells["no_recertification"].blind_true_pass_rate < cells["full_HT"].blind_true_pass_rate
    assert cells["full_HT"].mean_cost_units < cells["exec_policy_only"].mean_cost_units

    # Causal Verifier Proof: A(VT) strictly beats A(V0)
    assert report.causal_verifier_ablation.vt_win_rate == 1.0
    assert report.causal_verifier_ablation.vt_true_pass_rate > report.causal_verifier_ablation.v0_true_pass_rate

    # Side Bonus artifacts & Model Judgment Bench balanced grading
    assert (tmp_path / "benchmark_report.md").is_file()
    assert (tmp_path / "final_verifier.json").is_file()
    assert (tmp_path / "final_actor_harness.json").is_file()
    assert (tmp_path / "model_judgment_bench_v2.json").is_file()
    assert (tmp_path / "dpo_distillation_pack.jsonl").is_file()
    assert (tmp_path / "sdpo_distillation_pack.jsonl").is_file()

    bench2 = json.loads((tmp_path / "model_judgment_bench_v2.json").read_text(encoding="utf-8"))
    final_v = VerifierSnapshot.load_json(tmp_path / "final_verifier.json")
    hyb_final = HybridVerifier(final_v)

    def _verifier_as_judge(item: dict) -> dict:
        if item["question_type"] == "pairwise_scientific_judgment":
            ca = CandidateRecord.from_dict(item["candidate_a"])
            cb = CandidateRecord.from_dict(item["candidate_b"])
            pref, _, _ = hyb_final.compare_pair(ca, cb)
            return {"preferred_candidate_id": pref}
        c = CandidateRecord.from_dict(item["candidate"])
        return {"admit": hyb_final.evaluate(c).passed}

    graded = evaluate_model_on_judgment_bench(bench2, _verifier_as_judge)
    assert graded["pairwise_accuracy"] == 1.0
    assert graded["balanced_single_accuracy"] == 1.0


def test_emergent_loop_multi_round_and_cli_dual_evolve_and_bridges(tmp_path: Path) -> None:
    # 1. Open-world & scientist event bridges
    ow_rec = candidate_record_from_open_world(
        task_id="ow_1",
        subdomain="photonic_meta",
        candidate_id="ow_c1",
        candidate_params={"layers": 5},
        verifier_output={"passed": False, "primary_score": 0.72, "margins": {"min_gap": -0.04}},
    )
    assert ow_rec.domain_id == "photonic_meta"
    assert len(ow_rec.physics_faults) == 1

    fbs = feedback_from_scientist_events(
        [
            {
                "event_id": "sci_1",
                "track": "blind_judgment",
                "preferred_label": "B",
                "rejection_tags": {"A": "robustness_fragile", "B": "acceptable"},
                "rationale": "B is much more robust.",
            }
        ],
        domain_id="dom_x",
        blind_label_to_candidate={"A": "cand_a", "B": "cand_b"},
    )
    assert any(f.kind == "pairwise" and f.preferred_candidate_id == "cand_b" for f in fbs)
    assert any(f.kind == "verdict" and f.candidate_ids == ("cand_a",) and f.human_approved is False for f in fbs)

    # 2. DualEvolutionLoop.run(...) multi-round closed loop + FrontierBlindspotSignal
    v0 = VerifierSnapshot("V0", 0, None)
    h0 = create_empty_actor_harness(verifier_version="V0", verifier_digest=v0.digest)
    c_bad = CandidateRecord("c_bad", "t1", "dom_x", descriptors={"num_layers": 10}, primary_score=0.95)
    c_good = CandidateRecord("c_good", "t1", "dom_x", descriptors={"num_layers": 5}, primary_score=0.88)

    def _solve(h: ActorHarnessSnapshot, tids: list[str]) -> dict[str, CandidateRecord]:
        rt = ActorRuntime(h)
        kept, _, _ = rt.filter_with_feasible_policies("dom_x", [c_bad, c_good])
        pick = kept[0] if kept else c_bad
        return {tid: pick for tid in tids}

    summary = DualEvolutionLoop(auto_recompile_on_shift=False, max_actor_steps_per_round=2).run(
        rounds_spec=[
            {
                "round_index": 1,
                "frontier_task_ids": ["t1"],
                "new_human_feedback": [
                    HumanFeedback("hf1", 1, "dom_x", "verdict", ("c_bad",), "Keep num_layers <= 6.", human_approved=False)
                ],
                "feedback_candidates": {"c_bad": c_bad, "c_good": c_good},
            }
        ],
        initial_harness=h0,
        initial_verifier=v0,
        solve_fn=_solve,
    )
    assert summary.final_verifier.version_id == "V1"
    assert summary.rounds[0].actor_adopted is True
    assert summary.rounds[0].blindspot_signal is not None
    assert "t1" in summary.rounds[0].blindspot_signal.solved_task_ids

    # 3. CLI `metron dual-evolve` dry-run & live execution
    rc_dry = cli_main(["dual-evolve", "--workspace", str(tmp_path / "cli_dry"), "--dry-run"])
    assert rc_dry == 0

    fb_file = tmp_path / "fb.json"
    cands_file = tmp_path / "cands.json"
    fb_file.write_text(
        json.dumps([HumanFeedback("hf_cli", 1, "dom_x", "verdict", ("c_bad",), "Keep num_layers <= 6.", human_approved=False).to_dict()]),
        encoding="utf-8",
    )
    cands_file.write_text(
        json.dumps({"c_bad": c_bad.to_dict(), "c_good": c_good.to_dict()}),
        encoding="utf-8",
    )
    cli_ws = tmp_path / "cli_live"
    rc_live = cli_main(
        [
            "dual-evolve",
            "--workspace",
            str(cli_ws),
            "--feedback",
            str(fb_file),
            "--candidates",
            str(cands_file),
        ]
    )
    assert rc_live == 0
    assert (cli_ws / "verifier_active.json").is_file()
    assert (cli_ws / "actor_harness_active.json").is_file()
    assert (cli_ws / "sdpo_pack.jsonl").is_file()
    cli_h = ActorHarnessSnapshot.load_json(cli_ws / "actor_harness_active.json")
    assert len(cli_h.active_policies()) >= 1


def test_boundary_eval_budget_one_and_empty_observe_and_multi_seed_stability() -> None:
    pool = (
        CandidateRecord("c1", "t1", "dom_x", descriptors={"x": 1.0}, primary_score=0.7),
        CandidateRecord("c2", "t1", "dom_x", descriptors={"x": 2.0}, primary_score=0.9),
    )
    task = DesignTask("t1", "dom_x", "Tiny", "Tiny task", candidate_pool=pool)
    hyb0 = HybridVerifier(VerifierSnapshot("V0", 0, None))

    # Empty observe_and_evolve & tight eval_budget=1 MUST never crash or overrun budget
    for name, agent in build_all_baselines().items():
        tr0 = agent.observe_and_evolve(round_index=0, certificates=(), candidates={})
        assert tr0.family == name
        res = agent.solve_task(task, hyb0, eval_budget=1, rng=random.Random(1))
        assert len(res.evaluated_candidates) == 1
        assert res.cost.verifier_evals == 1

    # Multi-seed stability across 3 distinct seeds on real dual-domain physics
    for s in (2026, 2027, 2028):
        rep = run_dual_domain_benchmark(seed=s, eval_budget=3)
        by_arm = {a.arm_id: a for a in rep.arm_results}
        assert by_arm["Ours"].blind_true_pass_rate == 1.0
        assert by_arm["Ours"].surrogate_mirage_rate == 0.0
        assert by_arm["Ours"].pass_forgetting_fgt == 0.0
        assert by_arm["Ours"].blind_true_pass_rate > by_arm["B0"].blind_true_pass_rate
        assert by_arm["Ours"].blind_true_pass_rate > by_arm["Abl_V0"].blind_true_pass_rate
        assert by_arm["Ours"].blind_true_pass_rate > by_arm["Abl_PromptV"].blind_true_pass_rate
        assert by_arm["Ours"].post_shift_true_pass_rate > by_arm["Abl_NoRecert"].post_shift_true_pass_rate
        assert rep.verifier_progression[-1].false_replacement_rate == 0.0


def test_security_sandbox_rce_dos_safe_expr_boolop_and_none_safety() -> None:
    # 1. Generator/frame RCE escapes, str.format escapes, and infinite-loop DoS MUST be blocked!
    rce_payloads = (
        "def f(x):\n    g = (i for i in [1])\n    return g.gi_frame.f_builtins\n",
        "def f(x):\n    holder = []\n    def gen():\n        yield holder[0].gi_frame.f_back.f_builtins\n    g = gen()\n    holder.append(g)\n    return list(g)\n",
        "def f(x):\n    return '{0.__class__}'.format(x)\n",
        "def f(x):\n    while True:\n        pass\n",
    )
    for idx, src in enumerate(rce_payloads):
        tool = ExecToolAsset(f"evil_{idx}", "dom", "surrogate", src, "ver:1")
        ok, errs = pre_gate_verify_asset(tool, timeout_sec=0.5)
        assert ok is False and errs, f"Payload #{idx} bypassed sandbox pre-gate!"

    # 2. safe_expr BoolOp preserves Python value semantics & blocks bignum power DoS
    assert eval_safe_expression("(a or b) <= 5", {"a": 10, "b": 0}) is False
    assert eval_safe_expression("(a and b) <= 5", {"a": 1, "b": 10}) is False
    with pytest.raises(ValueError):
        eval_safe_expression("((((10**12)**12)**12)**12)", {})

    # 3. Compiled feasible policy handles None / wrong types & dotted fields safely without TypeError
    pol = compile_feasible_projection_policy(
        policy_id="fp_safe",
        domain_id="dom",
        predicates=[
            TastePredicate("p_num", "min_t", ">=", 20.0, "min 20", domain_id="dom"),
            TastePredicate("p_dot", "geom.layers", "<=", 6, "max 6", domain_id="dom"),
        ],
        verifier_digest="ver:1",
    )
    ns = SandboxedAssetExecutor().compile_namespace(pol.source_code, "fp_safe")
    assert ns["check_feasible"]({"min_t": None, "geom": {"layers": 4}}) == (False, ["p_num"])
    assert ns["check_feasible"]({"min_t": "bad", "geom": {"layers": 4}}) == (False, ["p_num"])
    assert ns["check_feasible"]({"min_t": 25.0, "geom": {"layers": 4}}) == (True, [])

    # 4. Compiled T1 residual tool checks per-rule limits without cross-rule bleeding
    rg = compile_t1_residual_tool(
        tool_id="rg_per_rule",
        domain_id="dom",
        envelopes=[
            PhysicsEnvelopeRule("r1", "dom", max_surrogate_discrepancy_rel=0.25, residual_bias=0.20, conformal_quantile=0.0),
            PhysicsEnvelopeRule("r2", "dom", max_surrogate_discrepancy_rel=0.10, residual_bias=0.01, conformal_quantile=0.06),
        ],
        verifier_digest="ver:1",
    )
    rg_ns = SandboxedAssetExecutor().compile_namespace(rg.source_code, "rg_per_rule")
    out = rg_ns["predict_discrepancy"]({})
    assert out["in_envelope"] is True and abs(out["conformal_upper"] - 0.20) < 1e-6


def test_verifier_t1_t2_priority_compound_bounds_custom_t1_ratchet_conflict_isolation_and_recertify() -> None:
    # 1. HybridVerifier T1/T2 interaction priority & missing domain envelope feature check
    v = VerifierSnapshot(
        "V1",
        1,
        "V0",
        t1_envelopes=(PhysicsEnvelopeRule("e1", "dom", max_surrogate_discrepancy_rel=0.10, feature_bounds={"pitch": (0.0, 0.65)}),),
        t2_predicates=(TastePredicate("p1", "num_layers", "<=", 6, "max 6", domain_id="dom"),),
    )
    hyb = HybridVerifier(v)
    # OOD + T2 fail -> cheap T2 rejection before expensive oracle escalation, oracle_replaced=False
    c_both = CandidateRecord("c_both", "t1", "dom", descriptors={"num_layers": 12, "pitch": 0.90}, primary_score=0.9)
    cert_both = hyb.evaluate(c_both)
    assert cert_both.verdict == "REJECTED_T2_TASTE"
    assert cert_both.recommended_actor_target == "exec_policy_feasible"
    assert cert_both.t1_oracle_replaced is False
    # Hard CORE_F05 + OOD -> immediate REJECTED_T1_PHYSICS (never escalate known-broken design!)
    c_hard = CandidateRecord("c_hard", "t1", "dom", descriptors={"num_layers": 4, "pitch": 0.90}, perturbed_feasible=False)
    assert hyb.evaluate(c_hard).verdict == "REJECTED_T1_PHYSICS"
    # Missing domain-specific envelope feature -> ESCALATE_TO_ORACLE, never silent oracle_replaced=True
    c_miss = CandidateRecord("c_miss", "t1", "dom", descriptors={"num_layers": 4})
    cert_miss = hyb.evaluate(c_miss)
    assert cert_miss.verdict == "ESCALATE_TO_ORACLE" and cert_miss.t1_oracle_replaced is False

    # 2. Compound bounds on same field, useless rule rejection, custom T1 rule preservation, & conflict isolation
    ev = VerifierEvolver()
    c_low = CandidateRecord("c_low", "t1", "dom", descriptors={"thickness": 5.0})
    c_mid = CandidateRecord("c_mid", "t1", "dom", descriptors={"thickness": 25.0})
    c_hi = CandidateRecord("c_hi", "t1", "dom", descriptors={"thickness": 80.0})
    cands = {"c_low": c_low, "c_mid": c_mid, "c_hi": c_hi}

    res_cmp = ev.evolve(
        VerifierSnapshot("V0", 0, None),
        new_feedback=[HumanFeedback("f_cmp", 1, "dom", "verdict", ("c_low",), "Keep thickness >= 10 and thickness <= 50.", human_approved=False)],
        candidates=cands,
    )
    assert res_cmp.adopted is True
    assert len(res_cmp.active_snapshot.t2_predicates) == 2
    hyb_cmp = HybridVerifier(res_cmp.active_snapshot)
    assert not hyb_cmp.evaluate(c_low).passed and hyb_cmp.evaluate(c_mid).passed and not hyb_cmp.evaluate(c_hi).passed

    # Useless rule failing to improve unresolved feedback MUST be rejected by Consistency Ratchet
    res_useless = ev.evolve(
        VerifierSnapshot("V0", 0, None),
        new_feedback=[
            HumanFeedback(
                "f_u", 1, "dom", "verdict", ("c_low",), "Reject", human_approved=False,
                extracted_rules=({"tier": "t2", "predicate_id": "noop", "field": "thickness", "op": "<=", "value": 999},),
            )
        ],
        candidates=cands,
    )
    assert res_useless.adopted is False

    # Custom T1 rule ID preserves feature_bounds during physics_residuals calibration
    v_cust = VerifierSnapshot("V0", 0, None, t1_envelopes=(PhysicsEnvelopeRule("my_env", "dom", feature_bounds={"pitch": (0.0, 0.65)}),))
    res_cust = ev.evolve(
        v_cust,
        new_feedback=(),
        physics_residuals=[
            {"domain_id": "dom", "features": {"pitch": 0.2}, "rel_discrepancy": 0.01},
            {"domain_id": "dom", "features": {"pitch": 0.3}, "rel_discrepancy": 0.02},
            {"domain_id": "dom", "features": {"pitch": 0.4}, "rel_discrepancy": 0.03},
            {"domain_id": "dom", "features": {"pitch": 0.9}, "rel_discrepancy": 0.40},
        ],
    )
    assert len(res_cust.active_snapshot.t1_envelopes) == 1
    assert res_cust.active_snapshot.t1_envelopes[0].rule_id == "my_env"
    assert res_cust.active_snapshot.t1_envelopes[0].conformal_quantile < 0.05

    # Multi-scientist noisy feedback conflict isolation adopts clean rule & quarantines conflicting rule
    ev_iso = VerifierEvolver(isolate_conflicting_feedback=True)
    prior_ok = [HumanFeedback("prior_mid", 1, "dom", "verdict", ("c_mid",), "Approve mid.", human_approved=True)]
    noisy_batch = [
        HumanFeedback("sci_good", 2, "dom", "verdict", ("c_hi",), "Keep thickness <= 50.", human_approved=False),
        HumanFeedback("sci_noisy", 2, "dom", "verdict", ("c_mid",), "Oops thickness <= 10.", human_approved=False),
    ]
    res_iso = ev_iso.evolve(VerifierSnapshot("V0", 0, None), new_feedback=noisy_batch, prior_feedback=prior_ok, candidates=cands)
    assert res_iso.adopted is True
    assert "sci_noisy" in res_iso.quarantined_feedback_ids
    assert HybridVerifier(res_iso.active_snapshot).evaluate(c_mid).passed is True
    assert HybridVerifier(res_iso.active_snapshot).evaluate(c_hi).passed is False

    # 3. Recertify marks wildcard surrogate tool & unfixable search_strategy STALE
    v_old = VerifierSnapshot("V0", 0, None, t3_preference=PreferenceWeights(feature_weights={"num_layers": 2.0}, feature_scales={"num_layers": 10.0}))
    v_new = VerifierSnapshot(
        "V1", 1, "V0",
        t1_envelopes=(PhysicsEnvelopeRule("e_dom", "dom_a", max_surrogate_discrepancy_rel=0.10),),
        t2_predicates=(TastePredicate("p_cap", "num_layers", "<=", 6, "max 6", domain_id="dom_a"),),
        t3_preference=v_old.t3_preference,
    )
    h0 = create_empty_actor_harness(verifier_version="V0", verifier_digest=v_old.digest)
    h1 = apply_actor_mutation(h0, ActorMutation("exec_tools", "wild_surr", "wildcard surrogate", {"domain_id": "*", "tool_kind": "surrogate", "source_code": "def f(x): return 0.5\n"}))
    h2 = apply_actor_mutation(h1, ActorMutation("exec_policy", "search_a", "old search", {"domain_id": "dom_a", "policy_kind": "search_strategy", "source_code": "def score_candidate(d, p=0.0): return float(d.get('num_layers', 0))\n"}))
    c_rc = {
        "c12": CandidateRecord("c12", "t1", "dom_a", descriptors={"num_layers": 12}, primary_score=0.9),
        "c4": CandidateRecord("c4", "t1", "dom_a", descriptors={"num_layers": 4}, primary_score=0.8),
    }
    h_rc, _ = recertify_harness_on_verifier_shift(h2, old_verifier=v_old, new_verifier=v_new, reference_candidates=c_rc, auto_recompile_feasible_policy=True)
    assert h_rc.exec_tools["wild_surr"].status == "STALE"
    assert h_rc.exec_policy["search_a"].status == "STALE"

    # 4. PromptJudgeVerifier rejects egregious single-rule violations (non-strawman!) & bills prompt tokens
    pj = PromptJudgeVerifier(judge_noise_std=0.0, seed=42)
    pj.ingest_feedback([HumanFeedback("f1", 1, "dom_a", "verdict", ("c12",), "Require num_layers <= 6.", human_approved=False)])
    cert_pj = pj.evaluate(CandidateRecord("c_big", "t1", "dom_a", descriptors={"num_layers": 20}, primary_score=0.95))
    assert cert_pj.passed is False and cert_pj.verdict == "REJECTED_T2_TASTE"
    assert pj.last_prompt_tokens > 0

    # 5. DualEvolutionLoop.run MUST NOT retain Consistency-Ratchet-rejected feedback in prior_feedback!
    c_good = CandidateRecord("cg", "t1", "dom_z", descriptors={"num_layers": 4}, primary_score=0.8)
    c_bad = CandidateRecord("cb", "t1", "dom_z", descriptors={"num_layers": 10}, primary_score=0.9)
    v_init = VerifierSnapshot("V0", 0, None)
    h_init = create_empty_actor_harness(verifier_version="V0", verifier_digest=v_init.digest)
    loop_sum = DualEvolutionLoop().run(
        rounds_spec=[
            {
                "round_index": 1,
                "frontier_task_ids": ["t1"],
                "new_human_feedback": [
                    HumanFeedback("r1_rej", 1, "dom_z", "verdict", ("cb",), "Keep num_layers <= 6.", human_approved=False),
                    HumanFeedback("r1_ok", 1, "dom_z", "verdict", ("cg",), "Approve 4L.", human_approved=True),
                ],
                "feedback_candidates": {"cg": c_good, "cb": c_bad},
            },
            {
                "round_index": 2,
                "frontier_task_ids": ["t1"],
                "new_human_feedback": [
                    HumanFeedback("r2_bad", 2, "dom_z", "verdict", ("cg",), "Oops num_layers <= 2.", human_approved=False),
                ],
                "feedback_candidates": {"cg": c_good, "cb": c_bad},
            },
            {
                "round_index": 3,
                "frontier_task_ids": ["t1"],
                "new_human_feedback": [
                    HumanFeedback("r3_pair", 3, "dom_z", "pairwise", ("cg", "cb"), "Prefer cg.", preferred_candidate_id="cg"),
                ],
                "feedback_candidates": {"cg": c_good, "cb": c_bad},
            },
        ],
        initial_harness=h_init,
        initial_verifier=v_init,
        solve_fn=lambda _h, tids: {t: c_good for t in tids},
    )
    assert loop_sum.rounds[1].verifier_adopted is False
    assert "r2_bad" not in loop_sum.final_verifier.distilled_feedback_ids
    assert loop_sum.rounds[2].verifier_adopted is True

    # 6. Anti-leakage verification: surrogate blind candidates in dual-domain benchmark have 0.0 discrepancy
    from pipelines.run_rsi_benchmark import build_dual_domain_real_physics_curriculum

    cur = build_dual_domain_real_physics_curriculum(seed=2026)
    for bt in cur["blind_tasks"]:
        assert bt.exact_oracle_fn is not None
        for cand in bt.candidate_pool:
            assert cand.oracle_fidelity_tier == "surrogate"
            assert cand.oracle_discrepancy_rel == 0.0



