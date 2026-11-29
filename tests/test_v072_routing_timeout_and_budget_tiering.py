"""Verification Suite for Metron v0.7.2 Live-Stress Engineering Fixes (#1 + #2 + #3).

Verifies all three domain-agnostic engineering improvements exposed by the 134-trace
live dual-LLM benchmarks:
  1. Metadata-driven quantitative postflight / Tier-2 robustness routing (`diagnose.py`):
     - Structurally valid candidates failing `postflight` / `tier2_robustness` `WRONG_SIZE`
       faults unlock `("code_lib", "code_tool", "context_trigger")` instead of Route-6 lock-in.
     - Preflight / schema (`CORE_F02`) failures still route to procedural fixes first.
     - `Text-Only` ablations intersect cleanly via `allowed_axes_filter`.
  2. Timeout-aware metrological Selection Gate & bounded honest retries (`protocol.py` + `engine.py`):
     - `timed_out=True` propagates into `EpisodeOutcome.extra`, appends `SOLVER_TIMEOUT`,
       and forces `passed=False` (blocking silent fallback passes).
     - `base` timeout cannot cause false adoption when `cand` does not pass (`inconclusive_base_timeout`).
     - `cand` timeout cannot fake a win via fallback score or `reality_gain` (`candidate_timed_out`)
       and never pollutes `ParetoArchive`.
     - Genuine timeout elimination (passing `cand` where `base` timed out) adopts via `pass_gain`.
     - `max_timeout_retries=1` recovers transient timeouts while billing 100% of retry cost.
  3. First-class Train/Val budget tiering, preloaded Zone-B tool visibility, per-task timeout,
     and in-place `code_lib` refinement guidance (`llm_driver.py` + `cli.py`).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from metron.core.harness import MetronHarness
from metron.core.types import (
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F05_ROBUSTNESS_COLLAPSE,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    Consequence,
    Exactness,
    QualificationStatus,
    Spec,
    ToolKind,
)
from metron.outer import (
    CLIExecMetaProposer,
    CLIExecSolverAdapter,
    EpisodeCost,
    EpisodeOutcome,
    GenericStreamTaskEnv,
    HarnessBundle,
    HarnessMutation,
    OuterHarnessEngine,
    OuterTask,
    RegressionBudget,
    TaskEnvironment,
    create_empty_bundle,
    diagnose,
    run_automated_outer_loop,
)
from metron.outer.engine import CallableMetaProposer
from tests.test_v071_robustness_declarative_and_evolve import _V071ToyPack, _make_base_spec


# =============================================================================
# 1. Fix #1: Metadata-Driven Quantitative Postflight & CORE_F05 Routing
# =============================================================================
def test_fix1_quantitative_postflight_unlocks_code_substrate(tmp_path: Path) -> None:
    """Valid-schema postflight / CORE_F05 WRONG_SIZE faults unlock code_lib/code_tool."""
    b0 = create_empty_bundle(tmp_path / "b0", gen_id="gen_0000")

    # Arbitrary domain postflight WRONG_SIZE fault + CORE_F05 (zero preflight CORE_F02)
    o_quant = EpisodeOutcome(
        task_id="t_quant",
        gen_id=b0.gen_id,
        bundle_digest=b0.bundle_digest,
        passed=False,
        primary_score=19.5,
        faults=("CUSTOM_F03_METRIC_BELOW_SPEC", CORE_F05_ROBUSTNESS_COLLAPSE),
        privileged_feedback={
            "domain": "synthetic_field",
            "ruling_faults": [
                {
                    "code": "CUSTOM_F03_METRIC_BELOW_SPEC",
                    "stage": "postflight",
                    "exactness": Exactness.THRESHOLD.value,
                    "consequence": Consequence.WRONG_SIZE.value,
                    "message": "Quantitative metric below spec threshold.",
                },
                {
                    "code": CORE_F05_ROBUSTNESS_COLLAPSE,
                    "stage": "tier2_robustness",
                    "exactness": Exactness.THRESHOLD.value,
                    "consequence": Consequence.WRONG_SIZE.value,
                    "message": "Perturbed variant breached spec threshold.",
                },
            ],
        },
        extra={"domain": "synthetic_field"},
    )
    diag = diagnose(b0, [o_quant])
    assert diag.dominant_route == "code_lib"
    assert diag.recommended_axis == "code_lib"
    assert diag.allowed_axes == ("code_lib", "code_tool", "context_trigger")

    # Preflight schema error (CORE_F02) on same episode stays in procedural Route 6 first
    o_preflight = EpisodeOutcome(
        task_id="t_schema",
        gen_id=b0.gen_id,
        bundle_digest=b0.bundle_digest,
        passed=False,
        primary_score=0.0,
        faults=(CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL, "CUSTOM_F03_METRIC_BELOW_SPEC"),
        privileged_feedback={
            "domain": "synthetic_field",
            "ruling_faults": [
                {
                    "code": CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    "stage": "declarative_spec_constraint",
                    "exactness": Exactness.EXACT.value,
                    "consequence": Consequence.WRONG_SUBJECT.value,
                    "message": "Candidate failed declarative max_layers constraint.",
                },
                {
                    "code": "CUSTOM_F03_METRIC_BELOW_SPEC",
                    "stage": "postflight",
                    "exactness": Exactness.THRESHOLD.value,
                    "consequence": Consequence.WRONG_SIZE.value,
                    "message": "Empty candidate metric below spec.",
                },
            ],
        },
        extra={"domain": "synthetic_field"},
    )
    diag_pre = diagnose(b0, [o_preflight])
    assert diag_pre.dominant_route == "context_episodic"
    assert "code_lib" not in diag_pre.allowed_axes

    # CORE_F06 still takes priority via Route 1b
    o_f06 = EpisodeOutcome(
        task_id="t_f06",
        gen_id=b0.gen_id,
        bundle_digest=b0.bundle_digest,
        passed=False,
        primary_score=10.0,
        faults=(CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT, CORE_F05_ROBUSTNESS_COLLAPSE),
        privileged_feedback={"domain": "synthetic_field"},
        extra={"domain": "synthetic_field"},
    )
    diag_f06 = diagnose(b0, [o_f06])
    assert diag_f06.dominant_route == "code_tool"
    assert diag_f06.recommended_tool_kind == "surrogate"


# =============================================================================
# 2. Fix #2: Timeout-Aware Selection Gate & Honest Bounded Retries
# =============================================================================
class _ScriptedTimeoutEnv(TaskEnvironment):
    """Deterministic TaskEnvironment for testing timeout selection gate & retry billing."""

    def __init__(self, script: dict[tuple[str, str], list[EpisodeOutcome]]) -> None:
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[tuple[str, str]] = []

    def run_episode(self, task: OuterTask, bundle: HarnessBundle, workdir: Path) -> EpisodeOutcome:
        key = (task.task_id, bundle.gen_id)
        self.calls.append(key)
        queue = self.script[key]
        out = queue.pop(0) if len(queue) > 1 else queue[0]
        return EpisodeOutcome(
            task_id=task.task_id,
            gen_id=bundle.gen_id,
            bundle_digest=bundle.bundle_digest,
            passed=out.passed,
            primary_score=out.primary_score,
            higher_is_better=out.higher_is_better,
            faults=out.faults,
            cost=out.cost,
            privileged_feedback=dict(out.privileged_feedback),
            extra=dict(out.extra),
        )


def _mk_out(
    tid: str,
    *,
    passed: bool,
    score: float,
    timed_out: bool = False,
    faults: tuple[str, ...] = (),
    oracle_calls: int = 2,
    wall_sec: float = 1.0,
) -> EpisodeOutcome:
    f_all = tuple(dict.fromkeys((*faults, "SOLVER_TIMEOUT"))) if timed_out else faults
    return EpisodeOutcome(
        task_id=tid,
        gen_id="placeholder",
        bundle_digest="placeholder",
        passed=(False if timed_out else passed),
        primary_score=score,
        faults=f_all,
        cost=EpisodeCost(oracle_calls=oracle_calls, compute_sec=wall_sec, wall_sec=wall_sec),
        privileged_feedback={"domain": "toy", **({"timed_out": True} if timed_out else {})},
        extra={"domain": "toy", "timed_out": timed_out},
    )


def _one_trigger_proposer(bundle: HarnessBundle, diag: Any, failed: Any, allowed: Any) -> HarnessMutation:
    axis = "context_trigger" if "context_trigger" in allowed else allowed[0]
    if axis == "context_trigger":
        return HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="trig_test",
            summary="Test trigger mutation",
            payload={
                "trigger_id": "trig_test",
                "match_domains": ["toy"],
                "body": "Test margin rule.",
            },
            evidence_refs=("t_train",),
        )
    return HarnessMutation(
        mutation_axis="code_lib",
        mutation_target="helper_test",
        summary="Test helper mutation",
        payload={"code": "def helper(x):\n    return x\n\ndef self_test():\n    assert helper(1) == 1\n"},
        evidence_refs=("t_train",),
    )


def test_fix2_base_timeout_blocks_false_adoption_when_cand_fails(tmp_path: Path) -> None:
    """Base val timeout (0.0) vs failing cand (19.98) MUST reject as inconclusive_base_timeout."""
    train = OuterTask(task_id="t_train", domain="toy", prompt="train")
    val = OuterTask(task_id="t_val", domain="toy", prompt="val")
    env = _ScriptedTimeoutEnv(
        {
            ("t_train", "gen_0000"): [_mk_out("t_train", passed=False, score=5.0, faults=("RUBRIC_FAIL",))],
            ("t_val", "gen_0000"): [_mk_out("t_val", passed=False, score=0.0, timed_out=True)],
            ("t_val", "gen_0001"): [_mk_out("t_val", passed=False, score=19.98, timed_out=False)],
        }
    )
    engine = OuterHarnessEngine(
        env=env,
        root_dir=tmp_path / "ws_base_to",
        proposer=CallableMetaProposer(_one_trigger_proposer),
        timeout_aware_selection=True,
    )
    try:
        h0 = engine.initialize_empty_bundle()
        res = engine.evolve_step(h0, train_tasks=[train], validation_tasks=[val])
        assert res.adopted is False
        assert "inconclusive_base_timeout" in res.reason
        assert res.pareto_inserted is False
        assert res.active_bundle.bundle_digest == h0.bundle_digest
    finally:
        engine.close()


def test_fix2_cand_timeout_fallback_cannot_win_or_pollute_pareto(tmp_path: Path) -> None:
    """Cand timeout falling back to a higher/cleaner seed score MUST be rejected & not archived."""
    train = OuterTask(task_id="t_train", domain="toy", prompt="train")
    val = OuterTask(task_id="t_val", domain="toy", prompt="val")
    env = _ScriptedTimeoutEnv(
        {
            ("t_train", "gen_0000"): [_mk_out("t_train", passed=False, score=5.0, faults=("RUBRIC_FAIL",))],
            # Base completed cleanly with CORE_F06 mirage (score=0.0112, reality=0.0)
            ("t_val", "gen_0000"): [
                _mk_out(
                    "t_val",
                    passed=False,
                    score=0.0112,
                    timed_out=False,
                    faults=(CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,),
                )
            ],
            # Candidate timed out and fell back to clean seed (score=0.01394, no CORE_F06!)
            ("t_val", "gen_0001"): [
                _mk_out("t_val", passed=False, score=0.01394, timed_out=True, faults=())
            ],
        }
    )
    engine = OuterHarnessEngine(
        env=env,
        root_dir=tmp_path / "ws_cand_to",
        proposer=CallableMetaProposer(_one_trigger_proposer),
        timeout_aware_selection=True,
    )
    try:
        h0 = engine.initialize_empty_bundle()
        res = engine.evolve_step(h0, train_tasks=[train], validation_tasks=[val])
        assert res.adopted is False
        assert "candidate_timed_out" in res.reason
        assert res.pareto_inserted is False
        assert len(engine.archive_frontier()) == 0
    finally:
        engine.close()


def test_fix2_verified_timeout_recovery_and_honest_retry_billing(tmp_path: Path) -> None:
    """Transient timeout retries bill full cumulative cost; confirmed pass recovery adopts cleanly."""
    train = OuterTask(task_id="t_train", domain="toy", prompt="train")
    val = OuterTask(task_id="t_val", domain="toy", prompt="val")

    # 1. Transient base timeout recovered on retry #1 -> clean score comparison + cumulative cost
    env_retry = _ScriptedTimeoutEnv(
        {
            ("t_train", "gen_0000"): [_mk_out("t_train", passed=False, score=5.0, faults=("RUBRIC_FAIL",))],
            ("t_val", "gen_0000"): [
                _mk_out("t_val", passed=False, score=0.0, timed_out=True, oracle_calls=3, wall_sec=10.0),
                _mk_out("t_val", passed=False, score=12.0, timed_out=False, oracle_calls=4, wall_sec=5.0),
            ],
            ("t_val", "gen_0001"): [
                _mk_out("t_val", passed=False, score=10.0, timed_out=False, oracle_calls=4, wall_sec=5.0),
            ],
        }
    )
    engine_r = OuterHarnessEngine(
        env=env_retry,
        root_dir=tmp_path / "ws_retry",
        proposer=CallableMetaProposer(_one_trigger_proposer),
        timeout_aware_selection=True,
        max_timeout_retries=1,
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.5),
    )
    try:
        h0 = engine_r.initialize_empty_bundle()
        res = engine_r.evolve_step(h0, train_tasks=[train], validation_tasks=[val])
        # Retry revealed true base score = 12.0 > cand 10.0 -> rejected instead of false adoption!
        assert res.adopted is False
        assert res.base_val_outcomes["t_val"].extra["timeout_retries_used"] == 1
        # Cumulative cost honestly billed BOTH timeout attempt (3 calls, 10s) + retry (4 calls, 5s)
        assert res.base_val_outcomes["t_val"].cost.oracle_calls == 7
        assert res.base_val_outcomes["t_val"].cost.wall_sec == pytest.approx(15.0)
    finally:
        engine_r.close()

    # 2. Confirmed timeout elimination: base still times out, cand genuinely PASSES -> adopts!
    env_pass = _ScriptedTimeoutEnv(
        {
            ("t_train", "gen_0000"): [_mk_out("t_train", passed=False, score=5.0, faults=("RUBRIC_FAIL",))],
            ("t_val", "gen_0000"): [_mk_out("t_val", passed=False, score=0.0, timed_out=True)],
            ("t_val", "gen_0001"): [_mk_out("t_val", passed=True, score=14.0, timed_out=False)],
        }
    )
    engine_p = OuterHarnessEngine(
        env=env_pass,
        root_dir=tmp_path / "ws_pass_rec",
        proposer=CallableMetaProposer(_one_trigger_proposer),
        timeout_aware_selection=True,
    )
    try:
        h0 = engine_p.initialize_empty_bundle()
        res = engine_p.evolve_step(h0, train_tasks=[train], validation_tasks=[val])
        assert res.adopted is True
        assert "adopted_pass_rate_gain" in res.reason
    finally:
        engine_p.close()


def test_fix2_protocol_propagates_cli_timeout_and_blocks_pass(tmp_path: Path) -> None:
    """CLIExecSolverAdapter timeout propagates through GenericStreamTaskEnv as passed=False."""
    slow_cmd = [sys.executable, "-c", "import time; time.sleep(5)"]
    adapter = CLIExecSolverAdapter(cmd_template=slow_cmd, timeout_sec=0.3)
    env = GenericStreamTaskEnv(
        verifier_fn=lambda task, out: (True, 99.0, (), {"fallback": True}),
        solver_fn=adapter,
    )
    b0 = create_empty_bundle(tmp_path / "stream_to", gen_id="gen_0000")
    task = OuterTask(task_id="slow_t1", domain="generic", prompt="sleep")
    outcome = env.run_episode(task, b0, tmp_path / "ep_slow")
    assert outcome.extra.get("timed_out") is True
    assert "SOLVER_TIMEOUT" in outcome.faults
    assert outcome.passed is False


# =============================================================================
# 3. Fix #3: Tiered Train/Val Budgets, Preloaded Zone-B Visibility & CLI Flags
# =============================================================================
def test_fix3_tiered_train_val_budget_and_preloaded_zone_b_visibility(tmp_path: Path) -> None:
    """train_oracle_budget=28 promotes a Zone B tool on Train, visible & reused at 0 cal on tight Val=12."""
    pack = _V071ToyPack()
    tight_spec = _make_base_spec(spec_id="tiered_spec")
    tight_spec = Spec(
        spec_id=tight_spec.spec_id,
        domain_pack_id=tight_spec.domain_pack_id,
        title=tight_spec.title,
        objectives=tight_spec.objectives,
        constraints=tight_spec.constraints,
        robustness_spec=tight_spec.robustness_spec,
        budget_limits={"max_reference_oracle_calls": 12},
    )

    seen_budgets: dict[str, int] = {}
    seen_preloaded_prompts: dict[str, bool] = {}

    tool_src = (
        "def fast_eval(payload, objectives):\n"
        "    return {'primary_score': float(payload['score']), 'r_metric': float(payload['r_metric'])}\n"
    )

    def _mock_agent(
        harness: MetronHarness,
        spec: Spec,
        task: OuterTask,
        compiled: Any,
        bundle: HarnessBundle,
        workdir: Path,
    ) -> dict[str, Any]:
        max_b = int(spec.budget_limits.get("max_reference_oracle_calls", 0))
        seen_budgets[task.task_id] = max_b

        # Verify CLIExecSolverAdapter._stage_sandbox surfaces PRELOADED_ZONE_B_TOOLS when synced
        adapter = CLIExecSolverAdapter(cmd_template=[sys.executable, "-c", "print('{}')"])
        stage_dir = workdir / "stage_check"
        prompt_txt, _ = adapter._stage_sandbox(
            agent_work=stage_dir,
            candidate_file=stage_dir / "best_candidate.json",
            task=task,
            compiled=compiled,
            bundle=bundle,
            spec=spec,
            harness=harness,
        )
        seen_preloaded_prompts[task.task_id] = "PRELOADED_ZONE_B_TOOLS" in prompt_txt

        # On Train (B=28): forge & qualify a Zone B tool (4 cal calls) + Zone-C ADMITTED -> auto-promoted!
        if max_b >= 20 and not harness.synced_library_tools:
            tool_file = workdir / "fast_toy_eval.py"
            tool_file.write_text(tool_src, encoding="utf-8")
            tool_rec, _ = harness.tool_register(
                name="fast_toy_eval",
                version="1.0",
                kind=ToolKind.FORWARD_SOLVER,
                entrypoint_path=tool_file,
                callable_name="fast_eval",
                validity_envelope={"n_layers": [2, 10], "r_metric": [0.75, 0.95]},
            )
            cert, _ = harness.tool_qualify(
                tool_digest=tool_rec.tool_digest,
                spec_digest=spec.spec_digest,
                n_cal=4,
            )
            assert cert.status == QualificationStatus.TIER1_CALIBRATED

        # Produce robust candidate on Train (passes -> promotes tool!) and on Val
        if "ROBUST" in compiled.rendered_prompt or max_b >= 20:
            cand = {"n_layers": 4, "r_metric": 0.825, "score": 11.5, "perturb_r_drop": 0.004, "materials_used": ["M_A", "M_B"]}
        else:
            cand = {"n_layers": 4, "r_metric": 0.801, "score": 10.0, "perturb_r_drop": 0.003, "materials_used": ["M_A", "M_B"]}
        return {"raw_candidate": cand}

    # Check proposer prompt includes in-place upgrade guidance
    meta_proposer = CLIExecMetaProposer(callable_fn=lambda payload: {"mutation": None})
    b0 = create_empty_bundle(tmp_path / "prompt_chk", gen_id="gen_0000")
    prompt_str = meta_proposer._build_prompt({"allowed_axes": ["code_lib"]})
    assert "upgrade/fix it in-place" in prompt_str

    summary = run_automated_outer_loop(
        domain_pack=pack,
        spec=tight_spec,
        workspace_dir=tmp_path / "tiered_ws",
        proposer=meta_proposer,
        solver_fn=_mock_agent,
        max_generations=1,
        train_oracle_budget=28,
        timeout_aware_selection=True,
        max_timeout_retries=1,
        run_robustness=True,
        stop_when_healthy=False,
    )

    assert seen_budgets["tiered_spec_train"] == 28
    # Tool qualified & promoted on Train -> persisted in shared ZoneBToolLibrary!
    assert summary["library_tools_count"] == 1
    assert seen_preloaded_prompts["tiered_spec_train"] is False

    # Verify a fresh Val episode under tight B=12 syncs that tool at 0 cal calls & sees PRELOADED_ZONE_B_TOOLS
    val_ws = tmp_path / "val_reuse_ws"
    h_val = MetronHarness(
        workspace=val_ws,
        domain_pack=pack,
        session_id="val-reuse",
        tool_library=summary["tool_library_path"],
    )
    try:
        assert len(h_val.synced_library_tools) == 1
        sealed_val, _ = h_val.spec_init(tight_spec)
        assert int(sealed_val.budget_limits["max_reference_oracle_calls"]) == 12
        adapter = CLIExecSolverAdapter(cmd_template=[sys.executable, "-c", "print('{}')"])
        ptxt, _ = adapter._stage_sandbox(
            agent_work=tmp_path / "val_stage",
            candidate_file=tmp_path / "val_stage" / "best_candidate.json",
            task=OuterTask(task_id="val_t", domain=pack.pack_id, prompt="val"),
            compiled=b0.compile_context(OuterTask(task_id="val_t", domain=pack.pack_id, prompt="val")),
            bundle=b0,
            spec=sealed_val,
            harness=h_val,
        )
        assert "PRELOADED_ZONE_B_TOOLS" in ptxt
        assert "fast_toy_eval" in ptxt
        assert h_val.journal.total_cost().forge_and_qual_oracle_calls == 0
    finally:
        h_val.close()


def test_fix3_cli_evolve_dry_run_exposes_tiered_and_timeout_flags(tmp_path: Path) -> None:
    """`metron evolve --train-budget 28 --solver-timeout 480 --timeout-retries 1 --dry-run` works cleanly."""
    from metron.domains.multiband_photonic_emc.pack import build_default_multiband_spec

    spec = build_default_multiband_spec(max_oracle_calls=12)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "spec_id": spec.spec_id,
                "domain_pack_id": spec.domain_pack_id,
                "title": spec.title,
                "objectives": spec.objectives,
                "constraints": spec.constraints,
                "robustness_spec": spec.robustness_spec,
                "budget_limits": spec.budget_limits,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "metron.cli",
            "evolve",
            "--domain",
            "multiband_photonic_emc",
            "--spec",
            str(spec_path),
            "--workspace",
            str(tmp_path / "cli_ws"),
            "--train-budget",
            "28",
            "--solver-timeout",
            "480",
            "--timeout-retries",
            "1",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    out = json.loads(proc.stdout)
    assert out["ok"] is True
    assert out["dry_run"] is True
    plan = out["execution_plan"]
    assert plan["train_oracle_budget"] == 28
    assert plan["solver_timeout_sec"] == 480.0
    assert plan["timeout_retries"] == 1
    assert plan["timeout_aware_selection"] is True
