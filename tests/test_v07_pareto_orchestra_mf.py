"""Metron v0.7.0 Verification Suite (Part 2): Pareto Frontier Archive, Multi-Role
`solve.py` Orchestration Primitives, Active `CORE_F06` Multi-Fidelity Acquisition &
Residual Feedback Loop, and `OuterHarnessEngine` Integration.

Gates verified:
  1. Pareto Frontier Archive (`archive.py`): non-dominated coexistence, dominated
     rejection, dominance eviction, crowding-distance pruning preserving all 4
     boundary extremes, NaN/Inf rejection, UCB/strategy/domain parent selection,
     and atomic JSON persistence round-trip.
  2. Composable Multi-Role `solve.py` Orchestra (`orchestra.py`): 3-role pipeline
     (`explorer -> optimizer -> required critic_auditor`) under a single shared hard
     `RoleBudgetLedger`, `stop_on_pass=True` skipping optional stages while STILL
     executing `required=True` `critic_auditor`, condition skipping, clean budget
     exhaustion halt without overrun, and real `code/solve.py` dynamic execution.
  3. Active `CORE_F06` Multi-Fidelity Acquisition & Residual Loop (`multifidelity.py`
     + `diagnose.py`): diverse high-gain/high-risk/high-uncertainty selection
     skipping near-duplicate twins & already-audited digests, residual dataset
     ingestion & JSONL round-trip, `diagnose(...)` routing to `code_physics_or_tool` /
     `recommended_axis="code_tool"` / `recommended_tool_kind="surrogate"`, and
     structured export into `sdpo_privileged_feedback.jsonl`.
  4. End-to-End `OuterHarnessEngine` Pareto Integration (`engine.py`): retains two
     non-dominated strategies (fast vs high-reality-retention) on `archive_frontier()`,
     rejects strictly dominated and FGT-violating strategies, selects parents by
     strategy, and reloads persisted `pareto_archive.json`.
  5. Zero Domain Coupling across `src/metron/{core,mcp,outer}/`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import pytest

from metron.core.types import CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT
from metron.outer import (
    ActiveAcquisitionPolicy,
    ArchiveEntry,
    CallableMetaProposer,
    CandidateProbe,
    EpisodeCost,
    EpisodeOutcome,
    GenericStreamTaskEnv,
    HarnessBundle,
    HarnessMutation,
    MultiFidelityResidualDataset,
    OuterHarnessEngine,
    OuterTask,
    ParetoArchive,
    RegressionBudget,
    ResidualPoint,
    RoleBudgetLedger,
    StageSpec,
    apply_mutation,
    create_empty_bundle,
    diagnose,
    dominates,
    export_sdpo_record,
    run_staged_orchestra,
)
from tests.test_domain_isolation import (
    test_core_and_mcp_never_import_domains as _check_domain_isolation,
)


# =============================================================================
# Gate 1: Pareto Frontier Archive
# =============================================================================


def _entry(
    digest: str,
    *,
    pass_rate: float = 1.0,
    score: float = 0.9,
    cost: float = 2.0,
    reality: float = 1.0,
    domains: tuple[str, ...] = ("physics",),
    gen_id: str | None = None,
    axis: str = "code_lib",
) -> ArchiveEntry:
    return ArchiveEntry(
        bundle_digest=digest,
        gen_id=gen_id or f"gen_{digest}",
        bundle_dir=f"/tmp/bundles/{digest}",
        avg_pass_rate=pass_rate,
        avg_primary_score=score,
        mean_cost_units=cost,
        reality_retention=reality,
        domain_tags=domains,
        mutation_axis=axis,
    )


def test_gate1_pareto_archive_dominance_crowding_ucb_and_persistence(tmp_path: Path) -> None:
    archive_path = tmp_path / "pareto_archive.json"
    archive = ParetoArchive(max_size=5, path=archive_path)

    # 1a. Non-dominated (high-quality/high-cost) and (fast/low-cost) BOTH survive
    hq = _entry("digest_hq", pass_rate=1.0, score=0.96, cost=12.0, reality=1.0, domains=("mechanics",))
    fast = _entry("digest_fast", pass_rate=1.0, score=0.84, cost=1.2, reality=1.0, domains=("mechanics",))
    assert not dominates(hq, fast)
    assert not dominates(fast, hq)

    ok1, ev1 = archive.try_insert(hq)
    ok2, ev2 = archive.try_insert(fast)
    assert (ok1, ev1) == (True, [])
    assert (ok2, ev2) == (True, [])
    assert {e.bundle_digest for e in archive.frontier()} == {"digest_hq", "digest_fast"}

    # 1b. Strictly dominated bundle is rejected cleanly
    dom = _entry("digest_dom", pass_rate=1.0, score=0.80, cost=5.0, reality=0.95)
    assert archive.dominates(fast, dom)
    ok_dom, ev_dom = archive.try_insert(dom)
    assert (ok_dom, ev_dom) == (False, [])
    assert archive.get("digest_dom") is None

    # 1c. Duplicate bundle_digest updates metadata cleanly without duplicating slot
    fast_dup = _entry("digest_fast", pass_rate=1.0, score=0.84, cost=1.2, reality=1.0, domains=("optics",))
    ok_dup, ev_dup = archive.try_insert(fast_dup)
    assert (ok_dup, ev_dup) == (False, [])
    assert len(archive) == 2
    assert set(archive.get("digest_fast").domain_tags) == {"mechanics", "optics"}

    # 1d. Dominating entry evicts strictly dominated existing entry
    faster_better = _entry("digest_fast_v2", pass_rate=1.0, score=0.88, cost=1.0, reality=1.0, domains=("mechanics",))
    ok_fb, ev_fb = archive.try_insert(faster_better)
    assert ok_fb is True
    assert ev_fb == ["digest_fast"]
    assert {e.bundle_digest for e in archive.frontier()} == {"digest_hq", "digest_fast_v2"}

    # 1e. NaN / Inf / invalid bounds rejected loudly!
    for bad_kwargs in (
        {"score": float("nan")},
        {"score": float("inf")},
        {"pass_rate": float("nan")},
        {"pass_rate": 1.2},
        {"cost": float("inf")},
        {"cost": -0.5},
        {"reality": float("-inf")},
        {"reality": -0.1},
    ):
        with pytest.raises(ValueError):
            _entry("digest_bad", **bad_kwargs)

    # 1f. Crowding-distance pruning preserves ALL 4 boundary extremes while pruning tight interior
    a_crowd = ParetoArchive(max_size=5)
    ext_pass = _entry("ext_pass", pass_rate=1.00, score=0.70, cost=8.0, reality=0.60)
    ext_score = _entry("ext_score", pass_rate=0.85, score=0.99, cost=9.5, reality=0.70)
    ext_cost = _entry("ext_cost", pass_rate=0.75, score=0.60, cost=0.5, reality=0.65)
    ext_real = _entry("ext_real", pass_rate=0.80, score=0.72, cost=7.0, reality=1.00)
    mid_sparse = _entry("mid_sparse", pass_rate=0.92, score=0.86, cost=3.0, reality=0.88)
    mid_crowded = _entry("mid_crowded", pass_rate=0.91, score=0.855, cost=3.1, reality=0.875)

    for e in (ext_pass, ext_score, ext_cost, ext_real, mid_sparse, mid_crowded):
        a_crowd.try_insert(e)

    assert len(a_crowd) == 5
    surviving_digests = {e.bundle_digest for e in a_crowd.frontier()}
    # Every single boundary extreme MUST survive pruning!
    assert {"ext_pass", "ext_score", "ext_cost", "ext_real"} <= surviving_digests
    # One crowded interior point was pruned to honor max_size=5
    assert len(surviving_digests & {"mid_sparse", "mid_crowded"}) == 1

    # 1g. Parent selection strategies + domain preference + UCB diversification
    assert archive.select_parent(strategy="best_quality").bundle_digest == "digest_hq"
    assert archive.select_parent(strategy="lowest_cost").bundle_digest == "digest_fast_v2"

    # Add domain-tagged reality specialist to test domain filter & best_reality
    a_sel = ParetoArchive(max_size=5, path=tmp_path / "sel_archive.json")
    p_hi = _entry("p_hi", pass_rate=1.0, score=0.94, cost=10.0, reality=0.92, domains=("domain_a",))
    p_lo = _entry("p_lo", pass_rate=1.0, score=0.86, cost=1.0, reality=0.90, domains=("domain_a",))
    p_real = _entry("p_real", pass_rate=0.95, score=0.82, cost=6.0, reality=1.0, domains=("domain_b",))
    for e in (p_hi, p_lo, p_real):
        assert a_sel.try_insert(e)[0] is True

    assert a_sel.select_parent(domain="domain_b", strategy="best_quality").bundle_digest == "p_real"
    assert a_sel.select_parent(strategy="best_reality").bundle_digest == "p_real"

    # UCB selection over repeated draws diversifies across domain_a parents and increments selections
    picked_a: list[str] = []
    for _ in range(8):
        chosen = a_sel.select_parent(domain="domain_a", strategy="ucb", exploration_c=0.25)
        picked_a.append(chosen.bundle_digest)
    assert set(picked_a) == {"p_hi", "p_lo"}
    assert a_sel.get("p_hi").selections >= 1
    assert a_sel.get("p_lo").selections >= 1

    # 1h. Atomic persistence round-trips cleanly via both ParetoArchive.load and constructor auto-load
    reloaded = ParetoArchive.load(tmp_path / "sel_archive.json")
    assert [e.to_dict() for e in reloaded.frontier()] == [e.to_dict() for e in a_sel.frontier()]
    auto_loaded = ParetoArchive(max_size=5, path=tmp_path / "sel_archive.json")
    assert [e.to_dict() for e in auto_loaded.frontier()] == [e.to_dict() for e in a_sel.frontier()]


# =============================================================================
# Gate 2: Composable Multi-Role `solve.py` Orchestra
# =============================================================================


def test_gate2_composable_multi_role_orchestra_and_shared_budget_ledger(tmp_path: Path) -> None:
    b0 = create_empty_bundle(tmp_path / "orch_bundles", gen_id="gen_0000")
    task = OuterTask(task_id="t_orch", domain="optimization", prompt="Find and audit candidate.")
    compiled = b0.compile_context(task)

    # 2a. Full 3-role pipeline (explorer -> optimizer -> required critic_auditor)
    executed_full: list[str] = []

    def explorer_fail(task: OuterTask, compiled_context: Any, bundle: HarnessBundle, workdir: Path, state: dict[str, Any]) -> dict[str, Any]:
        executed_full.append("explorer")
        return {
            "passed": False,
            "draft": {"x": 2.0},
            "state_updates": {"seed": 2.0},
            "cost": EpisodeCost(oracle_calls=1, input_tokens=100, output_tokens=50),
            "artifacts_used": ["role:explorer"],
        }

    def optimizer_pass(state: dict[str, Any]) -> dict[str, Any]:
        executed_full.append("optimizer")
        improved = float(state["seed"]) * 2.0
        return {
            "passed": True,
            "answer": improved,
            "state_updates": {"candidate": improved},
            "cost": EpisodeCost(oracle_calls=2, input_tokens=120, output_tokens=80),
            "artifacts_used": ["role:optimizer"],
        }

    def critic_ok(state: dict[str, Any]) -> dict[str, Any]:
        executed_full.append("critic_auditor")
        cand = state.get("candidate", state.get("seed"))
        ok = cand is not None and float(cand) >= 4.0
        return {
            "passed": ok,
            "audit_verdict": "verified" if ok else "failed_audit",
            "cost": EpisodeCost(oracle_calls=1, input_tokens=60, output_tokens=40),
            "artifacts_used": ["role:critic_auditor"],
        }

    stages = [
        StageSpec(role="explorer", max_oracle_calls=2, stop_on_pass=True, required=False),
        StageSpec(role="optimizer", max_oracle_calls=4, stop_on_pass=True, required=False),
        StageSpec(role="critic_auditor", max_oracle_calls=2, stop_on_pass=True, required=True),
    ]
    ledger_full = RoleBudgetLedger(total_oracle_budget=6, total_token_budget=2000, total_wall_sec=30.0)
    res_full = run_staged_orchestra(
        task=task,
        compiled_context=compiled,
        bundle=b0,
        workdir=tmp_path / "ep_full",
        stages=stages,
        role_runners={
            "explorer": explorer_fail,
            "optimizer": optimizer_pass,
            "critic_auditor": critic_ok,
        },
        ledger=ledger_full,
    )
    assert executed_full == ["explorer", "optimizer", "critic_auditor"]
    assert res_full["passed"] is True
    assert res_full["stopped_early"] is False
    assert res_full["final_output"]["answer"] == pytest.approx(4.0)
    assert res_full["final_output"]["audit_verdict"] == "verified"
    assert res_full["total_cost"]["total_oracle_calls"] == 4
    assert ledger_full.remaining_oracle() == 2
    assert set(ledger_full.spend_by_role.keys()) == {"explorer", "optimizer", "critic_auditor"}

    # 2b. stop_on_pass=True skips optional optimizer while STILL running required=True critic_auditor!
    executed_early: list[str] = []

    def explorer_pass_directly(state: dict[str, Any]) -> dict[str, Any]:
        executed_early.append("explorer")
        return {
            "passed": True,
            "answer": 5.0,
            "state_updates": {"candidate": 5.0},
            "cost": EpisodeCost(oracle_calls=1, input_tokens=80, output_tokens=40),
        }

    def optimizer_should_skip(state: dict[str, Any]) -> dict[str, Any]:
        executed_early.append("optimizer")
        raise AssertionError("Optional optimizer MUST be skipped after explorer passes!")

    def critic_runs_and_audits(state: dict[str, Any]) -> dict[str, Any]:
        executed_early.append("critic_auditor")
        return {
            "passed": True,
            "audit_verdict": "independent_pass",
            "cost": EpisodeCost(oracle_calls=1, input_tokens=50, output_tokens=20),
        }

    ledger_early = RoleBudgetLedger(total_oracle_budget=6)
    res_early = run_staged_orchestra(
        task=task,
        compiled_context=compiled,
        bundle=b0,
        workdir=tmp_path / "ep_early",
        stages=stages,
        role_runners={
            "explorer": explorer_pass_directly,
            "optimizer": optimizer_should_skip,
            "critic_auditor": critic_runs_and_audits,
        },
        ledger=ledger_early,
    )
    assert executed_early == ["explorer", "critic_auditor"]
    assert res_early["passed"] is True
    assert res_early["stopped_early"] is True
    assert res_early["final_output"]["answer"] == pytest.approx(5.0)
    assert res_early["final_output"]["audit_verdict"] == "independent_pass"
    statuses = {st["role"]: st["status"] for st in res_early["stage_traces"]}
    assert statuses == {
        "explorer": "executed",
        "optimizer": "skipped_early_stop",
        "critic_auditor": "executed",
    }

    # Critic veto: if required critic_auditor detects an error, final passed flips to False!
    res_veto = run_staged_orchestra(
        task=task,
        compiled_context=compiled,
        bundle=b0,
        workdir=tmp_path / "ep_veto",
        stages=stages,
        role_runners={
            "explorer": lambda state: {"passed": True, "answer": 99.0, "cost": EpisodeCost(oracle_calls=1)},
            "optimizer": optimizer_should_skip,
            "critic_auditor": lambda state: {"passed": False, "audit_verdict": "vetoed", "cost": EpisodeCost(oracle_calls=1)},
        },
        ledger=RoleBudgetLedger(total_oracle_budget=6),
    )
    assert res_veto["passed"] is False
    assert res_veto["final_output"]["audit_verdict"] == "vetoed"

    # 2c. Shared budget exhaustion halts cleanly at stage boundary without overrunning ledger!
    executed_budget: list[str] = []
    ledger_tight = RoleBudgetLedger(total_oracle_budget=2)

    def exp_spend_all(state: dict[str, Any]) -> dict[str, Any]:
        executed_budget.append("explorer")
        assert state["stage_budget"]["max_oracle_calls"] == 2
        return {"passed": False, "cost": EpisodeCost(oracle_calls=2)}

    def opt_never_runs(state: dict[str, Any]) -> dict[str, Any]:
        executed_budget.append("optimizer")
        return {"passed": True, "cost": EpisodeCost(oracle_calls=3)}

    res_tight = run_staged_orchestra(
        task=task,
        compiled_context=compiled,
        bundle=b0,
        workdir=tmp_path / "ep_tight",
        stages=stages,
        role_runners={
            "explorer": exp_spend_all,
            "optimizer": opt_never_runs,
            "critic_auditor": critic_ok,
        },
        ledger=ledger_tight,
    )
    assert executed_budget == ["explorer"]
    assert res_tight["stopped_early"] is True
    assert res_tight["stop_reason"] == "budget_exhausted_at_stage"
    assert res_tight["budget_exhausted_at_stage"] == "optimizer"
    assert ledger_tight.total_cost().total_oracle_calls == 2
    assert ledger_tight.remaining_oracle() == 0
    assert ledger_tight.check_can_run("optimizer", planned_oracle=1)[0] is False
    assert res_tight["stage_traces"][-1]["status"] == "budget_exhausted"

    # 2d. Condition-gated stage skipping
    cond_stages = [
        StageSpec(role="explorer", stop_on_pass=False),
        StageSpec(role="forger", condition=lambda st: bool(st.get("needs_forge")), stop_on_pass=False),
        StageSpec(role="critic_auditor", required=True),
    ]
    res_cond = run_staged_orchestra(
        task=task,
        compiled_context=compiled,
        bundle=b0,
        workdir=tmp_path / "ep_cond",
        stages=cond_stages,
        role_runners={
            "explorer": lambda state: {"passed": True, "state_updates": {"needs_forge": False}},
            "forger": lambda state: (_ for _ in ()).throw(AssertionError("forger should be skipped")),
            "critic_auditor": lambda state: {"passed": True},
        },
        ledger=RoleBudgetLedger(total_oracle_budget=5),
    )
    assert [st["status"] for st in res_cond["stage_traces"]] == [
        "executed",
        "skipped_condition",
        "executed",
    ]

    # 2e. End-to-end execution INSIDE an evolved code/solve.py via GenericStreamTaskEnv
    evolved_solve_py = '''
from pathlib import Path
from typing import Any
from metron.outer.orchestra import RoleBudgetLedger, StageSpec, run_staged_orchestra
from metron.outer.protocol import EpisodeCost

def solve(task: Any, compiled_context: Any, bundle: Any, workdir: Path) -> dict[str, Any]:
    ledger = RoleBudgetLedger(total_oracle_budget=4, total_token_budget=1000)
    stages = [
        StageSpec(role="explorer", max_oracle_calls=2, stop_on_pass=True),
        StageSpec(role="optimizer", max_oracle_calls=2, stop_on_pass=True),
        StageSpec(role="critic_auditor", max_oracle_calls=1, required=True),
    ]
    def run_explorer(state: dict[str, Any]) -> dict[str, Any]:
        x = int(task.metadata["x"])
        return {
            "passed": False,
            "state_updates": {"val": x + 1},
            "cost": EpisodeCost(oracle_calls=1, input_tokens=50, output_tokens=20),
        }
    def run_optimizer(state: dict[str, Any]) -> dict[str, Any]:
        v = int(state["val"]) * 10
        return {
            "passed": True,
            "answer": v,
            "state_updates": {"val": v},
            "cost": EpisodeCost(oracle_calls=1, input_tokens=60, output_tokens=30),
        }
    def run_critic(state: dict[str, Any]) -> dict[str, Any]:
        ok = int(state["val"]) == int(task.metadata["expected"])
        return {
            "passed": ok,
            "cost": EpisodeCost(oracle_calls=1, input_tokens=30, output_tokens=10),
            "artifacts_used": ["orchestra:3stage"],
        }
    return run_staged_orchestra(
        task=task,
        compiled_context=compiled_context,
        bundle=bundle,
        workdir=workdir,
        stages=stages,
        role_runners={
            "explorer": run_explorer,
            "optimizer": run_optimizer,
            "critic_auditor": run_critic,
        },
        ledger=ledger,
    )
'''
    b_orch = apply_mutation(
        b0,
        HarnessMutation(
            mutation_axis="code_orchestra",
            mutation_target="solve.py",
            summary="Compose 3-role explorer->optimizer->critic_auditor solve.py",
            payload={"source": evolved_solve_py},
        ),
        tmp_path / "orch_bundles",
        gen_id="gen_0001",
    )
    env = GenericStreamTaskEnv(
        solver_fn=None,
        verifier_fn=lambda t, o: (
            bool(o.get("passed")) and o.get("answer") == t.metadata["expected"],
            1.0 if o.get("answer") == t.metadata["expected"] else 0.0,
            [],
            {"domain": t.domain},
        ),
    )
    out = env.run_episode(
        OuterTask(task_id="t_solve_orch", domain="math", prompt="Run pipeline", metadata={"x": 4, "expected": 50}),
        b_orch,
        tmp_path / "ep_solve_py",
    )
    assert out.passed is True
    assert out.primary_score == pytest.approx(1.0)
    assert out.cost.total_oracle_calls == 3
    assert "orchestra:3stage" in out.artifacts_used


# =============================================================================
# Gate 3: Active `CORE_F06` Multi-Fidelity Acquisition & Residual Feedback Loop
# =============================================================================


def test_gate3_active_acquisition_residual_dataset_and_diagnose_sdpo_loop(tmp_path: Path) -> None:
    # 3a. ActiveAcquisitionPolicy selects high-gain + high-boundary-risk + diverse candidates,
    #     skipping near-duplicate twins and already_audited digests!
    policy = ActiveAcquisitionPolicy(
        gain_weight=0.45,
        risk_weight=0.35,
        uncertainty_weight=0.20,
        min_descriptor_distance=0.05,
    )
    probes = [
        # Already audited: even with top scores, MUST be skipped!
        CandidateProbe(
            candidate_digest="cand_audited",
            low_fid_score=1.00,
            descriptors={"d1": 0.90, "d2": 0.90},
            uncertainty=0.95,
            boundary_risk=0.95,
        ),
        # Top eligible candidate (high gain + high boundary risk)
        CandidateProbe(
            candidate_digest="cand_top",
            low_fid_score=0.95,
            descriptors={"d1": 0.50, "d2": 0.50},
            uncertainty=0.70,
            boundary_risk=0.90,
        ),
        # Near-duplicate twin of cand_top (distance = hypot(0.01, 0.01) ~= 0.014 < 0.05) -> MUST be skipped!
        CandidateProbe(
            candidate_digest="cand_twin",
            low_fid_score=0.94,
            descriptors={"d1": 0.51, "d2": 0.51},
            uncertainty=0.69,
            boundary_risk=0.89,
        ),
        # Diverse high-risk / high-uncertainty candidate far away -> MUST be selected #2!
        CandidateProbe(
            candidate_digest="cand_diverse_risky",
            low_fid_score=0.80,
            descriptors={"d1": 0.10, "d2": 0.85},
            uncertainty=0.85,
            boundary_risk=0.80,
        ),
        # Low-value safe candidate far away -> ranked #3
        CandidateProbe(
            candidate_digest="cand_low_info",
            low_fid_score=0.20,
            descriptors={"d1": 0.85, "d2": 0.10},
            uncertainty=0.05,
            boundary_risk=0.05,
        ),
    ]
    picked = policy.select_for_high_fidelity(
        probes,
        budget_k=2,
        already_audited={"cand_audited"},
    )
    assert [p.candidate_digest for p in picked] == ["cand_top", "cand_diverse_risky"]

    # When only a point and its near-duplicate twin exist, never waste scarce budget on the twin!
    twins_only = [probes[1], probes[2]]
    picked_twins = policy.select_for_high_fidelity(twins_only, budget_k=5)
    assert [p.candidate_digest for p in picked_twins] == ["cand_top"]

    # Lower-is-better orientation works symmetrically
    lower_probes = [
        CandidateProbe("c_low_good", low_fid_score=1.5, higher_is_better=False, descriptors={"x": 0.1}),
        CandidateProbe("c_low_bad", low_fid_score=9.5, higher_is_better=False, descriptors={"x": 0.9}),
    ]
    assert policy.select_for_high_fidelity(lower_probes, budget_k=1)[0].candidate_digest == "c_low_good"

    # Non-finite probe rejected loudly
    with pytest.raises(ValueError):
        CandidateProbe("c_nan", low_fid_score=float("nan"))

    # 3b. MultiFidelityResidualDataset ingests export_multifidelity_residuals()-schema rows & round-trips JSONL
    exported_rows = [
        {
            "candidate_digest": "cand:001",
            "descriptors": {"ratio": 0.12, "thickness": 0.04, "non_numeric_tag": "ignored_cleanly"},
            "low_tier": "reference",
            "high_tier": "high_fidelity",
            "primary_metric": "efficiency",
            "low_primary": 1.00,
            "high_primary": 0.78,
            "primary_residual": -0.22,
            "primary_rel_diff": 0.22 / 0.78,
            "has_core_f06": True,
            "high_exact_faults": [CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT],
        },
        {
            "candidate_digest": "cand:002",
            "descriptors": {"ratio": 0.25, "thickness": 0.08},
            "low_tier": "reference",
            "high_tier": "high_fidelity",
            "primary_metric": "efficiency",
            "low_primary": 0.90,
            "high_primary": 0.84,
            "primary_residual": -0.06,
            "primary_rel_diff": 0.06 / 0.84,
            "has_core_f06": False,
            "high_exact_faults": [],
        },
    ]
    ds = MultiFidelityResidualDataset.from_dicts(exported_rows)
    assert len(ds) == 2
    assert ds.points[0].descriptors == {"ratio": 0.12, "thickness": 0.04}

    summary = ds.summary()
    assert summary["n_pairs"] == 2
    assert summary["n_core_f06"] == 1
    assert summary["worst_candidate_digest"] == "cand:001"
    assert summary["signed_bias"] == pytest.approx((-0.22 - 0.06) / 2.0)
    assert summary["max_abs_rel_diff"] == pytest.approx(0.22 / 0.78)
    assert summary["needs_residual_corrector"] is True

    jsonl_path = tmp_path / "residuals.jsonl"
    ds.to_jsonl(jsonl_path)
    ds_reloaded = MultiFidelityResidualDataset.from_jsonl(jsonl_path)
    assert ds_reloaded.summary() == summary

    # Tightly agreeing residuals do NOT trigger residual corrector
    ds_clean = MultiFidelityResidualDataset(
        [
            ResidualPoint(
                candidate_digest="cand:clean",
                low_tier="reference",
                high_tier="high_fidelity",
                primary_metric="efficiency",
                low_primary=1.00,
                high_primary=1.01,
                primary_residual=0.01,
                primary_rel_diff=0.01 / 1.01,
                descriptors={"ratio": 0.2},
                has_core_f06=False,
            )
        ]
    )
    assert ds_clean.summary()["needs_residual_corrector"] is False

    # 3c. diagnose(...) with CORE_F06 residual dataset routes to code_physics_or_tool /
    #     recommended_axis="code_tool" / recommended_tool_kind="surrogate" + SDPO export!
    b0 = create_empty_bundle(tmp_path / "diag_bundles", gen_id="gen_0000")
    passing_low_fid = EpisodeOutcome(
        task_id="mf_task_01",
        gen_id=b0.gen_id,
        bundle_digest=b0.bundle_digest,
        passed=True,
        primary_score=0.95,
        faults=(),
        extra={"domain": "multiphysics"},
    )
    # Even when low-fidelity looked healthy, residual dataset wakes up surrogate residual evolution!
    diag = diagnose(b0, [passing_low_fid], residual_dataset=ds)
    assert diag.dominant_route == "code_physics_or_tool"
    assert diag.recommended_axis == "code_tool"
    assert "code_tool" in diag.allowed_axes
    assert diag.recommended_tool_kind == "surrogate"
    assert diag.multifidelity_residual_summary == summary

    # Automatic extraction from outcome.privileged_feedback["multifidelity_residuals"] also works!
    ep_with_embedded_mf = EpisodeOutcome(
        task_id="mf_task_02",
        gen_id=b0.gen_id,
        bundle_digest=b0.bundle_digest,
        passed=False,
        primary_score=0.78,
        faults=(CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,),
        privileged_feedback={"domain": "multiphysics", "multifidelity_residuals": exported_rows},
        extra={"domain": "multiphysics"},
    )
    diag_auto = diagnose(b0, [ep_with_embedded_mf])
    assert diag_auto.dominant_route == "code_physics_or_tool"
    assert diag_auto.recommended_axis == "code_tool"
    assert diag_auto.recommended_tool_kind == "surrogate"
    assert diag_auto.multifidelity_residual_summary["n_core_f06"] == 1

    # Clean residuals keep healthy outcome healthy
    diag_clean = diagnose(b0, [passing_low_fid], residual_dataset=ds_clean)
    assert diag_clean.dominant_route == "healthy"
    assert diag_clean.multifidelity_residual_summary["needs_residual_corrector"] is False

    # Export residual diagnostics to sdpo_privileged_feedback.jsonl
    sdpo_path = tmp_path / "sdpo_privileged_feedback.jsonl"
    rec = export_sdpo_record(sdpo_path, ep_with_embedded_mf, diag_auto, None)
    assert rec["bottleneck_route"] == "code_physics_or_tool"
    assert rec["recommended_tool_kind"] == "surrogate"
    assert rec["multifidelity_residual_summary"]["n_pairs"] == 2
    assert rec["multifidelity_residual_summary"]["needs_residual_corrector"] is True

    lines = [json.loads(line) for line in sdpo_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["recommended_tool_kind"] == "surrogate"
    assert lines[0]["multifidelity_residual_summary"]["worst_candidate_digest"] == "cand:001"


# =============================================================================
# Gate 4: End-to-End `OuterHarnessEngine` Pareto Integration
# =============================================================================


def test_gate4_outer_harness_engine_pareto_frontier_integration(tmp_path: Path) -> None:
    t_anchor = OuterTask(task_id="t_anchor", domain="sim", prompt="Anchor benchmark task.")
    t_target = OuterTask(task_id="t_target", domain="sim", prompt="High-fidelity target task.")

    def solver_fn(task: OuterTask, compiled: Any, bundle: HarnessBundle, workdir: Path) -> dict[str, Any]:
        mods = set(bundle.list_lib_modules())

        # Strategy D: FGT-violating strategy that breaks t_anchor!
        if "strat_fgt_break" in mods:
            if task.task_id == "t_anchor":
                return {
                    "passed": False,
                    "score": 0.10,
                    "faults": ["REGRESSION_BREAK"],
                    "cost": EpisodeCost(oracle_calls=1),
                }
            return {
                "passed": True,
                "score": 0.99,
                "faults": [],
                "cost": EpisodeCost(oracle_calls=1),
            }

        # Strategy B: High-reality-retention strategy (slower/costlier, tiny tolerated score dip
        # within RegressionBudget max_score_forgetting=0.02, ZERO CORE_F06 -> reality_retention=1.0!)
        if "strat_high_reality" in mods:
            return {
                "passed": True,
                "score": 0.89,
                "faults": [],
                "cost": EpisodeCost(oracle_calls=8, compute_sec=0.5),
            }

        # Strategy C: Strictly dominated by Strategy A (lower score, higher cost, same 0.5 reality)
        if "strat_dominated" in mods:
            faults = [CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT] if task.task_id == "t_target" else []
            return {
                "passed": True,
                "score": 0.85,
                "faults": faults,
                "cost": EpisodeCost(oracle_calls=6, compute_sec=0.5),
            }

        # Strategy A: Fast strategy (low cost=1, score=0.90, emits CORE_F06 on t_target -> reality=0.5)
        if "strat_fast" in mods:
            faults = [CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT] if task.task_id == "t_target" else []
            return {
                "passed": True,
                "score": 0.90,
                "faults": faults,
                "cost": EpisodeCost(oracle_calls=1, compute_sec=0.05),
            }

        # Base H_0: anchor passes, target fails with SOLVER_ERROR -> routes to code_tool/code_lib
        if task.task_id == "t_anchor":
            return {
                "passed": True,
                "score": 0.80,
                "faults": [],
                "cost": EpisodeCost(oracle_calls=4),
            }
        return {
            "passed": False,
            "score": 0.20,
            "faults": ["SOLVER_ERROR"],
            "cost": EpisodeCost(oracle_calls=4),
        }

    env = GenericStreamTaskEnv(
        solver_fn=solver_fn,
        verifier_fn=lambda t, o: (
            bool(o["passed"]),
            float(o["score"]),
            list(o["faults"]),
            {"domain": t.domain},
        ),
    )

    queued = [
        # Step 1: Strategy A (fast, low-cost, reality_retention=0.5) -> adopted & archived!
        HarnessMutation(
            mutation_axis="code_lib",
            mutation_target="strat_fast",
            summary="Fast low-cost solver (with CORE_F06 risk on target)",
            payload={"source": "def run(): return 'fast'\n"},
        ),
        # Step 2: Strategy B (high-reality-retention=1.0, higher cost, 0.89 score within FGT=0.02)
        #         -> non-dominated vs Strategy A -> BOTH survive on archive_frontier()!
        HarnessMutation(
            mutation_axis="code_lib",
            mutation_target="strat_high_reality",
            summary="High-reality-retention solver eliminating CORE_F06",
            payload={"source": "def run(): return 'high_reality'\n"},
        ),
        # Step 3: Strategy C (strictly dominated by Strategy A, branched from H_0)
        #         -> rejected by ParetoArchive!
        HarnessMutation(
            mutation_axis="code_lib",
            mutation_target="strat_dominated",
            summary="Dominated slower lower-score solver",
            payload={"source": "def run(): return 'dominated'\n"},
        ),
        # Step 4: Strategy D (violates RegressionBudget FGT > 0 on t_anchor)
        #         -> rejected & NEVER enters archive_frontier()!
        HarnessMutation(
            mutation_axis="code_lib",
            mutation_target="strat_fgt_break",
            summary="Destructive FGT-violating solver",
            payload={"source": "def run(): return 'broken_anchor'\n"},
        ),
    ]
    cursor = [0]

    def proposer_fn(
        bundle: HarnessBundle,
        diagnosis: Any,
        failed: Sequence[dict[str, Any]],
        allowed_axes: Sequence[str],
    ) -> HarnessMutation | None:
        m = queued[cursor[0]]
        cursor[0] += 1
        return m

    outer_root = tmp_path / "outer_pareto_engine"
    engine = OuterHarnessEngine(
        env=env,
        root_dir=outer_root,
        proposer=CallableMetaProposer(proposer_fn),
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
        archive_max_size=5,
        enable_pareto_archive=True,
    )
    try:
        h0 = engine.initialize_empty_bundle()
        assert engine.archive_frontier() == []

        # Step 1: H_0 -> Strategy A (fast)
        r1 = engine.evolve_step(
            h0,
            train_tasks=[t_target],
            validation_tasks=[t_target],
            regression_anchor_tasks=[t_anchor],
        )
        assert r1.adopted is True
        assert r1.pareto_inserted is True
        fast_bundle = r1.active_bundle
        assert len(engine.archive_frontier()) == 1
        assert engine.archive_frontier()[0].bundle_digest == fast_bundle.bundle_digest
        assert engine.archive_frontier()[0].reality_retention == pytest.approx(0.5)

        # Step 2: Strategy A -> Strategy B (high-reality-retention)
        # Note: t_target under Strategy A emitted CORE_F06, so diagnose routes to code_tool/code_lib!
        r2 = engine.evolve_step(
            fast_bundle,
            train_tasks=[t_target],
            validation_tasks=[t_target],
            regression_anchor_tasks=[t_anchor],
        )
        assert r2.pareto_inserted is True
        assert r2.candidate_bundle is not None
        high_real_bundle = r2.candidate_bundle

        # BOTH non-dominated strategies survive on engine.archive_frontier()!
        frontier_digests = {e.bundle_digest for e in engine.archive_frontier()}
        assert frontier_digests == {fast_bundle.bundle_digest, high_real_bundle.bundle_digest}
        by_digest = {e.bundle_digest: e for e in engine.archive_frontier()}
        assert by_digest[fast_bundle.bundle_digest].mean_cost_units < by_digest[high_real_bundle.bundle_digest].mean_cost_units
        assert by_digest[high_real_bundle.bundle_digest].reality_retention == pytest.approx(1.0)
        assert by_digest[fast_bundle.bundle_digest].reality_retention == pytest.approx(0.5)

        # Step 3: Strategy C (strictly dominated by Strategy A) branched from H_0 -> NOT added to frontier!
        r3 = engine.evolve_step(
            h0,
            train_tasks=[t_target],
            validation_tasks=[t_target],
            regression_anchor_tasks=[t_anchor],
        )
        assert r3.pareto_inserted is False
        assert {e.bundle_digest for e in engine.archive_frontier()} == {
            fast_bundle.bundle_digest,
            high_real_bundle.bundle_digest,
        }

        # Step 4: Strategy D (FGT-violating on t_anchor) -> rejected by RegressionBudget & NEVER archived!
        r4 = engine.evolve_step(
            fast_bundle,
            train_tasks=[t_target],
            validation_tasks=[t_target],
            regression_anchor_tasks=[t_anchor],
        )
        assert r4.adopted is False
        assert r4.pareto_inserted is False
        assert "regression_budget_violated" in r4.reason
        assert any("pass_forgetting_fgt" in v for v in r4.regression_violations)
        assert {e.bundle_digest for e in engine.archive_frontier()} == {
            fast_bundle.bundle_digest,
            high_real_bundle.bundle_digest,
        }

        # Parent selection selects exact specialist bundle from Pareto frontier!
        assert engine.select_parent_bundle(strategy="lowest_cost").bundle_digest == fast_bundle.bundle_digest
        assert engine.select_parent_bundle(strategy="best_reality").bundle_digest == high_real_bundle.bundle_digest
        assert (outer_root / "pareto_archive.json").is_file()
    finally:
        engine.close()

    # Re-opening a fresh OuterHarnessEngine on outer_root automatically reloads the persisted frontier!
    engine_reloaded = OuterHarnessEngine(
        env=env,
        root_dir=outer_root,
        proposer=CallableMetaProposer(lambda b, d, f, axes: None),
        archive_max_size=5,
        enable_pareto_archive=True,
    )
    try:
        assert {e.bundle_digest for e in engine_reloaded.archive_frontier()} == {
            fast_bundle.bundle_digest,
            high_real_bundle.bundle_digest,
        }
    finally:
        engine_reloaded.close()


def test_supplementary_v07_edge_cases_sdpo_engine_wiring_and_ledger_guards(tmp_path: Path) -> None:
    # 1. OuterHarnessEngine.evolve_step(..., residual_dataset=ds) routes to code_physics_or_tool
    #    and writes recommended_tool_kind="surrogate" + multifidelity_residual_summary to SDPO JSONL!
    t1 = OuterTask(task_id="mf_ep_1", domain="multiphysics", prompt="Run surrogate check.")
    env = GenericStreamTaskEnv(
        solver_fn=lambda t, c, b, w: {"passed": True, "score": 0.92},
        verifier_fn=lambda t, o: (True, 0.92, [], {"domain": t.domain}),
    )
    ds = MultiFidelityResidualDataset.from_dicts(
        [
            {
                "candidate_digest": "cand:drift",
                "descriptors": {"alpha": 0.3},
                "low_tier": "reference",
                "high_tier": "high_fidelity",
                "primary_metric": "gain",
                "low_primary": 1.0,
                "high_primary": 0.75,
                "has_core_f06": True,
            }
        ]
    )
    eng = OuterHarnessEngine(
        env=env,
        root_dir=tmp_path / "eng_mf_sdpo",
        proposer=CallableMetaProposer(lambda b, d, f, axes: None),
        enable_pareto_archive=False,
    )
    try:
        assert eng.pareto_archive is None
        assert eng.archive_frontier() == []
        h0 = eng.initialize_empty_bundle()
        assert eng.select_parent_bundle().bundle_digest == h0.bundle_digest
        step = eng.evolve_step(h0, train_tasks=[t1], residual_dataset=ds)
        assert step.diagnosis.dominant_route == "code_physics_or_tool"
        assert step.diagnosis.recommended_axis == "code_tool"
        assert step.diagnosis.recommended_tool_kind == "surrogate"
        assert step.diagnosis.multifidelity_residual_summary["n_core_f06"] == 1
        assert eng.sdpo_export_path is not None and eng.sdpo_export_path.is_file()
        sdpo_rec = json.loads(eng.sdpo_export_path.read_text(encoding="utf-8").splitlines()[0])
        assert sdpo_rec["bottleneck_route"] == "code_physics_or_tool"
        assert sdpo_rec["recommended_tool_kind"] == "surrogate"
        assert sdpo_rec["multifidelity_residual_summary"]["worst_candidate_digest"] == "cand:drift"
    finally:
        eng.close()

    # 2. RoleBudgetLedger token exhaustion & zero double-charging when runner charges ledger directly
    b0 = create_empty_bundle(tmp_path / "b_tok", gen_id="gen_0000")
    task = OuterTask(task_id="t_tok", domain="opt", prompt="Token budget check.")
    compiled = b0.compile_context(task)
    ledger = RoleBudgetLedger(total_oracle_budget=10, total_token_budget=100)

    def runner_direct_charge(
        task: OuterTask,
        compiled_context: Any,
        bundle: HarnessBundle,
        workdir: Path,
        state: dict[str, Any],
        ledger: RoleBudgetLedger,
    ) -> dict[str, Any]:
        ledger.charge("explorer", EpisodeCost(oracle_calls=2, input_tokens=60, output_tokens=40))
        return {"passed": False}

    res = run_staged_orchestra(
        task=task,
        compiled_context=compiled,
        bundle=b0,
        workdir=tmp_path / "ep_tok",
        stages=[
            StageSpec(role="explorer"),
            StageSpec(role="optimizer"),
        ],
        role_runners={
            "explorer": runner_direct_charge,
            "optimizer": lambda state: (_ for _ in ()).throw(AssertionError("Should halt on token budget")),
        },
        ledger=ledger,
    )
    assert res["stop_reason"] == "budget_exhausted_at_stage"
    assert res["budget_exhausted_at_stage"] == "optimizer"
    assert ledger.total_cost().total_oracle_calls == 2  # No double charge!
    assert ledger.total_cost().total_tokens == 100
    assert ledger.remaining_tokens() == 0

    # 3. Corrupted pareto_archive.json with NaN rejected on load
    bad_json = tmp_path / "bad_pareto.json"
    bad_json.write_text(
        '{"max_size": 5, "entries": [{"bundle_digest": "d1", "gen_id": "g1", "bundle_dir": "/tmp/g1", '
        '"avg_pass_rate": 1.0, "avg_primary_score": NaN, "mean_cost_units": 1.0, "reality_retention": 1.0}]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        ParetoArchive.load(bad_json)


def test_v07_adversarial_penetration_regressions(tmp_path: Path) -> None:
    """Regression tests for all 3 adversarial penetration findings (#85)."""
    # 1a. Budget exhaustion directly at required=True critic_auditor MUST flip passed -> False!
    b0 = create_empty_bundle(tmp_path / "adv_orch", gen_id="gen_0000")
    task = OuterTask(task_id="t_req_ex", domain="opt", prompt="Exhaust before required critic.")
    compiled = b0.compile_context(task)

    res_direct_req = run_staged_orchestra(
        task=task,
        compiled_context=compiled,
        bundle=b0,
        workdir=tmp_path / "ep_req_direct",
        stages=[
            StageSpec(role="explorer", stop_on_pass=True, required=False),
            StageSpec(role="optimizer", stop_on_pass=True, required=False),
            StageSpec(role="critic_auditor", stop_on_pass=True, required=True),
        ],
        role_runners={
            "explorer": lambda state: {"passed": True, "answer": 7, "cost": EpisodeCost(oracle_calls=2)},
            "optimizer": lambda state: (_ for _ in ()).throw(AssertionError("optional optimizer must skip")),
            "critic_auditor": lambda state: (_ for _ in ()).throw(AssertionError("critic must not overrun")),
        },
        ledger=RoleBudgetLedger(total_oracle_budget=2),
    )
    assert res_direct_req["passed"] is False
    assert res_direct_req["final_output"]["passed"] is False
    assert res_direct_req["stop_reason"] == "budget_exhausted_at_stage"
    assert res_direct_req["budget_exhausted_at_stage"] == "critic_auditor"

    # 1b. Budget exhaustion at optional stage BEFORE a later required=True stage MUST ALSO flip passed -> False!
    res_before_req = run_staged_orchestra(
        task=task,
        compiled_context=compiled,
        bundle=b0,
        workdir=tmp_path / "ep_req_indirect",
        stages=[
            StageSpec(role="explorer", stop_on_pass=False, required=False),
            StageSpec(role="optimizer", stop_on_pass=False, required=False),
            StageSpec(role="critic_auditor", stop_on_pass=True, required=True),
        ],
        role_runners={
            "explorer": lambda state: {"passed": True, "answer": 7, "cost": EpisodeCost(oracle_calls=2)},
            "optimizer": lambda state: (_ for _ in ()).throw(AssertionError("optimizer must not overrun")),
            "critic_auditor": lambda state: (_ for _ in ()).throw(AssertionError("critic must not overrun")),
        },
        ledger=RoleBudgetLedger(total_oracle_budget=2),
    )
    assert res_before_req["passed"] is False
    assert res_before_req["final_output"]["passed"] is False
    assert res_before_req["stop_reason"] == "budget_exhausted_at_stage"
    assert res_before_req["budget_exhausted_at_stage"] == "optimizer"

    # Negative EpisodeCost charge MUST be rejected loudly
    neg_ledger = RoleBudgetLedger(total_oracle_budget=5)
    with pytest.raises(ValueError):
        neg_ledger.charge("explorer", EpisodeCost(oracle_calls=-5))
    with pytest.raises(ValueError):
        neg_ledger.charge("explorer", EpisodeCost(input_tokens=-100))

    # 2. Corrupted ArchiveEntry / ParetoArchive JSON coercion loopholes blocked loudly
    base_entry = {
        "bundle_digest": "d1",
        "gen_id": "g1",
        "bundle_dir": "/tmp/g1",
        "avg_pass_rate": 1.0,
        "avg_primary_score": 0.9,
        "mean_cost_units": 1.0,
        "reality_retention": 1.0,
        "selections": 0,
    }
    with pytest.raises(ValueError):
        ArchiveEntry.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]
    for bad_patch in (
        {"bundle_digest": None},
        {"gen_id": None},
        {"bundle_dir": None},
        {"bundle_digest": 123},
        {"selections": True},
        {"selections": False},
        {"selections": 1.5},
        {"domain_tags": [None]},
    ):
        with pytest.raises(ValueError):
            ArchiveEntry.from_dict({**base_entry, **bad_patch})

    for bad_max in (True, False, 0, -1, 2.5, "5"):
        p_bad_max = tmp_path / f"bad_max_{type(bad_max).__name__}_{bad_max}.json"
        p_bad_max.write_text(
            json.dumps({"max_size": bad_max, "entries": [base_entry]}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            ParetoArchive.load(p_bad_max)

    # 3. MultiFidelityResidualDataset path traversal, NUL byte, non-dict JSONL, and high_primary==0.0 guards
    ds = MultiFidelityResidualDataset.from_dicts(
        [
            {
                "candidate_digest": "cand:zero_hi",
                "low_primary": 0.25,
                "high_primary": 0.0,
                "has_core_f06": True,
            }
        ]
    )
    assert math.isfinite(ds.points[0].primary_rel_diff)

    with pytest.raises(ValueError):
        ds.to_jsonl(tmp_path / ".." / "escaped.jsonl")
    with pytest.raises(ValueError):
        ds.to_jsonl(str(tmp_path / "bad\x00name.jsonl"))
    with pytest.raises(ValueError):
        MultiFidelityResidualDataset.from_jsonl(tmp_path / ".." / "escaped.jsonl")
    with pytest.raises(ValueError):
        MultiFidelityResidualDataset.from_jsonl(str(tmp_path / "bad\x00name.jsonl"))

    bad_jsonl = tmp_path / "non_dict.jsonl"
    bad_jsonl.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        MultiFidelityResidualDataset.from_jsonl(bad_jsonl)

    with pytest.raises(ValueError):
        ResidualPoint.from_dict({"candidate_digest": None, "low_primary": 1.0, "high_primary": 1.0})


# =============================================================================
# Gate 5: Zero Domain Coupling across core/, mcp/, and outer/
# =============================================================================


def test_gate5_zero_domain_coupling_across_core_mcp_and_outer() -> None:
    _check_domain_isolation()
