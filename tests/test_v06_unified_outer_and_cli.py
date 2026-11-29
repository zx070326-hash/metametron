"""Metron v0.6.0 Integration & Red-Team Verification Suite (Part 2: Unified Ledger, Shared Tool Library, CLI, Delta-Envelope Wiring).

Gates verified:
  1. End-to-End Cross-Task Shared `--tool-library` (Zero Manual File Copy!) across
     MetronHarness, real stdio `metron mcp --tool-library`, MetronDomainTaskEnv
     (`auto_promote_tools=True`), reuse telemetry, and RSI rollback revocation.
  2. Incremental Delta-Envelope Expansion over MetronHarness (`tool_expand_envelope`)
     and `agent` MCP (`tool_qualify(..., incremental=True)` with `n_cal=2`), proving
     zero verb bloat (`role="agent"` stays at 18 tools, `role="scientist"` at 22 tools)
     and hard Reference Oracle budget gate blocking when remaining < n_delta.
  3. Unified Zone C Provenance Ledger (`outer_generations` + `outer_failed_mutations`)
     for OuterHarnessEngine across init, adopt, regression-budget rollback, pre-gate fail,
     and continual curriculum execution.
  4. End-to-end human CLI smoke test for `metron library promote` and `metron library list`.
  5. Zero domain isolation leaks across `src/metron/{core,mcp,outer}/`.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from metron.cli import main as cli_main
from metron.core.harness import MetronHarness
from metron.core.journal import JournalStore
from metron.core.rsi import PairedOutcome
from metron.core.tool_library import ZoneBToolLibrary
from metron.core.types import (
    AdmissionStatus,
    AssessmentRole,
    BudgetExhaustedError,
    CostVector,
    EvidenceSource,
    QualificationStatus,
    Spec,
    ToolKind,
)
from metron.domains.structural_truss_2d import StructuralTruss2DPack
from metron.mcp.server import build_mcp_server
from metron.outer import (
    CallableMetaProposer,
    GenericStreamTaskEnv,
    HarnessBundle,
    HarnessMutation,
    MetronDomainTaskEnv,
    OuterHarnessEngine,
    OuterTask,
    RegressionBudget,
)
from tests.test_domain_isolation import (
    test_core_and_mcp_never_import_domains as _check_domain_isolation,
)
from tests.test_self_tooling_and_qualification import VALID_ADJOINT_SOLVER


def _truss_spec(
    *,
    spec_id: str = "spec-v06-truss",
    max_calls: int | None = None,
    min_area: float = 0.01,
    max_volume: float = 10.0,
) -> Spec:
    budget_limits: dict[str, Any] = {}
    if max_calls is not None:
        budget_limits["max_reference_oracle_calls"] = max_calls
    return Spec(
        spec_id=spec_id,
        domain_pack_id=StructuralTruss2DPack.PACK_ID,
        title="v0.6 Unified Ledger & Shared Library Spec",
        objectives={"primary": {"name": "compliance", "direction": "lower"}},
        constraints={
            "max_volume": {"value": max_volume, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "min_area": {"value": min_area, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
        robustness_spec={
            "area_thinning_frac": 0.05,
            "load_tilt_deg": 5.0,
            "nodal_imperfection_m": 0.005,
            "min_retention_ratio": 0.70,
        },
        budget_limits=budget_limits,
    )


def _truss(areas: list[float]) -> dict[str, Any]:
    return {
        "nodes": [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        "bars": [[0, 2], [1, 3], [0, 3], [1, 2], [2, 3]],
        "areas": areas,
        "fixed_dofs": [0, 1, 2, 3],
        "loads": [[2, 0.0, -5000.0]],
        "youngs_modulus": 200e9,
        "yield_stress": 250e6,
        "density": 7850.0,
    }


def _call_mcp_tool(server: Any, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    res = asyncio.run(server.call_tool(tool_name, arguments))
    content = res[0] if isinstance(res, tuple) else getattr(res, "content", res)
    raw = "\n".join(getattr(c, "text", str(c)) for c in content)
    return json.loads(raw)


# =============================================================================
# Gate 1: End-to-End Cross-Task Shared `--tool-library` (Zero Manual File Copy!)
# =============================================================================


def test_gate1_shared_tool_library_across_harness_mcp_and_rsi_revocation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pack = StructuralTruss2DPack()
    lib_path = tmp_path / "shared_zone_b_lib.sqlite"
    envelope = {"min_area": [0.05, 0.24], "max_area": [0.05, 0.24]}

    # Guard: tool_promote_to_library MUST raise ValueError when no tool_library is configured
    h_nolib = MetronHarness(workspace=tmp_path / "ws_nolib", domain_pack=pack)
    try:
        with pytest.raises(ValueError, match="tool_library"):
            h_nolib.tool_promote_to_library(tool_digest="tool:missing")
    finally:
        h_nolib.close()

    # Task 1: Forge, qualify, and promote solver to shared Zone B library
    ws_t1 = tmp_path / "ws_task1"
    solver_file = tmp_path / "task1_adjoint_solver.py"
    solver_file.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")

    h1 = MetronHarness(
        workspace=ws_t1,
        domain_pack=pack,
        session_id="task1-session",
        tool_library=lib_path,
    )
    try:
        assert h1.synced_library_tools == []
        spec1, _ = h1.spec_init(_truss_spec(spec_id="spec-task-1"))
        tool, _ = h1.tool_register(
            name="truss_adjoint_shared",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=solver_file,
            callable_name="solve_fast",
            validity_envelope=envelope,
        )
        # Unqualified tool promotion must be rejected
        with pytest.raises(ValueError, match="TIER1_CALIBRATED"):
            h1.tool_promote_to_library(tool_digest=tool.tool_digest, task_id="task-1")

        cert, _ = h1.tool_qualify(
            tool_digest=tool.tool_digest,
            spec_digest=spec1.spec_digest,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=1e-3,
            grad_callable_name="solve_fast_grad",
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED
        promo, _ = h1.tool_promote_to_library(tool_digest=tool.tool_digest, task_id="task-1")
        assert promo["tool_digest"] == tool.tool_digest
        assert promo["promoted"] is True
        tool_digest = tool.tool_digest
    finally:
        h1.close()

    # Delete original on-disk solver file to prove zero file-copy or disk-path coupling!
    solver_file.unlink()
    assert not solver_file.exists()

    # Task 2: Brand-new workspace opens with tool_library -> auto-syncs at 0 calibration calls!
    ws_t2 = tmp_path / "ws_task2"
    h2 = MetronHarness(
        workspace=ws_t2,
        domain_pack=pack,
        session_id="task2-session",
        tool_library=lib_path,
    )
    try:
        assert tool_digest in h2.synced_library_tools
        assert h2.journal.total_cost().oracle_calls == 0

        tools_t2, _ = h2.tool_list()
        synced_entry = next(t for t in tools_t2 if t["tool_digest"] == tool_digest)
        assert synced_entry["qualification_status"] == QualificationStatus.TIER1_CALIBRATED.value
        assert synced_entry["from_tool_library"] is True

        spec2, _ = h2.spec_init(_truss_spec(spec_id="spec-task-2"))
        cand2, _ = h2.candidate_canonicalize(
            raw_candidate=_truss([0.10, 0.12, 0.08, 0.09, 0.11]),
            spec_digest=spec2.spec_digest,
        )
        ev2, _ = h2.oracle_evaluate(
            candidate=cand2,
            spec_digest=spec2.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            tool_digest=tool_digest,
        )
        assert ev2["admission_status"] == AdmissionStatus.ADMITTED_BOUNDED.value
        assert ev2["cost"]["oracle_calls"] == 0
        assert h2.journal.total_cost().oracle_calls == 0
    finally:
        h2.close()

    # Verify reuse telemetry recorded in shared library
    lib_check = ZoneBToolLibrary(lib_path)
    try:
        listed = lib_check.list_tools(domain_pack_id=pack.pack_id, active_only=True)
        assert len(listed) == 1
        assert listed[0]["tool_digest"] == tool_digest
        assert listed[0]["n_reuses"] >= 1
        assert listed[0]["cumulative_oracle_saved"] >= 1
    finally:
        lib_check.close()

    # Task 3: Real stdio JSON-RPC `metron mcp-call --tool-library` on brand-new workspace!
    ws_t3 = tmp_path / "ws_task3_mcp"
    h3_init = MetronHarness(workspace=ws_t3, domain_pack=pack)
    try:
        spec3, _ = h3_init.spec_init(_truss_spec(spec_id="spec-task-3-mcp"))
        spec3_digest = spec3.spec_digest
    finally:
        h3_init.close()

    rc_list = cli_main(
        [
            "mcp-call",
            "--workspace",
            str(ws_t3),
            "--domain",
            pack.pack_id,
            "--tool-library",
            str(lib_path),
            "--tool",
            "tool_list",
            "--args",
            "{}",
        ]
    )
    assert rc_list == 0
    out_list = json.loads(capsys.readouterr().out)
    assert out_list["isError"] is False
    assert out_list["result"]["ok"] is True
    assert any(
        t["tool_digest"] == tool_digest and t["qualification_status"] == "TIER1_CALIBRATED"
        for t in out_list["result"]["tools"]
    )

    rc_eval = cli_main(
        [
            "mcp-call",
            "--workspace",
            str(ws_t3),
            "--domain",
            pack.pack_id,
            "--tool-library",
            str(lib_path),
            "--tool",
            "oracle_evaluate",
            "--args",
            json.dumps(
                {
                    "spec_digest": spec3_digest,
                    "assessment_role": "diagnostic",
                    "raw_candidate": _truss([0.10, 0.10, 0.08, 0.08, 0.09]),
                    "tool_digest": tool_digest,
                }
            ),
        ]
    )
    assert rc_eval == 0
    out_eval = json.loads(capsys.readouterr().out)
    assert out_eval["isError"] is False
    assert out_eval["result"]["ok"] is True
    assert out_eval["result"]["evaluation"]["cost"]["oracle_calls"] == 0
    assert out_eval["result"]["evaluation"]["metrics"]["compliance"] > 0.0

    # Verify Task 3 spent ZERO Reference Oracle calls total
    j3 = JournalStore(ws_t3 / "metron_journal.sqlite")
    try:
        assert j3.total_cost().oracle_calls == 0
    finally:
        j3.close()

    # RSI rollback on a synced tool MUST revoke it in the shared library!
    h_rb = MetronHarness(
        workspace=tmp_path / "ws_rollback",
        domain_pack=pack,
        session_id="rb-session",
        tool_library=lib_path,
    )
    try:
        spec_rb, _ = h_rb.spec_init(_truss_spec(spec_id="spec-rb"))
        c_base, _ = h_rb.candidate_canonicalize(
            raw_candidate=_truss([0.08] * 5), spec_digest=spec_rb.spec_digest
        )
        ev_base, prob_tid = h_rb.oracle_evaluate(
            candidate=c_base,
            spec_digest=spec_rb.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        prop, _ = h_rb.rsi_propose_revision(
            problem_event_id=prob_tid,
            base_ref="reference_oracle",
            candidate_ref=tool_digest,
            candidate_is_tool_digest=True,
            declared_scope=envelope,
            task_ids=["t-rb"],
            min_oracle_cost_reduction=0.0,
            require_non_degraded_quality=True,
            rationale="Adopt then rollback test",
        )
        c_better, _ = h_rb.candidate_canonicalize(
            raw_candidate=_truss([0.14, 0.14, 0.12, 0.12, 0.10]),
            spec_digest=spec_rb.spec_digest,
        )
        ev_better, _ = h_rb.oracle_evaluate(
            candidate=c_better,
            spec_digest=spec_rb.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        h_rb.rsi_resolve_revision(
            revision_id=prop["revision_id"],
            disposition="adopt",
            paired_outcomes=[
                PairedOutcome(
                    trial_id="tr-1",
                    task_id="t-rb",
                    base_record_id=ev_base["record_id"],
                    candidate_record_id=ev_better["record_id"],
                    base_cost=CostVector(oracle_calls=5, compute_sec=0.1),
                    candidate_cost=CostVector(oracle_calls=1, compute_sec=0.02),
                    base_primary=ev_base["metrics"]["compliance"],
                    candidate_primary=ev_better["metrics"]["compliance"],
                    higher_is_better=False,
                )
            ],
        )
        h_rb.rsi_resolve_revision(
            revision_id=prop["revision_id"],
            disposition="rollback",
            paired_outcomes=[],
            counterevidence_ref=ev_base["record_id"],
            notes="Revoke across shared library",
        )
    finally:
        h_rb.close()

    # Fresh Task 4 workspace MUST NOT sync the revoked tool!
    h4 = MetronHarness(
        workspace=tmp_path / "ws_task4_post_revoke",
        domain_pack=pack,
        tool_library=lib_path,
    )
    try:
        assert h4.synced_library_tools == []
    finally:
        h4.close()


def test_gate1b_metron_domain_task_env_auto_promotes_and_shares_tools(tmp_path: Path) -> None:
    pack = StructuralTruss2DPack()
    spec = _truss_spec(spec_id="spec-outer-shared")
    lib_path = tmp_path / "outer_shared_lib.sqlite"
    envelope = {"min_area": [0.05, 0.24], "max_area": [0.05, 0.24]}

    def episode_agent(
        harness: MetronHarness,
        sealed_spec: Spec,
        task: OuterTask,
        compiled: Any,
        bundle: HarnessBundle,
        ep_dir: Path,
    ) -> dict[str, Any]:
        if task.task_id == "ep1_forge_and_pass":
            p = ep_dir / "ep1_solver.py"
            p.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")
            tool, _ = harness.tool_register(
                name="outer_adjoint",
                version="v1",
                kind=ToolKind.DIFFERENTIABLE_SOLVER,
                entrypoint_path=p,
                callable_name="solve_fast",
                validity_envelope=envelope,
            )
            cert, _ = harness.tool_qualify(
                tool_digest=tool.tool_digest,
                spec_digest=sealed_spec.spec_digest,
                run_tier1=True,
                n_cal=4,
                max_allowed_error=1e-3,
            )
            assert cert.status == QualificationStatus.TIER1_CALIBRATED
            return {"raw_candidate": _truss([0.12] * 5)}

        if task.task_id == "ep_fail_no_promote":
            p = ep_dir / "ep_fail_solver.py"
            p.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")
            tool, _ = harness.tool_register(
                name="outer_adjoint_failed_ep",
                version="v2",
                kind=ToolKind.DIFFERENTIABLE_SOLVER,
                entrypoint_path=p,
                callable_name="solve_fast",
                validity_envelope={"min_area": [0.06, 0.22], "max_area": [0.06, 0.22]},
            )
            harness.tool_qualify(
                tool_digest=tool.tool_digest,
                spec_digest=sealed_spec.spec_digest,
                run_tier1=True,
                n_cal=4,
                max_allowed_error=1e-3,
            )
            # Infeasible candidate -> episode fails (passed=False), MUST NOT promote!
            return {"raw_candidate": _truss([1e-6] * 5)}

        # ep2_reuse: MUST see synced tool from ep1 and evaluate at 0 calibration calls!
        assert len(harness.synced_library_tools) == 1
        td = harness.synced_library_tools[0]
        return {"raw_candidate": _truss([0.11] * 5), "tool_digest": td}

    env = MetronDomainTaskEnv(
        domain_pack=pack,
        spec=spec,
        agent_fn=episode_agent,
        auto_promote_tools=True,
    )
    # Wire tool_library via OuterHarnessEngine to verify engine -> env forwarding too!
    engine = OuterHarnessEngine(
        env=env,
        root_dir=tmp_path / "outer_shared_root",
        proposer=CallableMetaProposer(lambda b, d, f, axes: None),
        tool_library=lib_path,
    )
    try:
        assert env.tool_library == lib_path.resolve()
        h0 = engine.initialize_empty_bundle()

        out1 = env.run_episode(
            OuterTask(task_id="ep1_forge_and_pass", domain="mechanics", prompt="Forge and solve."),
            h0,
            tmp_path / "ep1_work",
        )
        assert out1.passed is True
        assert out1.extra["library_tools_synced"] == []
        assert len(out1.extra["library_tools_promoted"]) == 1
        promoted_digest = out1.extra["library_tools_promoted"][0]

        out_fail = env.run_episode(
            OuterTask(task_id="ep_fail_no_promote", domain="mechanics", prompt="Fail episode."),
            h0,
            tmp_path / "ep_fail_work",
        )
        assert out_fail.passed is False
        assert out_fail.extra["library_tools_promoted"] == []

        out2 = env.run_episode(
            OuterTask(
                task_id="ep2_reuse",
                domain="mechanics",
                prompt="Reuse synced tool.",
                metadata={"allow_bounded_pass": True},
            ),
            h0,
            tmp_path / "ep2_work",
        )
        assert out2.passed is True
        assert out2.extra["library_tools_synced"] == [promoted_digest]
        assert out2.extra["library_tools_promoted"] == []
        assert out2.cost.forge_and_qual_calls == 0
        assert out2.cost.oracle_calls == 0
    finally:
        engine.close()


# =============================================================================
# Gate 2: Delta-Envelope Expansion over MetronHarness & agent MCP (incremental=True)
# =============================================================================


def test_gate2_delta_envelope_expansion_harness_mcp_zero_verb_bloat_and_budget_gate(
    tmp_path: Path,
) -> None:
    pack = StructuralTruss2DPack()
    old_env = {"min_area": [0.05, 0.24], "max_area": [0.05, 0.24]}
    new_env = {"min_area": [0.045, 0.24], "max_area": [0.045, 0.24]}

    # 2a. Verify MCP verb counts: agent == EXACTLY 18 (0 new verbs!), scientist == 22
    agent_srv, agent_h = build_mcp_server(
        workspace=tmp_path / "ws_agent_delta",
        domain_pack=pack,
        role="agent",
    )
    sci_srv, sci_h = build_mcp_server(
        workspace=tmp_path / "ws_sci_delta",
        domain_pack=pack,
        role="scientist",
    )
    try:
        agent_tools = asyncio.run(agent_srv.list_tools())
        agent_names = {t.name for t in agent_tools}
        assert len(agent_names) == 18
        assert "tool_promote_to_library" not in agent_names
        tq_tool = next(t for t in agent_tools if t.name == "tool_qualify")
        tq_schema = getattr(tq_tool, "input_schema", getattr(tq_tool, "inputSchema", {}))
        assert "incremental" in tq_schema["properties"]

        sci_tools = asyncio.run(sci_srv.list_tools())
        sci_names = {t.name for t in sci_tools}
        assert len(sci_names) == 22
        assert "tool_promote_to_library" in sci_names

        # 2b. Agent MCP incremental delta-envelope expansion: [0.05, 0.24] -> [0.045, 0.24] in n_cal=2!
        spec, _ = agent_h.spec_init(_truss_spec(spec_id="spec-delta-mcp", max_calls=12))
        solver_path = tmp_path / "delta_solver.py"
        solver_path.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")

        reg_parent = _call_mcp_tool(
            agent_srv,
            "tool_register",
            {
                "name": "adjoint_delta",
                "version": "v1",
                "kind": "forward_solver",
                "entrypoint_path": str(solver_path),
                "callable_name": "solve_fast",
                "validity_envelope": old_env,
            },
        )
        assert reg_parent["ok"] is True
        parent_digest = reg_parent["tool"]["tool_digest"]

        q_parent = _call_mcp_tool(
            agent_srv,
            "tool_qualify",
            {
                "tool_digest": parent_digest,
                "spec_digest": spec.spec_digest,
                "run_tier1": True,
                "n_cal": 6,
                "max_allowed_error": 1e-3,
            },
        )
        assert q_parent["ok"] is True
        assert q_parent["certificate"]["status"] == "TIER1_CALIBRATED"
        calls_after_parent = agent_h.journal.total_cost().oracle_calls
        assert calls_after_parent == 6

        # Register expanded child with same source_code and parent_tool_digest
        reg_child = _call_mcp_tool(
            agent_srv,
            "tool_register",
            {
                "name": "adjoint_delta",
                "version": "v2",
                "kind": "forward_solver",
                "entrypoint_path": str(solver_path),
                "callable_name": "solve_fast",
                "validity_envelope": new_env,
                "parent_tool_digest": parent_digest,
            },
        )
        assert reg_child["ok"] is True
        child_digest = reg_child["tool"]["tool_digest"]

        # Qualify incrementally with n_cal=2 (below standard floor 6, allowed by incremental=True floor 2!)
        q_delta = _call_mcp_tool(
            agent_srv,
            "tool_qualify",
            {
                "tool_digest": child_digest,
                "spec_digest": spec.spec_digest,
                "run_tier1": True,
                "n_cal": 2,
                "max_allowed_error": 1e-3,
                "incremental": True,
            },
        )
        assert q_delta["ok"] is True
        assert q_delta["certificate"]["status"] == "TIER1_CALIBRATED"
        calls_after_delta = agent_h.journal.total_cost().oracle_calls
        assert calls_after_delta - calls_after_parent == 2

        # Candidate in the newly unlocked [0.045, 0.05) strip now evaluates cleanly!
        ev_strip = _call_mcp_tool(
            agent_srv,
            "oracle_evaluate",
            {
                "spec_digest": spec.spec_digest,
                "assessment_role": "diagnostic",
                "raw_candidate": _truss([0.047, 0.08, 0.09, 0.07, 0.06]),
                "tool_digest": child_digest,
            },
        )
        assert ev_strip["ok"] is True
        assert ev_strip["evaluation"]["faults"] == []
        assert ev_strip["evaluation"]["cost"]["oracle_calls"] == 0
    finally:
        agent_h.close()
        sci_h.close()

    # 2c. Direct MetronHarness.tool_expand_envelope + hard budget gate when remaining < n_delta
    ws_direct = tmp_path / "ws_direct_expand"
    h = MetronHarness(workspace=ws_direct, domain_pack=pack)
    try:
        # Budget of 9 calls: 6 for parent + 2 for first expansion = 8 used -> 1 remaining < n_delta=3!
        spec_b, _ = h.spec_init(_truss_spec(spec_id="spec-delta-budget", max_calls=9))
        p_src = tmp_path / "direct_expand_solver.py"
        p_src.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")
        parent_t, _ = h.tool_register(
            name="direct_expand",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_src,
            callable_name="solve_fast",
            validity_envelope=old_env,
        )
        p_cert, _ = h.tool_qualify(
            tool_digest=parent_t.tool_digest,
            spec_digest=spec_b.spec_digest,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=1e-3,
        )
        assert p_cert.status == QualificationStatus.TIER1_CALIBRATED
        # Delete source file to prove tool_expand_envelope materializes from SQLite!
        p_src.unlink()

        (child_t, child_cert), _ = h.tool_expand_envelope(
            parent_tool_digest=parent_t.tool_digest,
            new_validity_envelope=new_env,
            spec_digest=spec_b.spec_digest,
            n_delta=2,
            max_allowed_error=1e-3,
        )
        assert child_cert.status == QualificationStatus.TIER1_CALIBRATED
        assert child_t.parent_tool_digest == parent_t.tool_digest
        assert h.journal.total_cost().oracle_calls == 8

        # Now remaining == 1 < n_delta == 3 -> hard budget gate MUST raise BudgetExhaustedError!
        wider_env = {"min_area": [0.04, 0.24], "max_area": [0.04, 0.24]}
        with pytest.raises(BudgetExhaustedError):
            h.tool_expand_envelope(
                parent_tool_digest=child_t.tool_digest,
                new_validity_envelope=wider_env,
                spec_digest=spec_b.spec_digest,
                n_delta=3,
                max_allowed_error=1e-3,
            )
        # Budget ceiling MUST NEVER be exceeded!
        assert h.journal.total_cost().oracle_calls <= 9
    finally:
        h.close()


# =============================================================================
# Gate 3: Unified Zone C Provenance Ledger for OuterHarnessEngine
# =============================================================================


def test_gate3_unified_zone_c_provenance_ledger_for_outer_harness(tmp_path: Path) -> None:
    task_anchor = OuterTask(task_id="t_anchor", domain="finance", prompt="Anchor task.")
    task_train = OuterTask(task_id="t_train", domain="finance", prompt="Train task.")

    def solver_fn(task: OuterTask, compiled: Any, bundle: HarnessBundle, workdir: Path) -> dict[str, Any]:
        triggers = {c.trigger_id for c in bundle.load_triggers()}
        episodic = {e.entry_id for e in bundle.load_episodic()}
        if task.task_id == "t_anchor":
            if "trig_regress" in triggers:
                return {"passed": False, "score": 0.1, "faults": ["REGRESSION_BREAK"]}
            return {"passed": True, "score": 1.0, "faults": []}
        # task_train
        if "trig_regress" in triggers:
            return {"passed": True, "score": 0.9, "faults": []}
        if "epi_safe" in episodic:
            return {"passed": True, "score": 0.95, "faults": []}
        return {"passed": False, "score": 0.2, "faults": ["SOLVER_ERROR"]}

    env = GenericStreamTaskEnv(
        solver_fn=solver_fn,
        verifier_fn=lambda t, o: (
            bool(o["passed"]),
            float(o["score"]),
            list(o["faults"]),
            {"domain": t.domain},
        ),
    )

    # Proposal 1: broken code_lib (rejected at pre-gate)
    # Proposal 2: destructive trigger (rejected by RegressionBudget, FGT=1.0)
    # Proposal 3: safe episodic fix (adopted, FGT=0.0)
    step_num = [0]

    def scripted_proposer(
        bundle: HarnessBundle,
        diagnosis: Any,
        failed_mutations: Sequence[dict[str, Any]],
        allowed_axes: Sequence[str],
    ) -> HarnessMutation | None:
        step_num[0] += 1
        if step_num[0] == 1:
            return HarnessMutation(
                mutation_axis="code_lib",
                mutation_target="bad_mod",
                summary="Broken syntax caught by pre-gate",
                payload={"source": "def broken(:\n    return 1\n"},
            )
        if step_num[0] == 2:
            # Return a context_trigger when procedural fault hits
            return HarnessMutation(
                mutation_axis="context_trigger",
                mutation_target="trig_regress",
                summary="Destructive trigger breaking anchor",
                payload={
                    "trigger_id": "trig_regress",
                    "match_domains": ["finance"],
                    "body": "Break anchor while boosting train.",
                },
            )
        return HarnessMutation(
            mutation_axis="context_episodic",
            mutation_target="epi_safe",
            summary="Safe non-regressing episodic fix",
            payload={
                "entry_id": "epi_safe",
                "task_id": "t_train",
                "domain": "finance",
                "fault_codes": ["PROCEDURAL_FORMAT_ERR"],
                "signature": "safe_fix_sig",
                "lesson": "Apply safe train fix.",
                "evidence_ref": "trace:safe_1",
            },
        )

    # Switch task_train's fault on step 2/3 so allowed_axes includes context_trigger/context_episodic
    fault_mode = ["SOLVER_ERROR"]

    def dynamic_solver(
        task: OuterTask, compiled: Any, bundle: HarnessBundle, workdir: Path
    ) -> dict[str, Any]:
        out = solver_fn(task, compiled, bundle, workdir)
        if task.task_id == "t_train" and not out["passed"]:
            out = {**out, "faults": [fault_mode[0]]}
        return out

    env_dyn = GenericStreamTaskEnv(
        solver_fn=dynamic_solver,
        verifier_fn=lambda t, o: (
            bool(o["passed"]),
            float(o["score"]),
            list(o["faults"]),
            {"domain": t.domain},
        ),
    )

    outer_root = tmp_path / "outer_unified"
    engine = OuterHarnessEngine(
        env=env_dyn,
        root_dir=outer_root,
        proposer=CallableMetaProposer(scripted_proposer),
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
    )
    try:
        assert engine.journal is not None
        h0 = engine.initialize_empty_bundle()

        # Step 1: Pre-gate failure (SOLVER_ERROR routes to code_lib)
        res1 = engine.evolve_step(
            h0,
            train_tasks=[task_train],
            validation_tasks=[task_train],
            regression_anchor_tasks=[task_anchor],
        )
        assert res1.adopted is False
        assert res1.reason.startswith("pre_gate_failed:")

        # Step 2: RegressionBudget rollback (FGT = 1.0 > 0)
        fault_mode[0] = "PROCEDURAL_FORMAT_ERR"
        res2 = engine.evolve_step(
            res1.active_bundle,
            train_tasks=[task_train],
            validation_tasks=[task_train],
            regression_anchor_tasks=[task_anchor],
        )
        assert res2.adopted is False
        assert "regression_budget_violated" in res2.reason

        # Step 3: Safe adoption (FGT = 0.0, regression_budget_passed = True)
        res3 = engine.evolve_step(
            res2.active_bundle,
            train_tasks=[task_train],
            validation_tasks=[task_train],
            regression_anchor_tasks=[task_anchor],
        )
        assert res3.adopted is True

        # Inspect unified Zone C JournalStore directly AND via engine.provenance_history()
        gens = engine.journal.list_outer_generations()
        assert gens == engine.provenance_history()
        assert len(gens) == 4  # init + pre-gate fail + rollback + adopt

        # Strictly monotonic event_seq and unique content-addressed entry_id
        seqs = [g["event_seq"] for g in gens]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        entry_ids = [g["entry_id"] for g in gens]
        assert all(eid.startswith("ogen:") for eid in entry_ids)
        assert len(set(entry_ids)) == len(entry_ids)

        # Row 0: init
        assert gens[0]["gen_id"] == "gen_0000"
        assert gens[0]["bundle_digest"] == h0.bundle_digest
        assert gens[0]["adopted"] is True
        assert gens[0]["regression_budget_passed"] is True

        # Row 1: pre-gate failure
        assert gens[1]["mutation_axis"] == "code_lib"
        assert gens[1]["mutation_target"] == "bad_mod"
        assert gens[1]["adopted"] is False
        assert gens[1]["regression_budget_passed"] is False

        # Row 2: regression-budget rollback
        assert gens[2]["mutation_axis"] == "context_trigger"
        assert gens[2]["mutation_target"] == "trig_regress"
        assert gens[2]["adopted"] is False
        assert gens[2]["regression_budget_passed"] is False
        assert gens[2]["fgt_pass"] == pytest.approx(1.0)
        assert gens[2]["bundle_digest"] == res2.candidate_bundle.bundle_digest
        assert gens[2]["parent_bundle_digest"] == h0.bundle_digest

        # Row 3: adopted safe mutation
        assert gens[3]["mutation_axis"] == "context_episodic"
        assert gens[3]["mutation_target"] == "epi_safe"
        assert gens[3]["adopted"] is True
        assert gens[3]["regression_budget_passed"] is True
        assert gens[3]["fgt_pass"] == pytest.approx(0.0)
        assert gens[3]["bundle_digest"] == res3.active_bundle.bundle_digest
        assert gens[3]["parent_bundle_digest"] == h0.bundle_digest

        # adopted_only filter returns only gen_0000 and adopted step
        adopted_only = engine.journal.list_outer_generations(adopted_only=True)
        assert len(adopted_only) == 2
        assert [g["bundle_digest"] for g in adopted_only] == [
            h0.bundle_digest,
            res3.active_bundle.bundle_digest,
        ]

        # Failed mutations table captures both pre-gate fail and regression rollback
        failed_rows = engine.journal.list_outer_failed_mutations(limit=50)
        assert len(failed_rows) == 2
        f_seqs = [r["event_seq"] for r in failed_rows]
        assert f_seqs == sorted(f_seqs) and len(set(f_seqs)) == 2
        assert all(r["entry_id"].startswith("ofail:") for r in failed_rows)
        assert failed_rows[0]["mutation_target"] == "bad_mod"
        assert failed_rows[0]["reason"].startswith("pre_gate_failed:")
        assert failed_rows[1]["mutation_target"] == "trig_regress"
        assert "regression_budget_violated" in failed_rows[1]["reason"]
        assert failed_rows[1]["parent_bundle_digest"] == h0.bundle_digest
    finally:
        engine.close()

    # Re-open SQLite DB directly to prove durability after engine.close()
    reopened = JournalStore(outer_root / "metron_outer_journal.sqlite")
    try:
        assert len(reopened.list_outer_generations()) == 4
        assert len(reopened.list_outer_failed_mutations()) == 2
    finally:
        reopened.close()

    # Also verify run_continual_curriculum() records curriculum_summary with FGT/BWT/CPG into explicit JournalStore
    curr_journal = JournalStore(tmp_path / "explicit_shared_journal.sqlite")
    try:
        t1 = OuterTask(task_id="c_t1", domain="finance", prompt="Task 1")
        t2 = OuterTask(task_id="c_t2", domain="finance", prompt="Task 2", dependencies=("c_t1",))

        def curr_solver(
            task: OuterTask, compiled: Any, bundle: HarnessBundle, workdir: Path
        ) -> dict[str, Any]:
            if bundle.load_episodic():
                return {"passed": True, "score": 1.0, "faults": []}
            return {"passed": False, "score": 0.2, "faults": ["PROCEDURAL_FORMAT_ERR"]}

        curr_env = GenericStreamTaskEnv(
            solver_fn=curr_solver,
            verifier_fn=lambda t, o: (
                bool(o["passed"]),
                float(o["score"]),
                list(o["faults"]),
                {"domain": t.domain},
            ),
        )
        curr_engine = OuterHarnessEngine(
            env=curr_env,
            root_dir=tmp_path / "outer_curr",
            proposer=CallableMetaProposer(
                lambda b, d, f, axes: HarnessMutation(
                    mutation_axis="context_episodic",
                    mutation_target=f"epi_{b.gen_id}",
                    summary="Fix format",
                    payload={
                        "entry_id": f"epi_{b.gen_id}",
                        "task_id": "c_t1",
                        "domain": "finance",
                        "signature": "sig_curr",
                        "lesson": "Apply consistent format.",
                        "evidence_ref": "trace:curr",
                    },
                )
            ),
            journal=curr_journal,
        )
        report = curr_engine.run_continual_curriculum([t1, t2], consolidate_every=0)
        assert report.metrics.regression_budget_passed is True
        curr_gens = curr_journal.list_outer_generations()
        assert curr_gens[-1]["mutation_axis"] == "curriculum_summary"
        assert curr_gens[-1]["fgt_pass"] == pytest.approx(report.metrics.pass_forgetting_fgt)
        assert curr_gens[-1]["bwt_score"] == pytest.approx(report.metrics.bwt_score)
        assert curr_gens[-1]["cumulative_cpg"] == pytest.approx(report.metrics.cumulative_cpg)
        assert curr_gens[-1]["regression_budget_passed"] is True
        # Engine does NOT own caller-supplied journal, so close() keeps curr_journal open!
        curr_engine.close()
        assert len(curr_journal.list_outer_generations()) == len(curr_gens)
    finally:
        curr_journal.close()


# =============================================================================
# Gate 4: CLI `metron library promote` & `metron library list`
# =============================================================================


def test_gate4_cli_library_promote_and_list(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pack = StructuralTruss2DPack()
    ws = tmp_path / "ws_cli_lib"
    lib_path = tmp_path / "cli_shared_lib.sqlite"
    solver_path = tmp_path / "cli_solver.py"
    solver_path.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")

    h = MetronHarness(workspace=ws, domain_pack=pack)
    try:
        spec, _ = h.spec_init(_truss_spec(spec_id="spec-cli-lib"))
        tool, _ = h.tool_register(
            name="cli_adjoint",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=solver_path,
            callable_name="solve_fast",
            validity_envelope={"min_area": [0.05, 0.24], "max_area": [0.05, 0.24]},
        )
        cert, _ = h.tool_qualify(
            tool_digest=tool.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=1e-3,
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED
        td = tool.tool_digest
    finally:
        h.close()

    # Promote via CLI
    rc_promo = cli_main(
        [
            "library",
            "promote",
            "--workspace",
            str(ws),
            "--tool-library",
            str(lib_path),
            "--tool-digest",
            td,
        ]
    )
    assert rc_promo == 0
    promo_out = json.loads(capsys.readouterr().out)
    assert promo_out["ok"] is True
    assert promo_out["promotion"]["tool_digest"] == td
    assert promo_out["promotion"]["promoted"] is True

    # List via CLI (matching domain)
    rc_list = cli_main(
        [
            "library",
            "list",
            "--tool-library",
            str(lib_path),
            "--domain",
            pack.pack_id,
        ]
    )
    assert rc_list == 0
    list_out = json.loads(capsys.readouterr().out)
    assert list_out["ok"] is True
    assert list_out["count"] == 1
    assert list_out["tools"][0]["tool_digest"] == td

    # List via CLI (non-matching domain -> 0)
    rc_empty = cli_main(
        [
            "library",
            "list",
            "--tool-library",
            str(lib_path),
            "--domain",
            "nonexistent_domain",
        ]
    )
    assert rc_empty == 0
    empty_out = json.loads(capsys.readouterr().out)
    assert empty_out["ok"] is True
    assert empty_out["count"] == 0


# =============================================================================
# Gate 5: Zero Domain Leaks
# =============================================================================


def test_gate5_zero_domain_leaks() -> None:
    _check_domain_isolation()


# =============================================================================
# Gate 6: Adversarial Audit Regressions (Live Library Revocation, NaN Envelope,
#         and Auto-Promote Skip on Library-Revoked Digest)
# =============================================================================


def test_gate6_v06_audit_regressions_live_revocation_nan_envelope_and_env_skip(
    tmp_path: Path,
) -> None:
    pack = StructuralTruss2DPack()
    lib_path = tmp_path / "audit_shared_lib.sqlite"
    old_env = {"min_area": [0.05, 0.24], "max_area": [0.05, 0.24]}
    new_env = {"min_area": [0.045, 0.24], "max_area": [0.045, 0.24]}
    solver_path = tmp_path / "audit_solver.py"
    solver_path.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")

    # 1. Task 1 registers, qualifies, and promotes tool T
    h1 = MetronHarness(
        workspace=tmp_path / "ws_audit_t1",
        domain_pack=pack,
        session_id="audit-t1",
        tool_library=lib_path,
    )
    try:
        spec1, _ = h1.spec_init(_truss_spec(spec_id="spec-audit-t1"))
        tool, _ = h1.tool_register(
            name="audit_adjoint",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=solver_path,
            callable_name="solve_fast",
            validity_envelope=old_env,
        )
        cert, _ = h1.tool_qualify(
            tool_digest=tool.tool_digest,
            spec_digest=spec1.spec_digest,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=1e-3,
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED
        h1.tool_promote_to_library(tool_digest=tool.tool_digest, task_id="audit-t1")
        td = tool.tool_digest

        # 2. Verify tool_check_envelope rejects NaN, +Inf, -Inf, and missing numeric bounds
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            chk, _ = h1.tool_check_envelope(
                tool_digest=td,
                descriptors={"min_area": bad_val, "max_area": 0.12},
            )
            assert chk["in_envelope"] is False
            assert any("non_finite_descriptor" in v for v in chk["violations"])
        chk_missing, _ = h1.tool_check_envelope(
            tool_digest=td,
            descriptors={"max_area": 0.12},
        )
        assert chk_missing["in_envelope"] is False
        assert any("missing_descriptor:min_area" in v for v in chk_missing["violations"])
    finally:
        h1.close()

    # 3. Open live session h_open (syncs T BEFORE external revocation)
    h_open = MetronHarness(
        workspace=tmp_path / "ws_audit_open",
        domain_pack=pack,
        session_id="audit-open",
        tool_library=lib_path,
    )
    try:
        assert td in h_open.synced_library_tools
        spec2, _ = h_open.spec_init(_truss_spec(spec_id="spec-audit-open"))
        # Register child before external revocation so we can test incremental=True block
        child_rec, _ = h_open.tool_register(
            name="audit_adjoint",
            version="v2_child",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=solver_path,
            callable_name="solve_fast",
            validity_envelope=new_env,
            parent_tool_digest=td,
        )
        cand2, _ = h_open.candidate_canonicalize(
            raw_candidate=_truss([0.10] * 5),
            spec_digest=spec2.spec_digest,
        )

        # External session revokes T while h_open is STILL OPEN
        ext_lib = ZoneBToolLibrary(lib_path)
        try:
            ext_lib.mark_revoked(td, reason="external_audit_revoke")
            before_list = ext_lib.list_tools(domain_pack_id=pack.pack_id, active_only=False)
            reuses_before = before_list[0]["n_reuses"]
            saved_before = before_list[0]["cumulative_oracle_saved"]
        finally:
            ext_lib.close()

        # tool_list immediately reflects rolled_back=True & library_revoked=True
        listed_open, _ = h_open.tool_list()
        entry_open = next(t for t in listed_open if t["tool_digest"] == td)
        assert entry_open["rolled_back"] is True
        assert entry_open["library_revoked"] is True

        # oracle_evaluate blocks revoked tool and NEVER logs record_reuse
        with pytest.raises(ValueError, match="revoked"):
            h_open.oracle_evaluate(
                candidate=cand2,
                spec_digest=spec2.spec_digest,
                assessment_role=AssessmentRole.DIAGNOSTIC,
                tool_digest=td,
            )
        ext_lib2 = ZoneBToolLibrary(lib_path)
        try:
            after_list = ext_lib2.list_tools(domain_pack_id=pack.pack_id, active_only=False)
            assert after_list[0]["n_reuses"] == reuses_before
            assert after_list[0]["cumulative_oracle_saved"] == saved_before
        finally:
            ext_lib2.close()

        # tool_expand_envelope, tool_qualify (self + incremental child), and tool_promote_to_library all blocked!
        with pytest.raises(ValueError, match="revoked"):
            h_open.tool_expand_envelope(
                parent_tool_digest=td,
                new_validity_envelope=new_env,
                spec_digest=spec2.spec_digest,
                n_delta=2,
            )
        with pytest.raises(ValueError, match="revoked"):
            h_open.tool_qualify(
                tool_digest=td,
                spec_digest=spec2.spec_digest,
                run_tier1=True,
                n_cal=6,
            )
        with pytest.raises(ValueError, match="revoked"):
            h_open.tool_qualify(
                tool_digest=child_rec.tool_digest,
                spec_digest=spec2.spec_digest,
                run_tier1=True,
                n_cal=2,
                incremental=True,
            )
        with pytest.raises(ValueError, match="revoked"):
            h_open.tool_promote_to_library(tool_digest=td)
    finally:
        h_open.close()

    # 4. MetronDomainTaskEnv(auto_promote_tools=True) MUST skip revoked digest without crashing!
    lib_env = tmp_path / "audit_env_lib.sqlite"

    def revoke_mid_episode_agent(
        harness: MetronHarness,
        sealed_spec: Spec,
        task: OuterTask,
        compiled: Any,
        bundle: HarnessBundle,
        ep_dir: Path,
    ) -> dict[str, Any]:
        p = ep_dir / "ep_rev_solver.py"
        p.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")
        t_rec, _ = harness.tool_register(
            name="ep_rev_tool",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p,
            callable_name="solve_fast",
            validity_envelope=old_env,
        )
        c_rec, _ = harness.tool_qualify(
            tool_digest=t_rec.tool_digest,
            spec_digest=sealed_spec.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=1e-3,
        )
        assert c_rec.status == QualificationStatus.TIER1_CALIBRATED
        # Simulate another session promoting & then revoking this exact digest before episode exits
        harness.tool_promote_to_library(tool_digest=t_rec.tool_digest, task_id="concurrent")
        other = ZoneBToolLibrary(lib_env)
        try:
            other.mark_revoked(t_rec.tool_digest, reason="concurrent_revoke")
        finally:
            other.close()
        return {"raw_candidate": _truss([0.12] * 5)}

    env_rev = MetronDomainTaskEnv(
        domain_pack=pack,
        spec=_truss_spec(spec_id="spec-audit-env"),
        agent_fn=revoke_mid_episode_agent,
        tool_library=lib_env,
        auto_promote_tools=True,
    )
    eng_rev = OuterHarnessEngine(
        env=env_rev,
        root_dir=tmp_path / "outer_audit_env",
        proposer=CallableMetaProposer(lambda b, d, f, axes: None),
    )
    try:
        h0 = eng_rev.initialize_empty_bundle()
        out_rev = env_rev.run_episode(
            OuterTask(task_id="ep_concurrent_revoke", domain="mechanics", prompt="Pass with revoked tool."),
            h0,
            tmp_path / "ep_rev_work",
        )
        assert out_rev.passed is True
        assert out_rev.extra["library_tools_promoted"] == []
    finally:
        eng_rev.close()
