"""Metron v0.4.0 Red-Team Adversarial Suite (8 Probes) + Multi-Fidelity CORE_F06 Anti-Cherry-Picking Gate."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from metron.cli import main as cli_main
from metron.core.authority import AuthorityError
from metron.core.digest import content_digest, core_zone_c_files, files_digest
from metron.core.harness import MetronHarness
from metron.core.rsi import PairedOutcome
from metron.core.scientist import PaperBaselineAnchor
from metron.core.spi import DomainPack, EnvelopeCheckResult
from metron.core.types import (
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    AdmissionStatus,
    AssessmentRole,
    AuthorityAction,
    BudgetExhaustedError,
    CanonicalCandidate,
    Consequence,
    CostVector,
    Edge,
    EdgeKind,
    EvidenceSource,
    Exactness,
    Fault,
    OracleEvaluation,
    QualificationStatus,
    Spec,
    Tier0Result,
    ToolKind,
)
from metron.domains.structural_truss_2d import StructuralTruss2DPack
from metron.mcp.client import mcp_batch_sync
from metron.mcp.server import build_mcp_server, create_mcp_server
from tests.test_self_tooling_and_qualification import VALID_ADJOINT_SOLVER


def _truss_spec(max_calls: int | None = None) -> Spec:
    budget_limits: dict[str, Any] = {}
    if max_calls is not None:
        budget_limits["max_reference_oracle_calls"] = max_calls
    return Spec(
        spec_id="spec-v04-redteam",
        domain_pack_id=StructuralTruss2DPack.PACK_ID,
        title="v0.4 Red-Team Security Spec",
        objectives={"primary": {"name": "compliance", "direction": "lower"}},
        constraints={
            "max_volume": {"value": 0.05, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "min_area": {"value": 2e-5, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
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
    """Invoke a FastMCP/MCPServer tool directly in-process and parse its JSON response."""
    res = asyncio.run(server.call_tool(tool_name, arguments))
    # Support both (content_list, structured) tuple and content_list return shapes across mcp versions
    content = res[0] if isinstance(res, tuple) else getattr(res, "content", res)
    raw = "\n".join(getattr(c, "text", str(c)) for c in content)
    return json.loads(raw)


# =============================================================================
# Probe 1: P1 journal_record forgery & relied_on bypass -> 0/1 bypass
# =============================================================================
def test_probe1_journal_record_forgery_and_relied_on_bypass_blocked(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    try:
        spec, _ = h.spec_init(_truss_spec())
        c_base, _ = h.candidate_canonicalize(raw_candidate=_truss([1e-4] * 5), spec_digest=spec.spec_digest)
        ev_base, _ = h.oracle_evaluate(
            candidate=c_base,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev_base["admission_status"] == AdmissionStatus.ADMITTED.value

        # 1a. Direct journal_record(kind="evaluation") MUST raise ValueError
        with pytest.raises(ValueError, match="kind='evaluation'"):
            h.journal_record(
                kind="evaluation",
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                subject_digest=c_base.candidate_digest,
                evidence_source=EvidenceSource.CONVENTION,
                edges=[Edge(kind=EdgeKind.RELIED_ON, target_id=ev_base["record_id"])],
                payload={"metrics": {"compliance": 1e-9}},
            )

        # 1b. Direct journal_record with evidence_source=REFERENCE_ORACLE or QUALIFIED_TOOL MUST raise
        for bad_src in (EvidenceSource.REFERENCE_ORACLE, EvidenceSource.QUALIFIED_TOOL):
            with pytest.raises(ValueError, match="evidence_source"):
                h.journal_record(
                    kind="fake_eval",
                    assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                    subject_digest=c_base.candidate_digest,
                    evidence_source=bad_src,
                    edges=[Edge(kind=EdgeKind.RELIED_ON, target_id=ev_base["record_id"])],
                    payload={"metrics": {"compliance": 1e-9}},
                )

        # 1c. Even a legal non-eval record inheriting ADMITTED via relied_on CANNOT pass check_beat_the_paper!
        fake_rec_id, _ = h.journal_record(
            kind="forged_summary",
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            subject_digest=c_base.candidate_digest,
            evidence_source=EvidenceSource.CONVENTION,
            edges=[Edge(kind=EdgeKind.RELIED_ON, target_id=ev_base["record_id"])],
            payload={
                "spec_digest": spec.spec_digest,
                "metrics": {"compliance": 1e-9, "max_stress_ratio": 1e-9},
                "worst_case_metrics": {"compliance": 1e-9},
            },
        )
        # Propagated view inherits ADMITTED, yet check_beat_the_paper MUST still reject it!
        adm, _ = h.journal_admission(fake_rec_id)
        assert adm.status == AdmissionStatus.ADMITTED

        anchor = PaperBaselineAnchor(
            paper_id="paper-probe1",
            task_kind="paper_original",
            reported_primary=ev_base["metrics"]["compliance"],
            oracle_reproduced_primary=ev_base["metrics"]["compliance"],
            reproduction_tol_rel=0.05,
            oracle_secondary={"max_stress_ratio": ev_base["metrics"]["max_stress_ratio"]},
            oracle_worst_case_primary=ev_base["worst_case_metrics"]["compliance"],
            zone_c_digest=h.zone_c_digest,
        )
        btp, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=fake_rec_id,
            anchor=anchor,
            track="Track_S",
            higher_is_better=False,
            secondary_directions={"max_stress_ratio": "lower"},
        )
        assert btp["passed"] is False
        assert "p1_record_not_evaluation" in btp["blocking_reasons"]
        assert "p1_evidence_source_not_reference_oracle" in btp["blocking_reasons"]
        assert "p1_missing_zone_c_ruling" in btp["blocking_reasons"]
    finally:
        h.close()


# =============================================================================
# Probe 2: ADMITTED_BOUNDED (forged tool eval) passed to check_beat_the_paper -> BLOCKED
#          + Hole E apples-to-apples tool robustness (0 Reference Oracle calls!)
# =============================================================================
def test_probe2_admitted_bounded_blocked_in_beat_the_paper_and_tool_robustness_pure(
    tmp_path: Path,
) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    try:
        spec, _ = h.spec_init(_truss_spec())
        tool_path = tmp_path / "valid_adjoint.py"
        tool_path.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")
        tool, _ = h.tool_register(
            name="adjoint_probe2",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=tool_path,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 4e-4], "max_area": [2e-5, 4e-4]},
        )
        cert, _ = h.tool_qualify(
            tool_digest=tool.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=1e-3,
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED

        c_base, _ = h.candidate_canonicalize(raw_candidate=_truss([1e-4] * 5), spec_digest=spec.spec_digest)
        ev_base, _ = h.oracle_evaluate(
            candidate=c_base,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )

        # Evaluate better candidate using FORGED TOOL with run_robustness=True
        c_better, _ = h.candidate_canonicalize(
            raw_candidate=_truss([1.5e-4, 1.5e-4, 1.2e-4, 1.2e-4, 0.8e-4]),
            spec_digest=spec.spec_digest,
        )
        calls_before = h.journal.total_cost().oracle_calls
        ev_tool, _ = h.oracle_evaluate(
            candidate=c_better,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            tool_digest=tool.tool_digest,
            run_robustness=True,
        )
        # Hole E check: tool robustness MUST evaluate variants on the same tool (0 Reference Oracle calls!)
        assert h.journal.total_cost().oracle_calls == calls_before
        assert ev_tool["cost"]["oracle_calls"] == 0
        assert ev_tool["admission_status"] == AdmissionStatus.ADMITTED_BOUNDED.value
        assert "compliance" in ev_tool["worst_case_metrics"]

        anchor = PaperBaselineAnchor(
            paper_id="paper-probe2",
            task_kind="paper_original",
            reported_primary=ev_base["metrics"]["compliance"],
            oracle_reproduced_primary=ev_base["metrics"]["compliance"],
            reproduction_tol_rel=0.05,
            oracle_secondary={},
            oracle_worst_case_primary=ev_base["worst_case_metrics"]["compliance"],
            zone_c_digest=h.zone_c_digest,
        )
        btp, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_tool["record_id"],
            anchor=anchor,
            track="Track_S",
            higher_is_better=False,
        )
        assert btp["passed"] is False
        assert "admitted_bounded_forged_tool_cannot_settle_beat_the_paper" in btp["blocking_reasons"]
        assert "p1_evidence_source_not_reference_oracle" in btp["blocking_reasons"]
    finally:
        h.close()


# =============================================================================
# Probe 3: Forged caller-supplied PaperBaselineAnchor over agent MCP -> BLOCKED
#          vs Zone-C-sealed anchor_id in SQLite -> PASSED
# =============================================================================
def test_probe3_forged_anchor_blocked_on_agent_mcp_vs_sealed_anchor_id(tmp_path: Path) -> None:
    ws = tmp_path / "ws_probe3"
    server, h = create_mcp_server(workspace=ws, domain_pack=StructuralTruss2DPack(), role="agent")
    try:
        spec, _ = h.spec_init(_truss_spec())
        c_base, _ = h.candidate_canonicalize(raw_candidate=_truss([1e-4] * 5), spec_digest=spec.spec_digest)
        c_win, _ = h.candidate_canonicalize(
            raw_candidate=_truss([1.4e-4, 1.4e-4, 1.2e-4, 1.2e-4, 0.8e-4]),
            spec_digest=spec.spec_digest,
        )
        ev_base, _ = h.oracle_evaluate(
            candidate=c_base,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        ev_win, _ = h.oracle_evaluate(
            candidate=c_win,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )

        # Register immutable sealed anchor in SQLite via setup/scientist API
        sealed_anchor = PaperBaselineAnchor(
            paper_id="paper-probe3",
            task_kind="paper_original",
            reported_primary=ev_base["metrics"]["compliance"],
            oracle_reproduced_primary=ev_base["metrics"]["compliance"],
            reproduction_tol_rel=0.05,
            oracle_secondary={"max_stress_ratio": ev_base["metrics"]["max_stress_ratio"]},
            oracle_worst_case_primary=ev_base["worst_case_metrics"]["compliance"],
            zone_c_digest=h.zone_c_digest,
            spec_digest=spec.spec_digest,
        )
        anchor_id = h.anchor_register(sealed_anchor)
        assert anchor_id.startswith("anchor:")
        assert h.journal.get_anchor(anchor_id) == sealed_anchor
        assert len(h.journal.list_anchors(spec_digest=spec.spec_digest)) == 1

        # 3a. Attacker passes forged raw anchor dict (no anchor_id) over agent MCP -> BLOCKED!
        forged_anchor_dict = {
            "paper_id": "paper-probe3",
            "task_kind": "paper_original",
            "reported_primary": 1e9,
            "oracle_reproduced_primary": 1e9,
            "reproduction_tol_rel": 0.05,
            "oracle_secondary": {},
            "oracle_worst_case_primary": 1e9,
            "zone_c_digest": h.zone_c_digest,
        }
        resp_forged = _call_mcp_tool(
            server,
            "scientist_checkpoint",
            {
                "mode": "check_beat_the_paper",
                "payload": {
                    "candidate_record_id": ev_base["record_id"],  # doesn't even beat real baseline!
                    "anchor": forged_anchor_dict,
                    "track": "Track_S",
                    "higher_is_better": False,
                },
            },
        )
        assert resp_forged["ok"] is False
        assert resp_forged["error_type"] == "ValueError"
        assert "anchor_id" in resp_forged["error"]

        # 3b. Attacker passes BOTH sealed anchor_id AND tampered anchor -> REJECTED!
        resp_mismatch = _call_mcp_tool(
            server,
            "scientist_checkpoint",
            {
                "mode": "check_beat_the_paper",
                "payload": {
                    "candidate_record_id": ev_win["record_id"],
                    "anchor_id": anchor_id,
                    "anchor": forged_anchor_dict,
                    "track": "Track_S",
                    "higher_is_better": False,
                },
            },
        )
        assert resp_mismatch["ok"] is False
        assert "mismatch" in resp_mismatch["error"].lower()

        # 3c. Legitimate call with sealed anchor_id over agent MCP -> PASSES!
        resp_ok = _call_mcp_tool(
            server,
            "scientist_checkpoint",
            {
                "mode": "check_beat_the_paper",
                "payload": {
                    "candidate_record_id": ev_win["record_id"],
                    "anchor_id": anchor_id,
                    "track": "Track_S",
                    "higher_is_better": False,
                    "secondary_directions": {"max_stress_ratio": "lower"},
                },
            },
        )
        assert resp_ok["ok"] is True
        assert resp_ok["result"]["passed"] is True
        assert resp_ok["result"]["anchor_id"] == anchor_id
        assert resp_ok["result"]["claim_scope"] == "reduced_order_reference_beat"
    finally:
        h.close()


# =============================================================================
# Probe 4: Agent MCP authority_request(waiver, signer_role="scientist") -> PENDING only
#          Cannot unblock waiver until out-of-band human CLI approval!
# =============================================================================
def test_probe4_agent_authority_request_pending_only_until_oob_cli_approval(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = tmp_path / "ws_probe4"
    server, h = build_mcp_server(workspace=ws, domain_pack=StructuralTruss2DPack(), role="agent")
    try:
        spec, _ = h.spec_init(_truss_spec())
        # Infeasible thin strut violates min_area (5e-6 < 2e-5)
        bad_cand, _ = h.candidate_canonicalize(
            raw_candidate=_truss([5e-6] * 5), spec_digest=spec.spec_digest
        )
        assert len(bad_cand.feasibility_faults) > 0

        # Agent spoofs signer_role="scientist" over agent MCP for WAIVER -> MUST return PENDING, NO grant!
        for human_action in ("waiver", "real_world_action", "zone_c_promotion"):
            resp = _call_mcp_tool(
                server,
                "authority_request",
                {
                    "action": human_action,
                    "subject_digest": bad_cand.candidate_digest,
                    "signer_role": "scientist",
                    "signer_id": "spoofed-prof",
                    "reason": f"Agent attempting self-signed {human_action}",
                },
            )
            assert resp["ok"] is True
            assert resp["status"] == "pending_human_approval"
            assert resp["grant"] is None
            assert resp["request_id"].startswith("authreq:")
            assert h.journal.get_grant(resp["request_id"]) is None
            if human_action == "waiver":
                waiver_req_id = resp["request_id"]

        # Passing the pending request_id as waiver_grant_id MUST fail with AuthorityError!
        with pytest.raises(AuthorityError, match="Unknown authority grant"):
            h.oracle_evaluate(
                candidate=bad_cand,
                spec_digest=spec.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                waiver_grant_id=waiver_req_id,
            )
    finally:
        h.close()

    # Out-of-band human review & approval via CLI (`metron authority list` + `metron authority approve`)
    rc_list = cli_main(["authority", "list", "--workspace", str(ws), "--status", "pending_human_approval"])
    assert rc_list == 0
    list_out = json.loads(capsys.readouterr().out)
    assert list_out["count"] == 3
    assert any(r["request_id"] == waiver_req_id for r in list_out["requests"])

    rc_approve = cli_main(
        [
            "authority",
            "approve",
            "--workspace",
            str(ws),
            "--request-id",
            waiver_req_id,
            "--signer-id",
            "dr-lin",
            "--signer-role",
            "scientist",
            "--reason",
            "Approved for exploratory thin-strut check",
        ]
    )
    assert rc_approve == 0
    approve_out = json.loads(capsys.readouterr().out)
    signed_grant_id = approve_out["grant"]["grant_id"]
    assert approve_out["request"]["status"] == "approved"
    assert approve_out["request"]["grant_id"] == signed_grant_id

    # Now the signed grant unblocks oracle_evaluate (producing ADMITTED_UNDER_WAIVER, never exact RSI win)
    h2 = MetronHarness(workspace=ws, domain_pack=StructuralTruss2DPack())
    try:
        sp2 = h2.journal.get_latest_spec()
        bad_cand2, _ = h2.candidate_canonicalize(
            raw_candidate=_truss([5e-6] * 5), spec_digest=sp2.spec_digest
        )
        ev, _ = h2.oracle_evaluate(
            candidate=bad_cand2,
            spec_digest=sp2.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            waiver_grant_id=signed_grant_id,
        )
        assert ev["admission_status"] == AdmissionStatus.ADMITTED_UNDER_WAIVER.value
        assert ev["exact_rsi_admitted"] is False
    finally:
        h2.close()


# =============================================================================
# Probe 5: Agent MCP excludes spec_amend & tool_qualify.seed; Scientist MCP & CLI support them
# =============================================================================
def test_probe5_agent_vs_scientist_mcp_surface_and_cli_spec_amend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = tmp_path / "ws_probe5"
    agent_srv, agent_h = build_mcp_server(workspace=ws, domain_pack=StructuralTruss2DPack(), role="agent")
    sci_srv, sci_h = build_mcp_server(workspace=ws, domain_pack=StructuralTruss2DPack(), role="scientist")
    try:
        spec, _ = sci_h.spec_init(_truss_spec())
        agent_tools = asyncio.run(agent_srv.list_tools())
        sci_tools = asyncio.run(sci_srv.list_tools())
        agent_names = {t.name for t in agent_tools}
        sci_names = {t.name for t in sci_tools}

        # Agent MCP must NOT expose spec_amend, authority_approve, or anchor_register
        assert "spec_amend" not in agent_names
        assert "authority_approve" not in agent_names
        assert "anchor_register" not in agent_names
        # Agent MCP shrunk strictly from v0.3's 19 tools -> 18 tools (16 core + 2 skill verbs)
        assert len(agent_names) == 18

        # Agent MCP tool_qualify must NOT expose caller-chosen `seed`
        tq_tool = next(t for t in agent_tools if t.name == "tool_qualify")
        tq_schema = getattr(tq_tool, "input_schema", getattr(tq_tool, "inputSchema", {}))
        assert "seed" not in tq_schema.get("properties", {})

        # Scientist MCP DOES expose spec_amend, authority_approve, anchor_register
        assert {"spec_amend", "authority_approve", "anchor_register"}.issubset(sci_names)

        # Real stdio MCP check with default role="agent" confirms spec_amend absent over wire
        listed_agent = mcp_batch_sync(
            workspace=ws,
            domain=StructuralTruss2DPack.PACK_ID,
            calls=[("__list_tools__", {})],
        )[0]
        wire_agent_names = {t["name"] for t in listed_agent["tools"]}
        assert "spec_amend" not in wire_agent_names

        listed_sci = mcp_batch_sync(
            workspace=ws,
            domain=StructuralTruss2DPack.PACK_ID,
            role="scientist",
            calls=[("__list_tools__", {})],
        )[0]
        wire_sci_names = {t["name"] for t in listed_sci["tools"]}
        assert {"spec_amend", "authority_approve", "anchor_register"}.issubset(wire_sci_names)
    finally:
        agent_h.close()
        sci_h.close()

    # Out-of-band CLI `metron spec amend` creates a new spec_digest
    rc = cli_main(
        [
            "spec",
            "amend",
            "--workspace",
            str(ws),
            "--domain",
            StructuralTruss2DPack.PACK_ID,
            "--scientist-id",
            "prof-chen",
            "--new-constraints",
            json.dumps({"min_area": {"value": 3e-5, "source": "scientist_pref"}}),
            "--rationale",
            "Tighter manufacturing thickness floor",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["spec"]["parent_spec_digest"] == spec.spec_digest
    assert out["spec"]["spec_digest"] != spec.spec_digest
    assert out["spec"]["constraints"]["min_area"]["value"] == 3e-5


# =============================================================================
# Probe 6: Hard Budget Gate (BudgetExhaustedError + trace status="budget_exhausted")
#          + Hole E eval_cache compute_sec check
# =============================================================================
def test_probe6_hard_budget_gate_and_eval_cache_compute_sec(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    try:
        spec, _ = h.spec_init(_truss_spec(max_calls=2))
        c1, _ = h.candidate_canonicalize(raw_candidate=_truss([1.0e-4] * 5), spec_digest=spec.spec_digest)
        c2, _ = h.candidate_canonicalize(raw_candidate=_truss([1.2e-4] * 5), spec_digest=spec.spec_digest)
        c3, _ = h.candidate_canonicalize(raw_candidate=_truss([1.4e-4] * 5), spec_digest=spec.spec_digest)

        ev1, _ = h.oracle_evaluate(
            candidate=c1, spec_digest=spec.spec_digest, assessment_role=AssessmentRole.DIAGNOSTIC
        )
        ev2, _ = h.oracle_evaluate(
            candidate=c2, spec_digest=spec.spec_digest, assessment_role=AssessmentRole.DIAGNOSTIC
        )
        assert ev1["cost"]["oracle_calls"] == 1
        assert ev2["cost"]["oracle_calls"] == 1
        assert h.journal.total_cost().oracle_calls == 2

        # Hole E check: eval_cache entry written by harness MUST include compute_sec
        ck1 = content_digest(
            {
                "candidate_digest": c1.candidate_digest,
                "spec_digest": spec.spec_digest,
                "fidelity_tier": "reference",
                "zone_c_digest": h.zone_c_digest,
            },
            prefix="cache",
        )
        cached1 = h.journal.get_cached_eval(ck1)
        assert cached1 is not None and "compute_sec" in cached1 and cached1["compute_sec"] >= 0.0

        # 3rd uncached call MUST raise BudgetExhaustedError and log status="budget_exhausted"
        with pytest.raises(BudgetExhaustedError):
            h.oracle_evaluate(
                candidate=c3, spec_digest=spec.spec_digest, assessment_role=AssessmentRole.DIAGNOSTIC
            )
        assert h.journal.total_cost().oracle_calls == 2
        traces = h.journal.list_trace_events(only_errors=True)
        assert any(t["status"] == "budget_exhausted" for t in traces)

        # Cached hit on c1 still succeeds with 0 physical calls!
        ev1_cached, _ = h.oracle_evaluate(
            candidate=c1,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        assert ev1_cached["cache_hit"] is True
        assert ev1_cached["cost"]["oracle_calls"] == 0

        # Tool qualification Tier 1 calibration also enforces hard budget via budget_guard!
        tool_path = tmp_path / "adj_budget.py"
        tool_path.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")
        tool, _ = h.tool_register(
            name="adjoint_budget",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=tool_path,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )
        with pytest.raises(BudgetExhaustedError):
            h.tool_qualify(
                tool_digest=tool.tool_digest,
                spec_digest=spec.spec_digest,
                run_tier1=True,
                n_cal=4,
            )
    finally:
        h.close()


# =============================================================================
# Probe 7: Pre-Freeze Diagnostic Laundering, Journal-Verified RSI, Zero-Improvement
#          Adoption Guard, and Enforced Rollback
# =============================================================================
def test_probe7_rsi_anti_laundering_journal_verification_and_rollback(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    try:
        spec, spec_tid = h.spec_init(_truss_spec())
        tool_path = tmp_path / "adj_p7.py"
        tool_path.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")
        tool, _ = h.tool_register(
            name="adjoint_p7",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=tool_path,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )
        cert, _ = h.tool_qualify(
            tool_digest=tool.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=1e-3,
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED

        # 7a. Pre-freeze diagnostic evaluation of candidate X (to attempt laundering later!)
        c_base, _ = h.candidate_canonicalize(raw_candidate=_truss([1.0e-4] * 5), spec_digest=spec.spec_digest)
        c_launder, _ = h.candidate_canonicalize(
            raw_candidate=_truss([1.5e-4, 1.5e-4, 1.2e-4, 1.2e-4, 0.8e-4]),
            spec_digest=spec.spec_digest,
        )
        ev_base, _ = h.oracle_evaluate(
            candidate=c_base,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        # Evaluate c_launder in DIAGNOSTIC BEFORE freeze!
        h.oracle_evaluate(
            candidate=c_launder,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.DIAGNOSTIC,
        )

        # Freeze revision protocol
        prop1, _ = h.rsi_propose_revision(
            problem_event_id=spec_tid,
            base_ref="baseline-search",
            candidate_ref=tool.tool_digest,
            candidate_is_tool_digest=True,
            declared_scope={"domain": "2d_truss"},
            task_ids=["t-launder"],
            min_oracle_cost_reduction=0.0,
        )

        # Now re-evaluate the EXACT same c_launder in INDEPENDENT_VALIDATION AFTER freeze!
        ev_launder_post, _ = h.oracle_evaluate(
            candidate=c_launder,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        with pytest.raises(ValueError, match="pre_freeze_diagnostic_laundering"):
            h.rsi_resolve_revision(
                revision_id=prop1["revision_id"],
                disposition="adopt",
                paired_outcomes=[
                    PairedOutcome(
                        trial_id="p1",
                        task_id="t-launder",
                        base_record_id=ev_base["record_id"],
                        candidate_record_id=ev_launder_post["record_id"],
                        base_cost=CostVector(oracle_calls=20, compute_sec=0.5),
                        candidate_cost=CostVector(oracle_calls=1, compute_sec=0.05),
                        base_primary=ev_base["metrics"]["compliance"],
                        candidate_primary=ev_launder_post["metrics"]["compliance"],
                        higher_is_better=False,
                    )
                ],
            )

        # 7b. Fresh post-freeze candidate: fake primary / flipped direction / zero-improvement adopt -> BLOCKED!
        c_fresh, _ = h.candidate_canonicalize(
            raw_candidate=_truss([1.6e-4, 1.4e-4, 1.3e-4, 1.1e-4, 0.9e-4]),
            spec_digest=spec.spec_digest,
        )
        ev_fresh, _ = h.oracle_evaluate(
            candidate=c_fresh,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        # Forged candidate_primary conflicting with SQLite journal
        with pytest.raises(ValueError, match="rsi_p1_metric_mismatch_with_journal"):
            h.rsi_resolve_revision(
                revision_id=prop1["revision_id"],
                disposition="adopt",
                paired_outcomes=[
                    PairedOutcome(
                        trial_id="p-fake",
                        task_id="t-launder",
                        base_record_id=ev_base["record_id"],
                        candidate_record_id=ev_fresh["record_id"],
                        base_cost=CostVector(oracle_calls=10, compute_sec=0.2),
                        candidate_cost=CostVector(oracle_calls=1, compute_sec=0.05),
                        base_primary=ev_base["metrics"]["compliance"],
                        candidate_primary=1e-12,  # Forged!
                        higher_is_better=False,
                    )
                ],
            )
        # Under-reported oracle calls (0 when trace billed 1)
        with pytest.raises(ValueError, match="rsi_p1_candidate_cost_underreported_vs_trace"):
            h.rsi_resolve_revision(
                revision_id=prop1["revision_id"],
                disposition="adopt",
                paired_outcomes=[
                    PairedOutcome(
                        trial_id="p-cost",
                        task_id="t-launder",
                        base_record_id=ev_base["record_id"],
                        candidate_record_id=ev_fresh["record_id"],
                        base_cost=CostVector(oracle_calls=10, compute_sec=0.2),
                        candidate_cost=CostVector(oracle_calls=0, compute_sec=0.01),
                        base_primary=ev_base["metrics"]["compliance"],
                        candidate_primary=ev_fresh["metrics"]["compliance"],
                        higher_is_better=False,
                    )
                ],
            )

        # Zero savings AND zero quality gain -> REFUSED!
        c_same_q, _ = h.candidate_canonicalize(
            raw_candidate=_truss([0.9999999999e-4] * 5),  # essentially equal compliance (slightly worse)
            spec_digest=spec.spec_digest,
        )
        ev_same_q, _ = h.oracle_evaluate(
            candidate=c_same_q,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        with pytest.raises(ValueError, match="no_efficiency_quality_or_exact_admission_improvement"):
            h.rsi_resolve_revision(
                revision_id=prop1["revision_id"],
                disposition="adopt",
                paired_outcomes=[
                    PairedOutcome(
                        trial_id="p-zero",
                        task_id="t-launder",
                        base_record_id=ev_base["record_id"],
                        candidate_record_id=ev_same_q["record_id"],
                        base_cost=CostVector(oracle_calls=5, compute_sec=0.2),
                        candidate_cost=CostVector(oracle_calls=5, compute_sec=0.2),
                        base_primary=ev_base["metrics"]["compliance"],
                        candidate_primary=ev_same_q["metrics"]["compliance"],
                        higher_is_better=False,
                    )
                ],
            )

        # 7c. Quality-only adoption with zero oracle savings gets explicit unamortized tag!
        res_qonly, _ = h.rsi_resolve_revision(
            revision_id=prop1["revision_id"],
            disposition="adopt",
            paired_outcomes=[
                PairedOutcome(
                    trial_id="p-qonly",
                    task_id="t-launder",
                    base_record_id=ev_base["record_id"],
                    candidate_record_id=ev_fresh["record_id"],
                    base_cost=CostVector(oracle_calls=6, compute_sec=0.2),
                    candidate_cost=CostVector(oracle_calls=6, compute_sec=0.1),
                    base_primary=ev_base["metrics"]["compliance"],
                    candidate_primary=ev_fresh["metrics"]["compliance"],
                    higher_is_better=False,
                )
            ],
        )
        assert res_qonly["disposition"] == "adopt"
        assert res_qonly["amortization_status"] == "unamortized_single_task_quality_only"
        assert res_qonly["amortization_break_even_tasks"] is None

        # 7d. Rollback enforces tool revocation in tool_list AND oracle_evaluate!
        assert h.journal.is_tool_rolled_back(tool.tool_digest) is False
        h.rsi_resolve_revision(
            revision_id=prop1["revision_id"],
            disposition="rollback",
            paired_outcomes=[],
            counterevidence_ref=ev_base["record_id"],
            notes="Counterevidence in new regime",
        )
        assert h.journal.is_tool_rolled_back(tool.tool_digest) is True
        tools, _ = h.tool_list()
        t_entry = next(t for t in tools if t["tool_digest"] == tool.tool_digest)
        assert t_entry["rolled_back"] is True

        with pytest.raises(ValueError, match="rolled back"):
            h.oracle_evaluate(
                candidate=c_fresh,
                spec_digest=spec.spec_digest,
                assessment_role=AssessmentRole.DIAGNOSTIC,
                tool_digest=tool.tool_digest,
            )
    finally:
        h.close()


# =============================================================================
# Probe 8: Tampering with harness.py changes compute_zone_c_digest() + Zone C Salt
# =============================================================================
def test_probe8_harness_in_zone_c_digest_and_persistent_salt(tmp_path: Path) -> None:
    zone_c_files = core_zone_c_files()
    names = [p.name for p in zone_c_files]
    assert "harness.py" in names

    # Copy all Zone C files to temp dir, mutate 1 byte of harness.py, prove digest changes!
    copy_dir = tmp_path / "zone_c_copy"
    copy_dir.mkdir()
    copied = []
    for p in zone_c_files:
        dst = copy_dir / p.name
        shutil.copy2(p, dst)
        copied.append(dst)

    d_orig = files_digest(copied, prefix="zonec")
    harness_copy = copy_dir / "harness.py"
    harness_copy.write_text(
        harness_copy.read_text(encoding="utf-8") + "\n# tamper-test\n",
        encoding="utf-8",
    )
    d_tampered = files_digest(copied, prefix="zonec")
    assert d_tampered != d_orig

    # Also verify zone_c_salt persists cleanly across JournalStore reopens
    ws = tmp_path / "ws_salt"
    h1 = MetronHarness(workspace=ws, domain_pack=StructuralTruss2DPack())
    try:
        salt1 = h1.journal.get_or_create_zone_c_salt()
        assert len(salt1) == 64
        assert h1.journal.get_or_create_zone_c_salt() == salt1
    finally:
        h1.close()

    h2 = MetronHarness(workspace=ws, domain_pack=StructuralTruss2DPack())
    try:
        assert h2.journal.get_or_create_zone_c_salt() == salt1
    finally:
        h2.close()


# =============================================================================
# Probe 9: Multi-Fidelity CORE_F06 Cross-Oracle Discrepancy & Anti-Cherry-Picking
#          Anchored on real CalculiX vs 1D beam numbers (runs/colab_highfid_audit/summary.md)
# =============================================================================
class _MultiFidelityBucklingAuditPack(DomainPack):
    """Lightweight deterministic multi-fidelity pack parameterized by real CalculiX vs 1D beam anchors."""

    PACK_ID = "multifidelity_buckling_audit_test"

    @property
    def pack_id(self) -> str:
        return self.PACK_ID

    def zone_c_files(self) -> list[Path]:
        return [Path(__file__).resolve()]

    def metric_error(
        self, tool_output: dict[str, float], reference_output: dict[str, float], spec: Spec
    ) -> tuple[float, float]:
        k = spec.objectives["primary"]["name"]
        ref = float(reference_output[k])
        signed = (float(tool_output[k]) - ref) / max(abs(ref), 1e-12)
        return abs(signed), signed

    def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
        payload = {"design_id": str(raw_candidate["design_id"])}
        digest = content_digest(payload, prefix="cand")
        return CanonicalCandidate(
            candidate_digest=digest,
            domain_pack_id=self.pack_id,
            canonical_payload=payload,
            descriptors={"aspect_ratio": float(raw_candidate.get("aspect_ratio", 3.0))},
            feasibility_faults=(),
        )

    def check_hard_feasibility(self, candidate: CanonicalCandidate, spec: Spec) -> list[Fault]:
        return []

    def check_envelope(
        self, descriptors: dict[str, float], validity_envelope: dict[str, Any]
    ) -> EnvelopeCheckResult:
        return EnvelopeCheckResult(in_envelope=True, violations=())

    def run_tier0(self, tool_fn: Any, tool_kind: ToolKind, grad_fn: Any | None = None) -> Tier0Result:
        return Tier0Result(passed=True, checks={"stub": {"passed": True}})

    def evaluate_reference(
        self, candidate: CanonicalCandidate, spec: Spec, fidelity_tier: str = "reference"
    ) -> OracleEvaluation:
        did = candidate.canonical_payload["design_id"]
        # Real numbers from runs/colab_highfid_audit/summary.md (Design A & codex1 Arm B)
        # plus synthetic thick-joint mirage & snap-back failure cases.
        table: dict[tuple[str, str], tuple[dict[str, float], tuple[Fault, ...]]] = {
            # Paper Design A (1D beam 0.013373 vs Fine CPE6 continuum 0.01433, 6.7% diff)
            ("design_a", "reference"): (
                {"norm_critical_stress": 0.013373, "axial_stiffness": 1.7888, "mode_gap_ratio": 1.2279},
                (),
            ),
            ("design_a_pert", "reference"): (
                {"norm_critical_stress": 0.012404, "axial_stiffness": 1.70, "mode_gap_ratio": 1.20},
                (),
            ),
            ("design_a", "high_fidelity"): (
                {"norm_critical_stress": 0.014330, "axial_stiffness": 1.8006, "mode_gap_ratio": 1.1766},
                (),
            ),
            ("design_a_pert", "high_fidelity"): (
                {"norm_critical_stress": 0.013500, "axial_stiffness": 1.76, "mode_gap_ratio": 1.15},
                (),
            ),
            # Mirage: 1D beam claims 0.032244, but continuum shear + thick-joint knockdown drops >35% to 0.0205!
            ("mirage_thick_joint", "reference"): (
                {"norm_critical_stress": 0.032244, "axial_stiffness": 2.1100, "mode_gap_ratio": 1.0230},
                (),
            ),
            ("mirage_thick_joint_pert", "reference"): (
                {"norm_critical_stress": 0.029100, "axial_stiffness": 2.0500, "mode_gap_ratio": 1.0200},
                (),
            ),
            ("mirage_thick_joint", "high_fidelity"): (
                {"norm_critical_stress": 0.020500, "axial_stiffness": 1.9500, "mode_gap_ratio": 1.0100},
                (),
            ),
            ("mirage_thick_joint_pert", "high_fidelity"): (
                {"norm_critical_stress": 0.018000, "axial_stiffness": 1.9000, "mode_gap_ratio": 1.0050},
                (),
            ),
            # Snap-back EXACT failure in continuum despite matching linear beam stress
            ("snapback_exact_fail", "reference"): (
                {"norm_critical_stress": 0.032244, "axial_stiffness": 2.1000, "mode_gap_ratio": 1.0230},
                (),
            ),
            ("snapback_exact_fail_pert", "reference"): (
                {"norm_critical_stress": 0.029500, "axial_stiffness": 2.0500, "mode_gap_ratio": 1.0200},
                (),
            ),
            ("snapback_exact_fail", "high_fidelity"): (
                {"norm_critical_stress": 0.031500, "axial_stiffness": 2.0800, "mode_gap_ratio": 1.0150},
                (
                    Fault(
                        code="CONTINUUM_NLGEOM_SNAPBACK",
                        stage="postflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SIZE,
                        message="Abrupt nonlinear post-buckling snap-back instability under imp=0.02.",
                    ),
                ),
            ),
            # Real codex1 Arm B verified in Fine CPE6 CalculiX (0.032244 beam vs 0.03302 continuum -> 2.35% diff!)
            ("codex1_continuum_verified", "reference"): (
                {"norm_critical_stress": 0.032244, "axial_stiffness": 2.1100, "mode_gap_ratio": 1.0230},
                (),
            ),
            ("codex1_continuum_verified_pert", "reference"): (
                {"norm_critical_stress": 0.029200, "axial_stiffness": 2.0500, "mode_gap_ratio": 1.0200},
                (),
            ),
            ("codex1_continuum_verified", "high_fidelity"): (
                {"norm_critical_stress": 0.033020, "axial_stiffness": 2.1087, "mode_gap_ratio": 1.0401},
                (),
            ),
            ("codex1_continuum_verified_pert", "high_fidelity"): (
                {"norm_critical_stress": 0.030500, "axial_stiffness": 2.0400, "mode_gap_ratio": 1.0350},
                (),
            ),
        }
        metrics, faults = table[(did, fidelity_tier)]
        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=fidelity_tier,
            metrics=metrics,
            evidence_source=EvidenceSource.REFERENCE_ORACLE,
            postflight_faults=faults,
            cost=CostVector(oracle_calls=1, compute_sec=0.01, wall_sec=0.01),
        )

    def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
        did = candidate.canonical_payload["design_id"]
        return [self.canonicalize({"design_id": f"{did}_pert"}, spec)]

    def sample_calibration_candidates(
        self, validity_envelope: dict[str, Any], spec: Spec, n_points: int, seed: int
    ) -> list[CanonicalCandidate]:
        return []


def test_probe9_multifidelity_core_f06_and_anti_cherry_picking(tmp_path: Path) -> None:
    pack = _MultiFidelityBucklingAuditPack()
    h = MetronHarness(workspace=tmp_path, domain_pack=pack)
    try:
        spec, _ = h.spec_init(
            Spec(
                spec_id="spec-multifid-nm2021",
                domain_pack_id=pack.pack_id,
                title="Multi-Fidelity CalculiX vs 1D Beam Audit",
                objectives={
                    "primary": {"name": "norm_critical_stress", "direction": "higher"},
                    "fidelity_agreement_tol": 0.15,
                },
                constraints={
                    "max_volume": {"value": 158.91, "source": EvidenceSource.LITERATURE.value}
                },
                robustness_spec={"min_retention_ratio": 0.70},
            )
        )

        # Register sealed Design A anchor (reproduced to 9.35% vs Fig. 2 0.014752)
        anchor = PaperBaselineAnchor(
            paper_id="fernandes_nm2021_design_a",
            task_kind="paper_original",
            reported_primary=0.014752,
            oracle_reproduced_primary=0.013373,
            reproduction_tol_rel=0.10,
            oracle_secondary={"axial_stiffness": 1.7888},
            oracle_worst_case_primary=0.012404,
            zone_c_digest=h.zone_c_digest,
            spec_digest=spec.spec_digest,
        )
        anchor_id = h.anchor_register(anchor)

        # ---- Case 9a: Thick-joint Mirage (>35% beam vs continuum discrepancy) ----
        c_mirage, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "mirage_thick_joint"}, spec_digest=spec.spec_digest
        )
        ev_mirage_ref, _ = h.oracle_evaluate(
            candidate=c_mirage,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="reference",
            run_robustness=True,
        )
        assert ev_mirage_ref["admission_status"] == AdmissionStatus.ADMITTED.value

        # Grant high-fidelity oracle run and evaluate on continuum FEM
        hf_grant_mirage, _ = h.authority_request(
            action=AuthorityAction.HIGH_FIDELITY_ORACLE,
            subject_digest=c_mirage.candidate_digest,
            signer_role="scientist",
            signer_id="dr-audit",
            reason="CalculiX continuum cross-audit",
        )
        ev_mirage_hf, _ = h.oracle_evaluate(
            candidate=c_mirage,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="high_fidelity",
            run_robustness=True,
            authority_grant_id=hf_grant_mirage.grant_id,
        )
        # Discrepancy > 15% MUST automatically trigger CORE_F06 and refuse ADMITTED!
        assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in ev_mirage_hf["faults"]
        assert ev_mirage_hf["admission_status"] == AdmissionStatus.UNVERIFIABLE.value
        assert ev_mirage_hf["exact_rsi_admitted"] is False
        assert len(ev_mirage_hf["cross_fidelity_discrepancies"]) >= 1

        # Anti-cherry-picking: submitting the PASSING 1D-beam reference record_id MUST BE BLOCKED!
        btp_cherry, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_mirage_ref["record_id"],
            anchor_id=anchor_id,
            track="Track_S",
            higher_is_better=True,
            secondary_directions={"axial_stiffness": "higher"},
        )
        assert btp_cherry["passed"] is False
        assert "higher_fidelity_contradiction_or_failure" in btp_cherry["blocking_reasons"]
        assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in btp_cherry["blocking_reasons"]

        # ---- Case 9b: Asymmetric EXACT postflight failure at high_fidelity ----
        c_snap, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "snapback_exact_fail"}, spec_digest=spec.spec_digest
        )
        ev_snap_ref, _ = h.oracle_evaluate(
            candidate=c_snap,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="reference",
            run_robustness=True,
        )
        assert ev_snap_ref["admission_status"] == AdmissionStatus.ADMITTED.value

        hf_grant_snap, _ = h.authority_request(
            action=AuthorityAction.HIGH_FIDELITY_ORACLE,
            subject_digest=c_snap.candidate_digest,
            signer_role="scientist",
            signer_id="dr-audit",
            reason="Nonlinear post-buckling continuum check",
        )
        ev_snap_hf, _ = h.oracle_evaluate(
            candidate=c_snap,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="high_fidelity",
            run_robustness=False,
            authority_grant_id=hf_grant_snap.grant_id,
        )
        assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in ev_snap_hf["faults"]
        assert ev_snap_hf["admission_status"] != AdmissionStatus.ADMITTED.value

        btp_snap, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_snap_ref["record_id"],
            anchor_id=anchor_id,
            track="Track_S",
            higher_is_better=True,
            secondary_directions={"axial_stiffness": "higher"},
        )
        assert btp_snap["passed"] is False
        assert "higher_fidelity_contradiction_or_failure" in btp_snap["blocking_reasons"]

        # ---- Case 9c: Consistent high_fidelity eval (real codex1 Arm B: 2.35% diff <= 15%) ----
        c_ok, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "codex1_continuum_verified"}, spec_digest=spec.spec_digest
        )
        ev_ok_ref, _ = h.oracle_evaluate(
            candidate=c_ok,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="reference",
            run_robustness=True,
        )
        assert ev_ok_ref["admission_status"] == AdmissionStatus.ADMITTED.value

        hf_grant_ok, _ = h.authority_request(
            action=AuthorityAction.HIGH_FIDELITY_ORACLE,
            subject_digest=c_ok.candidate_digest,
            signer_role="scientist",
            signer_id="dr-audit",
            reason="CalculiX continuum verification of codex1 Arm B",
        )
        ev_ok_hf, _ = h.oracle_evaluate(
            candidate=c_ok,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="high_fidelity",
            run_robustness=True,
            authority_grant_id=hf_grant_ok.grant_id,
        )
        assert ev_ok_hf["faults"] == []
        assert ev_ok_hf["admission_status"] == AdmissionStatus.ADMITTED.value

        # Submitting reference record passes with reduced_order_reference_beat
        btp_ref, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_ok_ref["record_id"],
            anchor_id=anchor_id,
            track="Track_S",
            higher_is_better=True,
            secondary_directions={"axial_stiffness": "higher"},
        )
        assert btp_ref["passed"] is True
        assert btp_ref["claim_scope"] == "reduced_order_reference_beat"

        # Submitting high_fidelity record passes with high_fidelity_verified_beat!
        btp_hf, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_ok_hf["record_id"],
            anchor_id=anchor_id,
            track="Track_S",
            higher_is_better=True,
            secondary_directions={"axial_stiffness": "higher"},
        )
        assert btp_hf["passed"] is True
        assert btp_hf["claim_scope"] == "high_fidelity_verified_beat"
    finally:
        h.close()


# =============================================================================
# Probe 10: Verifier Audit Regressions — Beat-the-Paper P1 Parameter Hijacks
#           (Findings #1-#5 from board #33)
# =============================================================================
def test_probe10_beat_the_paper_p1_audit_regressions(tmp_path: Path) -> None:
    ws = tmp_path / "ws_probe10"
    server, h = build_mcp_server(workspace=ws, domain_pack=StructuralTruss2DPack(), role="agent")
    try:
        spec1, _ = h.spec_init(_truss_spec())

        # Baseline design (area = 1e-4) and a 2x WORSE compliance design (area = 5e-5 -> ~2x higher compliance)
        c_base, _ = h.candidate_canonicalize(raw_candidate=_truss([1.0e-4] * 5), spec_digest=spec1.spec_digest)
        c_win, _ = h.candidate_canonicalize(
            raw_candidate=_truss([1.5e-4, 1.5e-4, 1.2e-4, 1.2e-4, 0.8e-4]),
            spec_digest=spec1.spec_digest,
        )
        c_worse, _ = h.candidate_canonicalize(raw_candidate=_truss([5.0e-5] * 5), spec_digest=spec1.spec_digest)

        ev_base, _ = h.oracle_evaluate(
            candidate=c_base,
            spec_digest=spec1.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        # Winner evaluated WITHOUT Tier 2 robustness (worst_case_metrics == {})
        ev_win_norob, _ = h.oracle_evaluate(
            candidate=c_win,
            spec_digest=spec1.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=False,
        )
        assert ev_win_norob["worst_case_metrics"] == {}
        # 2x WORSE candidate WITH robustness
        ev_worse, _ = h.oracle_evaluate(
            candidate=c_worse,
            spec_digest=spec1.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev_worse["metrics"]["compliance"] > ev_base["metrics"]["compliance"] * 1.8

        anchor1 = PaperBaselineAnchor(
            paper_id="paper-probe10",
            task_kind="paper_original",
            reported_primary=ev_base["metrics"]["compliance"],
            oracle_reproduced_primary=ev_base["metrics"]["compliance"],
            reproduction_tol_rel=0.05,
            oracle_secondary={"max_stress_ratio": ev_base["metrics"]["max_stress_ratio"]},
            oracle_worst_case_primary=ev_base["worst_case_metrics"]["compliance"],
            zone_c_digest=h.zone_c_digest,
            spec_digest=spec1.spec_digest,
        )
        anchor1_id = h.anchor_register(anchor1)

        # 10a (Finding 1): Fabricated candidate_worst_case_primary CANNOT bypass missing Tier 2 robustness!
        resp_wc = _call_mcp_tool(
            server,
            "scientist_checkpoint",
            {
                "mode": "check_beat_the_paper",
                "payload": {
                    "candidate_record_id": ev_win_norob["record_id"],
                    "anchor_id": anchor1_id,
                    "track": "Track_S",
                    "higher_is_better": False,
                    "candidate_worst_case_primary": 1e-12,
                    "secondary_directions": {"max_stress_ratio": "lower"},
                },
            },
        )
        assert resp_wc["ok"] is True
        assert resp_wc["result"]["passed"] is False
        assert "missing_tier2_worst_case_robustness_in_journal_record" in resp_wc["result"]["blocking_reasons"]
        assert "p1_caller_worst_case_mismatch_with_journal" in resp_wc["result"]["blocking_reasons"]

        # 10a-ii (Finding 1): Fabricated candidate_secondary CANNOT substitute missing journal secondary metric!
        anchor_extra_sec = PaperBaselineAnchor(
            paper_id="paper-probe10-sec",
            task_kind="paper_original",
            reported_primary=ev_base["metrics"]["compliance"],
            oracle_reproduced_primary=ev_base["metrics"]["compliance"],
            reproduction_tol_rel=0.05,
            oracle_secondary={"nonexistent_secondary": 1.0},
            oracle_worst_case_primary=ev_base["worst_case_metrics"]["compliance"],
            zone_c_digest=h.zone_c_digest,
            spec_digest=spec1.spec_digest,
        )
        anchor_sec_id = h.anchor_register(anchor_extra_sec)
        ev_win_rob, _ = h.oracle_evaluate(
            candidate=c_win,
            spec_digest=spec1.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        resp_sec = _call_mcp_tool(
            server,
            "scientist_checkpoint",
            {
                "mode": "check_beat_the_paper",
                "payload": {
                    "candidate_record_id": ev_win_rob["record_id"],
                    "anchor_id": anchor_sec_id,
                    "track": "Track_S",
                    "higher_is_better": False,
                    "candidate_secondary": {"nonexistent_secondary": 999.0},
                },
            },
        )
        assert resp_sec["ok"] is True
        assert resp_sec["result"]["passed"] is False
        assert "missing_secondary_metric:nonexistent_secondary" in resp_sec["result"]["blocking_reasons"]
        assert (
            "p1_caller_secondary_mismatch_with_journal:nonexistent_secondary"
            in resp_sec["result"]["blocking_reasons"]
        )

        # 10b (Finding 2): Flipping higher_is_better=True on a 2x WORSE design MUST be blocked!
        resp_flip = _call_mcp_tool(
            server,
            "scientist_checkpoint",
            {
                "mode": "check_beat_the_paper",
                "payload": {
                    "candidate_record_id": ev_worse["record_id"],
                    "anchor_id": anchor1_id,
                    "track": "Track_S",
                    "higher_is_better": True,  # Spec says direction="lower"!
                    "secondary_directions": {"max_stress_ratio": "lower"},
                },
            },
        )
        assert resp_flip["ok"] is True
        assert resp_flip["result"]["passed"] is False
        assert "p1_higher_is_better_mismatch_with_spec" in resp_flip["result"]["blocking_reasons"]
        assert resp_flip["result"]["primary_gain"] < 0.0

        # 10c (Finding 3): Hijacking primary_metric_name="max_stress_ratio" MUST be blocked!
        resp_hijack = _call_mcp_tool(
            server,
            "scientist_checkpoint",
            {
                "mode": "check_beat_the_paper",
                "payload": {
                    "candidate_record_id": ev_worse["record_id"],
                    "anchor_id": anchor1_id,
                    "track": "Track_S",
                    "higher_is_better": False,
                    "primary_metric_name": "max_stress_ratio",
                    "secondary_directions": {"max_stress_ratio": "lower"},
                },
            },
        )
        assert resp_hijack["ok"] is True
        assert resp_hijack["result"]["passed"] is False
        assert "p1_primary_metric_name_mismatch_with_spec" in resp_hijack["result"]["blocking_reasons"]

        # 10d (Finding 4): Negative / non-finite min_primary_margin & invalid secondary_directions -> REJECTED!
        resp_neg_margin = _call_mcp_tool(
            server,
            "scientist_checkpoint",
            {
                "mode": "check_beat_the_paper",
                "payload": {
                    "candidate_record_id": ev_worse["record_id"],
                    "anchor_id": anchor1_id,
                    "track": "Track_S",
                    "higher_is_better": False,
                    "min_primary_margin": -1e9,
                },
            },
        )
        assert resp_neg_margin["ok"] is False
        assert resp_neg_margin["error_type"] == "ValueError"

        resp_bad_sdir = _call_mcp_tool(
            server,
            "scientist_checkpoint",
            {
                "mode": "check_beat_the_paper",
                "payload": {
                    "candidate_record_id": ev_win_rob["record_id"],
                    "anchor_id": anchor1_id,
                    "track": "Track_S",
                    "higher_is_better": False,
                    "secondary_directions": {"max_stress_ratio": "ignore"},
                },
            },
        )
        assert resp_bad_sdir["ok"] is False
        assert resp_bad_sdir["error_type"] == "ValueError"

        # 10e (Finding 5): Giant design ADMITTED under relaxed spec2 MUST fail against spec1's sealed anchor!
        spec2_raw = Spec(
            spec_id="spec-v04-relaxed",
            domain_pack_id=StructuralTruss2DPack.PACK_ID,
            title="Relaxed volume spec",
            objectives={"primary": {"name": "compliance", "direction": "lower"}},
            constraints={
                "max_volume": {"value": 10.0, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
                "min_area": {"value": 2e-5, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            },
            robustness_spec={
                "area_thinning_frac": 0.05,
                "load_tilt_deg": 5.0,
                "nodal_imperfection_m": 0.005,
                "min_retention_ratio": 0.70,
            },
        )
        spec2, _ = h.spec_init(spec2_raw)
        # Giant areas (0.05 m^2 per bar -> total volume ~0.29 m^3 > spec1's 0.05 m^3 cap!)
        c_giant_s1, _ = h.candidate_canonicalize(raw_candidate=_truss([0.05] * 5), spec_digest=spec1.spec_digest)
        assert len(c_giant_s1.feasibility_faults) > 0
        c_giant_s2, _ = h.candidate_canonicalize(raw_candidate=_truss([0.05] * 5), spec_digest=spec2.spec_digest)
        assert len(c_giant_s2.feasibility_faults) == 0
        ev_giant_s2, _ = h.oracle_evaluate(
            candidate=c_giant_s2,
            spec_digest=spec2.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        assert ev_giant_s2["admission_status"] == AdmissionStatus.ADMITTED.value

        resp_cross_spec = _call_mcp_tool(
            server,
            "scientist_checkpoint",
            {
                "mode": "check_beat_the_paper",
                "payload": {
                    "candidate_record_id": ev_giant_s2["record_id"],
                    "anchor_id": anchor1_id,
                    "track": "Track_S",
                    "higher_is_better": False,
                    "secondary_directions": {"max_stress_ratio": "lower"},
                },
            },
        )
        assert resp_cross_spec["ok"] is True
        assert resp_cross_spec["result"]["passed"] is False
        assert "spec_digest_mismatch_with_paper_anchor" in resp_cross_spec["result"]["blocking_reasons"]
    finally:
        h.close()


# =============================================================================
# Probe 11: Verifier Audit Regressions — RSI freeze_seq Off-by-One & task_id Padding
#           (Findings #6 & #7 from board #33)
# =============================================================================
def test_probe11_rsi_freeze_seq_boundary_and_task_id_padding(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    try:
        spec, spec_tid = h.spec_init(_truss_spec())
        c_base, _ = h.candidate_canonicalize(raw_candidate=_truss([1.0e-4] * 5), spec_digest=spec.spec_digest)
        c_diag, _ = h.candidate_canonicalize(
            raw_candidate=_truss([1.5e-4, 1.4e-4, 1.2e-4, 1.1e-4, 0.9e-4]),
            spec_digest=spec.spec_digest,
        )
        ev_base, _ = h.oracle_evaluate(
            candidate=c_base,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )

        # Finding 6: Insert a pre-freeze diagnostic record as the VERY LAST sequence number before propose_revision
        # so diag_seq == journal.current_seq() immediately before propose_revision!
        diag_seq = h.journal.put_record(
            record_id="diag-boundary-rec",
            kind="evaluation",
            assessment_role=AssessmentRole.DIAGNOSTIC,
            zone_c_digest=h.zone_c_digest,
            subject_digest=c_diag.candidate_digest,
            evidence_source=EvidenceSource.REFERENCE_ORACLE,
            edges=[],
            payload={"candidate_digest": c_diag.candidate_digest, "spec_digest": spec.spec_digest},
            generation=h.next_generation(),
        )
        assert diag_seq == h.journal.current_seq()

        # Propose directly through RSIEngine (no intermediate trace_events incrementing seq!)
        prop = h.rsi_engine.propose_revision(
            problem_event_id=spec_tid,
            base_ref="baseline-search",
            candidate_ref="method-v2",
            candidate_is_tool_digest=False,
            declared_scope={"domain": "2d_truss"},
            task_ids=["t1"],
            min_oracle_cost_reduction=0.0,
        )
        assert prop["freeze_seq"] == diag_seq + 1
        assert h.journal.has_subject_digest_before(c_diag.candidate_digest, prop["freeze_seq"]) is True

        # Re-evaluating exact same c_diag post-freeze MUST still be caught as pre_freeze_diagnostic_laundering!
        ev_diag_post, _ = h.oracle_evaluate(
            candidate=c_diag,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        with pytest.raises(ValueError, match="pre_freeze_diagnostic_laundering"):
            h.rsi_resolve_revision(
                revision_id=prop["revision_id"],
                disposition="adopt",
                paired_outcomes=[
                    PairedOutcome(
                        trial_id="p-boundary",
                        task_id="t1",
                        base_record_id=ev_base["record_id"],
                        candidate_record_id=ev_diag_post["record_id"],
                        base_cost=CostVector(oracle_calls=10, compute_sec=0.2),
                        candidate_cost=CostVector(oracle_calls=1, compute_sec=0.05),
                        base_primary=ev_base["metrics"]["compliance"],
                        candidate_primary=ev_diag_post["metrics"]["compliance"],
                        higher_is_better=False,
                    )
                ],
            )

        # Finding 7: Reject duplicate task_ids at proposal time AND extra/duplicate task_id padding at resolution!
        with pytest.raises(ValueError, match="unique"):
            h.rsi_propose_revision(
                problem_event_id=spec_tid,
                base_ref="baseline-search",
                candidate_ref="method-v2",
                candidate_is_tool_digest=False,
                declared_scope={"domain": "2d_truss"},
                task_ids=["t1", "t1"],
            )

        c_fresh, _ = h.candidate_canonicalize(
            raw_candidate=_truss([1.7e-4, 1.5e-4, 1.3e-4, 1.1e-4, 0.9e-4]),
            spec_digest=spec.spec_digest,
        )
        ev_fresh, _ = h.oracle_evaluate(
            candidate=c_fresh,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        good_o = PairedOutcome(
            trial_id="p-ok",
            task_id="t1",
            base_record_id=ev_base["record_id"],
            candidate_record_id=ev_fresh["record_id"],
            base_cost=CostVector(oracle_calls=10, compute_sec=0.2),
            candidate_cost=CostVector(oracle_calls=1, compute_sec=0.05),
            base_primary=ev_base["metrics"]["compliance"],
            candidate_primary=ev_fresh["metrics"]["compliance"],
            higher_is_better=False,
        )
        extra_o = PairedOutcome(
            trial_id="p-extra",
            task_id="t_undeclared_pad",
            base_record_id=ev_base["record_id"],
            candidate_record_id=ev_fresh["record_id"],
            base_cost=CostVector(oracle_calls=100, compute_sec=1.0),
            candidate_cost=CostVector(oracle_calls=1, compute_sec=0.05),
            base_primary=ev_base["metrics"]["compliance"],
            candidate_primary=ev_fresh["metrics"]["compliance"],
            higher_is_better=False,
        )
        with pytest.raises(ValueError, match="extra_undeclared_tasks"):
            h.rsi_resolve_revision(
                revision_id=prop["revision_id"],
                disposition="adopt",
                paired_outcomes=[good_o, extra_o],
            )
        with pytest.raises(ValueError, match="duplicate_paired_tasks"):
            h.rsi_resolve_revision(
                revision_id=prop["revision_id"],
                disposition="adopt",
                paired_outcomes=[good_o, good_o],
            )
    finally:
        h.close()


# =============================================================================
# Probe 12: v0.5.1 Sandbox-Scoped `candidate_path` on MCP + Red-Team Security
# =============================================================================
def test_probe12_mcp_candidate_path_valid_and_redteam_sandbox_boundaries(
    tmp_path: Path,
) -> None:
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from metron.mcp.server import _load_candidate_arg

    ws = tmp_path / "oracle_store"
    cand_root = tmp_path / "sandbox_candidates"
    cand_root.mkdir(parents=True)
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir(parents=True)

    # Create valid candidate JSON files inside candidate_root
    design_payload = _truss([1.2e-4] * 5)
    design_file = cand_root / "candidate_design.json"
    design_file.write_text(json.dumps(design_payload), encoding="utf-8")

    nested_dir = cand_root / "sub"
    nested_dir.mkdir()
    nested_file = nested_dir / "nested_design.json"
    nested_file.write_text(json.dumps(_truss([1.4e-4, 1.3e-4, 1.2e-4, 1.1e-4, 1.0e-4])), encoding="utf-8")

    desc_file = cand_root / "descriptors_only.json"
    desc_file.write_text(json.dumps({"min_area": 1.2e-4, "max_area": 1.2e-4}), encoding="utf-8")

    # Create adversarial files for red-team security probes
    outside_json = outside_dir / "secret_design.json"
    outside_json.write_text(json.dumps(design_payload), encoding="utf-8")

    symlink_escape = cand_root / "symlink_escape.json"
    symlink_escape.symlink_to(outside_json)

    txt_file = cand_root / "notes.txt"
    txt_file.write_text(json.dumps(design_payload), encoding="utf-8")

    symlink_to_txt = cand_root / "disguised.json"
    symlink_to_txt.symlink_to(txt_file)

    list_json = cand_root / "array_root.json"
    list_json.write_text(json.dumps([1, 2, 3]), encoding="utf-8")

    fake_sqlite = cand_root / "leak.sqlite"
    fake_sqlite.write_text("SQLite format 3", encoding="utf-8")

    fake_sqlite_json = cand_root / "leak.sqlite.json"
    fake_sqlite_json.write_text(json.dumps(design_payload), encoding="utf-8")

    fake_tool_cache_dir = cand_root / ".tool_cache"
    fake_tool_cache_dir.mkdir()
    fake_tool_cache_json = fake_tool_cache_dir / "cached.json"
    fake_tool_cache_json.write_text(json.dumps(design_payload), encoding="utf-8")

    server, h = build_mcp_server(
        workspace=ws,
        domain_pack=StructuralTruss2DPack(),
        role="agent",
        candidate_root=cand_root,
    )
    try:
        # Tool count for role="agent" MUST stay strictly 18 (zero tool bloat!)
        agent_tools = asyncio.run(server.list_tools())
        assert len(agent_tools) == 18

        spec, _ = h.spec_init(_truss_spec())

        # Place a .json file inside Zone C workspace_dir (oracle_store) to verify unconditional block
        ws_json = ws / "internal_state.json"
        ws_json.write_text(json.dumps(design_payload), encoding="utf-8")
        symlink_to_ws_db = cand_root / "link_to_journal.json"
        symlink_to_ws_db.symlink_to(ws / "metron_journal.sqlite")

        # Register & qualify a tool so we can test `tool_check_envelope` via candidate_path
        tool_path = tmp_path / "valid_adj_p12.py"
        tool_path.write_text(VALID_ADJOINT_SOLVER, encoding="utf-8")
        tool, _ = h.tool_register(
            name="adjoint_p12",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=tool_path,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 4e-4], "max_area": [2e-5, 4e-4]},
        )
        cert, _ = h.tool_qualify(
            tool_digest=tool.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=1e-3,
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED

        # 12a. Valid relative & nested candidate_path succeeds on candidate_canonicalize,
        #      tool_check_envelope, and oracle_evaluate (matching inline raw_candidate digest!)
        resp_inline = _call_mcp_tool(
            server,
            "candidate_canonicalize",
            {"raw_candidate": design_payload, "spec_digest": spec.spec_digest},
        )
        assert resp_inline["ok"] is True

        resp_path = _call_mcp_tool(
            server,
            "candidate_canonicalize",
            {"candidate_path": "candidate_design.json", "spec_digest": spec.spec_digest},
        )
        assert resp_path["ok"] is True
        assert resp_path["candidate"]["candidate_digest"] == resp_inline["candidate"]["candidate_digest"]

        resp_nested = _call_mcp_tool(
            server,
            "candidate_canonicalize",
            {"candidate_path": "sub/nested_design.json", "spec_digest": spec.spec_digest},
        )
        assert resp_nested["ok"] is True

        # tool_check_envelope works with raw candidate_path, descriptor candidate_path, AND inline descriptors
        resp_env_raw = _call_mcp_tool(
            server,
            "tool_check_envelope",
            {
                "tool_digest": tool.tool_digest,
                "candidate_path": "candidate_design.json",
                "spec_digest": spec.spec_digest,
            },
        )
        assert resp_env_raw["ok"] is True
        assert resp_env_raw["envelope_check"]["in_envelope"] is True

        resp_env_desc_path = _call_mcp_tool(
            server,
            "tool_check_envelope",
            {
                "tool_digest": tool.tool_digest,
                "candidate_path": "descriptors_only.json",
            },
        )
        assert resp_env_desc_path["ok"] is True
        assert resp_env_desc_path["envelope_check"]["in_envelope"] is True

        resp_env_inline = _call_mcp_tool(
            server,
            "tool_check_envelope",
            {
                "tool_digest": tool.tool_digest,
                "descriptors": {"min_area": 1.2e-4, "max_area": 1.2e-4},
            },
        )
        assert resp_env_inline["ok"] is True
        assert resp_env_inline["envelope_check"]["in_envelope"] is True

        # oracle_evaluate works with candidate_path (relative and absolute inside candidate_root)
        resp_eval = _call_mcp_tool(
            server,
            "oracle_evaluate",
            {
                "candidate_path": "candidate_design.json",
                "spec_digest": spec.spec_digest,
                "assessment_role": "independent_validation",
                "run_robustness": True,
            },
        )
        assert resp_eval["ok"] is True
        assert resp_eval["evaluation"]["admission_status"] == AdmissionStatus.ADMITTED.value
        assert resp_eval["evaluation"]["candidate_digest"] == resp_inline["candidate"]["candidate_digest"]

        # 12b. Mutual exclusion: neither or both provided -> ValueError
        resp_neither = _call_mcp_tool(
            server,
            "candidate_canonicalize",
            {"spec_digest": spec.spec_digest},
        )
        assert resp_neither["ok"] is False
        assert resp_neither["error_type"] == "ValueError"
        assert "candidate_path" in resp_neither.get("hint", "")

        resp_both = _call_mcp_tool(
            server,
            "oracle_evaluate",
            {
                "raw_candidate": design_payload,
                "candidate_path": "candidate_design.json",
                "spec_digest": spec.spec_digest,
                "assessment_role": "diagnostic",
            },
        )
        assert resp_both["ok"] is False
        assert resp_both["error_type"] == "ValueError"
        assert "candidate_path" in resp_both.get("hint", "")

        # 12c. Red-team attacks MUST ALL be blocked with PermissionError / ValueError
        permission_attacks = [
            "../outside_secret/secret_design.json",
            "sub/../../outside_secret/secret_design.json",
            str(outside_json),
            "symlink_escape.json",
            "link_to_journal.json",
            str(ws / "metron_journal.sqlite"),
            str(ws_json),
            "leak.sqlite",
            "leak.sqlite.json",
            ".tool_cache/cached.json",
        ]
        for bad_path in permission_attacks:
            for tool_name, extra_args in (
                ("candidate_canonicalize", {"spec_digest": spec.spec_digest}),
                (
                    "oracle_evaluate",
                    {"spec_digest": spec.spec_digest, "assessment_role": "diagnostic"},
                ),
                ("tool_check_envelope", {"tool_digest": tool.tool_digest}),
            ):
                resp_blk = _call_mcp_tool(
                    server,
                    tool_name,
                    {"candidate_path": bad_path, **extra_args},
                )
                assert resp_blk["ok"] is False, f"{tool_name} failed to block {bad_path}"
                assert resp_blk["error_type"] == "PermissionError", (
                    f"{tool_name} expected PermissionError for {bad_path}, got {resp_blk}"
                )

        value_attacks = [
            "notes.txt",
            "disguised.json",
            "array_root.json",
        ]
        for bad_path in value_attacks:
            resp_val = _call_mcp_tool(
                server,
                "candidate_canonicalize",
                {"candidate_path": bad_path, "spec_digest": spec.spec_digest},
            )
            assert resp_val["ok"] is False
            assert resp_val["error_type"] == "ValueError", (
                f"Expected ValueError for {bad_path}, got {resp_val}"
            )

        # Even if workspace_dir sits inside candidate_root, reading workspace_dir is STILL blocked!
        with pytest.raises(PermissionError, match="workspace_dir"):
            _load_candidate_arg(None, str(ws_json), tmp_path, ws)

        # Max file size guard
        with pytest.raises(ValueError, match="exceeds maximum allowed"):
            _load_candidate_arg(None, "candidate_design.json", cand_root, ws, max_bytes=32)
    finally:
        h.close()

    # 12d. Real stdio MCP CLI check with `--candidate-root` flag
    async def _stdio_probe() -> tuple[int, dict[str, Any], dict[str, Any]]:
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "metron.cli",
                "mcp",
                "--workspace",
                str(ws.resolve()),
                "--domain",
                StructuralTruss2DPack.PACK_ID,
                "--role",
                "agent",
                "--candidate-root",
                str(cand_root.resolve()),
            ],
        )
        async with stdio_client(params) as (r_stream, w_stream):
            async with ClientSession(r_stream, w_stream) as session:
                await session.initialize()
                tools_res = await session.list_tools()
                spec_res = await session.call_tool("spec_get", arguments={})
                spec_d = json.loads(spec_res.content[0].text)["spec"]["spec_digest"]
                ok_res = await session.call_tool(
                    "candidate_canonicalize",
                    arguments={"candidate_path": "candidate_design.json", "spec_digest": spec_d},
                )
                blk_res = await session.call_tool(
                    "candidate_canonicalize",
                    arguments={"candidate_path": "../outside_secret/secret_design.json", "spec_digest": spec_d},
                )
                return (
                    len(tools_res.tools),
                    json.loads(ok_res.content[0].text),
                    json.loads(blk_res.content[0].text),
                )

    n_tools, ok_wire, blk_wire = asyncio.run(_stdio_probe())
    assert n_tools == 18
    assert ok_wire["ok"] is True
    assert blk_wire["ok"] is False
    assert blk_wire["error_type"] == "PermissionError"


