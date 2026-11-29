"""Tests for AI-forged tool metrology: Tier 0 rejection, Tier 1 calibration, envelope revocation."""

from __future__ import annotations

from pathlib import Path

from metron.core.harness import MetronHarness
from metron.core.types import (
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    AdmissionStatus,
    AssessmentRole,
    EvidenceSource,
    QualificationStatus,
    Spec,
    ToolKind,
)
from metron.domains.structural_truss_2d import StructuralTruss2DPack


def _write_file(path: Path, code: str) -> Path:
    path.write_text(code, encoding="utf-8")
    return path


def _make_spec() -> Spec:
    return Spec(
        spec_id="spec-qual-01",
        domain_pack_id=StructuralTruss2DPack.PACK_ID,
        title="Qualification test spec",
        objectives={"primary": {"name": "compliance", "direction": "lower"}},
        constraints={
            "max_volume": {"value": 0.05, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "min_area": {"value": 2e-5, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
    )


BUGGY_SCALE_SOLVER = """
def solve_fast(payload, objectives):
    # Buggy: forgets to divide by E*A and returns arbitrary scaled constant!
    return {"compliance": 123.45}
"""

VALID_ADJOINT_SOLVER = """
import math
import numpy as np

def _solve_internal(payload):
    nodes = np.asarray(payload["nodes"], dtype=np.float64)
    bars = np.asarray(payload["bars"], dtype=np.int64)
    areas = np.asarray(payload["areas"], dtype=np.float64)
    fixed = sorted({int(d) for d in payload["fixed_dofs"]})
    E = float(payload.get("youngs_modulus", 200e9))
    n = nodes.shape[0]
    K = np.zeros((2 * n, 2 * n), dtype=np.float64)
    f = np.zeros(2 * n, dtype=np.float64)
    for ni, fx, fy in payload["loads"]:
        f[2 * int(ni)] += float(fx)
        f[2 * int(ni) + 1] += float(fy)
    lengths = np.zeros(len(bars))
    cos_sin = []
    for e, (i, j) in enumerate(bars):
        dx = nodes[j, 0] - nodes[i, 0]
        dy = nodes[j, 1] - nodes[i, 1]
        L = math.hypot(dx, dy)
        lengths[e] = L
        c, s = dx / L, dy / L
        cos_sin.append((c, s))
        k = (E * areas[e] / L) * np.array([
            [c*c, c*s, -c*c, -c*s],
            [c*s, s*s, -c*s, -s*s],
            [-c*c, -c*s, c*c, c*s],
            [-c*s, -s*s, c*s, s*s],
        ])
        dofs = [2*i, 2*i+1, 2*j, 2*j+1]
        for a in range(4):
            for b in range(4):
                K[dofs[a], dofs[b]] += k[a, b]
    free = [d for d in range(2 * n) if d not in fixed]
    u = np.zeros(2 * n)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    return u, lengths, cos_sin, E, f

def solve_fast(payload, objectives):
    u, lengths, _, _, f = _solve_internal(payload)
    return {"compliance": float(np.dot(f, u))}

def solve_fast_grad(payload, objectives):
    # Exact adjoint compliance sensitivity: dC/dA_e = -(E / L_e) * (dl_e)^2
    u, lengths, cos_sin, E, _ = _solve_internal(payload)
    bars = payload["bars"]
    grads = []
    for e, (i, j) in enumerate(bars):
        c, s = cos_sin[e]
        dl = c * (u[2*j] - u[2*i]) + s * (u[2*j+1] - u[2*i+1])
        grads.append(-E * (dl ** 2) / lengths[e])
    return grads
"""

BUGGY_GRAD_SOLVER = VALID_ADJOINT_SOLVER.replace(
    "grads.append(-E * (dl ** 2) / lengths[e])",
    "grads.append(+E * (dl ** 2) / lengths[e])",  # Wrong sign!
)


def test_tier0_rejects_buggy_solver_and_buggy_gradient(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    try:
        spec, _ = h.spec_init(_make_spec())

        p_bug = _write_file(tmp_path / "buggy_solver.py", BUGGY_SCALE_SOLVER)
        t_bug, _ = h.tool_register(
            name="fast_truss",
            version="v0-buggy",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_bug,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )
        cert_bug, _ = h.tool_qualify(
            tool_digest=t_bug.tool_digest, spec_digest=spec.spec_digest, run_tier1=True
        )
        assert cert_bug.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert_bug.faults)
        # Tier 0 rejection spends ZERO Reference Oracle calls!
        assert cert_bug.calibration_cost.oracle_calls == 0

        # Buggy gradient sign must be caught by Tier 0 finite-difference check
        p_bgrad = _write_file(tmp_path / "buggy_grad.py", BUGGY_GRAD_SOLVER)
        t_bgrad, _ = h.tool_register(
            name="adjoint_truss",
            version="v0-badgrad",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=p_bgrad,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )
        cert_bgrad, _ = h.tool_qualify(
            tool_digest=t_bgrad.tool_digest, spec_digest=spec.spec_digest, run_tier1=True
        )
        assert cert_bgrad.status == QualificationStatus.REJECTED_TIER0
        assert cert_bgrad.tier0_checks["adjoint_gradient_fd"]["passed"] is False
    finally:
        h.close()


def test_valid_adjoint_tool_calibration_and_envelope_revocation(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    try:
        spec, _ = h.spec_init(_make_spec())
        p_ok = _write_file(tmp_path / "valid_adjoint.py", VALID_ADJOINT_SOLVER)
        t_ok, _ = h.tool_register(
            name="adjoint_truss",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=p_ok,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 4e-4], "max_area": [2e-5, 4e-4]},
        )
        cert, _ = h.tool_qualify(
            tool_digest=t_ok.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=1e-3,
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED
        assert cert.max_error is not None and cert.max_error < 1e-9
        # Calibration oracle calls are 100% charged to forge_and_qual cost!
        assert cert.calibration_cost.forge_and_qual_oracle_calls == 6

        # Inside envelope -> ADMITTED_BOUNDED (0 Reference Oracle calls!)
        in_cand, _ = h.candidate_canonicalize(
            raw_candidate={
                "nodes": [[0.0, 0.0], [0.0, 1.0], [1.0, 0.5]],
                "bars": [[0, 2], [1, 2]],
                "areas": [1e-4, 1.5e-4],
                "fixed_dofs": [0, 1, 2, 3],
                "loads": [[2, 0.0, -1000.0]],
            },
            spec_digest=spec.spec_digest,
        )
        ev_in, _ = h.oracle_evaluate(
            candidate=in_cand,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            tool_digest=t_ok.tool_digest,
        )
        assert ev_in["admission_status"] == AdmissionStatus.ADMITTED_BOUNDED.value
        assert ev_in["exact_rsi_admitted"] is True
        assert ev_in["cost"]["oracle_calls"] == 0

        # Drift OUTSIDE validity envelope (area=8e-4 > 4e-4) -> auto-revoked CORE_F04!
        out_cand, _ = h.candidate_canonicalize(
            raw_candidate={
                "nodes": [[0.0, 0.0], [0.0, 1.0], [1.0, 0.5]],
                "bars": [[0, 2], [1, 2]],
                "areas": [8e-4, 8e-4],
                "fixed_dofs": [0, 1, 2, 3],
                "loads": [[2, 0.0, -1000.0]],
            },
            spec_digest=spec.spec_digest,
        )
        ev_out, _ = h.oracle_evaluate(
            candidate=out_cand,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            tool_digest=t_ok.tool_digest,
        )
        assert CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE in ev_out["faults"]
        assert ev_out["admission_status"] == AdmissionStatus.UNVERIFIABLE.value
        assert ev_out["exact_rsi_admitted"] is False
    finally:
        h.close()


def test_sandbox_kills_infinite_loop_forged_tool_and_eval_cache_hits(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    h.qualify_engine.tool_timeout_sec = 0.5
    try:
        spec, _ = h.spec_init(_make_spec())
        p_hang = _write_file(
            tmp_path / "hang_solver.py",
            "def solve_fast(payload, objectives):\n    while True:\n        pass\n",
        )
        t_hang, _ = h.tool_register(
            name="hanging_tool",
            version="v0",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_hang,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )
        cert, _ = h.tool_qualify(
            tool_digest=t_hang.tool_digest, spec_digest=spec.spec_digest, run_tier1=True
        )
        assert cert.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert.faults)

        # Verify content-addressed evaluation cache separates logical vs physical oracle calls
        cand, _ = h.candidate_canonicalize(
            raw_candidate={
                "nodes": [[0.0, 0.0], [0.0, 1.0], [1.0, 0.5]],
                "bars": [[0, 2], [1, 2]],
                "areas": [1e-4, 1e-4],
                "fixed_dofs": [0, 1, 2, 3],
                "loads": [[2, 0.0, -1000.0]],
            },
            spec_digest=spec.spec_digest,
        )
        ev1, _ = h.oracle_evaluate(
            candidate=cand,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        ev2, _ = h.oracle_evaluate(
            candidate=cand,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        assert ev1["cache_hit"] is False and ev1["cost"]["oracle_calls"] == 1
        assert ev2["cache_hit"] is True and ev2["cost"]["oracle_calls"] == 0
        assert ev1["metrics"]["compliance"] == ev2["metrics"]["compliance"]

        # Explicit grad_callable_name on non-differentiable ToolKind MUST fail loudly (never silently skip!)
        import pytest
        p_surr = _write_file(tmp_path / "surr.py", VALID_ADJOINT_SOLVER)
        t_surr, _ = h.tool_register(
            name="surr_tool",
            version="v1",
            kind=ToolKind.SURROGATE,
            entrypoint_path=p_surr,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )
        with pytest.raises(ValueError, match="kind='differentiable_solver'"):
            h.tool_qualify(
                tool_digest=t_surr.tool_digest,
                spec_digest=spec.spec_digest,
                grad_callable_name="solve_fast_grad",
            )

        # Tier 1 calibration reuses cached Reference Oracle points on same (spec, seed, n_cal)
        t_v2, _ = h.tool_register(
            name="adj_v2",
            version="v2",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=p_surr,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )
        c1, _ = h.tool_qualify(
            tool_digest=t_v2.tool_digest, spec_digest=spec.spec_digest, n_cal=4, seed=99
        )
        assert c1.calibration_cost.forge_and_qual_oracle_calls == 4
        t_v3, _ = h.tool_register(
            name="adj_v3",
            version="v3",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=p_surr,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )
        c2, _ = h.tool_qualify(
            tool_digest=t_v3.tool_digest, spec_digest=spec.spec_digest, n_cal=4, seed=99
        )
        assert c2.status == QualificationStatus.TIER1_CALIBRATED
        assert c2.calibration_cost.forge_and_qual_oracle_calls == 0
    finally:
        h.close()
