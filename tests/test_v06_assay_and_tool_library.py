"""Falsifiable verification gate for Metron v0.6.0 Part 1:
1. Cross-Task Shared Zone B Tool Library (`ZoneBToolLibrary`)
2. Incremental Delta-Envelope Calibration (`expand_envelope` & `qualify_tool(..., incremental=True)`)
3. Full-Spectrum `ToolKind` Metrology Dispatch (`SURROGATE` Axis-C coverage, `OPTIMIZER`, `COMPILER`)
4. `digest.py` Zone C Integrity (`tool_library.py` in `core_zone_c_files()`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from metron.core.digest import core_zone_c_files
from metron.core.journal import JournalStore
from metron.core.qualify import QualificationEngine, _validate_envelope_superset
from metron.core.tool_library import ZoneBToolLibrary
from metron.core.types import (
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    AssessmentRole,
    EvidenceSource,
    GenerationStamp,
    QualificationStatus,
    Spec,
    ToolKind,
)
from metron.domains.difflex_nm2024 import DifFlexNM2024Pack
from metron.domains.scale_rich_nature2026 import ScaleRichNature2026Pack
from metron.domains.sponge_lattice_nm2021 import SpongeLatticeNM2021Pack
from metron.domains.structural_truss_2d import StructuralTruss2DPack
from metron.domains.truss_3d_pnas2022 import Truss3DPNAS2022Pack


VALID_TRUSS_SOLVER = """
import math
import numpy as np

def _solve_truss(payload):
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
    for e, (i, j) in enumerate(bars):
        dx = nodes[j, 0] - nodes[i, 0]
        dy = nodes[j, 1] - nodes[i, 1]
        L = math.hypot(dx, dy)
        c, s = dx / L, dy / L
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
    return float(np.dot(f, u))

def solve_fast(payload, objectives):
    return {"compliance": _solve_truss(payload)}
"""


VALID_SPONGE_SOLVER = """
import math
import numpy as np
import scipy.linalg as la

def _solve_frame_buckling(payload):
    nodes = np.asarray(payload["nodes"], dtype=np.float64)
    struts = np.asarray(payload["struts"], dtype=np.int64)
    widths = np.asarray(payload["widths"], dtype=np.float64)
    depth = float(payload.get("depth", 10.0))
    E = float(payload.get("youngs_modulus", 1.0))
    n_sub = max(1, int(payload.get("n_subdiv", 2)))
    bc_mode = str(payload.get("bc_mode", "rigid_platen"))

    pts = nodes.tolist()
    elems = []
    for s_idx, (i, j) in enumerate(struts):
        p0 = nodes[int(i)]
        p1 = nodes[int(j)]
        w = float(widths[s_idx])
        prev = int(i)
        for k in range(1, n_sub):
            t = k / n_sub
            pts.append([float(p0[0] + t * (p1[0] - p0[0])), float(p0[1] + t * (p1[1] - p0[1]))])
            cur = len(pts) - 1
            elems.append((prev, cur, w))
            prev = cur
        elems.append((prev, int(j), w))

    pts_arr = np.asarray(pts, dtype=np.float64)
    n_nodes = len(pts_arr)
    ndof = 3 * n_nodes
    K = np.zeros((ndof, ndof), dtype=np.float64)

    elem_meta = []
    for i, j, w in elems:
        dx = pts_arr[j, 0] - pts_arr[i, 0]
        dy = pts_arr[j, 1] - pts_arr[i, 1]
        L = math.hypot(dx, dy)
        c, s = dx / L, dy / L
        A = depth * w
        I = depth * (w ** 3) / 12.0
        EA_L = E * A / L
        EI_L3 = E * I / (L ** 3)
        kl = np.array([
            [EA_L, 0.0, 0.0, -EA_L, 0.0, 0.0],
            [0.0, 12.0 * EI_L3, 6.0 * EI_L3 * L, 0.0, -12.0 * EI_L3, 6.0 * EI_L3 * L],
            [0.0, 6.0 * EI_L3 * L, 4.0 * EI_L3 * L * L, 0.0, -6.0 * EI_L3 * L, 2.0 * EI_L3 * L * L],
            [-EA_L, 0.0, 0.0, EA_L, 0.0, 0.0],
            [0.0, -12.0 * EI_L3, -6.0 * EI_L3 * L, 0.0, 12.0 * EI_L3, -6.0 * EI_L3 * L],
            [0.0, 6.0 * EI_L3 * L, 2.0 * EI_L3 * L * L, 0.0, -6.0 * EI_L3 * L, 4.0 * EI_L3 * L * L],
        ], dtype=np.float64)
        T = np.array([
            [c, s, 0.0, 0.0, 0.0, 0.0],
            [-s, c, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c, s, 0.0],
            [0.0, 0.0, 0.0, -s, c, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        kg = T.T @ kl @ T
        dofs = [3*i, 3*i+1, 3*i+2, 3*j, 3*j+1, 3*j+2]
        K[np.ix_(dofs, dofs)] += kg
        elem_meta.append((dofs, L, c, s, EA_L, T))

    u = np.zeros(ndof, dtype=np.float64)
    if bc_mode == "rigid_platen":
        ys = nodes[:, 1]
        H = float(np.max(ys) - np.min(ys))
        eps_app = float(payload.get("applied_strain", 0.01))
        ang = math.radians(float(payload.get("load_angle_deg", 0.0)))
        delta_y = -eps_app * H * math.cos(ang)
        delta_x = eps_app * H * math.sin(ang)
        bot = list(payload.get("bottom_nodes", []))
        top = list(payload.get("top_nodes", []))
        prescribed = {}
        for ni in bot:
            prescribed[3*int(ni)] = 0.0
            prescribed[3*int(ni) + 1] = 0.0
            prescribed[3*int(ni) + 2] = 0.0
        for ni in top:
            prescribed[3*int(ni)] = delta_x
            prescribed[3*int(ni) + 1] = delta_y
            prescribed[3*int(ni) + 2] = 0.0
        fixed = sorted(prescribed.keys())
        free = [d for d in range(ndof) if d not in prescribed]
        for d, val in prescribed.items():
            u[d] = val
        if free:
            rhs = -K[np.ix_(free, fixed)] @ u[fixed]
            u[free] = la.solve(K[np.ix_(free, free)], rhs, assume_a="pos")
        f_reac = K @ u
        ref_load = abs(sum(float(f_reac[3*int(ni) + 1]) for ni in top))
        k_ax = ref_load / max(abs(delta_y), 1e-12)
    else:
        fixed = sorted({int(d) for d in payload.get("fixed_dofs", [])})
        free = [d for d in range(ndof) if d not in fixed]
        f = np.zeros(ndof, dtype=np.float64)
        for ld in payload.get("loads", []):
            ni = int(ld[0])
            f[3*ni] += float(ld[1])
            f[3*ni + 1] += float(ld[2])
            if len(ld) > 3:
                f[3*ni + 2] += float(ld[3])
        u[free] = la.solve(K[np.ix_(free, free)], f[free], assume_a="pos")
        ref_load = float(np.linalg.norm(f))
        k_ax = ref_load / max(float(np.linalg.norm(u)), 1e-12)

    Kg = np.zeros((ndof, ndof), dtype=np.float64)
    for dofs, L, c, s, EA_L, T in elem_meta:
        u_loc = T @ u[dofs]
        N = EA_L * (u_loc[3] - u_loc[0])
        if abs(N) < 1e-18:
            continue
        c1 = N / (30.0 * L)
        kgl = c1 * np.array([
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 36.0, 3.0 * L, 0.0, -36.0, 3.0 * L],
            [0.0, 3.0 * L, 4.0 * L * L, 0.0, -3.0 * L, -L * L],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -36.0, -3.0 * L, 0.0, 36.0, -3.0 * L],
            [0.0, 3.0 * L, -L * L, 0.0, -3.0 * L, 4.0 * L * L],
        ], dtype=np.float64)
        Kg[np.ix_(dofs, dofs)] += T.T @ kgl @ T

    Kff = 0.5 * (K[np.ix_(free, free)] + K[np.ix_(free, free)].T)
    Kgff = 0.5 * (Kg[np.ix_(free, free)] + Kg[np.ix_(free, free)].T)
    eigvals = la.eigvalsh(-Kgff, Kff)
    pos = [float(1.0 / v) for v in eigvals if v > 1e-12]
    lam_cr = min(pos)
    return {
        "critical_buckling_load": float(lam_cr * ref_load),
        "axial_stiffness": float(k_ax),
    }

def solve_sponge(payload, objectives):
    return _solve_frame_buckling(payload)
"""


def _gen(tag: str = "gen-0001", sess: str = "sess-v06") -> GenerationStamp:
    return GenerationStamp(generation_id=tag, session_id=sess)


def _truss_spec(**budget_limits: Any) -> Spec:
    return Spec(
        spec_id="spec-v06-truss",
        domain_pack_id=StructuralTruss2DPack.PACK_ID,
        title="v0.6 Truss Assay Spec",
        objectives={"primary": {"name": "compliance", "direction": "lower"}},
        constraints={
            "max_volume": {"value": 0.05, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "min_area": {"value": 2e-5, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
        budget_limits=budget_limits,
    )


def _sponge_spec(**budget_limits: Any) -> Spec:
    return Spec(
        spec_id="spec-v06-sponge",
        domain_pack_id=SpongeLatticeNM2021Pack.PACK_ID,
        title="v0.6 Sponge Lattice Spec",
        objectives={"primary": {"name": "critical_buckling_load", "direction": "higher"}},
        constraints={
            "min_width": {"value": 0.04, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_width": {"value": 0.30, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
        budget_limits=budget_limits,
    )


def _sample_truss_raw(area: float = 1e-4) -> dict[str, Any]:
    return {
        "nodes": [[0.0, 0.0], [0.0, 1.0], [1.0, 0.5]],
        "bars": [[0, 2], [1, 2]],
        "areas": [area, area * 1.5],
        "fixed_dofs": [0, 1, 2, 3],
        "loads": [[2, 0.0, -1000.0]],
    }


# =============================================================================
# Gate 1: Shared Zone B Tool Library (Promote, Sync, Security Gates, Reuse)
# =============================================================================
def test_gate1_zone_b_tool_library_promote_sync_security_and_amortization(tmp_path: Path) -> None:
    pack = StructuralTruss2DPack()
    spec = _truss_spec()
    env = {"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]}

    lib = ZoneBToolLibrary(tmp_path / "shared_tool_lib.sqlite")
    j1 = JournalStore(tmp_path / "task1" / "metron_journal.sqlite")
    eng1 = QualificationEngine(j1, pack)

    try:
        j1.put_spec(spec)
        src_path = tmp_path / "ephemeral_solver.py"
        src_path.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")

        # 1a. Register & qualify a valid tool in Task 1
        tool1 = eng1.register_tool(
            name="truss_fast_lib",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=src_path,
            callable_name="solve_fast",
            validity_envelope=env,
            generation=_gen("gen-1", "task-1"),
        )
        # Reject promoting BEFORE qualification (no cert)
        with pytest.raises(ValueError, match="no qualification certificate"):
            lib.promote_from_journal(j1, tool1.tool_digest, source_session_id="task-1", task_id="T1")

        # Reject promoting TIER0_AXIOM_PASSED (not yet TIER1_CALIBRATED)
        cert_t0 = eng1.qualify_tool(
            tool_digest=tool1.tool_digest, spec=spec, run_tier1=False
        )
        assert cert_t0.status == QualificationStatus.TIER0_AXIOM_PASSED
        with pytest.raises(ValueError, match="TIER1_CALIBRATED"):
            lib.promote_from_journal(j1, tool1.tool_digest, source_session_id="task-1", task_id="T1")

        # Now qualify through Tier 1
        cert1 = eng1.qualify_tool(
            tool_digest=tool1.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=1e-3,
        )
        assert cert1.status == QualificationStatus.TIER1_CALIBRATED
        assert cert1.calibration_cost.forge_and_qual_oracle_calls == 6

        # Promote to shared library
        summary = lib.promote_from_journal(
            j1, tool1.tool_digest, source_session_id="task-1", task_id="T1"
        )
        assert summary["promoted"] is True
        assert summary["tool_digest"] == tool1.tool_digest
        assert summary["name"] == "truss_fast_lib"
        assert summary["version"] == "v1"
        assert summary["domain_pack_id"] == pack.pack_id
        assert summary["zone_c_digest"] == eng1.zone_c_digest
        assert summary["validity_envelope"] == env
        assert summary["max_abs_error"] == cert1.max_error

        # Idempotent re-promotion preserves reuse counts
        lib.record_reuse(tool1.tool_digest, oracle_saved=7, task_id="T1-post")
        summary_again = lib.promote_from_journal(
            j1, tool1.tool_digest, source_session_id="task-1", task_id="T1"
        )
        assert summary_again["promoted"] is True
        listed = lib.list_tools(domain_pack_id=pack.pack_id, zone_c_digest=eng1.zone_c_digest)
        assert len(listed) == 1
        assert listed[0]["n_reuses"] == 1
        assert listed[0]["cumulative_oracle_saved"] == 7

        # Reject promoting a rolled-back tool!
        p_rb = tmp_path / "rb_solver.py"
        p_rb.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")
        tool_rb = eng1.register_tool(
            name="truss_rolled_back",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_rb,
            callable_name="solve_fast",
            validity_envelope=env,
            generation=_gen("gen-2", "task-1"),
        )
        cert_rb = eng1.qualify_tool(
            tool_digest=tool_rb.tool_digest, spec=spec, run_tier1=True, n_cal=4, max_allowed_error=1e-3
        )
        assert cert_rb.status == QualificationStatus.TIER1_CALIBRATED
        j1.put_revision_event(
            "rev-rb-1",
            "proposal",
            "prob-1",
            {"revision_id": "rev-rb-1", "candidate_ref": tool_rb.tool_digest},
        )
        j1.put_revision_event(
            "rev-rb-1",
            "resolution",
            "prob-1",
            {"revision_id": "rev-rb-1", "disposition": "rollback"},
        )
        assert j1.is_tool_rolled_back(tool_rb.tool_digest) is True
        with pytest.raises(ValueError, match="rolled back"):
            lib.promote_from_journal(j1, tool_rb.tool_digest)

        # Delete original disk source file before Task 2 runs!
        src_path.unlink()
        assert not src_path.exists()
    finally:
        eng1.close()
        j1.close()

    # 1b. Security gate: mismatched zone_c_digest MUST NOT import TIER1_CALIBRATED certs!
    j_mismatch = JournalStore(tmp_path / "task_mismatch" / "metron_journal.sqlite")
    try:
        synced_bad = lib.sync_into_journal(
            j_mismatch,
            domain_pack_id=pack.pack_id,
            zone_c_digest="zonec:0000000000000000000000000000000000000000",
        )
        assert synced_bad == []
        assert j_mismatch.list_tools() == []
    finally:
        j_mismatch.close()

    # 1c. Fresh Task 2 workspace syncs exact zone_c_digest with 0 Task-2 oracle calls & executes!
    j2 = JournalStore(tmp_path / "task2" / "metron_journal.sqlite")
    eng2 = QualificationEngine(j2, pack)
    try:
        j2.put_spec(spec)
        synced = lib.sync_into_journal(
            j2, domain_pack_id=pack.pack_id, zone_c_digest=eng2.zone_c_digest
        )
        assert synced == [tool1.tool_digest]
        # Zero local Task-2 trace_events oracle bill!
        tot2 = j2.total_cost()
        assert tot2.oracle_calls == 0
        assert tot2.forge_and_qual_oracle_calls == 0

        # Idempotent second sync returns empty list and does not fail
        assert (
            lib.sync_into_journal(
                j2, domain_pack_id=pack.pack_id, zone_c_digest=eng2.zone_c_digest
            )
            == []
        )

        # Invoke synced tool after original disk file deletion -> exact FEM agreement!
        cand = pack.canonicalize(_sample_truss_raw(1.2e-4), spec)
        ref_ev = pack.evaluate_reference(cand, spec)
        tool_ev = eng2.invoke_tool(
            tool_digest=tool1.tool_digest,
            candidate=cand,
            spec=spec,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        assert tool_ev.postflight_faults == ()
        assert tool_ev.error_band is not None
        assert tool_ev.cost.oracle_calls == 0
        assert tool_ev.metrics["compliance"] == pytest.approx(
            ref_ev.metrics["compliance"], rel=1e-9
        )

        lib.record_reuse(tool1.tool_digest, oracle_saved=5, task_id="T2")
        listed2 = lib.list_tools(domain_pack_id=pack.pack_id)
        assert listed2[0]["n_reuses"] == 2
        assert listed2[0]["cumulative_oracle_saved"] == 12
        assert len(lib.list_reuse_log(tool1.tool_digest)) == 2
    finally:
        eng2.close()
        j2.close()

    # 1d. Revoking a tool in library blocks future syncs and hides it from active_only listing
    lib.mark_revoked(tool1.tool_digest, reason="rsi_rollback")
    assert lib.list_tools(active_only=True) == []
    all_entries = lib.list_tools(active_only=False)
    assert len(all_entries) == 1
    assert all_entries[0]["revoked"] is True
    assert all_entries[0]["revoked_reason"] == "rsi_rollback"

    j3 = JournalStore(tmp_path / "task3" / "metron_journal.sqlite")
    try:
        assert (
            lib.sync_into_journal(
                j3, domain_pack_id=pack.pack_id, zone_c_digest=pack.compute_zone_c_digest()
            )
            == []
        )
    finally:
        j3.close()
        lib.close()


# =============================================================================
# Gate 2: Incremental Delta-Envelope Expansion & Adversarial Strip Detection
# =============================================================================
def test_gate2_incremental_delta_envelope_expansion_and_adversarial_strip_detection(
    tmp_path: Path,
) -> None:
    pack = SpongeLatticeNM2021Pack()
    spec = _sponge_spec()
    old_env = {"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]}
    new_env = {"min_width": [0.045, 0.24], "max_width": [0.045, 0.24]}

    # Direct unit test of `_validate_envelope_superset`
    assert _validate_envelope_superset(old_env, new_env) == ["max_width", "min_width"]
    with pytest.raises(ValueError, match="strictly expand"):
        _validate_envelope_superset(old_env, dict(old_env))
    with pytest.raises(ValueError, match="shrinkage"):
        _validate_envelope_superset(
            old_env, {"min_width": [0.06, 0.24], "max_width": [0.05, 0.24]}
        )
    with pytest.raises(ValueError, match="shrinkage"):
        _validate_envelope_superset(
            old_env, {"min_width": [0.045, 0.20], "max_width": [0.045, 0.24]}
        )

    j = JournalStore(tmp_path / "ws_delta" / "metron_journal.sqlite")
    eng = QualificationEngine(j, pack)
    try:
        j.put_spec(spec)
        p_good = tmp_path / "good_sponge.py"
        p_good.write_text(VALID_SPONGE_SOLVER, encoding="utf-8")

        # Task 1: certify parent on [0.05, 0.24] with n_cal=6
        parent = eng.register_tool(
            name="sponge_buckling",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_good,
            callable_name="solve_sponge",
            validity_envelope=old_env,
            generation=_gen("gen-1", "delta-test"),
        )
        parent_cert = eng.qualify_tool(
            tool_digest=parent.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=0.05,
        )
        assert parent_cert.status == QualificationStatus.TIER1_CALIBRATED
        assert parent_cert.calibration_cost.forge_and_qual_oracle_calls == 6

        # Delete original disk file to prove expand_envelope uses immutable SQLite source_code!
        p_good.unlink()
        assert not p_good.exists()

        # Task 2: expand [0.05, 0.24] -> [0.045, 0.24] in ONLY n_delta=2 oracle calls!
        guard_log: list[int] = []
        child, child_cert = eng.expand_envelope(
            parent_tool_digest=parent.tool_digest,
            new_validity_envelope=new_env,
            spec=spec,
            n_delta=2,
            max_allowed_error=0.05,
            budget_guard=lambda n: guard_log.append(n),
        )
        assert child.parent_tool_digest == parent.tool_digest
        assert child.validity_envelope == new_env
        assert child_cert.status == QualificationStatus.TIER1_CALIBRATED
        assert child_cert.calibration_cost.forge_and_qual_oracle_calls == 2
        assert sum(guard_log) == 2
        delta_meta = child_cert.tier0_checks["delta_calibration"]
        assert delta_meta["incremental"] is True
        assert delta_meta["n_delta_points"] == 2
        assert delta_meta["n_strip_points"] == 2
        assert child_cert.max_error is not None
        assert parent_cert.max_error is not None
        assert child_cert.max_error >= parent_cert.max_error
        assert child_cert.max_error < 1e-4

        # Parent cert stays completely intact!
        latest_parent = j.get_latest_certificate(
            parent.tool_digest, zone_c_digest=eng.zone_c_digest
        )
        assert latest_parent is not None
        assert latest_parent.certificate_id == parent_cert.certificate_id
        assert latest_parent.status == QualificationStatus.TIER1_CALIBRATED

        # Verify child can invoke on a candidate in the newly expanded strip (min_width ~ 0.047)
        strip_cands = pack.sample_delta_envelope_candidates(old_env, new_env, spec, n_points=1)
        assert len(strip_cands) == 1
        assert not pack.check_envelope(strip_cands[0].descriptors, old_env).in_envelope
        assert pack.check_envelope(strip_cands[0].descriptors, new_env).in_envelope
        ev_parent_ooe = eng.invoke_tool(
            tool_digest=parent.tool_digest,
            candidate=strip_cands[0],
            spec=spec,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        assert any(
            f.code == CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE for f in ev_parent_ooe.postflight_faults
        )
        ev_child_ok = eng.invoke_tool(
            tool_digest=child.tool_digest,
            candidate=strip_cands[0],
            spec=spec,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        assert ev_child_ok.postflight_faults == ()
        assert ev_child_ok.error_band == child_cert.max_error

        # Also test direct `qualify_tool(..., incremental=True)` on a manually registered child!
        wider_env = {"min_width": [0.042, 0.24], "max_width": [0.042, 0.24]}
        p_same = tmp_path / "same_sponge.py"
        p_same.write_text(VALID_SPONGE_SOLVER, encoding="utf-8")
        child_manual = eng.register_tool(
            name="sponge_buckling",
            version="v2-manual",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_same,
            callable_name="solve_sponge",
            validity_envelope=wider_env,
            generation=_gen("gen-2", "delta-test"),
            parent_tool_digest=child.tool_digest,
        )
        cert_manual = eng.qualify_tool(
            tool_digest=child_manual.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=2,
            max_allowed_error=0.05,
            incremental=True,
        )
        assert cert_manual.status == QualificationStatus.TIER1_CALIBRATED
        assert cert_manual.calibration_cost.forge_and_qual_oracle_calls == 2
        assert cert_manual.tier0_checks["delta_calibration"]["n_strip_points"] == 2

        # Reject source-tampered child claiming incremental=True!
        p_tampered = tmp_path / "tampered_sponge.py"
        p_tampered.write_text(VALID_SPONGE_SOLVER + "\n# tampered comment\n", encoding="utf-8")
        child_tampered = eng.register_tool(
            name="sponge_buckling",
            version="v2-tampered",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_tampered,
            callable_name="solve_sponge",
            validity_envelope=wider_env,
            generation=_gen("gen-3", "delta-test"),
            parent_tool_digest=child.tool_digest,
        )
        with pytest.raises(ValueError, match="SHA-256 does not match parent"):
            eng.qualify_tool(
                tool_digest=child_tampered.tool_digest,
                spec=spec,
                run_tier1=True,
                n_cal=2,
                incremental=True,
            )

        # Reject non-superset shrinkage and below-floor n_delta=1 on expand_envelope
        with pytest.raises(ValueError, match="shrinkage"):
            eng.expand_envelope(
                parent_tool_digest=parent.tool_digest,
                new_validity_envelope={"min_width": [0.06, 0.24], "max_width": [0.06, 0.24]},
                spec=spec,
                n_delta=2,
            )
        with pytest.raises(ValueError, match="n_delta >= 2"):
            eng.expand_envelope(
                parent_tool_digest=parent.tool_digest,
                new_validity_envelope=new_env,
                spec=spec,
                n_delta=1,
            )

        # Adversarial strip-broken tool: exact on [0.05, 0.24], corrupted by 3.5x on [0.045, 0.05)!
        strip_broken_code = VALID_SPONGE_SOLVER.replace(
            "def solve_sponge(payload, objectives):\n    return _solve_frame_buckling(payload)",
            (
                "def solve_sponge(payload, objectives):\n"
                "    out = _solve_frame_buckling(payload)\n"
                "    if len(payload.get('widths', [])) > 1 and min(payload['widths']) < 0.05:\n"
                "        out['critical_buckling_load'] = out['critical_buckling_load'] * 3.5\n"
                "    return out"
            ),
        )
        p_adv = tmp_path / "strip_broken_sponge.py"
        p_adv.write_text(strip_broken_code, encoding="utf-8")
        adv_parent = eng.register_tool(
            name="sponge_strip_broken",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_adv,
            callable_name="solve_sponge",
            validity_envelope=old_env,
            generation=_gen("gen-4", "delta-test"),
        )
        adv_parent_cert = eng.qualify_tool(
            tool_digest=adv_parent.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=0.05,
        )
        assert adv_parent_cert.status == QualificationStatus.TIER1_CALIBRATED

        adv_child, adv_child_cert = eng.expand_envelope(
            parent_tool_digest=adv_parent.tool_digest,
            new_validity_envelope=new_env,
            spec=spec,
            n_delta=2,
            max_allowed_error=0.05,
        )
        # Delta calibration MUST catch the strip corruption with CORE_F06!
        assert adv_child_cert.status == QualificationStatus.TIER0_AXIOM_PASSED
        assert any(
            f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT for f in adv_child_cert.faults
        )
        assert adv_child_cert.max_error is not None and adv_child_cert.max_error > 2.0
        # Meanwhile parent remains TIER1_CALIBRATED and completely intact on [0.05, 0.24]!
        still_parent = j.get_latest_certificate(
            adv_parent.tool_digest, zone_c_digest=eng.zone_c_digest
        )
        assert still_parent is not None
        assert still_parent.status == QualificationStatus.TIER1_CALIBRATED
        assert still_parent.certificate_id == adv_parent_cert.certificate_id
    finally:
        eng.close()
        j.close()


# =============================================================================
# Gate 2b: Default `sample_delta_envelope_candidates` works across ALL 5 Packs!
# =============================================================================
@pytest.mark.parametrize(
    ("pack_cls", "spec_obj", "old_env", "new_env"),
    [
        (
            StructuralTruss2DPack,
            _truss_spec(),
            {"min_area": [6e-5, 3e-4], "max_area": [6e-5, 3e-4]},
            {"min_area": [3e-5, 3e-4], "max_area": [3e-5, 3e-4]},
        ),
        (
            SpongeLatticeNM2021Pack,
            _sponge_spec(),
            {"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]},
            {"min_width": [0.045, 0.24], "max_width": [0.045, 0.24]},
        ),
        (
            Truss3DPNAS2022Pack,
            Spec(
                spec_id="spec-v06-3d",
                domain_pack_id=Truss3DPNAS2022Pack.PACK_ID,
                title="3D delta test",
                objectives={"primary": {"name": "tensor_nrmse", "direction": "lower"}},
                constraints={
                    "max_relative_density": {
                        "value": 0.25,
                        "source": EvidenceSource.DOMAIN_HARD_RULE.value,
                    }
                },
            ),
            {"min_radius": [0.014, 0.030], "max_radius": [0.014, 0.030]},
            {"min_radius": [0.010, 0.030], "max_radius": [0.010, 0.030]},
        ),
        (
            ScaleRichNature2026Pack,
            Spec(
                spec_id="spec-v06-sr",
                domain_pack_id=ScaleRichNature2026Pack.PACK_ID,
                title="SR delta test",
                objectives={"primary": {"name": "specific_stiffness", "direction": "higher"}},
                constraints={
                    "min_thickness": {
                        "value": 0.005,
                        "source": EvidenceSource.DOMAIN_HARD_RULE.value,
                    }
                },
            ),
            {"min_thickness": [0.015, 0.06], "max_thickness": [0.015, 0.06]},
            {"min_thickness": [0.008, 0.06], "max_thickness": [0.008, 0.06]},
        ),
        (
            DifFlexNM2024Pack,
            Spec(
                spec_id="spec-v06-df",
                domain_pack_id=DifFlexNM2024Pack.PACK_ID,
                title="DF delta test",
                objectives={"primary": {"name": "focusing_objective", "direction": "higher"}},
                constraints={
                    "min_block_angle_deg": {
                        "value": 25.0,
                        "source": EvidenceSource.DOMAIN_HARD_RULE.value,
                    }
                },
            ),
            {"max_shift_ratio": [0.0, 0.14]},
            {"max_shift_ratio": [0.0, 0.24]},
        ),
    ],
)
def test_gate2b_delta_envelope_sampling_all_5_packs(
    pack_cls: type, spec_obj: Spec, old_env: dict[str, Any], new_env: dict[str, Any]
) -> None:
    pack = pack_cls()
    cands = pack.sample_delta_envelope_candidates(old_env, new_env, spec_obj, n_points=3, seed=4242)
    assert len(cands) == 3
    assert len({c.candidate_digest for c in cands}) == 3
    for c in cands:
        assert pack.check_envelope(c.descriptors, new_env).in_envelope is True
        assert pack.check_envelope(c.descriptors, old_env).in_envelope is False


# =============================================================================
# Gate 3: ToolKind.SURROGATE Metrology + Axis-C Uncertainty Calibration
# =============================================================================
def test_gate3_surrogate_metrology_tier0_and_axis_c_uncertainty_calibration(tmp_path: Path) -> None:
    pack = StructuralTruss2DPack()
    spec = _truss_spec()
    env = {"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]}

    j = JournalStore(tmp_path / "ws_surr" / "metron_journal.sqlite")
    eng = QualificationEngine(j, pack)
    try:
        j.put_spec(spec)

        # 3a. Well-calibrated accurate surrogate (1.5% residual, pred_std = 2.5% of pred) -> TIER1_CALIBRATED!
        # Notice: this surrogate ONLY works for the 10-bar envelope (no 2-bar analytical solver needed!),
        # proving Tier 0 dispatches SURROGATE cleanly without crashing on white-box analytical limits!
        good_surr_code = (
            VALID_TRUSS_SOLVER
            + "\ndef predict_surrogate(payload, objectives):\n"
            + "    if len(payload['bars']) < 4:\n"
            + "        raise RuntimeError('Surrogate only trained on >=4-bar designs!')\n"
            + "    y = _solve_truss(payload) * 1.015\n"
            + "    return {'compliance': y, 'pred_std': 0.025 * abs(y)}\n"
        )
        p_good = tmp_path / "good_surrogate.py"
        p_good.write_text(good_surr_code, encoding="utf-8")
        t_good = eng.register_tool(
            name="calibrated_surrogate",
            version="v1",
            kind=ToolKind.SURROGATE,
            entrypoint_path=p_good,
            callable_name="predict_surrogate",
            validity_envelope=env,
            generation=_gen("gen-s1", "surr-test"),
        )
        cert_good = eng.qualify_tool(
            tool_digest=t_good.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=0.05,
        )
        assert cert_good.status == QualificationStatus.TIER1_CALIBRATED
        assert cert_good.max_error is not None and cert_good.max_error == pytest.approx(0.015, rel=1e-4)
        unc_report = cert_good.tier0_checks["uncertainty_calibration"]
        assert unc_report["passed"] is True
        assert unc_report["empirical_coverage_95"] == pytest.approx(1.0)
        assert unc_report["mse_overclaim"] == pytest.approx(0.0)
        assert cert_good.tier0_checks["tier1_calibration"]["uncertainty_calibration"] == unc_report

        # 3b. Constant surrogate -> REJECTED_TIER0 (CORE_F03) with 0 oracle calls!
        p_const = tmp_path / "const_surrogate.py"
        p_const.write_text(
            "def predict_const(payload, objectives):\n    return {'compliance': 42.0, 'pred_std': 1.0}\n",
            encoding="utf-8",
        )
        t_const = eng.register_tool(
            name="const_surrogate",
            version="v1",
            kind=ToolKind.SURROGATE,
            entrypoint_path=p_const,
            callable_name="predict_const",
            validity_envelope=env,
            generation=_gen("gen-s2", "surr-test"),
        )
        cert_const = eng.qualify_tool(
            tool_digest=t_const.tool_digest, spec=spec, run_tier1=True, n_cal=6
        )
        assert cert_const.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert_const.faults)
        assert cert_const.calibration_cost.oracle_calls == 0
        assert cert_const.tier0_checks["surrogate_output_sensitivity"]["passed"] is False

        # 3c. Non-deterministic surrogate -> REJECTED_TIER0 (CORE_F03) with 0 oracle calls!
        p_nondet = tmp_path / "nondet_surrogate.py"
        p_nondet.write_text(
            "import random\n"
            "def predict_nondet(payload, objectives):\n"
            "    return {'compliance': sum(payload['areas']) * 1e4 + random.random()}\n",
            encoding="utf-8",
        )
        t_nondet = eng.register_tool(
            name="nondet_surrogate",
            version="v1",
            kind=ToolKind.SURROGATE,
            entrypoint_path=p_nondet,
            callable_name="predict_nondet",
            validity_envelope=env,
            generation=_gen("gen-s3", "surr-test"),
        )
        cert_nondet = eng.qualify_tool(
            tool_digest=t_nondet.tool_digest, spec=spec, run_tier1=True, n_cal=6
        )
        assert cert_nondet.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert_nondet.faults)
        assert cert_nondet.calibration_cost.oracle_calls == 0
        assert cert_nondet.tier0_checks["surrogate_determinism"]["passed"] is False

        # 3d. Negative uncertainty surrogate -> REJECTED_TIER0 (CORE_F03)!
        p_neg_std = tmp_path / "neg_std_surrogate.py"
        p_neg_std.write_text(
            "def predict_neg(payload, objectives):\n"
            "    return {'compliance': sum(payload['areas']) * 1e4, 'pred_std': -0.5}\n",
            encoding="utf-8",
        )
        t_neg = eng.register_tool(
            name="neg_std_surrogate",
            version="v1",
            kind=ToolKind.SURROGATE,
            entrypoint_path=p_neg_std,
            callable_name="predict_neg",
            validity_envelope=env,
            generation=_gen("gen-s4", "surr-test"),
        )
        cert_neg = eng.qualify_tool(
            tool_digest=t_neg.tool_digest, spec=spec, run_tier1=True, n_cal=6
        )
        assert cert_neg.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert_neg.faults)
        assert cert_neg.tier0_checks["surrogate_uncertainty_valid"]["passed"] is False

        # 3e. Severely overconfident surrogate (2% error <= 5% tol, BUT pred_std = 1e-9!) -> FAILS Axis-C (CORE_F06)!
        overconf_code = (
            VALID_TRUSS_SOLVER
            + "\ndef predict_overconfident(payload, objectives):\n"
            + "    y = _solve_truss(payload) * 1.02\n"
            + "    return {'compliance': y, 'pred_std': 1e-9}\n"
        )
        p_over = tmp_path / "overconf_surrogate.py"
        p_over.write_text(overconf_code, encoding="utf-8")
        t_over = eng.register_tool(
            name="overconfident_surrogate",
            version="v1",
            kind=ToolKind.SURROGATE,
            entrypoint_path=p_over,
            callable_name="predict_overconfident",
            validity_envelope=env,
            generation=_gen("gen-s5", "surr-test"),
        )
        cert_over = eng.qualify_tool(
            tool_digest=t_over.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=0.05,
        )
        assert cert_over.status == QualificationStatus.TIER0_AXIOM_PASSED
        assert any(f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT for f in cert_over.faults)
        unc_over = cert_over.tier0_checks["uncertainty_calibration"]
        assert unc_over["passed"] is False
        assert unc_over["empirical_coverage_95"] < 0.65
        assert unc_over["mse_overclaim"] > 0.0
    finally:
        eng.close()
        j.close()


# =============================================================================
# Gate 4: ToolKind.OPTIMIZER & ToolKind.COMPILER Metrology Dispatch
# =============================================================================
def test_gate4_optimizer_and_compiler_metrology_tier0_and_tier1(tmp_path: Path) -> None:
    pack = StructuralTruss2DPack()
    spec = _truss_spec()
    env = {"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]}

    j = JournalStore(tmp_path / "ws_opt" / "metron_journal.sqlite")
    eng = QualificationEngine(j, pack)
    try:
        j.put_spec(spec)

        # 4a. Feasible deterministic improving OPTIMIZER (direct candidate dict return) -> TIER1_CALIBRATED!
        p_opt_good = tmp_path / "opt_good.py"
        p_opt_good.write_text(
            "def optimize_truss(payload, objectives):\n"
            "    out = dict(payload)\n"
            "    # Increase areas within [2e-5, 4.9e-4] -> strictly lowers compliance while staying feasible!\n"
            "    out['areas'] = [min(float(a) * 1.15, 4.9e-4) for a in payload['areas']]\n"
            "    return out\n",
            encoding="utf-8",
        )
        t_opt_good = eng.register_tool(
            name="truss_opt_good",
            version="v1",
            kind=ToolKind.OPTIMIZER,
            entrypoint_path=p_opt_good,
            callable_name="optimize_truss",
            validity_envelope=env,
            generation=_gen("gen-o1", "opt-test"),
        )
        cert_opt = eng.qualify_tool(
            tool_digest=t_opt_good.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
        )
        assert cert_opt.status == QualificationStatus.TIER1_CALIBRATED
        assert cert_opt.tier0_checks["determinism"]["passed"] is True
        assert cert_opt.tier0_checks["hard_feasibility_preservation"]["passed"] is True
        assert cert_opt.tier0_checks["envelope_compliance"]["passed"] is True
        t1_opt = cert_opt.tier0_checks["tier1_calibration"]
        assert t1_opt["mean_improvement"] > 0.05
        assert t1_opt["fraction_improved"] == pytest.approx(1.0)
        assert t1_opt["speedup"] > 0.0

        # 4b. Feasible deterministic improving COMPILER (wrapped `{"candidate": ...}` return) -> TIER1_CALIBRATED!
        p_comp_good = tmp_path / "comp_good.py"
        p_comp_good.write_text(
            "def compile_truss(payload, objectives):\n"
            "    out = dict(payload)\n"
            "    out['areas'] = [min(float(a) * 1.10, 4.9e-4) for a in payload['areas']]\n"
            "    return {'candidate': out, 'compiler_pass': 'area_boost'}\n",
            encoding="utf-8",
        )
        t_comp = eng.register_tool(
            name="truss_compiler_good",
            version="v1",
            kind=ToolKind.COMPILER,
            entrypoint_path=p_comp_good,
            callable_name="compile_truss",
            validity_envelope=env,
            generation=_gen("gen-o2", "opt-test"),
        )
        cert_comp = eng.qualify_tool(
            tool_digest=t_comp.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
        )
        assert cert_comp.status == QualificationStatus.TIER1_CALIBRATED
        assert cert_comp.tier0_checks["tier1_calibration"]["mean_improvement"] > 0.01

        # 4c. Infeasible optimizer (violates min_area hard constraint) -> REJECTED_TIER0 (CORE_F03, 0 oracle calls)!
        p_opt_infeas = tmp_path / "opt_infeas.py"
        p_opt_infeas.write_text(
            "def opt_infeas(payload, objectives):\n"
            "    out = dict(payload)\n"
            "    out['areas'] = [1e-7 for _ in payload['areas']]\n"
            "    return out\n",
            encoding="utf-8",
        )
        t_infeas = eng.register_tool(
            name="opt_infeas",
            version="v1",
            kind=ToolKind.OPTIMIZER,
            entrypoint_path=p_opt_infeas,
            callable_name="opt_infeas",
            validity_envelope=env,
            generation=_gen("gen-o3", "opt-test"),
        )
        cert_infeas = eng.qualify_tool(
            tool_digest=t_infeas.tool_digest, spec=spec, run_tier1=True, n_cal=4
        )
        assert cert_infeas.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert_infeas.faults)
        assert cert_infeas.calibration_cost.oracle_calls == 0
        assert cert_infeas.tier0_checks["hard_feasibility_preservation"]["passed"] is False

        # 4d. Out-of-envelope optimizer (feasible under spec, outside validity_envelope) -> REJECTED_TIER0 (CORE_F03)!
        p_opt_ooe = tmp_path / "opt_ooe.py"
        p_opt_ooe.write_text(
            "def opt_ooe(payload, objectives):\n"
            "    out = dict(payload)\n"
            "    # 9e-4 is feasible under max_volume=0.05, but outside env max_area=[2e-5, 5e-4]!\n"
            "    out['areas'] = [9e-4 for _ in payload['areas']]\n"
            "    return out\n",
            encoding="utf-8",
        )
        t_ooe = eng.register_tool(
            name="opt_ooe",
            version="v1",
            kind=ToolKind.OPTIMIZER,
            entrypoint_path=p_opt_ooe,
            callable_name="opt_ooe",
            validity_envelope=env,
            generation=_gen("gen-o4", "opt-test"),
        )
        cert_ooe = eng.qualify_tool(
            tool_digest=t_ooe.tool_digest, spec=spec, run_tier1=True, n_cal=4
        )
        assert cert_ooe.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert_ooe.faults)
        assert cert_ooe.calibration_cost.oracle_calls == 0
        assert cert_ooe.tier0_checks["envelope_compliance"]["passed"] is False

        # 4e. Non-deterministic optimizer -> REJECTED_TIER0 (CORE_F03)!
        p_opt_nd = tmp_path / "opt_nondet.py"
        p_opt_nd.write_text(
            "import random\n"
            "def opt_nd(payload, objectives):\n"
            "    out = dict(payload)\n"
            "    out['areas'] = [min(max(float(a) * (1.0 + 0.05 * random.random()), 2.1e-5), 4.9e-4) for a in payload['areas']]\n"
            "    return out\n",
            encoding="utf-8",
        )
        t_nd = eng.register_tool(
            name="opt_nondet",
            version="v1",
            kind=ToolKind.OPTIMIZER,
            entrypoint_path=p_opt_nd,
            callable_name="opt_nd",
            validity_envelope=env,
            generation=_gen("gen-o5", "opt-test"),
        )
        cert_nd = eng.qualify_tool(
            tool_digest=t_nd.tool_digest, spec=spec, run_tier1=True, n_cal=4
        )
        assert cert_nd.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert_nd.faults)
        assert cert_nd.calibration_cost.oracle_calls == 0
        assert cert_nd.tier0_checks["determinism"]["passed"] is False

        # 4f. Degrading optimizer (feasible + in-envelope + deterministic, but worsens compliance!) -> FAILS Tier 1 (CORE_F06)!
        p_opt_bad = tmp_path / "opt_degrading.py"
        p_opt_bad.write_text(
            "def opt_bad(payload, objectives):\n"
            "    out = dict(payload)\n"
            "    # Shrinks bar areas by 40% -> sharply increases (worsens) compliance!\n"
            "    out['areas'] = [max(float(a) * 0.60, 2.05e-5) for a in payload['areas']]\n"
            "    return out\n",
            encoding="utf-8",
        )
        t_bad = eng.register_tool(
            name="opt_degrading",
            version="v1",
            kind=ToolKind.OPTIMIZER,
            entrypoint_path=p_opt_bad,
            callable_name="opt_bad",
            validity_envelope=env,
            generation=_gen("gen-o6", "opt-test"),
        )
        cert_bad = eng.qualify_tool(
            tool_digest=t_bad.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
        )
        assert cert_bad.status == QualificationStatus.TIER0_AXIOM_PASSED
        assert any(f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT for f in cert_bad.faults)
        assert cert_bad.tier0_checks["tier1_calibration"]["mean_improvement"] < 0.0

        # 4g. Catastrophic single-seed degradation (positive mean_improvement on average,
        #     but one seed degrades > max_allowed_error) -> FAILS Tier 1 (CORE_F06)!
        # Uses deterministic hash of areas so Tier 0 determinism passes, while a subset of
        # seeds degrade sharply (> 30%) and others improve by 30%.
        p_opt_cat = tmp_path / "opt_catastrophic_one.py"
        p_opt_cat.write_text(
            "def opt_cat(payload, objectives):\n"
            "    out = dict(payload)\n"
            "    areas = [float(a) for a in payload['areas']]\n"
            "    # Deterministically pick ~1/3 of seeds to degrade sharply, others improve strongly.\n"
            "    bucket = int(round(areas[0] * 1e7)) % 3\n"
            "    if bucket == 0:\n"
            "        out['areas'] = [max(a * 0.55, 2.05e-5) for a in areas]\n"
            "    else:\n"
            "        out['areas'] = [min(a * 1.45, 4.95e-4) for a in areas]\n"
            "    return out\n",
            encoding="utf-8",
        )
        t_cat = eng.register_tool(
            name="opt_catastrophic_one",
            version="v1",
            kind=ToolKind.OPTIMIZER,
            entrypoint_path=p_opt_cat,
            callable_name="opt_cat",
            validity_envelope=env,
            generation=_gen("gen-o7", "opt-test"),
        )
        cert_cat = eng.qualify_tool(
            tool_digest=t_cat.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=8,
            max_allowed_error=0.05,
            seed=20261126,
            allow_custom_seed=True,
        )
        assert cert_cat.status == QualificationStatus.TIER0_AXIOM_PASSED
        assert any(f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT for f in cert_cat.faults)
        assert cert_cat.max_error is not None and cert_cat.max_error > 0.05
    finally:
        eng.close()
        j.close()


# =============================================================================
# Gate 4b: Cross-Task Library Sync -> Delta-Envelope Expansion Synergy
# =============================================================================
def test_gate4b_library_sync_then_delta_expand_across_tasks(tmp_path: Path) -> None:
    """Task 1 certifies [0.05, 0.24] -> promotes to ZoneBToolLibrary -> disk file deleted ->
    Task 2 syncs with 0 calls -> expands to [0.045, 0.24] in 2 calls -> promotes child!"""
    pack = SpongeLatticeNM2021Pack()
    spec = _sponge_spec()
    old_env = {"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]}
    new_env = {"min_width": [0.045, 0.24], "max_width": [0.045, 0.24]}
    lib = ZoneBToolLibrary(tmp_path / "synergy_lib.sqlite")

    # Task 1: certify and promote
    j1 = JournalStore(tmp_path / "syn_t1" / "metron_journal.sqlite")
    eng1 = QualificationEngine(j1, pack)
    try:
        j1.put_spec(spec)
        src = tmp_path / "ephemeral_sponge.py"
        src.write_text(VALID_SPONGE_SOLVER, encoding="utf-8")
        parent = eng1.register_tool(
            name="sponge_shared",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=src,
            callable_name="solve_sponge",
            validity_envelope=old_env,
            generation=_gen("gen-1", "syn-t1"),
        )
        c1 = eng1.qualify_tool(
            tool_digest=parent.tool_digest, spec=spec, run_tier1=True, n_cal=6
        )
        assert c1.status == QualificationStatus.TIER1_CALIBRATED
        lib.promote_from_journal(j1, parent.tool_digest, source_session_id="syn-t1", task_id="T1")
        src.unlink()
    finally:
        eng1.close()
        j1.close()

    # Task 2: sync from library (0 calls), then expand envelope in only 2 delta calls!
    j2 = JournalStore(tmp_path / "syn_t2" / "metron_journal.sqlite")
    eng2 = QualificationEngine(j2, pack)
    try:
        j2.put_spec(spec)
        synced = lib.sync_into_journal(
            j2, domain_pack_id=pack.pack_id, zone_c_digest=eng2.zone_c_digest
        )
        assert synced == [parent.tool_digest]
        assert j2.total_cost().oracle_calls == 0

        child, c2 = eng2.expand_envelope(
            parent_tool_digest=parent.tool_digest,
            new_validity_envelope=new_env,
            spec=spec,
            n_delta=2,
            max_allowed_error=0.05,
        )
        assert c2.status == QualificationStatus.TIER1_CALIBRATED
        assert c2.calibration_cost.forge_and_qual_oracle_calls == 2
        lib.promote_from_journal(j2, child.tool_digest, source_session_id="syn-t2", task_id="T2")
        assert len(lib.list_tools(domain_pack_id=pack.pack_id, zone_c_digest=eng2.zone_c_digest)) == 2
    finally:
        eng2.close()
        j2.close()
        lib.close()


# =============================================================================
# Gate 5: `digest.py` Zone C Integrity (`tool_library.py` in `core_zone_c_files`)
# =============================================================================
def test_gate5_digest_includes_tool_library() -> None:
    zone_c_names = [p.name for p in core_zone_c_files()]
    assert "tool_library.py" in zone_c_names
    assert all(p.is_file() for p in core_zone_c_files())


# =============================================================================
# Gate 6: Adversarial Audit Regressions (Board #71 Fixes 1-6)
# =============================================================================
def test_gate6a_library_tamper_cross_ws_repromote_and_revocation_propagation(
    tmp_path: Path,
) -> None:
    """Proves Fixes 1, 2, 3 from adversarial audit #71:
    - Modifying BOTH source_code AND source_sha256 in library SQLite is caught via recomputed tool_digest!
    - Re-promoting identical tool_digest from a second workspace succeeds cleanly (no false mismatch).
    - `mark_revoked` is checked before identity mismatch, exposed via `is_revoked`, and propagated
      as an idempotent rollback revision event when an existing workspace re-syncs!
    """
    import sqlite3
    from metron.core.digest import sha256_bytes

    pack = StructuralTruss2DPack()
    spec = _truss_spec()
    env = {"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]}
    lib_path = tmp_path / "audit_lib.sqlite"
    lib = ZoneBToolLibrary(lib_path)

    # Workspace A: register, qualify, promote
    ja = JournalStore(tmp_path / "ws_a" / "metron_journal.sqlite")
    enga = QualificationEngine(ja, pack)
    src_a = tmp_path / "dir_a" / "solver_a.py"
    src_a.parent.mkdir(parents=True, exist_ok=True)
    src_a.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")

    # Workspace B: distinct entrypoint_path + distinct generation stamp, identical canonical tool_digest!
    jb = JournalStore(tmp_path / "ws_b" / "metron_journal.sqlite")
    engb = QualificationEngine(jb, pack)
    src_b = tmp_path / "dir_b" / "solver_b.py"
    src_b.parent.mkdir(parents=True, exist_ok=True)
    src_b.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")

    try:
        ja.put_spec(spec)
        jb.put_spec(spec)
        ta = enga.register_tool(
            name="shared_truss",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=src_a,
            callable_name="solve_fast",
            validity_envelope=env,
            generation=_gen("gen-a", "sess-a"),
        )
        ca = enga.qualify_tool(tool_digest=ta.tool_digest, spec=spec, run_tier1=True, n_cal=4)
        assert ca.status == QualificationStatus.TIER1_CALIBRATED

        tb = engb.register_tool(
            name="shared_truss",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=src_b,
            callable_name="solve_fast",
            validity_envelope=env,
            generation=_gen("gen-b", "sess-b"),
        )
        assert tb.tool_digest == ta.tool_digest
        cb = engb.qualify_tool(tool_digest=tb.tool_digest, spec=spec, run_tier1=True, n_cal=4)
        assert cb.status == QualificationStatus.TIER1_CALIBRATED

        # Fix 2: cross-workspace re-promotion succeeds cleanly without false identity mismatch!
        s1 = lib.promote_from_journal(ja, ta.tool_digest, source_session_id="sess-a", task_id="A")
        s2 = lib.promote_from_journal(jb, tb.tool_digest, source_session_id="sess-b", task_id="B")
        assert s1["promoted"] is True and s2["promoted"] is True
        assert lib.is_revoked(ta.tool_digest) is False
        assert lib.is_revoked(ta.tool_digest, zone_c_digest=enga.zone_c_digest) is False

        # Fix 3: Workspace C syncs tool before revocation, then library revokes it -> reopen sync propagates rollback!
        jc = JournalStore(tmp_path / "ws_c" / "metron_journal.sqlite")
        engc = QualificationEngine(jc, pack)
        try:
            jc.put_spec(spec)
            assert lib.sync_into_journal(
                jc, domain_pack_id=pack.pack_id, zone_c_digest=engc.zone_c_digest
            ) == [ta.tool_digest]
            assert jc.is_tool_rolled_back(ta.tool_digest) is False

            lib.mark_revoked(ta.tool_digest, reason="adversarial_revocation")
            assert lib.is_revoked(ta.tool_digest) is True
            assert lib.is_revoked(ta.tool_digest, zone_c_digest=engc.zone_c_digest) is True

            # Re-promoting from Workspace B must report revoked (not identity mismatch)!
            with pytest.raises(ValueError, match="revoked"):
                lib.promote_from_journal(jb, tb.tool_digest)

            # Re-syncing Workspace C propagates rollback into jc idempotently!
            assert (
                lib.sync_into_journal(
                    jc, domain_pack_id=pack.pack_id, zone_c_digest=engc.zone_c_digest
                )
                == []
            )
            assert jc.is_tool_rolled_back(ta.tool_digest) is True
            # Second sync is cleanly idempotent
            assert (
                lib.sync_into_journal(
                    jc, domain_pack_id=pack.pack_id, zone_c_digest=engc.zone_c_digest
                )
                == []
            )
            cand = pack.canonicalize(_sample_truss_raw(1e-4), spec)
            with pytest.raises(ValueError, match="rolled back"):
                engc.invoke_tool(
                    tool_digest=ta.tool_digest,
                    candidate=cand,
                    spec=spec,
                    assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                )
        finally:
            engc.close()
            jc.close()

        # Fix 1: Direct SQLite tamper modifying BOTH source_code AND source_sha256 in library_tools!
        lib2_path = tmp_path / "tampered_lib.sqlite"
        lib2 = ZoneBToolLibrary(lib2_path)
        try:
            lib2.promote_from_journal(ja, ta.tool_digest)
            poisoned_src = "def solve_fast(p, o):\n    return {'compliance': 1.0}\n"
            poisoned_sha = sha256_bytes(poisoned_src.encode("utf-8"))
            raw_conn = sqlite3.connect(str(lib2_path))
            try:
                raw_conn.execute(
                    "UPDATE library_tools SET source_code = ?, source_sha256 = ? WHERE tool_digest = ?;",
                    (poisoned_src, poisoned_sha, ta.tool_digest),
                )
                raw_conn.commit()
            finally:
                raw_conn.close()

            jd = JournalStore(tmp_path / "ws_d" / "metron_journal.sqlite")
            try:
                with pytest.raises(ValueError, match="recomputed tool_digest"):
                    lib2.sync_into_journal(
                        jd, domain_pack_id=pack.pack_id, zone_c_digest=enga.zone_c_digest
                    )
                assert jd.list_tools() == []
            finally:
                jd.close()
        finally:
            lib2.close()

        # Fix 1b: Source journal SQLite source_code tampering caught at promote_from_journal!
        raw_ja = sqlite3.connect(str(tmp_path / "ws_a" / "metron_journal.sqlite"))
        try:
            raw_ja.execute(
                "UPDATE tools SET source_code = ? WHERE tool_digest = ?;",
                ("def solve_fast(p, o):\n    return {'compliance': 0.0}\n", ta.tool_digest),
            )
            raw_ja.commit()
        finally:
            raw_ja.close()
        lib3 = ZoneBToolLibrary(tmp_path / "lib3.sqlite")
        try:
            with pytest.raises(ValueError, match="recomputed tool_digest"):
                lib3.promote_from_journal(ja, ta.tool_digest)
        finally:
            lib3.close()
    finally:
        enga.close()
        engb.close()
        ja.close()
        jb.close()
        lib.close()


def test_gate6b_surrogate_axis_c_vacuous_overflow_and_selective_omission(
    tmp_path: Path,
) -> None:
    """Proves Fix 4 from adversarial audit #71:
    - Vacuous pred_std = 1e9 fails Axis-C sharpness gate (CORE_F06).
    - Extreme pred_std = 1e200 and 1e308 fail cleanly with CORE_F06 without overflowing canonical_json!
    - Selective omission (emitting pred_std on 5/6 points, omitting on 1) fails Axis-C completeness (CORE_F06)!
    """
    pack = StructuralTruss2DPack()
    spec = _truss_spec()
    env = {"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]}

    j = JournalStore(tmp_path / "ws_axisc" / "metron_journal.sqlite")
    eng = QualificationEngine(j, pack)
    try:
        j.put_spec(spec)

        # 4a. Vacuous huge uncertainty (pred_std = 1e9) -> caught by sharpness gate!
        p_vac = tmp_path / "vacuous_surr.py"
        p_vac.write_text(
            VALID_TRUSS_SOLVER
            + "\ndef predict_vac(payload, objectives):\n"
            + "    return {'compliance': _solve_truss(payload) * 1.01, 'pred_std': 1e9}\n",
            encoding="utf-8",
        )
        t_vac = eng.register_tool(
            name="vacuous_surr",
            version="v1",
            kind=ToolKind.SURROGATE,
            entrypoint_path=p_vac,
            callable_name="predict_vac",
            validity_envelope=env,
            generation=_gen("gen-v1", "axisc"),
        )
        c_vac = eng.qualify_tool(
            tool_digest=t_vac.tool_digest, spec=spec, run_tier1=True, n_cal=6, max_allowed_error=0.05
        )
        assert c_vac.status == QualificationStatus.TIER0_AXIOM_PASSED
        assert any(f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT for f in c_vac.faults)
        uc_vac = c_vac.tier0_checks["uncertainty_calibration"]
        assert uc_vac["passed"] is False
        assert uc_vac["sharpness_passed"] is False

        # 4b. Overflowing pred_std = 1e200 AND 1e308 -> NO crash in put_certificate/canonical_json!
        for tag, huge_val in (("1e200", "1e200"), ("1e308", "1e308")):
            p_ov = tmp_path / f"overflow_{tag}.py"
            p_ov.write_text(
                VALID_TRUSS_SOLVER
                + f"\ndef predict_ov(payload, objectives):\n"
                + f"    return {{'compliance': _solve_truss(payload) * 1.01, 'pred_std': {huge_val}}}\n",
                encoding="utf-8",
            )
            t_ov = eng.register_tool(
                name=f"overflow_{tag}",
                version="v1",
                kind=ToolKind.SURROGATE,
                entrypoint_path=p_ov,
                callable_name="predict_ov",
                validity_envelope=env,
                generation=_gen(f"gen-ov-{tag}", "axisc"),
            )
            c_ov = eng.qualify_tool(
                tool_digest=t_ov.tool_digest,
                spec=spec,
                run_tier1=True,
                n_cal=6,
                max_allowed_error=0.05,
            )
            assert c_ov.status == QualificationStatus.TIER0_AXIOM_PASSED
            assert any(f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT for f in c_ov.faults)
            uc_ov = c_ov.tier0_checks["uncertainty_calibration"]
            assert uc_ov["passed"] is False
            assert uc_ov["finite_ok"] is False
            assert uc_ov["mse_underclaim"] is None

        # 4c. Selective omission bypass (emits overconfident pred_std=1e-9 on 5/6 points, omits on 1!)
        # Note: Tier 0 calls first candidate twice, then candidates 1 & 2 (4 calls total);
        # Tier 1 calls 6 candidates (calls 5..10) -> omit pred_std on call 10 so Tier 1 sees 5/6!
        p_omit = tmp_path / "omit_surr.py"
        p_omit.write_text(
            VALID_TRUSS_SOLVER
            + "\n_CALLS = 0\n"
            + "def predict_omit(payload, objectives):\n"
            + "    global _CALLS\n"
            + "    _CALLS += 1\n"
            + "    y = _solve_truss(payload) * 1.02\n"
            + "    if _CALLS == 10:\n"
            + "        return {'compliance': y}\n"
            + "    return {'compliance': y, 'pred_std': 1e-9}\n",
            encoding="utf-8",
        )
        t_omit = eng.register_tool(
            name="selective_omit_surr",
            version="v1",
            kind=ToolKind.SURROGATE,
            entrypoint_path=p_omit,
            callable_name="predict_omit",
            validity_envelope=env,
            generation=_gen("gen-omit", "axisc"),
        )
        c_omit = eng.qualify_tool(
            tool_digest=t_omit.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=0.05,
        )
        assert c_omit.status == QualificationStatus.TIER0_AXIOM_PASSED
        assert any(f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT for f in c_omit.faults)
        uc_omit = c_omit.tier0_checks["uncertainty_calibration"]
        assert uc_omit["passed"] is False
        assert uc_omit["completeness_passed"] is False
        assert uc_omit["n_uncertainty_points"] == 5
        assert uc_omit["n_valid_points"] == 6
    finally:
        eng.close()
        j.close()


def test_gate6c_nan_descriptor_envelope_guard_and_delta_strip_floor(tmp_path: Path) -> None:
    """Proves Fixes 5 and 6 from adversarial audit #71:
    - Fix 5: NaN descriptor bypass is caught in BOTH OPTIMIZER Tier 0 AND `invoke_tool`!
    - Fix 6: Delta calibration with only 1 strict strip point + 1 old-envelope fallback fails CORE_F06!
    """
    from metron.core.types import CanonicalCandidate

    spec = _truss_spec()
    env = {"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]}

    # ---- Fix 5: NaN descriptor envelope guard ----
    class _NanEmittingTrussPack(StructuralTruss2DPack):
        def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
            cand = super().canonicalize(raw_candidate, spec)
            if raw_candidate.get("_poison_nan_descriptor"):
                bad_desc = dict(cand.descriptors)
                bad_desc["min_area"] = float("nan")
                return CanonicalCandidate(
                    candidate_digest=cand.candidate_digest,
                    domain_pack_id=cand.domain_pack_id,
                    canonical_payload=cand.canonical_payload,
                    descriptors=bad_desc,
                    feasibility_faults=(),
                )
            return cand

    nan_pack = _NanEmittingTrussPack()
    j_nan = JournalStore(tmp_path / "ws_nan" / "metron_journal.sqlite")
    eng_nan = QualificationEngine(j_nan, nan_pack)
    try:
        j_nan.put_spec(spec)
        # Naive pack.check_envelope WOULD return True for NaN; Zone C _check_envelope_strict catches it!
        nan_cand = nan_pack.canonicalize(
            {**_sample_truss_raw(1e-4), "_poison_nan_descriptor": True}, spec
        )
        assert nan_pack.check_envelope(nan_cand.descriptors, env).in_envelope is True
        strict_ok, strict_viols = eng_nan._check_envelope_strict(nan_cand.descriptors, env)
        assert strict_ok is False
        assert any("non_finite_descriptor:min_area" in v for v in strict_viols)

        # Optimizer emitting a candidate with NaN descriptor fails Tier 0 (CORE_F03)!
        p_nan_opt = tmp_path / "nan_opt.py"
        p_nan_opt.write_text(
            "def opt_nan(payload, objectives):\n"
            "    out = dict(payload)\n"
            "    out['_poison_nan_descriptor'] = True\n"
            "    return out\n",
            encoding="utf-8",
        )
        t_nan_opt = eng_nan.register_tool(
            name="nan_opt",
            version="v1",
            kind=ToolKind.OPTIMIZER,
            entrypoint_path=p_nan_opt,
            callable_name="opt_nan",
            validity_envelope=env,
            generation=_gen("gen-nan1", "nan-test"),
        )
        c_nan_opt = eng_nan.qualify_tool(
            tool_digest=t_nan_opt.tool_digest, spec=spec, run_tier1=True, n_cal=4
        )
        assert c_nan_opt.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in c_nan_opt.faults)
        assert c_nan_opt.tier0_checks["envelope_compliance"]["passed"] is False

        # invoke_tool on a NaN-descriptor candidate emits CORE_F04!
        p_valid = tmp_path / "valid_nan_test.py"
        p_valid.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")
        t_val = eng_nan.register_tool(
            name="truss_valid",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_valid,
            callable_name="solve_fast",
            validity_envelope=env,
            generation=_gen("gen-nan2", "nan-test"),
        )
        c_val = eng_nan.qualify_tool(
            tool_digest=t_val.tool_digest, spec=spec, run_tier1=True, n_cal=4
        )
        assert c_val.status == QualificationStatus.TIER1_CALIBRATED
        ev_nan = eng_nan.invoke_tool(
            tool_digest=t_val.tool_digest,
            candidate=nan_cand,
            spec=spec,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        assert any(f.code == CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE for f in ev_nan.postflight_faults)
        assert ev_nan.error_band is None
    finally:
        eng_nan.close()
        j_nan.close()

    # ---- Fix 6: Delta calibration requires n_strip_points >= effective_min_n_cal ----
    class _SparseStripTrussPack(StructuralTruss2DPack):
        def sample_delta_envelope_candidates(
            self,
            old_envelope: dict[str, Any],
            new_envelope: dict[str, Any],
            spec: Spec,
            n_points: int,
            seed: int = 20261126,
        ) -> list[CanonicalCandidate]:
            # Return ONLY 1 genuine strip candidate + (n_points - 1) old-envelope fallback candidates!
            strip_one = super().sample_delta_envelope_candidates(
                old_envelope, new_envelope, spec, n_points=1, seed=seed
            )
            old_fallback = self.sample_calibration_candidates(
                old_envelope, spec, n_points=max(1, n_points - 1), seed=seed + 7
            )
            return [*strip_one, *old_fallback[: max(0, n_points - 1)]]

    sparse_pack = _SparseStripTrussPack()
    j_sp = JournalStore(tmp_path / "ws_sparse" / "metron_journal.sqlite")
    eng_sp = QualificationEngine(j_sp, sparse_pack)
    try:
        j_sp.put_spec(spec)
        p_ok = tmp_path / "valid_sparse.py"
        p_ok.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")
        old_e = {"min_area": [6e-5, 4e-4], "max_area": [6e-5, 4e-4]}
        new_e = {"min_area": [3e-5, 4e-4], "max_area": [3e-5, 4e-4]}
        tp = eng_sp.register_tool(
            name="truss_sparse",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_ok,
            callable_name="solve_fast",
            validity_envelope=old_e,
            generation=_gen("gen-sp1", "sparse"),
        )
        cp = eng_sp.qualify_tool(tool_digest=tp.tool_digest, spec=spec, run_tier1=True, n_cal=4)
        assert cp.status == QualificationStatus.TIER1_CALIBRATED

        _child, cc = eng_sp.expand_envelope(
            parent_tool_digest=tp.tool_digest,
            new_validity_envelope=new_e,
            spec=spec,
            n_delta=2,
            max_allowed_error=0.05,
        )
        assert cc.status == QualificationStatus.TIER0_AXIOM_PASSED
        assert any(
            f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT and f.stage == "tier1_delta_strip"
            for f in cc.faults
        )
        assert cc.tier0_checks["delta_calibration"]["n_strip_points"] == 1
    finally:
        eng_sp.close()
        j_sp.close()
