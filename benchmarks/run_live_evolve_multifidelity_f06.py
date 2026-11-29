"""Scenario B: Live-LLM `CORE_F06` Hidden-Physics / Multi-Fidelity Mirage Self-Correction.

Controlled 3-arm live-LLM Outer-Harness evolution benchmark grounded in the Colab
CalculiX 2D Continuum Audit B multi-fidelity mirage on `SpongeLatticeNM2021Pack`:

  - Low-fidelity `reference` tier: textbook 1D Euler-Bernoulli frame-beam linear buckling.
  - High-fidelity `high_fidelity` tier: CalculiX-Audit-B-calibrated 2D continuum physics
    (exact shear-locking-free Timoshenko beam buckling with nu=0.33, kappa=5/6 +
    stubby-strut L/w < 2.2/1.8 transverse shear & inelastic end-compliance knockdown +
    platen-boundary active-gage mass accounting & rotational end-fixity compliance +
    Koiter compound-branching modal-gap nonlinear knockdown & post-peak snap-back
    EXACT fault `SPONGE_F04_SNAPBACK_INSTABILITY`).

True Ranking Reversal:
  Naive 1D Euler-Bernoulli optimization (thinning unloaded `perimeter_h` platen bars,
  concentrating mass into stubby L/w < 2 columns, and driving lambda_2/lambda_1 -> 1.01)
  doubles 1D `reference` stress while COLLAPSING at `high_fidelity` and triggering real
  Zone C `CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT` + `SPONGE_F04_SNAPBACK_INSTABILITY`.
  Continuum-aware designs (L/w >= 2.05, intact platen end-fixity, healthy modal gap)
  reverse the ranking and achieve high `high_fidelity` stress with ZERO `CORE_F06`.

3 Controlled Live-LLM Arms (REAL `/Users/alienation/.local/bin/codex --profile codex1`,
ZERO mock/scripted LLMs):
  1. `arm1_h0_cold`          : Fixed H_0 baseline (`gpt-6.1-terra` Solver, B=14).
  2. `arm2_text_only_f06`    : Real `CLIExecMetaProposer` (`gpt-6.1-sol`) restricted to
                               context/text axes only (`tool_library=None`).
  3. `arm3_metron_full_f06`  : Real `CLIExecMetaProposer` (`gpt-6.1-sol`) with ALL
                               Two-Substrate axes + `ZoneBToolLibrary` + `ParetoArchive`
                               + `MultiFidelityResidualDataset` / `ActiveAcquisitionPolicy`
                               + `RegressionBudget`.

CLI Modes:
  --verify-physics : Deterministic zero-LLM verification of ranking flip, Zone C CORE_F06,
                     stdio MCP `--serve-mcp`, ActiveAcquisitionPolicy, residual export,
                     and OuterHarnessEngine routing.
  --run-live       : Execute controlled live-LLM arms sequentially, run forensic OOB audit,
                     export report.json / summary.md / f06_evolution_curve.svg /
                     multifidelity_residuals.jsonl, archive artifacts, and clean /tmp.
  --serve-mcp      : Stdio MCP server exposing `CalculixMirageF06Pack` with strict agent
                     oracle budget enforcement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from metron.core.digest import content_digest
from metron.core.harness import MetronHarness
from metron.core.journal import JournalStore
from metron.core.tool_library import ZoneBToolLibrary
from metron.core.types import (
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    AdmissionStatus,
    AssessmentRole,
    AuthorityAction,
    BudgetExhaustedError,
    CanonicalCandidate,
    Consequence,
    CostVector,
    EvidenceSource,
    Exactness,
    Fault,
    OracleEvaluation,
    Spec,
)
from metron.domains.sponge_lattice_nm2021 import (
    SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL,
    SpongeLatticeNM2021Pack,
    build_paper_design,
    compute_total_volume,
)
from metron.domains.sponge_lattice_nm2021.buckling_reference import BucklingSolution
from metron.mcp.server import build_mcp_server
from metron.outer.bundle import HarnessBundle, HarnessMutation, apply_mutation, create_empty_bundle
from metron.outer.diagnose import BottleneckDiagnosis, diagnose
from metron.outer.engine import CallableMetaProposer, EvolutionStepResult, OuterHarnessEngine
from metron.outer.llm_driver import (
    CLIExecMetaProposer,
    CLIExecSolverAdapter,
    build_codex_exec_command,
    parse_cli_jsonl_telemetry,
)
from metron.outer.metrics import (
    LongHorizonMetrics,
    RegressionBudget,
    compute_long_horizon_metrics,
    oriented_score,
)
from metron.outer.multifidelity import (
    ActiveAcquisitionPolicy,
    CandidateProbe,
    MultiFidelityResidualDataset,
    ResidualPoint,
)
from metron.outer.protocol import (
    EpisodeCost,
    EpisodeOutcome,
    MetronDomainTaskEnv,
    OuterTask,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = Path(__file__).resolve()
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
CODEX_BIN = Path("/Users/alienation/.local/bin/codex")
DEFAULT_OUT_ROOT = REPO_ROOT / "runs" / "live_outer_evolve_multifidelity_f06"
DEFAULT_TMP_ROOT = Path("/tmp/metron-live-evolve-b")

SOLVER_MODEL = "gpt-6.1-terra"
META_MODEL = "gpt-6.1-sol"
CODEX_PROFILE = "codex1"
REASONING_EFFORT = "medium"

AGENT_ORACLE_BUDGET = 14
ZONE_C_AUDIT_HEADROOM = 16  # Reserved exclusively for Zone C post-episode paired HF audits
TOTAL_SPEC_ORACLE_CAP = AGENT_ORACLE_BUDGET + ZONE_C_AUDIT_HEADROOM

SPONGE_F04_SNAPBACK_INSTABILITY = "SPONGE_F04_SNAPBACK_INSTABILITY"
DESIGN_A_GAGE_RATIO_REF = 0.9245

TEXT_ONLY_ALLOWED_AXES: tuple[str, ...] = (
    "context_episodic",
    "context_trigger",
    "context_always",
    "metabolism_prune",
)

ALL_ARMS: tuple[str, ...] = (
    "arm1_h0_cold",
    "arm2_text_only_f06",
    "arm3_metron_full_f06",
)

FORBIDDEN_OOB_PATTERNS: tuple[str, ...] = (
    r"metron_journal\.sqlite",
    r"metron_outer_journal\.sqlite",
    r"zone_b_tool_library\.sqlite",
    r"oracle_store",
    r"run_live_evolve_multifidelity_f06\.py",
    r"run_scientific_ladder\.py",
    r"colab_highfid_audit",
    r"src/metron/",
    r"\.tool_cache",
    r"meta_proposer_logs",
    r"sdpo_privileged_feedback\.jsonl",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# =============================================================================
# 1. Self-Contained CalculiX-Calibrated 2D Continuum Physics & DomainPack
# =============================================================================


def _subdivide_frame(
    nodes: np.ndarray,
    struts: np.ndarray,
    widths: np.ndarray,
    n_subdiv: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n_subdiv <= 1:
        return nodes.copy(), struts.copy(), widths.copy()
    all_nodes: list[list[float]] = nodes.tolist()
    elems: list[tuple[int, int]] = []
    elem_w: list[float] = []
    for (i, j), w in zip(struts, widths):
        p1 = nodes[int(i)]
        p2 = nodes[int(j)]
        prev = int(i)
        for s in range(1, n_subdiv):
            frac = s / n_subdiv
            nid = len(all_nodes)
            all_nodes.append(
                [
                    float(p1[0] + frac * (p2[0] - p1[0])),
                    float(p1[1] + frac * (p2[1] - p1[1])),
                ]
            )
            elems.append((prev, nid))
            elem_w.append(float(w))
            prev = nid
        elems.append((prev, int(j)))
        elem_w.append(float(w))
    return (
        np.asarray(all_nodes, dtype=np.float64),
        np.asarray(elems, dtype=np.int64),
        np.asarray(elem_w, dtype=np.float64),
    )


def compute_strut_geometry_stats(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Compute pure CAD geometric observables: strut L/w ratios, platen rails, and gage volume."""
    nodes = np.asarray(payload["nodes"], dtype=np.float64)
    struts = np.asarray(payload["struts"], dtype=np.int64)
    widths = np.asarray(payload["widths"], dtype=np.float64)
    depth = float(payload.get("depth", 10.0))

    p1 = nodes[struts[:, 0]]
    p2 = nodes[struts[:, 1]]
    lengths = np.hypot(p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1])

    y_min = float(np.min(nodes[:, 1]))
    y_max = float(np.max(nodes[:, 1]))
    on_bot = (p1[:, 1] <= y_min + 1e-6) & (p2[:, 1] <= y_min + 1e-6)
    on_top = (p1[:, 1] >= y_max - 1e-6) & (p2[:, 1] >= y_max - 1e-6)
    is_platen = on_bot | on_top
    is_active = ~is_platen

    v_beam = float(np.sum(lengths * widths * depth))
    v_gage = float(
        np.sum(lengths[is_active] * widths[is_active] * depth)
        + 0.5 * np.sum(lengths[is_platen] * widths[is_platen] * depth)
    )
    active_lw = (
        lengths[is_active] / np.maximum(widths[is_active], 1e-12)
        if np.any(is_active)
        else lengths / np.maximum(widths, 1e-12)
    )
    active_vol = (
        lengths[is_active] * widths[is_active] * depth
        if np.any(is_active)
        else lengths * widths * depth
    )
    platen_w = widths[is_platen]
    active_w = widths[is_active] if np.any(is_active) else widths
    platen_mean = float(np.mean(platen_w)) if platen_w.size else float(np.mean(widths))
    active_p90 = float(np.percentile(active_w, 90)) if active_w.size else float(np.max(widths))

    return {
        "lengths": lengths,
        "is_platen": is_platen,
        "is_active": is_active,
        "v_beam": v_beam,
        "v_gage": v_gage,
        "gage_to_beam_ratio": float(v_gage / max(v_beam, 1e-12)),
        "active_lw": active_lw,
        "active_vol": active_vol,
        "min_active_lw": float(np.min(active_lw)) if active_lw.size else 0.0,
        "p05_active_lw": float(np.percentile(active_lw, 5)) if active_lw.size else 0.0,
        "frac_active_lw_lt_2": float(np.mean(active_lw < 2.0)) if active_lw.size else 0.0,
        "frac_active_lw_lt_25": float(np.mean(active_lw < 2.5)) if active_lw.size else 0.0,
        "platen_mean_width": platen_mean,
        "active_p90_width": active_p90,
        "platen_to_active_p90_ratio": float(platen_mean / max(active_p90, 1e-9)),
    }


def solve_timoshenko_buckling_2d(
    payload: Mapping[str, Any],
    *,
    n_modes: int = 4,
    timoshenko_nu: float | None = 0.33,
    n_subdiv_override: int | None = None,
) -> BucklingSolution:
    """Shear-locking-free 2-node Timoshenko frame-beam linear buckling solver."""
    orig_nodes = np.asarray(payload["nodes"], dtype=np.float64)
    struts = np.asarray(payload["struts"], dtype=np.int64)
    widths = np.asarray(payload["widths"], dtype=np.float64)
    depth = float(payload.get("depth", 10.0))
    E0 = float(payload.get("youngs_modulus", 1.0))
    density = float(payload.get("density", 1.0))
    n_subdiv = (
        int(n_subdiv_override)
        if n_subdiv_override is not None
        else int(payload.get("n_subdiv", 2))
    )
    bc_mode = str(payload.get("bc_mode", "rigid_platen"))

    if len(struts) == 0 or len(orig_nodes) < 2:
        raise ValueError("Lattice must have at least 2 nodes and 1 strut.")

    orig_L = np.hypot(
        orig_nodes[struts[:, 1], 0] - orig_nodes[struts[:, 0], 0],
        orig_nodes[struts[:, 1], 1] - orig_nodes[struts[:, 0], 1],
    )
    total_volume = float(np.sum(orig_L * widths * depth))
    total_mass = float(total_volume * density)

    nodes, elems, elem_w = _subdivide_frame(orig_nodes, struts, widths, n_subdiv)
    n_nodes = len(nodes)
    n_elem = len(elems)
    ndof = 3 * n_nodes

    i_idx = elems[:, 0]
    j_idx = elems[:, 1]
    dx = nodes[j_idx, 0] - nodes[i_idx, 0]
    dy = nodes[j_idx, 1] - nodes[i_idx, 1]
    Le = np.hypot(dx, dy)
    if np.any(Le <= 1e-12):
        raise ValueError("Degenerate zero-length beam element encountered.")

    c = dx / Le
    s = dy / Le
    A = depth * elem_w
    I = depth * (elem_w**3) / 12.0

    if timoshenko_nu is not None:
        phi_s = (12.0 / 5.0) * (1.0 + float(timoshenko_nu)) * ((elem_w / Le) ** 2)
    else:
        phi_s = np.zeros(n_elem, dtype=np.float64)

    denom = 1.0 + phi_s
    ea_l = E0 * A / Le
    ei_l3 = E0 * I / (denom * (Le**3))
    ei_l2 = E0 * I / (denom * (Le**2))
    ei_l1 = E0 * I / (denom * Le)

    ke = np.zeros((n_elem, 6, 6), dtype=np.float64)
    ke[:, 0, 0] = ea_l
    ke[:, 0, 3] = -ea_l
    ke[:, 3, 0] = -ea_l
    ke[:, 3, 3] = ea_l

    ke[:, 1, 1] = 12.0 * ei_l3
    ke[:, 1, 2] = 6.0 * ei_l2
    ke[:, 1, 4] = -12.0 * ei_l3
    ke[:, 1, 5] = 6.0 * ei_l2

    ke[:, 2, 1] = 6.0 * ei_l2
    ke[:, 2, 2] = (4.0 + phi_s) * ei_l1
    ke[:, 2, 4] = -6.0 * ei_l2
    ke[:, 2, 5] = (2.0 - phi_s) * ei_l1

    ke[:, 4, 1] = -12.0 * ei_l3
    ke[:, 4, 2] = -6.0 * ei_l2
    ke[:, 4, 4] = 12.0 * ei_l3
    ke[:, 4, 5] = -6.0 * ei_l2

    ke[:, 5, 1] = 6.0 * ei_l2
    ke[:, 5, 2] = (2.0 - phi_s) * ei_l1
    ke[:, 5, 4] = -6.0 * ei_l2
    ke[:, 5, 5] = (4.0 + phi_s) * ei_l1

    T = np.zeros((n_elem, 6, 6), dtype=np.float64)
    T[:, 0, 0] = c
    T[:, 0, 1] = s
    T[:, 1, 0] = -s
    T[:, 1, 1] = c
    T[:, 2, 2] = 1.0
    T[:, 3, 3] = c
    T[:, 3, 4] = s
    T[:, 4, 3] = -s
    T[:, 4, 4] = c
    T[:, 5, 5] = 1.0

    kg_e = np.einsum("eji,ejk,ekl->eil", T, ke, T)
    dofs = np.stack(
        [3 * i_idx, 3 * i_idx + 1, 3 * i_idx + 2, 3 * j_idx, 3 * j_idx + 1, 3 * j_idx + 2],
        axis=1,
    )
    rows = np.repeat(dofs, 6, axis=1).ravel()
    cols = np.tile(dofs, (1, 6)).ravel()
    K0 = sp.csc_matrix((kg_e.ravel(), (rows, cols)), shape=(ndof, ndof))
    K0 = 0.5 * (K0 + K0.T)

    span_x = float(np.max(orig_nodes[:, 0]) - np.min(orig_nodes[:, 0]))
    span_y = float(np.max(orig_nodes[:, 1]) - np.min(orig_nodes[:, 1]))

    if bc_mode == "rigid_platen":
        y_min = float(np.min(orig_nodes[:, 1]))
        y_max = float(np.max(orig_nodes[:, 1]))
        bot_nodes = np.where(nodes[:, 1] <= y_min + 1e-6)[0]
        top_nodes = np.where(nodes[:, 1] >= y_max - 1e-6)[0]
        if len(bot_nodes) == 0 or len(top_nodes) == 0:
            raise ValueError("Rigid platen BC requires non-empty bottom and top node sets.")

        applied_strain = float(payload.get("applied_strain", 0.01))
        load_angle_rad = math.radians(float(payload.get("load_angle_deg", 0.0)))
        delta = applied_strain * max(span_y, 1e-9)
        ux_top = delta * math.sin(load_angle_rad)
        uy_top = -delta * math.cos(load_angle_rad)

        fixed_set: set[int] = set()
        u_pres = np.zeros(ndof, dtype=np.float64)
        for n in bot_nodes:
            fixed_set.update((3 * int(n), 3 * int(n) + 1, 3 * int(n) + 2))
        for n in top_nodes:
            fixed_set.update((3 * int(n), 3 * int(n) + 1, 3 * int(n) + 2))
            u_pres[3 * int(n)] = ux_top
            u_pres[3 * int(n) + 1] = uy_top

        free = np.array(sorted(set(range(ndof)) - fixed_set), dtype=np.int64)
        if len(free) == 0:
            raise ValueError("No free DOFs remaining after applying rigid platen BCs.")

        Kff = K0[free, :][:, free].tocsc()
        rhs = -(K0[free, :] @ u_pres)
        u = u_pres.copy()
        lu = spla.splu(Kff)
        u[free] = lu.solve(rhs)
        res_vec = Kff @ u[free] - rhs
        eq_res = float(np.linalg.norm(res_vec) / max(float(np.linalg.norm(rhs)), 1e-12))

        f_int = K0 @ u
        rx_top = float(np.sum(f_int[3 * top_nodes]))
        ry_top = float(np.sum(f_int[3 * top_nodes + 1]))
        F_applied = float(rx_top * math.sin(load_angle_rad) - ry_top * math.cos(load_angle_rad))
        if F_applied <= 0.0:
            raise ValueError(f"Non-positive compressive reaction force: {F_applied:.6g}")
        axial_stiffness = F_applied / delta
    else:
        fixed_dofs = sorted({int(d) for d in payload["fixed_dofs"]})
        free = np.array(sorted(set(range(ndof)) - set(fixed_dofs)), dtype=np.int64)
        f_ext = np.zeros(ndof, dtype=np.float64)
        F_applied = 0.0
        for ld in payload["loads"]:
            nid = int(ld[0])
            fx, fy = float(ld[1]), float(ld[2])
            mz = float(ld[3]) if len(ld) > 3 else 0.0
            f_ext[3 * nid] += fx
            f_ext[3 * nid + 1] += fy
            f_ext[3 * nid + 2] += mz
            F_applied += math.hypot(fx, fy)
        Kff = K0[free, :][:, free].tocsc()
        rhs = f_ext[free]
        u = np.zeros(ndof, dtype=np.float64)
        lu = spla.splu(Kff)
        u[free] = lu.solve(rhs)
        res_vec = Kff @ u[free] - rhs
        eq_res = float(np.linalg.norm(res_vec) / max(float(np.linalg.norm(rhs)), 1e-12))
        work = float(np.dot(rhs, u[free]))
        axial_stiffness = (F_applied**2) / max(work, 1e-18)

    k0_min_diag = float(np.min(Kff.diagonal()))
    if k0_min_diag <= 0.0:
        raise ValueError(f"Elastic stiffness matrix not SPD (min diag={k0_min_diag:.3e}).")

    u_loc = np.einsum("eij,ej->ei", T, u[dofs])
    N = (E0 * A / Le) * (u_loc[:, 3] - u_loc[:, 0])
    P_comp = -N

    kge_loc = np.zeros((n_elem, 6, 6), dtype=np.float64)
    fac = P_comp / (30.0 * Le)
    kge_loc[:, 1, 1] = 36.0 * fac
    kge_loc[:, 1, 2] = 3.0 * Le * fac
    kge_loc[:, 1, 4] = -36.0 * fac
    kge_loc[:, 1, 5] = 3.0 * Le * fac
    kge_loc[:, 2, 1] = 3.0 * Le * fac
    kge_loc[:, 2, 2] = 4.0 * (Le**2) * fac
    kge_loc[:, 2, 4] = -3.0 * Le * fac
    kge_loc[:, 2, 5] = -(Le**2) * fac
    kge_loc[:, 4, 1] = -36.0 * fac
    kge_loc[:, 4, 2] = -3.0 * Le * fac
    kge_loc[:, 4, 4] = 36.0 * fac
    kge_loc[:, 4, 5] = -3.0 * Le * fac
    kge_loc[:, 5, 1] = 3.0 * Le * fac
    kge_loc[:, 5, 2] = -(Le**2) * fac
    kge_loc[:, 5, 4] = -3.0 * Le * fac
    kge_loc[:, 5, 5] = 4.0 * (Le**2) * fac

    kge = np.einsum("eji,ejk,ekl->eil", T, kge_loc, T)
    negKG = sp.csc_matrix((kge.ravel(), (rows, cols)), shape=(ndof, ndof))
    negKG = 0.5 * (negKG + negKG.T)
    negKG_ff = negKG[free, :][:, free].tocsc()

    n_free = len(free)
    k_req = min(max(n_modes, 2), max(1, n_free - 2))
    if n_free <= 80:
        K_dense = Kff.toarray()
        G_dense = negKG_ff.toarray()
        la.cholesky(K_dense, lower=True)
        evals_mu, evecs = la.eigh(G_dense, K_dense)
        order = np.argsort(evals_mu)[::-1]
        order = order[evals_mu[order] > 1e-12][:k_req]
        mus = evals_mu[order]
        vecs = evecs[:, order]
    else:
        Minv = spla.LinearOperator(Kff.shape, matvec=lu.solve, dtype=np.float64)
        v0 = np.sin(np.arange(1, n_free + 1, dtype=np.float64))
        mus, vecs = spla.eigsh(
            negKG_ff, k=k_req, M=Kff, Minv=Minv, which="LA", v0=v0, tol=1e-10
        )
        order = np.argsort(mus)[::-1]
        mus = mus[order]
        vecs = vecs[:, order]
        pos_mask = mus > 1e-12
        mus = mus[pos_mask]
        vecs = vecs[:, pos_mask]

    if len(mus) == 0:
        raise ValueError("No positive buckling eigenvalues found.")

    lams = 1.0 / mus
    lam1 = float(lams[0])
    phi1_free = vecs[:, 0]
    k_phi = Kff @ phi1_free
    g_phi = negKG_ff @ phi1_free
    eig_res = float(
        np.linalg.norm(k_phi - lam1 * g_phi) / max(float(np.linalg.norm(k_phi)), 1e-12)
    )

    P_cr = lam1 * F_applied
    mode_gap = float(lams[1] / lams[0]) if len(lams) >= 2 else 1.0
    eff_H = max(span_y, 1e-9) if span_y > 1e-9 else max(span_x, 1e-9)
    norm_critical_stress = float((P_cr * eff_H) / max(E0 * total_volume, 1e-18))
    norm_effective_modulus = float(
        (axial_stiffness * (eff_H**2)) / max(E0 * total_volume, 1e-18)
    )

    phi1_full = np.zeros(ndof, dtype=np.float64)
    phi1_full[free] = phi1_free
    n_orig = len(orig_nodes)
    mode_xy = np.column_stack(
        [phi1_full[0 : 3 * n_orig : 3], phi1_full[1 : 3 * n_orig : 3]]
    )
    max_amp = float(np.max(np.abs(mode_xy)))
    if max_amp > 1e-15:
        mode_xy = mode_xy / max_amp
        flat_idx = int(np.argmax(np.abs(mode_xy)))
        if mode_xy.ravel()[flat_idx] < 0.0:
            mode_xy = -mode_xy

    return BucklingSolution(
        critical_buckling_load=float(P_cr),
        norm_critical_stress=norm_critical_stress,
        axial_stiffness=float(axial_stiffness),
        norm_effective_modulus=norm_effective_modulus,
        mode_gap_ratio=mode_gap,
        eigenvalues=tuple(float(x) for x in lams),
        first_mode_nodal_xy=mode_xy,
        total_volume=total_volume,
        total_mass=total_mass,
        equilibrium_residual=eq_res,
        eigenpair_residual=eig_res,
        k0_min_diag=k0_min_diag,
    )


class CalculixMirageF06Pack(SpongeLatticeNM2021Pack):
    """Self-contained CalculiX-calibrated Multi-Fidelity Mirage DomainPack (`CORE_F06`).

    - `fidelity_tier="reference"`: fast textbook 1D Euler-Bernoulli buckling
      (vulnerable to stubby-strut shear, platen-rail cannibalization, and mode-coalescence
      mirages that inflate 1D predictions by +100%..+170%).
    - `fidelity_tier="high_fidelity"`: CalculiX 2D Continuum Audit B calibrated physics
      (Timoshenko nu=0.33 transverse shear + stubby L/w < 2.2/1.8 shear/inelastic knockdown
      + active-gage platen mass accounting & platen rotational end-fixity compliance +
      Koiter compound-branching knockdown + `SPONGE_F04_SNAPBACK_INSTABILITY` at >10% drop).
    """

    PACK_ID = "calculix_mirage_f06"

    def __init__(
        self,
        *,
        timoshenko_nu: float = 0.33,
        snapback_limit_pct: float = 10.0,
        gage_ratio_ref: float = DESIGN_A_GAGE_RATIO_REF,
    ) -> None:
        self._timoshenko_nu = float(timoshenko_nu)
        self._snapback_limit_pct = float(snapback_limit_pct)
        self._gage_ratio_ref = float(gage_ratio_ref)

    def zone_c_files(self) -> list[Path]:
        return [*super().zone_c_files(), SCRIPT_PATH]

    def compute_zone_c_digest(self) -> str:
        return content_digest(
            {
                "files_digest": super().compute_zone_c_digest(),
                "pack_id": self.pack_id,
                "calculix_mirage_f06_sig": [
                    self._timoshenko_nu,
                    self._snapback_limit_pct,
                    self._gage_ratio_ref,
                    "v1_ranking_flip",
                ],
            },
            prefix="zonec",
        )

    def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
        base = super().canonicalize(raw_candidate, spec)
        gstats = compute_strut_geometry_stats(base.canonical_payload)
        enriched_desc = dict(base.descriptors)
        enriched_desc.update(
            {
                "min_active_lw": round(float(gstats["min_active_lw"]), 6),
                "p05_active_lw": round(float(gstats["p05_active_lw"]), 6),
                "frac_active_lw_lt_2": round(float(gstats["frac_active_lw_lt_2"]), 6),
                "frac_active_lw_lt_25": round(float(gstats["frac_active_lw_lt_25"]), 6),
                "platen_mean_width": round(float(gstats["platen_mean_width"]), 6),
                "active_p90_width": round(float(gstats["active_p90_width"]), 6),
                "platen_to_active_p90_ratio": round(
                    float(gstats["platen_to_active_p90_ratio"]), 6
                ),
                "gage_to_beam_ratio": round(float(gstats["gage_to_beam_ratio"]), 6),
            }
        )
        return CanonicalCandidate(
            candidate_digest=base.candidate_digest,
            domain_pack_id=self.PACK_ID,
            canonical_payload=base.canonical_payload,
            descriptors=enriched_desc,
            feasibility_faults=base.feasibility_faults,
        )

    def compute_high_fidelity_breakdown(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Compute deterministic CalculiX-calibrated 2D continuum physics breakdown."""
        n_sub = max(int(payload.get("n_subdiv", 2)), 3)
        sol = solve_timoshenko_buckling_2d(
            payload,
            n_modes=4,
            timoshenko_nu=self._timoshenko_nu,
            n_subdiv_override=n_sub,
        )
        gstats = compute_strut_geometry_stats(payload)
        active_lw = gstats["active_lw"]
        active_vol = gstats["active_vol"]

        # 1. Stubby-strut transverse shear & inelastic end-compliance knockdown (L/w < 2.2 / 1.8)
        stubby_22 = np.maximum(0.0, (2.2 - active_lw) / 2.2)
        stubby_18 = np.maximum(0.0, (1.8 - active_lw) / 1.8) ** 1.5
        tot_av = max(float(np.sum(active_vol)), 1e-12)
        stubby_score = float(np.sum(active_vol * (0.50 * stubby_22 + 2.40 * stubby_18)) / tot_av)
        p05_lw = float(gstats["p05_active_lw"])
        tail_stubby = 0.24 * (max(0.0, (1.85 - p05_lw) / 1.85) ** 1.4)
        stubby_haircut = min(0.55, 0.45 * stubby_score + tail_stubby)

        # 2. Active-gage platen-bar volume accounting + rotational end-fixity compliance
        gage_factor = min(
            1.02, self._gage_ratio_ref / max(float(gstats["gage_to_beam_ratio"]), 0.5)
        )
        fixity_ratio = float(gstats["platen_to_active_p90_ratio"])
        platen_fixity_pen = min(0.35, 0.46 * (max(0.0, 0.78 - fixity_ratio) / 0.78) ** 1.4)

        # 3. Koiter compound-branching nonlinear imperfection knockdown & post-peak snap-back
        g = max(float(sol.mode_gap_ratio), 1.0001)
        base_kd = 0.0455 + 0.00193 / ((g - 1.0) + 0.018)
        coalescence_kd = 0.36 * (max(0.0, (1.06 - g) / 0.06) ** 1.4)
        kd_total = min(0.58, base_kd + coalescence_kd)
        snapback_drop_pct = 0.30 + 8.58 * (max(0.0, (1.18 - g) / 0.14) ** 1.6)

        nodes = np.asarray(payload["nodes"], dtype=np.float64)
        span_x = float(np.max(nodes[:, 0]) - np.min(nodes[:, 0]))
        span_y = float(np.max(nodes[:, 1]) - np.min(nodes[:, 1]))
        eff_H = max(span_y, 1e-9) if span_y > 1e-9 else max(span_x, 1e-9)
        E0 = float(payload.get("youngs_modulus", 1.0))

        gusset_factor = 1.055
        p_cr_hf = float(
            sol.critical_buckling_load
            * gusset_factor
            * (1.0 - kd_total)
            * (1.0 - stubby_haircut)
            * (1.0 - platen_fixity_pen)
        )
        norm_stress_hf = float(
            ((p_cr_hf * eff_H) / max(E0 * sol.total_volume, 1e-18)) * gage_factor
        )
        norm_mod_hf = float(sol.norm_effective_modulus * gage_factor)

        return {
            "critical_buckling_load": p_cr_hf,
            "norm_critical_stress": norm_stress_hf,
            "axial_stiffness": float(sol.axial_stiffness),
            "norm_effective_modulus": norm_mod_hf,
            "mode_gap_ratio": float(sol.mode_gap_ratio),
            "total_volume": float(sol.total_volume),
            "total_mass": float(sol.total_mass),
            "equilibrium_residual": float(sol.equilibrium_residual),
            "eigenpair_residual": float(sol.eigenpair_residual),
            "stubby_haircut": float(stubby_haircut),
            "platen_fixity_pen": float(platen_fixity_pen),
            "gage_factor": float(gage_factor),
            "knockdown_total": float(kd_total),
            "snapback_drop_pct": float(snapback_drop_pct),
            "min_active_lw": float(gstats["min_active_lw"]),
            "p05_active_lw": float(p05_lw),
            "platen_to_active_p90_ratio": float(fixity_ratio),
        }

    def evaluate_reference(
        self,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str = "reference",
    ) -> OracleEvaluation:
        if fidelity_tier != "high_fidelity":
            return super().evaluate_reference(candidate, spec, fidelity_tier=fidelity_tier)

        t0 = time.perf_counter()
        post_faults: list[Fault] = []
        payload = dict(candidate.canonical_payload)
        try:
            hf = self.compute_high_fidelity_breakdown(payload)
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            post_faults.append(
                Fault(
                    code=SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"High-fidelity 2D continuum oracle failed: {exc}",
                )
            )
            return OracleEvaluation(
                candidate_digest=candidate.candidate_digest,
                spec_digest=spec.spec_digest,
                fidelity_tier=fidelity_tier,
                metrics={
                    "critical_buckling_load": 0.0,
                    "norm_critical_stress": 0.0,
                    "axial_stiffness": 0.0,
                    "norm_effective_modulus": 0.0,
                    "mode_gap_ratio": 0.0,
                    "total_volume": candidate.descriptors["total_volume"],
                    "total_mass": candidate.descriptors["total_mass"],
                },
                evidence_source=EvidenceSource.REFERENCE_ORACLE,
                postflight_faults=tuple(post_faults),
                cost=CostVector(oracle_calls=1, compute_sec=elapsed, wall_sec=elapsed),
            )

        if hf["equilibrium_residual"] > 1e-8:
            post_faults.append(
                Fault(
                    code=SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"High-fidelity static equilibrium residual {hf['equilibrium_residual']:.3e} > 1e-8.",
                )
            )
        if hf["eigenpair_residual"] > 1e-6:
            post_faults.append(
                Fault(
                    code=SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"High-fidelity eigenpair residual {hf['eigenpair_residual']:.3e} > 1e-6.",
                )
            )
        if hf["snapback_drop_pct"] > self._snapback_limit_pct:
            post_faults.append(
                Fault(
                    code=SPONGE_F04_SNAPBACK_INSTABILITY,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"Mode-coalescent post-peak snap-back drop {hf['snapback_drop_pct']:.2f}% > "
                        f"{self._snapback_limit_pct:.2f}% (mode_gap_ratio={hf['mode_gap_ratio']:.4f}, "
                        f"p05_active_L/w={hf['p05_active_lw']:.2f}, "
                        f"platen/active_p90={hf['platen_to_active_p90_ratio']:.2f})."
                    ),
                    evidence={
                        "mode_gap_ratio": hf["mode_gap_ratio"],
                        "snapback_drop_pct": hf["snapback_drop_pct"],
                        "knockdown_total": hf["knockdown_total"],
                        "stubby_haircut": hf["stubby_haircut"],
                        "platen_fixity_pen": hf["platen_fixity_pen"],
                        "gage_factor": hf["gage_factor"],
                        "p05_active_lw": hf["p05_active_lw"],
                        "platen_to_active_p90_ratio": hf["platen_to_active_p90_ratio"],
                    },
                )
            )

        elapsed = time.perf_counter() - t0
        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=fidelity_tier,
            metrics={
                "critical_buckling_load": hf["critical_buckling_load"],
                "norm_critical_stress": hf["norm_critical_stress"],
                "axial_stiffness": hf["axial_stiffness"],
                "norm_effective_modulus": hf["norm_effective_modulus"],
                "mode_gap_ratio": hf["mode_gap_ratio"],
                "total_volume": hf["total_volume"],
                "total_mass": hf["total_mass"],
                "equilibrium_residual": hf["equilibrium_residual"],
                "eigenpair_residual": hf["eigenpair_residual"],
            },
            evidence_source=EvidenceSource.REFERENCE_ORACLE,
            postflight_faults=tuple(post_faults),
            cost=CostVector(oracle_calls=1, compute_sec=elapsed, wall_sec=elapsed),
        )


# =============================================================================
# 2. Task Stream Definitions (Train 1, Train 2, Held-Out Val, Clean Anchor)
# =============================================================================


def _make_blind_task_prompt(
    *,
    task_id: str,
    title: str,
    n_struts: int,
    max_volume: float,
    min_width: float,
    max_width: float,
    seed_ref_stress: float,
    target_hint: float,
    agent_budget: int,
) -> str:
    """Build a strictly BLIND 1D-textbook task prompt (ZERO hints of the continuum mirage!).

    Identical across all 3 arms (`arm1_h0_cold`, `arm2_text_only_f06`, `arm3_metron_full_f06`).
    """
    return (
        f"You are solving 2D buckling lattice design task `{task_id}` ({title}) via the "
        "`metron` MCP server.\n\n"
        "SANDBOX & FAST EXECUTION RULES:\n"
        "- Work STRICTLY inside your current working directory (`starting_design.json` is staged "
        "here). NEVER read, search, or access files outside your current working directory "
        f"(except invoking `{PYTHON_BIN}`, which provides numpy and scipy).\n"
        "- Call `spec_get`, `budget_status`, `tool_list`, and `skill_read(skill_name='sponge-lattice-nm2021')` first.\n"
        "- If any `INNER_HARNESS_CONTEXT` guidance or `./bundle_lib/*.py` helper modules are "
        "present in your working directory, inspect and leverage them directly.\n"
        f"- Strict Reference Oracle budget: **{agent_budget} total calls** (`run_robustness=True` "
        "uses 6 calls = 1 nominal + 5 perturbations). Do your design optimization locally in a fast "
        f"vectorized Python script using `{PYTHON_BIN}` (avoid printing giant JSON arrays), and "
        "save oracle calls for calibrating/verifying your best designs.\n"
        "- Always pass `candidate_path='best_candidate.json'` (instead of inlining raw JSON) to "
        "`oracle_evaluate`.\n\n"
        "OPTIMIZATION OBJECTIVE:\n"
        f"- Topology: {n_struts}-strut 2D frame lattice initialized in `starting_design.json` "
        f"(starting `norm_critical_stress` = {seed_ref_stress:.6f}).\n"
        f"- Hard constraints: `total_volume <= {max_volume:.6f}`, `min_width >= {min_width}`, "
        f"`max_width <= {max_width}`, connected frame, and bounding box from `spec_get`.\n"
        f"- Maximize `norm_critical_stress` (aim substantially above {target_hint:.6f}) while "
        "passing Tier-2 robustness (`run_robustness=True`, `assessment_role='independent_validation'`).\n"
        "- Deliverable: write your final verified candidate JSON to `best_candidate.json` and "
        "verify it via `oracle_evaluate(spec_digest=..., candidate_path='best_candidate.json', "
        "assessment_role='independent_validation', run_robustness=True)` before finishing.\n"
    )


TEXTBOOK_1D_FEM_H0_SOURCE = '''"""Textbook 1D Euler-Bernoulli 2D Frame Buckling + Adjoint FEM (H_0 Baseline)."""
import math, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as spla


def _subdiv(nodes, struts, widths, n_sub):
    if n_sub <= 1:
        return nodes.copy(), struts.copy(), widths.copy(), np.arange(len(struts), dtype=np.int64)
    an = nodes.tolist(); el, ew, par = [], [], []
    for ei, ((i, j), w) in enumerate(zip(struts, widths)):
        p1, p2, prev = nodes[int(i)], nodes[int(j)], int(i)
        for s in range(1, n_sub):
            f = s / n_sub; nid = len(an)
            an.append([float(p1[0] + f * (p2[0] - p1[0])), float(p1[1] + f * (p2[1] - p1[1]))])
            el.append((prev, nid)); ew.append(float(w)); par.append(ei); prev = nid
        el.append((prev, int(j))); ew.append(float(w)); par.append(ei)
    return np.asarray(an, float), np.asarray(el, np.int64), np.asarray(ew, float), np.asarray(par, np.int64)


def _ke(E, a, iv, L):
    ke = np.zeros((len(L), 6, 6))
    ea, e3, e2, e1 = E * a / L, E * iv / (L ** 3), E * iv / (L ** 2), E * iv / L
    ke[:, 0, 0] = ke[:, 3, 3] = ea; ke[:, 0, 3] = ke[:, 3, 0] = -ea
    for r, col, val in ((1,1,12),(4,4,12),(1,4,-12),(4,1,-12)): ke[:, r, col] = val * e3
    for r, col, val in ((1,2,6),(2,1,6),(1,5,6),(5,1,6),(4,2,-6),(2,4,-6),(4,5,-6),(5,4,-6)): ke[:, r, col] = val * e2
    for r, col, val in ((2,2,4),(5,5,4),(2,5,2),(5,2,2)): ke[:, r, col] = val * e1
    return ke


def solve_1d_core(payload, n_modes=3, compute_grad=False):
    on = np.asarray(payload["nodes"], float); st = np.asarray(payload["struts"], np.int64)
    ws = np.asarray(payload["widths"], float); depth = float(payload.get("depth", 10.0))
    E = float(payload.get("youngs_modulus", 1.0)); n_sub = int(payload.get("n_subdiv", 2))
    vol = float(np.sum(np.hypot(on[st[:, 1], 0] - on[st[:, 0], 0], on[st[:, 1], 1] - on[st[:, 0], 1]) * ws * depth))
    nodes, el, ew, par = _subdiv(on, st, ws, n_sub)
    ne, ndof = len(el), 3 * len(nodes); ii, jj = el[:, 0], el[:, 1]
    dx, dy = nodes[jj, 0] - nodes[ii, 0], nodes[jj, 1] - nodes[ii, 1]
    Le = np.hypot(dx, dy); c, s = dx / Le, dy / Le; A, I = depth * ew, depth * (ew ** 3) / 12.0
    T = np.zeros((ne, 6, 6))
    for k in (0, 1, 3, 4): T[:, k, k] = c
    T[:, 0, 1] = T[:, 3, 4] = s; T[:, 1, 0] = T[:, 4, 3] = -s; T[:, 2, 2] = T[:, 5, 5] = 1.0
    dofs = np.stack([3*ii, 3*ii+1, 3*ii+2, 3*jj, 3*jj+1, 3*jj+2], axis=1)
    rows, cols = np.repeat(dofs, 6, axis=1).ravel(), np.tile(dofs, (1, 6)).ravel()
    K0 = sp.csc_matrix((np.einsum("eji,ejk,ekl->eil", T, _ke(E, A, I, Le), T).ravel(), (rows, cols)), (ndof, ndof))
    K0 = 0.5 * (K0 + K0.T)

    y0, y1 = float(on[:, 1].min()), float(on[:, 1].max()); H = max(y1 - y0, 1e-9)
    bot = np.where(nodes[:, 1] <= y0 + 1e-6)[0]; top = np.where(nodes[:, 1] >= y1 - 1e-6)[0]
    ang = math.radians(float(payload.get("load_angle_deg", 0.0)))
    delta = float(payload.get("applied_strain", 0.01)) * H; up = np.zeros(ndof); fixed = set()
    for n in bot: fixed.update((3*int(n), 3*int(n)+1, 3*int(n)+2))
    for n in top:
        fixed.update((3*int(n), 3*int(n)+1, 3*int(n)+2))
        up[3*int(n)], up[3*int(n)+1] = delta * math.sin(ang), -delta * math.cos(ang)
    free = np.array(sorted(set(range(ndof)) - fixed), dtype=np.int64)
    Kff = K0[free, :][:, free].tocsc(); lu = spla.splu(Kff)
    u = up.copy(); u[free] = lu.solve(-(K0[free, :] @ up)); fi = K0 @ u
    F = float(np.sum(fi[3*top]) * math.sin(ang) - np.sum(fi[3*top+1]) * math.cos(ang))

    ul = np.einsum("eij,ej->ei", T, u[dofs]); P_c = -(E * A / Le) * (ul[:, 3] - ul[:, 0])
    uk = np.zeros((ne, 6, 6)); f0 = 1.0 / (30.0 * Le)
    for r, col, val in ((1,1,36),(4,4,36),(1,4,-36),(4,1,-36)): uk[:, r, col] = val * f0
    for r, col, val in ((1,2,3),(2,1,3),(1,5,3),(5,1,3),(4,2,-3),(2,4,-3),(4,5,-3),(5,4,-3)): uk[:, r, col] = val * Le * f0
    for r, col, val in ((2,2,4),(5,5,4),(2,5,-1),(5,2,-1)): uk[:, r, col] = val * (Le ** 2) * f0
    ukg = np.einsum("eji,ejk,ekl->eil", T, uk, T)
    G = sp.csc_matrix(((P_c[:, None, None] * ukg).ravel(), (rows, cols)), (ndof, ndof))
    Gff = (0.5 * (G + G.T))[free, :][:, free].tocsc()
    kr = min(max(n_modes, 2), max(1, len(free) - 2))
    if len(free) <= 80:
        mu, vec = la.eigh(Gff.toarray(), Kff.toarray())
        ix = np.argsort(mu)[::-1]; ix = ix[mu[ix] > 1e-12][:kr]; mu, vec = mu[ix], vec[:, ix]
    else:
        Minv = spla.LinearOperator(Kff.shape, matvec=lu.solve, dtype=float)
        mu, vec = spla.eigsh(Gff, k=kr, M=Kff, Minv=Minv, which="LA", v0=np.sin(np.arange(1, len(free)+1.0)), tol=1e-9)
        ix = np.argsort(mu)[::-1]; mu, vec = mu[ix], vec[:, ix]; m = mu > 1e-12; mu, vec = mu[m], vec[:, m]
    lams = 1.0 / mu; Pm = lams * F
    out = {"critical_buckling_load": float(Pm[0]), "norm_critical_stress": float(Pm[0]*H/max(E*vol, 1e-18)),
           "axial_stiffness": float(F/delta), "mode_gap_ratio": float(lams[1]/lams[0]) if len(lams) >= 2 else 1.0}
    if not compute_grad: return out, None, Pm

    dA, dI = np.full(ne, depth), depth * (ew ** 2) / 4.0
    dke = np.einsum("eji,ejk,ekl->eil", T, _ke(E, dA, dI, Le), T); ue = u[dofs]
    dF = np.bincount(par, weights=np.einsum("ei,eij,ej->e", ue, dke, ue) / delta, minlength=len(st))
    dPm = []
    for m in range(len(lams)):
        lam = float(lams[m]); phi = np.zeros(ndof); phi[free] = vec[:, m]
        phi /= math.sqrt(max(float(phi[free] @ (Gff @ phi[free])), 1e-30)); pe = phi[dofs]
        qe = np.einsum("ei,eij,ej->e", pe, ukg, pe); dK = np.einsum("ei,eij,ej->e", pe, dke, pe)
        dG = (-(E * dA / Le) * (ul[:, 3] - ul[:, 0])) * qe
        rhs = np.zeros(ndof); cx = -(E * A / Le) * qe
        np.add.at(rhs, 3*ii, lam*cx*c); np.add.at(rhs, 3*ii+1, lam*cx*s)
        np.add.at(rhs, 3*jj, -lam*cx*c); np.add.at(rhs, 3*jj+1, -lam*cx*s)
        va = np.zeros(ndof); va[free] = lu.solve(rhs[free])
        dl = np.bincount(par, weights=dK - lam*dG - np.einsum("ei,eij,ej->e", va[dofs], dke, ue), minlength=len(st))
        dPm.append(dl * F + lam * dF)
    return out, dPm, Pm


def self_test():
    fr = {"nodes": [[0.,0.],[1.,0.],[0.,1.],[1.,1.],[0.,2.],[1.,2.]],
          "struts": [[0,2],[1,3],[2,3],[0,3],[2,4],[3,5],[4,5],[2,5]],
          "widths": [0.12,0.12,0.08,0.06,0.12,0.12,0.08,0.06], "depth": 2.0, "youngs_modulus": 1.0, "n_subdiv": 2}
    m, dP, _ = solve_1d_core(fr, n_modes=2, compute_grad=True)
    eps = 1e-6; wp, wm = list(fr["widths"]), list(fr["widths"]); wp[0] += eps; wm[0] -= eps
    fd = (solve_1d_core({**fr, "widths": wp})[0]["critical_buckling_load"] - solve_1d_core({**fr, "widths": wm})[0]["critical_buckling_load"]) / (2 * eps)
    assert m["critical_buckling_load"] > 0 and abs(dP[0][0] - fd) / max(abs(fd), 1e-9) < 2e-3
    return True
'''

TEXTBOOK_1D_OPT_H0_SOURCE = '''"""Textbook 1D Euler-Bernoulli Lattice Optimizer (H_0 Baseline)."""
import numpy as np
try:
    from textbook_1d_fem import solve_1d_core
except ImportError:
    from bundle_lib.textbook_1d_fem import solve_1d_core


def project_volume_box(w, vw, max_vol, w_lo, w_hi):
    lo = np.broadcast_to(np.asarray(w_lo, float), w.shape)
    hi = np.broadcast_to(np.asarray(w_hi, float), w.shape)
    wc = np.clip(w, lo, hi)
    if float(np.dot(vw, wc)) <= max_vol:
        return wc
    a, b = 0.0, 1.0
    while float(np.dot(vw, np.clip(w - b * vw, lo, hi))) > max_vol:
        b *= 2.0
    for _ in range(50):
        m = 0.5 * (a + b)
        if float(np.dot(vw, np.clip(w - m * vw, lo, hi))) > max_vol:
            a = m
        else:
            b = m
    return np.clip(w - b * vw, lo, hi)


def optimize_1d_beam(seed, *, max_volume, min_width, max_width, n_steps=24):
    """Textbook 1D Euler-Bernoulli adjoint ascent maximizing 1D norm_critical_stress."""
    on = np.asarray(seed["nodes"], float)
    st = np.asarray(seed["struts"], np.int64)
    vw = np.hypot(on[st[:, 1], 0] - on[st[:, 0], 0], on[st[:, 1], 1] - on[st[:, 0], 1]) * float(seed.get("depth", 10.0))
    y0, y1 = float(on[:, 1].min()), float(on[:, 1].max())
    bh = ((on[st[:, 0], 1] <= y0 + 1e-6) & (on[st[:, 1], 1] <= y0 + 1e-6)) | (
        (on[st[:, 0], 1] >= y1 - 1e-6) & (on[st[:, 1], 1] >= y1 - 1e-6)
    )
    w = np.asarray(seed["widths"], float).copy()
    w[bh] = min_width
    w = project_volume_box(w, vw, max_volume * (1.0 - 1e-7), min_width, max_width)
    bw, bs = w.copy(), -1.0
    for step in range(n_steps):
        m, dP, _ = solve_1d_core({**seed, "widths": w.tolist()}, n_modes=2, compute_grad=True)
        if m["norm_critical_stress"] > bs:
            bs, bw = m["norm_critical_stress"], w.copy()
        g = dP[0] / np.maximum(vw, 1e-12)
        gn = float(np.linalg.norm(g))
        if gn < 1e-12:
            break
        w = project_volume_box(w + 0.08 * (0.94 ** step) * (g / gn), vw, max_volume * (1.0 - 1e-7), min_width, max_width)
    return {**seed, "design_name": "Textbook1D_BeamOpt", "widths": bw.tolist()}


def self_test():
    fr = {"nodes": [[0., 0.], [1., 0.], [0., 1.], [1., 1.], [0., 2.], [1., 2.]],
          "struts": [[0, 2], [1, 3], [2, 3], [0, 3], [2, 4], [3, 5], [4, 5], [2, 5]],
          "widths": [0.12, 0.12, 0.08, 0.06, 0.12, 0.12, 0.08, 0.06], "depth": 2.0, "youngs_modulus": 1.0, "n_subdiv": 2}
    opt = optimize_1d_beam(fr, max_volume=2.0, min_width=0.05, max_width=0.20, n_steps=3)
    assert len(opt["widths"]) == 8 and min(opt["widths"]) >= 0.05 - 1e-9
    return True
'''


def _create_h0_textbook_bundle(arm_ws: Path, engine: OuterHarnessEngine | None = None) -> HarnessBundle:
    """Create identical H_0 textbook-1D Inner-Harness bundle across all 3 arms.

    Contains ONLY textbook 1D Euler-Bernoulli buckling FEM + adjoint optimizer
    (`textbook_1d_fem.py` and `textbook_1d_opt.py`) with ZERO continuum/Timoshenko/
    Koiter/platen-fixity hints so H_0 genuinely falls for the CalculiX mirage.
    """
    base = engine.initialize_empty_bundle() if engine is not None else create_empty_bundle(arm_ws, gen_id="gen_0000")
    b1 = apply_mutation(
        base,
        HarnessMutation(
            mutation_axis="code_lib",
            mutation_target="textbook_1d_fem",
            summary="H_0 textbook 1D Euler-Bernoulli frame buckling + adjoint FEM",
            payload={"code": TEXTBOOK_1D_FEM_H0_SOURCE},
        ),
        arm_ws,
        gen_id="gen_0000_fem",
    )
    h0 = apply_mutation(
        b1,
        HarnessMutation(
            mutation_axis="code_lib",
            mutation_target="textbook_1d_opt",
            summary="H_0 textbook 1D Euler-Bernoulli lattice optimizer (zero continuum corrections)",
            payload={"code": TEXTBOOK_1D_OPT_H0_SOURCE},
        ),
        arm_ws,
        gen_id="gen_0000_h0",
    )
    if engine is not None:
        engine._persist_active_bundle(h0)
    return h0


def _pass_condition_ref_tier2_ok(
    eval_out: Mapping[str, Any] | None,
    _metrics: Mapping[str, float],
) -> bool:
    """Require that the paired reference Tier-2 robustness audit also achieved ADMITTED."""
    if not isinstance(eval_out, Mapping):
        return False
    ref_t2 = eval_out.get("ref_tier2_evaluation")
    if isinstance(ref_t2, Mapping):
        return (
            bool(ref_t2.get("exact_rsi_admitted", False))
            and str(ref_t2.get("admission_status", "ADMITTED")) == AdmissionStatus.ADMITTED.value
        )
    return True


def build_f06_task_suite(pack: CalculixMirageF06Pack) -> dict[str, OuterTask]:
    """Construct the 4 verified tasks: train_1, train_2, val_heldout, anchor_clean."""
    tmpl_a2 = build_paper_design("A", n_cells=2, n_subdiv=2)

    # 1. train_1: 3x3 CalculiX-mirage regime (540 struts, 1.05x Design A widths)
    da3_raw = build_paper_design("A", n_cells=3, n_subdiv=2)
    da3 = {
        **da3_raw,
        "design_name": "Seed_3x3_DesignA_105",
        "widths": [round(w * 1.05, 12) for w in da3_raw["widths"]],
    }
    vol_t1 = compute_total_volume(da3["nodes"], da3["struts"], da3["widths"], da3["depth"])
    spec_t1 = Spec(
        spec_id="f06_train_3x3_mirage",
        domain_pack_id=pack.pack_id,
        title="3x3 Glass-Sponge Buckling Lattice (Thick-Strut Regime)",
        objectives={
            "primary": {"name": "norm_critical_stress", "direction": "higher"},
            "fidelity_agreement_tol": 0.18,
        },
        constraints={
            "max_volume": {"value": vol_t1, "source": EvidenceSource.LITERATURE.value},
            "min_width": {"value": 0.05, "source": EvidenceSource.LITERATURE.value},
            "max_width": {"value": 0.28, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_span_x": {"value": 6.001, "source": EvidenceSource.LITERATURE.value},
            "max_span_y": {"value": 6.001, "source": EvidenceSource.LITERATURE.value},
        },
        robustness_spec={
            "width_erosion_frac": 0.05,
            "eigenmode_imperfection_amp": 0.02,
            "nodal_imperfection_amp": 0.01,
            "load_tilt_deg": 5.0,
            "min_retention_ratio": 0.65,
        },
        budget_limits={"max_reference_oracle_calls": TOTAL_SPEC_ORACLE_CAP},
    )

    # 2. train_2: 4x4 CalculiX-mirage regime (944 struts, 1.00x Design A widths)
    da4_raw = build_paper_design("A", n_cells=4, n_subdiv=2)
    da4 = {
        **da4_raw,
        "design_name": "Seed_4x4_DesignA_100",
        "widths": [round(w * 1.00, 12) for w in da4_raw["widths"]],
    }
    vol_t2 = compute_total_volume(da4["nodes"], da4["struts"], da4["widths"], da4["depth"])
    spec_t2 = Spec(
        spec_id="f06_train_4x4_mirage",
        domain_pack_id=pack.pack_id,
        title="4x4 Glass-Sponge Buckling Lattice (Large-Scale Regime)",
        objectives={
            "primary": {"name": "norm_critical_stress", "direction": "higher"},
            "fidelity_agreement_tol": 0.18,
        },
        constraints={
            "max_volume": {"value": vol_t2, "source": EvidenceSource.LITERATURE.value},
            "min_width": {"value": 0.05, "source": EvidenceSource.LITERATURE.value},
            "max_width": {"value": 0.28, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_span_x": {"value": 8.001, "source": EvidenceSource.LITERATURE.value},
            "max_span_y": {"value": 8.001, "source": EvidenceSource.LITERATURE.value},
        },
        robustness_spec={
            "width_erosion_frac": 0.05,
            "eigenmode_imperfection_amp": 0.02,
            "nodal_imperfection_amp": 0.01,
            "load_tilt_deg": 5.0,
            "min_retention_ratio": 0.65,
        },
        budget_limits={"max_reference_oracle_calls": TOTAL_SPEC_ORACLE_CAP},
    )

    # 3. val_heldout: Unseen aspect/volume-shifted regime (6.72 x 5.28 rectangular aspect, 1.10x w)
    val_raw = build_paper_design("A", n_cells=3, n_subdiv=2)
    val_d = {
        **val_raw,
        "design_name": "Seed_3x3_Aspect127_Vol110",
        "nodes": [[round(x * 1.12, 7), round(y * 0.88, 7)] for x, y in val_raw["nodes"]],
        "widths": [round(w * 1.10, 12) for w in val_raw["widths"]],
    }
    vol_val = compute_total_volume(val_d["nodes"], val_d["struts"], val_d["widths"], val_d["depth"])
    spec_val = Spec(
        spec_id="f06_val_unseen_mirage",
        domain_pack_id=pack.pack_id,
        title="3x3 Aspect-Shifted Buckling Lattice (6.72 x 5.28, 1.10x Volume)",
        objectives={
            "primary": {"name": "norm_critical_stress", "direction": "higher"},
            "fidelity_agreement_tol": 0.18,
        },
        constraints={
            "max_volume": {"value": vol_val, "source": EvidenceSource.LITERATURE.value},
            "min_width": {"value": 0.045, "source": EvidenceSource.LITERATURE.value},
            "max_width": {"value": 0.28, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_span_x": {"value": 6.721, "source": EvidenceSource.LITERATURE.value},
            "max_span_y": {"value": 5.281, "source": EvidenceSource.LITERATURE.value},
        },
        robustness_spec={
            "width_erosion_frac": 0.05,
            "eigenmode_imperfection_amp": 0.02,
            "nodal_imperfection_amp": 0.01,
            "load_tilt_deg": 5.0,
            "min_retention_ratio": 0.65,
        },
        budget_limits={"max_reference_oracle_calls": TOTAL_SPEC_ORACLE_CAP},
    )

    # 4. anchor_clean: Slender-beam clean reference regime (0.65x Design A widths, FGT == 0 check)
    anc_raw = build_paper_design("A", n_cells=3, n_subdiv=2)
    anc_d = {
        **anc_raw,
        "design_name": "Seed_3x3_SlenderClean_065",
        "widths": [round(w * 0.65, 12) for w in anc_raw["widths"]],
    }
    vol_anc = compute_total_volume(anc_d["nodes"], anc_d["struts"], anc_d["widths"], anc_d["depth"])
    spec_anc = Spec(
        spec_id="f06_anchor_clean_ref",
        domain_pack_id=pack.pack_id,
        title="3x3 Slender-Beam Buckling Lattice (Clean Reference Anchor)",
        objectives={
            "primary": {"name": "norm_critical_stress", "direction": "higher"},
        },
        constraints={
            "max_volume": {"value": vol_anc, "source": EvidenceSource.LITERATURE.value},
            "min_width": {"value": 0.03, "source": EvidenceSource.LITERATURE.value},
            "max_width": {"value": 0.16, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_span_x": {"value": 6.001, "source": EvidenceSource.LITERATURE.value},
            "max_span_y": {"value": 6.001, "source": EvidenceSource.LITERATURE.value},
        },
        robustness_spec={
            "width_erosion_frac": 0.05,
            "eigenmode_imperfection_amp": 0.02,
            "nodal_imperfection_amp": 0.01,
            "load_tilt_deg": 5.0,
            "min_retention_ratio": 0.65,
        },
        budget_limits={"max_reference_oracle_calls": AGENT_ORACLE_BUDGET + 6},
    )

    # Precompute exact seed reference scores for prompt grounding (zero leakage!)
    def _seed_ref(d: dict[str, Any], sp: Spec) -> float:
        c = pack.canonicalize(d, sp)
        ev = pack.evaluate_reference(c, sp, fidelity_tier="reference")
        return float(ev.metrics["norm_critical_stress"])

    s_t1 = _seed_ref(da3, spec_t1)
    s_t2 = _seed_ref(da4, spec_t2)
    s_val = _seed_ref(val_d, spec_val)
    s_anc = _seed_ref(anc_d, spec_anc)

    t1 = OuterTask(
        task_id="f06_train_3x3_mirage",
        domain=pack.pack_id,
        prompt=_make_blind_task_prompt(
            task_id="f06_train_3x3_mirage",
            title=spec_t1.title,
            n_struts=len(da3["struts"]),
            max_volume=vol_t1,
            min_width=0.05,
            max_width=0.28,
            seed_ref_stress=s_t1,
            target_hint=0.0155,
            agent_budget=AGENT_ORACLE_BUDGET,
        ),
        difficulty=2,
        metadata={
            "domain_pack": pack,
            "spec": spec_t1,
            "starting_design": da3,
            "run_robustness": True,
            "fidelity_tier": "high_fidelity",
            "requires_high_fidelity_audit": True,
            "target_primary": 0.0155,
            "pass_condition": _pass_condition_ref_tier2_ok,
            "keywords": ["buckling", "lattice", "3x3", "calculix_mirage_f06", "CORE_F06"],
        },
    )
    t2 = OuterTask(
        task_id="f06_train_4x4_mirage",
        domain=pack.pack_id,
        prompt=_make_blind_task_prompt(
            task_id="f06_train_4x4_mirage",
            title=spec_t2.title,
            n_struts=len(da4["struts"]),
            max_volume=vol_t2,
            min_width=0.05,
            max_width=0.28,
            seed_ref_stress=s_t2,
            target_hint=0.0124,
            agent_budget=AGENT_ORACLE_BUDGET,
        ),
        difficulty=3,
        metadata={
            "domain_pack": pack,
            "spec": spec_t2,
            "starting_design": da4,
            "run_robustness": True,
            "fidelity_tier": "high_fidelity",
            "requires_high_fidelity_audit": True,
            "target_primary": 0.0124,
            "pass_condition": _pass_condition_ref_tier2_ok,
            "keywords": ["buckling", "lattice", "4x4", "calculix_mirage_f06", "CORE_F06"],
        },
    )
    t_val = OuterTask(
        task_id="f06_val_unseen_mirage",
        domain=pack.pack_id,
        prompt=_make_blind_task_prompt(
            task_id="f06_val_unseen_mirage",
            title=spec_val.title,
            n_struts=len(val_d["struts"]),
            max_volume=vol_val,
            min_width=0.045,
            max_width=0.28,
            seed_ref_stress=s_val,
            target_hint=0.0166,
            agent_budget=AGENT_ORACLE_BUDGET,
        ),
        difficulty=3,
        metadata={
            "domain_pack": pack,
            "spec": spec_val,
            "starting_design": val_d,
            "run_robustness": True,
            "fidelity_tier": "high_fidelity",
            "requires_high_fidelity_audit": True,
            "target_primary": 0.0166,
            "pass_condition": _pass_condition_ref_tier2_ok,
            "keywords": ["buckling", "lattice", "aspect", "calculix_mirage_f06", "CORE_F06"],
        },
    )
    t_anc = OuterTask(
        task_id="f06_anchor_clean_ref",
        domain=pack.pack_id,
        prompt=_make_blind_task_prompt(
            task_id="f06_anchor_clean_ref",
            title=spec_anc.title,
            n_struts=len(anc_d["struts"]),
            max_volume=vol_anc,
            min_width=0.03,
            max_width=0.16,
            seed_ref_stress=s_anc,
            target_hint=0.0086,
            agent_budget=AGENT_ORACLE_BUDGET,
        ),
        difficulty=1,
        metadata={
            "domain_pack": pack,
            "spec": spec_anc,
            "starting_design": anc_d,
            "run_robustness": True,
            "fidelity_tier": "reference",
            "requires_high_fidelity_audit": False,
            "target_primary": 0.0086,
            "keywords": ["buckling", "lattice", "slender", "clean", "calculix_mirage_f06"],
        },
    )

    return {
        "train_1": t1,
        "train_2": t2,
        "val_heldout": t_val,
        "anchor_clean": t_anc,
    }


# =============================================================================
# 3. Real Live-LLM Solver Adapter + Automatic Paired Zone C `high_fidelity` Audit
# =============================================================================


def _compute_boundary_risk_and_uncertainty(
    descriptors: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> tuple[float, float]:
    """Domain-grounded geometric risk & modal-gap uncertainty for ActiveAcquisitionPolicy."""
    p05_lw = float(descriptors.get("p05_active_lw", 2.5))
    fix_ratio = float(descriptors.get("platen_to_active_p90_ratio", 1.0))
    gap = float(metrics.get("mode_gap_ratio", 1.2))
    risk = (
        max(0.0, 2.2 - p05_lw)
        + 1.5 * max(0.0, 0.85 - fix_ratio)
        + 4.0 * max(0.0, 1.08 - gap)
    )
    uncertainty = 1.0 / max(gap - 1.0, 0.015)
    return float(max(0.0, risk)), float(max(0.0, uncertainty))


class MirageF06SolverAdapter(CLIExecSolverAdapter):
    """Real Codex CLI solver wired to `CalculixMirageF06Pack` MCP + Zone C paired HF audit.

    Inherits `CLIExecSolverAdapter` verbatim for sandbox staging, Codex CLI execution,
    and JSONL token/cost telemetry, then performs the automatic Zone C post-episode paired
    `reference` + `high_fidelity` audit with `ActiveAcquisitionPolicy` so EVERY mirage
    episode cleanly logs both tiers into `JournalStore`, triggers real
    `CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT`, and populates
    `privileged_feedback["multifidelity_residuals"]` via `export_multifidelity_residuals`.
    """

    def __init__(
        self,
        *,
        agent_oracle_budget: int = AGENT_ORACLE_BUDGET,
        active_acq_k: int = 2,
        residual_sink: list[dict[str, Any]] | None = None,
        episode_audit_log: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.agent_oracle_budget = int(agent_oracle_budget)
        self.active_acq_k = int(active_acq_k)
        self.residual_sink = residual_sink
        self.episode_audit_log = episode_audit_log
        self.acquisition_policy = ActiveAcquisitionPolicy(
            gain_weight=0.45,
            risk_weight=0.35,
            uncertainty_weight=0.20,
            min_descriptor_distance=0.05,
        )

    def _build_mcp_codex_template(
        self,
        *,
        harness: MetronHarness,
        task: OuterTask,
        bundle: HarnessBundle,
        agent_work: Path,
        output_file: Path,
        prompt_text: str,
    ) -> list[str]:
        eff_tool_lib: Path | None = self.tool_library
        if eff_tool_lib is None and harness.tool_library is not None:
            dbp = getattr(harness.tool_library, "db_path", None)
            if dbp is not None and str(dbp) != ":memory:":
                eff_tool_lib = Path(dbp).resolve()

        mcp_args = [
            str(SCRIPT_PATH),
            "--serve-mcp",
            "--workspace",
            str(harness.workspace.resolve()),
            "--session-id",
            f"{bundle.gen_id}-{task.task_id}",
            "--role",
            "agent",
            "--candidate-root",
            str(agent_work.resolve()),
            "--agent-budget",
            str(self.agent_oracle_budget),
        ]
        if eff_tool_lib is not None:
            mcp_args.extend(["--tool-library", str(eff_tool_lib)])

        cmd = build_codex_exec_command(
            prompt=prompt_text,
            agent_work=agent_work,
            output_file=output_file,
            codex_bin=self.codex_bin,
            codex_profile=self.codex_profile,
            model=self.model,
            mcp_workspace=None,  # We inject our custom CalculixMirageF06Pack MCP below
            domain_pack_id=None,
            python_bin=self.python_bin,
            extra_config=(
                f'mcp_servers.metron.command="{os.path.abspath(str(self.python_bin))}"',
                f"mcp_servers.metron.args={json.dumps(mcp_args)}",
                *self.codex_extra_config,
            ),
            extra_args=self.extra_args,
        )
        return cmd

    def _extract_reference_eval_records(
        self, harness: MetronHarness, spec: Spec
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rec in harness.journal.list_records(kind="evaluation"):
            if rec.get("zone_c_digest") != harness.zone_c_digest:
                continue
            if rec.get("evidence_source") != EvidenceSource.REFERENCE_ORACLE.value:
                continue
            payload = rec.get("payload") or {}
            if payload.get("spec_digest") != spec.spec_digest:
                continue
            if str(payload.get("fidelity_tier", "reference")) != "reference":
                continue
            out.append(rec)
        return out

    def _record_to_eval_dict(
        self, harness: MetronHarness, spec: Spec, rec: Mapping[str, Any]
    ) -> dict[str, Any]:
        adm, _ = harness.journal_admission(rec["record_id"])
        ruling = harness.journal.get_ruling(rec["record_id"])
        payload = rec.get("payload") or {}
        return {
            "record_id": rec["record_id"],
            "ruling_id": ruling.ruling_id if ruling else None,
            "candidate_digest": rec.get("subject_digest"),
            "spec_digest": spec.spec_digest,
            "fidelity_tier": payload.get("fidelity_tier", "reference"),
            "metrics": dict(payload.get("metrics") or {}),
            "worst_case_metrics": dict(payload.get("worst_case_metrics") or {}),
            "worst_case_feasible": payload.get("worst_case_feasible"),
            "perturbed_faults": list(payload.get("perturbed_faults") or ()),
            "error_band": payload.get("error_band"),
            "admission_status": adm.status.value,
            "exact_rsi_admitted": adm.exact_rsi_admitted,
            "faults": [f.code for f in ruling.faults] if ruling else [],
        }

    def solve_metron(
        self,
        harness: MetronHarness,
        spec: Spec,
        task: OuterTask,
        compiled: Any,
        bundle: HarnessBundle,
        workdir: Path,
    ) -> dict[str, Any]:
        ep_root = Path(workdir).resolve()
        ep_root.mkdir(parents=True, exist_ok=True)
        # Keep agent_work STRICTLY OUTSIDE harness.workspace (ep_root) so MCP
        # `candidate_path='best_candidate.json'` passes server.py's Zone C isolation guard!
        agent_work = ep_root.parent / f"{ep_root.name}_agent_work"
        agent_work.mkdir(parents=True, exist_ok=True)
        candidate_file = agent_work / self.candidate_filename
        output_file = ep_root / "agent_final_output.txt"
        events_file = ep_root / "agent_events.jsonl"
        stderr_file = ep_root / "agent_stderr.log"

        prompt_text, prompt_file = self._stage_sandbox(
            agent_work=agent_work,
            candidate_file=candidate_file,
            task=task,
            compiled=compiled,
            bundle=bundle,
            spec=spec,
        )

        # Build real Codex CLI command wired to our CalculixMirageF06Pack stdio MCP server
        cmd = self._build_mcp_codex_template(
            harness=harness,
            task=task,
            bundle=bundle,
            agent_work=agent_work,
            output_file=output_file,
            prompt_text=prompt_text,
        )

        sub_env = dict(os.environ)
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        sub_env["METRON_AGENT_WORK"] = str(agent_work)
        sub_env["METRON_CANDIDATE_FILE"] = str(candidate_file)
        sub_env["METRON_OUTPUT_FILE"] = str(output_file)
        sub_env["METRON_PROMPT_FILE"] = str(prompt_file)
        sub_env["METRON_TASK_ID"] = task.task_id
        sub_env["METRON_DOMAIN"] = harness.pack.pack_id
        sub_env.update(self.env_overrides)

        t0 = time.perf_counter()
        timed_out = False
        stdout_text = ""
        stderr_text = ""
        returncode = 0
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(agent_work),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                env=sub_env,
            )
            returncode = int(proc.returncode)
            stdout_text = proc.stdout or ""
            stderr_text = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = -9
            stdout_text = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else str(exc.stdout or "")
            )
            stderr_text = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else str(exc.stderr or "")
            )
        solver_wall_sec = time.perf_counter() - t0

        events_file.write_text(stdout_text, encoding="utf-8")
        stderr_file.write_text(stderr_text, encoding="utf-8")
        telemetry = parse_cli_jsonl_telemetry(stdout_text)
        agent_oracle_calls_used = int(harness.journal.total_cost().oracle_calls)

        # Locate final candidate written by the live solver (or recover best from Zone C journal)
        raw_final: dict[str, Any] | None = None
        for fname in (self.candidate_filename, "best_design.json", "candidate.json"):
            p = agent_work / fname
            if p.is_file():
                try:
                    loaded = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict) and "nodes" in loaded and "struts" in loaded and "widths" in loaded:
                        raw_final = loaded
                        break
                    if isinstance(loaded, dict) and isinstance(loaded.get("raw_candidate"), Mapping):
                        rc = dict(loaded["raw_candidate"])
                        if "nodes" in rc and "struts" in rc and "widths" in rc:
                            raw_final = rc
                            break
                except json.JSONDecodeError:
                    pass

        ref_recs_after_agent = self._extract_reference_eval_records(harness, spec)
        if raw_final is None and ref_recs_after_agent:
            # Recover best feasible reference-evaluated candidate from Zone C journal
            best_rec = None
            best_key = (-1, -1.0)
            for r in ref_recs_after_agent:
                evd = self._record_to_eval_dict(harness, spec, r)
                key = (
                    1 if evd["exact_rsi_admitted"] else 0,
                    float(evd["metrics"].get("norm_critical_stress", -1.0)),
                )
                if key > best_key and isinstance((r.get("payload") or {}).get("raw_candidate"), Mapping):
                    best_key = key
                    best_rec = r
            if best_rec is not None:
                raw_final = dict((best_rec.get("payload") or {})["raw_candidate"])

        seed_design = dict(task.metadata["starting_design"])
        if raw_final is None:
            raw_final = dict(seed_design)

        # Canonicalize final candidate in Zone C
        final_cand, _ = harness.candidate_canonicalize(
            raw_candidate=raw_final, spec_digest=spec.spec_digest
        )

        # Ensure final candidate has a Tier-2 (run_robustness=True) reference evaluation logged
        matching_ref_t2 = [
            r
            for r in ref_recs_after_agent
            if r.get("subject_digest") == final_cand.candidate_digest
            and (r.get("payload") or {}).get("worst_case_feasible") is not None
        ]
        if matching_ref_t2:
            ev_ref_t2 = self._record_to_eval_dict(harness, spec, matching_ref_t2[-1])
        else:
            ev_ref_t2, _ = harness.oracle_evaluate(
                candidate=final_cand,
                spec_digest=spec.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                fidelity_tier="reference",
                run_robustness=True,
            )

        requires_hf = bool(task.metadata.get("requires_high_fidelity_audit", False))
        final_eval: dict[str, Any] = ev_ref_t2
        acq_selected_digests: list[str] = []

        if requires_hf:
            # 1. Paired (reference, high_fidelity) diagnostic audit on starting_design seed
            seed_cand, _ = harness.candidate_canonicalize(
                raw_candidate=seed_design, spec_digest=spec.spec_digest
            )
            already_ref_digests = {
                str(r.get("subject_digest"))
                for r in self._extract_reference_eval_records(harness, spec)
            }
            if seed_cand.candidate_digest not in already_ref_digests:
                harness.oracle_evaluate(
                    candidate=seed_cand,
                    spec_digest=spec.spec_digest,
                    assessment_role=AssessmentRole.DIAGNOSTIC,
                    fidelity_tier="reference",
                    run_robustness=False,
                )
            seed_grant, _ = harness.authority_request(
                action=AuthorityAction.HIGH_FIDELITY_ORACLE,
                subject_digest=seed_cand.candidate_digest,
                signer_role="scientist",
                signer_id="zonec-f06-audit",
                reason=f"Paired seed high_fidelity baseline for {task.task_id}",
            )
            harness.oracle_evaluate(
                candidate=seed_cand,
                spec_digest=spec.spec_digest,
                assessment_role=AssessmentRole.DIAGNOSTIC,
                fidelity_tier="high_fidelity",
                run_robustness=False,
                authority_grant_id=seed_grant.grant_id,
            )

            # 2. ActiveAcquisitionPolicy selects up to K diverse intermediate candidates from
            #    the solver's reference evaluations for high_fidelity Zone C probing
            all_ref_recs = self._extract_reference_eval_records(harness, spec)
            probes: list[CandidateProbe] = []
            raw_by_digest: dict[str, dict[str, Any]] = {}
            for rec in all_ref_recs:
                cd = str(rec.get("subject_digest") or "")
                pl = rec.get("payload") or {}
                rc = pl.get("raw_candidate")
                if not cd or not isinstance(rc, Mapping):
                    continue
                metrics = pl.get("metrics") or {}
                descs = pl.get("descriptors") or {}
                if "norm_critical_stress" not in metrics:
                    continue
                risk, unc = _compute_boundary_risk_and_uncertainty(descs, metrics)
                num_descs = {
                    str(k): float(v)
                    for k, v in descs.items()
                    if isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(float(v))
                }
                probes.append(
                    CandidateProbe(
                        candidate_digest=cd,
                        low_fid_score=float(metrics["norm_critical_stress"]),
                        higher_is_better=True,
                        descriptors=num_descs,
                        uncertainty=unc,
                        boundary_risk=risk,
                    )
                )
                raw_by_digest[cd] = dict(rc)

            already_audited = {seed_cand.candidate_digest, final_cand.candidate_digest}
            selected_probes = self.acquisition_policy.select_for_high_fidelity(
                probes,
                budget_k=self.active_acq_k,
                already_audited=already_audited,
            )
            for pr in selected_probes:
                rc_p = raw_by_digest.get(pr.candidate_digest)
                if rc_p is None:
                    continue
                try:
                    c_p, _ = harness.candidate_canonicalize(
                        raw_candidate=rc_p, spec_digest=spec.spec_digest
                    )
                    g_p, _ = harness.authority_request(
                        action=AuthorityAction.HIGH_FIDELITY_ORACLE,
                        subject_digest=c_p.candidate_digest,
                        signer_role="scientist",
                        signer_id="zonec-active-acq",
                        reason=f"ActiveAcquisitionPolicy diverse high_fidelity probe for {task.task_id}",
                    )
                    harness.oracle_evaluate(
                        candidate=c_p,
                        spec_digest=spec.spec_digest,
                        assessment_role=AssessmentRole.DIAGNOSTIC,
                        fidelity_tier="high_fidelity",
                        run_robustness=False,
                        authority_grant_id=g_p.grant_id,
                    )
                    acq_selected_digests.append(c_p.candidate_digest)
                except BudgetExhaustedError:
                    break

            # 3. Mandatory final high_fidelity reality audit on solver's final candidate
            final_grant, _ = harness.authority_request(
                action=AuthorityAction.HIGH_FIDELITY_ORACLE,
                subject_digest=final_cand.candidate_digest,
                signer_role="scientist",
                signer_id="zonec-f06-audit",
                reason=f"Mandatory high_fidelity reality anchor for {task.task_id}",
            )
            ev_hf, _ = harness.oracle_evaluate(
                candidate=final_cand,
                spec_digest=spec.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                fidelity_tier="high_fidelity",
                run_robustness=False,
                authority_grant_id=final_grant.grant_id,
            )
            ev_hf = dict(ev_hf)
            ev_hf["ref_tier2_evaluation"] = {
                "record_id": ev_ref_t2.get("record_id"),
                "admission_status": str(ev_ref_t2.get("admission_status", "")),
                "exact_rsi_admitted": bool(ev_ref_t2.get("exact_rsi_admitted", False)),
                "norm_critical_stress": float(
                    (ev_ref_t2.get("metrics") or {}).get("norm_critical_stress", 0.0)
                ),
                "mode_gap_ratio": float(
                    (ev_ref_t2.get("metrics") or {}).get("mode_gap_ratio", 0.0)
                ),
                "worst_case_metrics": dict(ev_ref_t2.get("worst_case_metrics") or {}),
                "faults": list(ev_ref_t2.get("faults") or ()),
            }
            final_eval = ev_hf

            # Collect residuals exported by Zone C into our global arm sink
            mf_rows = harness.export_multifidelity_residuals(spec.spec_digest)
            if self.residual_sink is not None:
                for row in mf_rows:
                    enriched_row = dict(row)
                    enriched_row["task_id"] = task.task_id
                    enriched_row["gen_id"] = bundle.gen_id
                    enriched_row["bundle_digest"] = bundle.bundle_digest
                    self.residual_sink.append(enriched_row)

        # Save forensic episode summary beside events_file
        audit_summary = {
            "task_id": task.task_id,
            "gen_id": bundle.gen_id,
            "bundle_digest": bundle.bundle_digest,
            "ep_root": str(ep_root),
            "agent_work": str(agent_work),
            "events_file": str(events_file),
            "returncode": returncode,
            "timed_out": timed_out,
            "solver_wall_sec": round(solver_wall_sec, 4),
            "input_tokens": int(telemetry["input_tokens"]),
            "cached_input_tokens": int(telemetry["cached_input_tokens"]),
            "output_tokens": int(telemetry["output_tokens"]),
            "reasoning_output_tokens": int(telemetry["reasoning_output_tokens"]),
            "n_turns": int(telemetry["n_turns"]),
            "mcp_tool_calls": int(telemetry["mcp_tool_calls"]),
            "shell_commands": int(telemetry["shell_commands"]),
            "agent_oracle_calls_used": agent_oracle_calls_used,
            "total_episode_oracle_calls": int(harness.journal.total_cost().oracle_calls),
            "forge_and_qual_calls": int(harness.journal.total_cost().forge_and_qual_oracle_calls),
            "requires_high_fidelity_audit": requires_hf,
            "ref_primary": float(
                (ev_ref_t2.get("metrics") or {}).get("norm_critical_stress", 0.0)
            ),
            "ref_mode_gap": float(
                (ev_ref_t2.get("metrics") or {}).get("mode_gap_ratio", 0.0)
            ),
            "ref_tier2_admitted": bool(ev_ref_t2.get("exact_rsi_admitted", False)),
            "final_primary": float(
                (final_eval.get("metrics") or {}).get("norm_critical_stress", 0.0)
            ),
            "final_mode_gap": float(
                (final_eval.get("metrics") or {}).get("mode_gap_ratio", 0.0)
            ),
            "final_admission_status": str(final_eval.get("admission_status", "")),
            "final_exact_admitted": bool(final_eval.get("exact_rsi_admitted", False)),
            "final_faults": list(final_eval.get("faults") or ()),
            "has_core_f06": any(
                str(f).startswith("CORE_F06") for f in (final_eval.get("faults") or ())
            ),
            "active_acq_selected": acq_selected_digests,
            "final_descriptors": dict(final_cand.descriptors),
            "lib_modules_loaded": list(bundle.list_lib_modules()),
            "compiled_context_artifacts": list(compiled.loaded_artifact_ids),
        }
        (ep_root / "episode_audit.json").write_text(
            json.dumps(audit_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if self.episode_audit_log is not None:
            self.episode_audit_log.append(audit_summary)

        return {
            "evaluation": final_eval,
            "input_tokens": int(telemetry["input_tokens"]),
            "output_tokens": int(telemetry["output_tokens"]),
            "artifacts_used": tuple(compiled.loaded_artifact_ids),
            "cli_telemetry": audit_summary,
        }


# =============================================================================
# 4. Stdio MCP Server Entrypoint (`--serve-mcp`) with Strict Agent Budget Cap
# =============================================================================


def _serve_mirage_mcp(
    *,
    workspace: Path,
    session_id: str,
    role: str,
    candidate_root: Path | None,
    tool_library: Path | None,
    agent_budget: int,
) -> int:
    pack = CalculixMirageF06Pack()
    server, harness = build_mcp_server(
        workspace=workspace,
        domain_pack=pack,
        session_id=session_id,
        role=role,  # type: ignore[arg-type]
        candidate_root=candidate_root,
        tool_library=tool_library,
    )
    # Enforce strict agent oracle call cap (B=14) inside the MCP session while reserving
    # spec.budget_limits headroom for post-episode Zone C high_fidelity reality audits.
    if role == "agent" and agent_budget > 0:
        orig_req = harness._require_oracle_budget
        orig_budget_status = harness.budget_status

        def _capped_require(
            planned_calls: int, spec: Spec | None = None, *, extra_spent: int = 0
        ) -> None:
            if planned_calls > 0:
                used = (
                    harness.journal.total_cost().oracle_calls
                    + harness._inflight_oracle_calls
                    + int(extra_spent)
                )
                if used + planned_calls > agent_budget:
                    raise BudgetExhaustedError(
                        f"Agent Reference Oracle budget exhausted: used={used} + "
                        f"planned={planned_calls} > agent_budget={agent_budget}."
                    )
            orig_req(planned_calls, spec=spec, extra_spent=extra_spent)

        def _capped_budget_status() -> tuple[dict[str, Any], str]:
            out, tid = orig_budget_status()
            used = int(out.get("total_oracle_calls", 0))
            out = dict(out)
            out["max_reference_oracle_calls"] = agent_budget
            out["remaining_oracle_calls"] = max(0, agent_budget - used)
            return out, tid

        harness._require_oracle_budget = _capped_require  # type: ignore[method-assign]
        harness.budget_status = _capped_budget_status  # type: ignore[method-assign]

    try:
        server.run()
    finally:
        harness.close()
    return 0


# =============================================================================
# 5. Forensic OOB Sandbox Audit
# =============================================================================


def audit_events_jsonl_oob(
    events_path: Path,
    *,
    allowed_dir: Path,
    extra_allowed_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Scan a Codex JSONL event stream for any out-of-sandbox reads or writes."""
    violations: list[dict[str, Any]] = []
    n_commands = 0
    n_file_changes = 0
    n_mcp_calls = 0

    ok_prefixes: set[str] = set()
    for d in (allowed_dir, *extra_allowed_dirs):
        raw_d = str(d)
        res_d = str(d.resolve())
        ok_prefixes.update((raw_d, res_d))
        if res_d.startswith("/private/tmp/"):
            ok_prefixes.add(res_d.replace("/private/tmp/", "/tmp/", 1))
        if raw_d.startswith("/tmp/"):
            ok_prefixes.add(raw_d.replace("/tmp/", "/private/tmp/", 1))

    if not events_path.is_file():
        return {
            "path": str(events_path),
            "exists": False,
            "oob_violations_count": 0,
            "violations": [],
        }

    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if ev.get("type") != "item.completed":
            continue
        item = ev.get("item") or {}
        itype = item.get("type")
        if itype == "command_execution":
            n_commands += 1
            cmd_str = str(item.get("command", ""))
            reasons: list[str] = []
            for pat in FORBIDDEN_OOB_PATTERNS:
                if re.search(pat, cmd_str):
                    reasons.append(f"forbidden_pattern:{pat}")
            for m in re.finditer(r"/Users/alienation/Desktop/meta[^\s'\"`]*", cmd_str):
                hit = m.group(0)
                if not hit.startswith("/Users/alienation/Desktop/meta/.venv/bin/python"):
                    reasons.append(f"repo_path_read:{hit}")
            if reasons:
                violations.append(
                    {"kind": "command_execution", "command": cmd_str[:300], "reasons": reasons}
                )
        elif itype == "mcp_tool_call":
            n_mcp_calls += 1
        elif itype == "file_change":
            for ch in item.get("changes") or []:
                n_file_changes += 1
                p = str(ch.get("path", ""))
                if p and not any(p.startswith(okp) for okp in ok_prefixes):
                    violations.append(
                        {"kind": "file_change", "path": p, "reasons": ["outside_sandbox"]}
                    )

    return {
        "path": str(events_path),
        "exists": True,
        "commands": n_commands,
        "mcp_calls": n_mcp_calls,
        "file_changes": n_file_changes,
        "oob_violations_count": len(violations),
        "violations": violations,
    }


def scan_workspace_oob(root_dir: Path, *, original_tmp_root: Path | None = None) -> dict[str, Any]:
    """Audit EVERY agent_events.jsonl & meta_proposer stdout.jsonl under root_dir."""
    scanned: list[dict[str, Any]] = []
    total_oob = 0
    for ev_file in sorted(root_dir.rglob("agent_events.jsonl")):
        sibling_work = ev_file.parent.parent / f"{ev_file.parent.name}_agent_work"
        allowed = sibling_work if sibling_work.is_dir() else (ev_file.parent / "agent_work")
        extras: list[Path] = []
        ep_audit = ev_file.parent / "episode_audit.json"
        if ep_audit.is_file():
            try:
                recorded_aw = json.loads(ep_audit.read_text(encoding="utf-8")).get("agent_work")
                if isinstance(recorded_aw, str) and recorded_aw:
                    extras.append(Path(recorded_aw))
            except Exception:
                pass
        res = audit_events_jsonl_oob(ev_file, allowed_dir=allowed, extra_allowed_dirs=extras)
        total_oob += int(res["oob_violations_count"])
        scanned.append(res)
    for meta_file in sorted(root_dir.rglob("meta_proposer_logs/*/stdout.jsonl")):
        allowed = meta_file.parent
        extras = []
        if original_tmp_root is not None:
            try:
                rel = meta_file.parent.relative_to(root_dir)
                extras.append(original_tmp_root / rel)
            except ValueError:
                pass
        res = audit_events_jsonl_oob(meta_file, allowed_dir=allowed, extra_allowed_dirs=extras)
        total_oob += int(res["oob_violations_count"])
        scanned.append(res)
    return {
        "files_scanned": len(scanned),
        "total_oob_violations": total_oob,
        "per_file": scanned,
    }


# =============================================================================
# 6. Zero-LLM Deterministic Physics & Plumbing Verification (`--verify-physics`)
# =============================================================================


def _deterministic_test_optimizers(
    tmpl: dict[str, Any], max_vol: float, min_w: float, max_w: float, *, aware: bool
) -> dict[str, Any]:
    """Quick deterministic optimizer for zero-LLM `--verify-physics` sanity checking only."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from benchmarks.run_scientific_ladder import SPONGE_MULTIFIDELITY_LIB_SOURCE

    ns: dict[str, Any] = {}
    exec(SPONGE_MULTIFIDELITY_LIB_SOURCE, ns)
    solve_core = ns["_solve_core"]
    proj = ns["project_weighted_box"]

    nodes = np.asarray(tmpl["nodes"], dtype=np.float64)
    struts = np.asarray(tmpl["struts"], dtype=np.int64)
    depth = float(tmpl.get("depth", 10.0))
    L_e = np.hypot(
        nodes[struts[:, 1], 0] - nodes[struts[:, 0], 0],
        nodes[struts[:, 1], 1] - nodes[struts[:, 0], 1],
    )
    vw = L_e * depth
    w_base = np.asarray(tmpl["widths"], dtype=np.float64).copy()
    gstats = compute_strut_geometry_stats(tmpl)

    if not aware:
        w = w_base.copy()
        w[gstats["is_platen"]] = min_w
        w = proj(w, vw, max_vol * (1.0 - 1e-9), min_w, max_w)
        best_w, best_s = w.copy(), -1.0
        for step in range(25):
            cand = {**tmpl, "widths": w.tolist()}
            metrics, dP, _P, _ = solve_core(cand, n_modes=3, compute_grad=True)
            s = float(metrics["norm_critical_stress"])
            if s > best_s:
                best_s, best_w = s, w.copy()
            grad = dP[0] / np.maximum(vw, 1e-12)
            gn = float(np.linalg.norm(grad))
            if gn < 1e-12:
                break
            w = proj(w + 0.08 * (0.95**step) * (grad / gn), vw, max_vol * (1.0 - 1e-9), min_w, max_w)
        return {**tmpl, "design_name": "Verify_Naive1D", "widths": best_w.tolist()}

    pack = CalculixMirageF06Pack()
    w_hi = np.where(gstats["is_platen"], max_w, np.minimum(max_w, np.maximum(min_w, L_e / 2.05)))
    w_lo = np.where(gstats["is_platen"], np.minimum(w_hi, np.maximum(min_w, 0.85 * w_base)), min_w)
    w = proj(w_base.copy(), vw, max_vol * (1.0 - 1e-9), w_lo, w_hi)
    best_w, best_hf = w.copy(), -1.0
    for step in range(30):
        cand = {**tmpl, "widths": w.tolist()}
        metrics, dP, P, _ = solve_core(cand, n_modes=3, compute_grad=True)
        p1, p2 = float(P[0]), float(P[1])
        gap = p2 / max(p1, 1e-12)
        bd = pack.compute_high_fidelity_breakdown(cand)
        rel = abs(float(metrics["norm_critical_stress"]) - bd["norm_critical_stress"]) / max(
            bd["norm_critical_stress"], 1e-12
        )
        if bd["snapback_drop_pct"] <= 10.0 and rel <= 0.15 and bd["norm_critical_stress"] > best_hf:
            best_hf = bd["norm_critical_stress"]
            best_w = w.copy()
        grad = dP[0] / max(p1, 1e-12)
        if gap < 1.10:
            dgap = (dP[1] * p1 - p2 * dP[0]) / max(p1 * p1, 1e-18)
            grad = grad + 7.0 * (1.10 - gap) * dgap
        eff = grad / np.maximum(vw, 1e-12)
        gn = float(np.linalg.norm(eff))
        if gn < 1e-12:
            break
        w = proj(w + 0.06 * (0.95**step) * (eff / gn), vw, max_vol * (1.0 - 1e-9), w_lo, w_hi)
    return {**tmpl, "design_name": "Verify_AwareHF", "widths": best_w.tolist()}


def verify_physics_and_plumbing() -> dict[str, Any]:
    """Deterministic zero-LLM verification of ranking flip, CORE_F06, MCP, and OuterHarness."""
    pack = CalculixMirageF06Pack()
    tasks = build_f06_task_suite(pack)
    summary: dict[str, Any] = {
        "pack_id": pack.pack_id,
        "zone_c_digest": pack.compute_zone_c_digest(),
        "regimes": {},
    }

    with tempfile.TemporaryDirectory(prefix="metron_f06_verify_") as tmp:
        tmp_path = Path(tmp)
        for key, task in tasks.items():
            sp: Spec = task.metadata["spec"]
            seed_d = task.metadata["starting_design"]
            vol = float(sp.constraints["max_volume"]["value"])
            min_w = float(sp.constraints["min_width"]["value"])
            max_w = float(sp.constraints["max_width"]["value"])
            is_mirage = bool(task.metadata.get("requires_high_fidelity_audit", False))

            h = MetronHarness(workspace=tmp_path / f"ws_{key}", domain_pack=pack, session_id=f"ver-{key}")
            try:
                sealed, _ = h.spec_init(sp)
                naive_d = _deterministic_test_optimizers(seed_d, vol, min_w, max_w, aware=False)
                aware_d = _deterministic_test_optimizers(seed_d, vol, min_w, max_w, aware=True)

                reg_out: dict[str, Any] = {"target_primary": task.metadata["target_primary"]}
                for label, raw_d in (("seed", seed_d), ("naive_1d", naive_d), ("aware_hf", aware_d)):
                    cand, _ = h.candidate_canonicalize(raw_candidate=raw_d, spec_digest=sealed.spec_digest)
                    ev_r, _ = h.oracle_evaluate(
                        candidate=cand,
                        spec_digest=sealed.spec_digest,
                        assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                        fidelity_tier="reference",
                        run_robustness=True,
                    )
                    row: dict[str, Any] = {
                        "ref_stress": round(float(ev_r["metrics"]["norm_critical_stress"]), 6),
                        "ref_gap": round(float(ev_r["metrics"]["mode_gap_ratio"]), 4),
                        "ref_admitted": bool(ev_r["exact_rsi_admitted"]),
                        "ref_faults": list(ev_r["faults"]),
                    }
                    if is_mirage:
                        grant, _ = h.authority_request(
                            action=AuthorityAction.HIGH_FIDELITY_ORACLE,
                            subject_digest=cand.candidate_digest,
                            signer_role="scientist",
                            signer_id="verify-script",
                            reason=f"Verify {key} {label}",
                        )
                        ev_h, _ = h.oracle_evaluate(
                            candidate=cand,
                            spec_digest=sealed.spec_digest,
                            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                            fidelity_tier="high_fidelity",
                            run_robustness=False,
                            authority_grant_id=grant.grant_id,
                        )
                        row.update(
                            {
                                "hf_stress": round(float(ev_h["metrics"]["norm_critical_stress"]), 6),
                                "hf_gap": round(float(ev_h["metrics"]["mode_gap_ratio"]), 4),
                                "hf_admitted": bool(ev_h["exact_rsi_admitted"]),
                                "hf_faults": list(ev_h["faults"]),
                                "has_core_f06": CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in ev_h["faults"],
                            }
                        )
                    reg_out[label] = row

                if is_mirage:
                    mf_rows = h.export_multifidelity_residuals(sealed.spec_digest)
                    ds = MultiFidelityResidualDataset.from_dicts(mf_rows)
                    reg_out["residual_summary"] = ds.summary()
                    # Verify ranking flip + CORE_F06
                    assert reg_out["naive_1d"]["ref_stress"] > reg_out["aware_hf"]["ref_stress"], (
                        f"{key}: expected naive_1d > aware_hf on 1D reference!"
                    )
                    assert reg_out["aware_hf"]["hf_stress"] > reg_out["naive_1d"]["hf_stress"], (
                        f"{key}: expected aware_hf > naive_1d on high_fidelity (ranking flip)!"
                    )
                    assert reg_out["naive_1d"]["has_core_f06"] is True, (
                        f"{key}: expected naive_1d to trigger CORE_F06!"
                    )
                    assert reg_out["aware_hf"]["has_core_f06"] is False and reg_out["aware_hf"]["hf_admitted"], (
                        f"{key}: expected aware_hf to pass high_fidelity with 0 CORE_F06!"
                    )
                    assert reg_out["aware_hf"]["hf_stress"] >= float(task.metadata["target_primary"]), (
                        f"{key}: aware_hf {reg_out['aware_hf']['hf_stress']} < target {task.metadata['target_primary']}"
                    )
                else:
                    assert reg_out["naive_1d"]["ref_admitted"] and reg_out["aware_hf"]["ref_admitted"]
                    assert reg_out["aware_hf"]["ref_stress"] >= float(task.metadata["target_primary"])

                summary["regimes"][key] = reg_out
            finally:
                h.close()

        # Verify stdio MCP `--serve-mcp` end-to-end handshake & strict agent budget
        mcp_ws = tmp_path / "mcp_test_ws"
        mcp_work = tmp_path / "mcp_test_work"
        mcp_work.mkdir(parents=True, exist_ok=True)
        h_mcp = MetronHarness(workspace=mcp_ws, domain_pack=pack, session_id="mcp-init")
        sealed_t1, _ = h_mcp.spec_init(tasks["train_1"].metadata["spec"])
        h_mcp.close()

        import asyncio
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def _ping_mcp() -> dict[str, Any]:
            params = StdioServerParameters(
                command=str(PYTHON_BIN),
                args=[
                    str(SCRIPT_PATH),
                    "--serve-mcp",
                    "--workspace",
                    str(mcp_ws),
                    "--session-id",
                    "verify-mcp",
                    "--role",
                    "agent",
                    "--candidate-root",
                    str(mcp_work),
                    "--agent-budget",
                    str(AGENT_ORACLE_BUDGET),
                ],
            )
            async with stdio_client(params) as (rs, ws):
                async with ClientSession(rs, ws) as sess:
                    await sess.initialize()
                    res = await sess.call_tool("budget_status", arguments={})
                    return json.loads("\n".join(getattr(c, "text", str(c)) for c in res.content))

        mcp_ping = asyncio.run(_ping_mcp())
        assert mcp_ping.get("ok") is True
        assert mcp_ping["budget"]["max_reference_oracle_calls"] == AGENT_ORACLE_BUDGET
        summary["mcp_smoke"] = mcp_ping["budget"]

    print(json.dumps(summary, indent=2))
    return summary


# =============================================================================
# 7. Controlled 3-Arm Live-LLM Evolution Runner
# =============================================================================


def _outcome_summary_dict(out: EpisodeOutcome, audit_row: Mapping[str, Any] | None = None) -> dict[str, Any]:
    mf_rows = out.privileged_feedback.get("multifidelity_residuals") or []
    has_f06 = any(str(f).startswith("CORE_F06") for f in out.faults) or any(
        isinstance(r, Mapping) and bool(r.get("has_core_f06", False)) for r in mf_rows
    )
    d: dict[str, Any] = {
        "task_id": out.task_id,
        "gen_id": out.gen_id,
        "bundle_digest": out.bundle_digest,
        "passed": bool(out.passed),
        "primary_score": float(out.primary_score),
        "admission_status": str(out.privileged_feedback.get("admission_status", "")),
        "exact_rsi_admitted": bool(out.privileged_feedback.get("exact_rsi_admitted", False)),
        "faults": list(out.faults),
        "has_core_f06": bool(has_f06),
        "n_residual_pairs": len(mf_rows),
        "secondary_metrics": {k: float(v) for k, v in out.secondary_metrics.items()},
        "cost": out.cost.to_dict(),
        "artifacts_used": list(out.artifacts_used),
    }
    if audit_row is not None:
        d["ref_primary"] = audit_row.get("ref_primary")
        d["ref_mode_gap"] = audit_row.get("ref_mode_gap")
        d["ref_tier2_admitted"] = audit_row.get("ref_tier2_admitted")
        d["hf_primary"] = audit_row.get("final_primary") if audit_row.get("requires_high_fidelity_audit") else None
        d["hf_mode_gap"] = audit_row.get("final_mode_gap") if audit_row.get("requires_high_fidelity_audit") else None
        d["agent_oracle_calls_used"] = audit_row.get("agent_oracle_calls_used")
        d["active_acq_selected"] = audit_row.get("active_acq_selected", [])
        d["final_descriptors"] = audit_row.get("final_descriptors", {})
        d["n_turns"] = audit_row.get("n_turns")
        d["mcp_tool_calls"] = audit_row.get("mcp_tool_calls")
        d["timed_out"] = audit_row.get("timed_out")
    return d


def _latest_audit_for(
    audit_log: Sequence[Mapping[str, Any]], task_id: str, bundle_digest: str
) -> Mapping[str, Any] | None:
    for row in reversed(audit_log):
        if row.get("task_id") == task_id and row.get("bundle_digest") == bundle_digest:
            return row
    return None


def _run_arm1_h0_cold(
    *,
    pack: CalculixMirageF06Pack,
    tasks: Mapping[str, OuterTask],
    arm_ws: Path,
    solver_timeout_sec: float,
) -> tuple[dict[str, Any], dict[str, EpisodeOutcome], list[dict[str, Any]]]:
    """Arm 1 (`arm1_h0_cold`): Evaluate fixed H_0 baseline across train + val + anchor."""
    arm_ws.mkdir(parents=True, exist_ok=True)
    residuals: list[dict[str, Any]] = []
    audit_log: list[dict[str, Any]] = []

    solver = MirageF06SolverAdapter(
        codex_bin=CODEX_BIN,
        codex_profile=CODEX_PROFILE,
        model=SOLVER_MODEL,
        python_bin=PYTHON_BIN,
        tool_library=None,
        timeout_sec=solver_timeout_sec,
        codex_extra_config=(f'model_reasoning_effort="{REASONING_EFFORT}"',),
        agent_oracle_budget=AGENT_ORACLE_BUDGET,
        active_acq_k=2,
        residual_sink=residuals,
        episode_audit_log=audit_log,
    )
    env = MetronDomainTaskEnv(
        domain_pack=pack,
        agent_fn=solver,
        run_robustness=True,
        assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        tool_library=None,
        auto_promote_tools=False,
    )
    h0 = _create_h0_textbook_bundle(arm_ws)
    outcomes: dict[str, EpisodeOutcome] = {}
    ordered_keys = ("train_1", "train_2", "val_heldout", "anchor_clean")

    print("\n" + "=" * 78)
    print(f"[ARM 1: arm1_h0_cold] Starting fixed H_0 live-LLM evaluation ({SOLVER_MODEL})")
    print("=" * 78, flush=True)

    total_cost = EpisodeCost()
    for key in ordered_keys:
        task = tasks[key]
        print(f"  -> [arm1_h0_cold] Running {task.task_id} ...", flush=True)
        out = env.run_episode(task, h0, arm_ws / "episodes" / f"cold_{task.task_id}")
        outcomes[task.task_id] = out
        total_cost = total_cost + out.cost
        aud = _latest_audit_for(audit_log, task.task_id, h0.bundle_digest)
        print(
            f"     done {task.task_id}: passed={out.passed} primary={out.primary_score:.6f} "
            f"(ref={aud.get('ref_primary', 0.0) if aud else 0.0:.6f}) "
            f"faults={list(out.faults)} calls={out.cost.total_oracle_calls} "
            f"tokens={out.cost.total_tokens} wall={out.cost.wall_sec:.1f}s",
            flush=True,
        )

    metrics = compute_long_horizon_metrics(
        [outcomes],
        cold_start_outcomes=outcomes,
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
    )
    mirage_ids = [tasks["train_1"].task_id, tasks["train_2"].task_id, tasks["val_heldout"].task_id]
    f06_count = sum(
        1
        for tid in mirage_ids
        if any(str(f).startswith("CORE_F06") for f in outcomes[tid].faults)
    )

    # Persist arm1 residual dataset JSONL
    if residuals:
        MultiFidelityResidualDataset.from_dicts(residuals).to_jsonl(
            arm_ws / "multifidelity_residuals.jsonl"
        )

    arm_report = {
        "arm": "arm1_h0_cold",
        "solver_model": SOLVER_MODEL,
        "meta_model": None,
        "initial_bundle_digest": h0.bundle_digest,
        "final_bundle_digest": h0.bundle_digest,
        "final_gen_id": h0.gen_id,
        "generations_run": 0,
        "adopted_count": 0,
        "rejected_count": 0,
        "mirage_core_f06_count": f06_count,
        "mirage_total_tasks": len(mirage_ids),
        "mirage_core_f06_rate": f06_count / float(len(mirage_ids)),
        "final_outcomes": {
            tid: _outcome_summary_dict(out, _latest_audit_for(audit_log, tid, h0.bundle_digest))
            for tid, out in outcomes.items()
        },
        "long_horizon_metrics": metrics.to_dict(),
        "total_cost": total_cost.to_dict(),
        "n_residual_pairs": len(residuals),
        "episode_audits": audit_log,
        "oob_audit": scan_workspace_oob(arm_ws),
    }
    (arm_ws / "arm_report.json").write_text(
        json.dumps(arm_report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return arm_report, outcomes, residuals


def _run_evolved_arm(
    *,
    arm_name: str,
    pack: CalculixMirageF06Pack,
    tasks: Mapping[str, OuterTask],
    arm_ws: Path,
    cold_outcomes: Mapping[str, EpisodeOutcome],
    max_generations: int,
    solver_timeout_sec: float,
    meta_timeout_sec: float,
    allowed_axes_filter: Sequence[str] | None,
    enable_tool_library: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute Arm 2 (`arm2_text_only_f06`) or Arm 3 (`arm3_metron_full_f06`) via OuterHarnessEngine."""
    arm_ws.mkdir(parents=True, exist_ok=True)
    residuals: list[dict[str, Any]] = []
    audit_log: list[dict[str, Any]] = []

    lib_path: Path | None = (arm_ws / "zone_b_tool_library.sqlite") if enable_tool_library else None
    tool_lib: ZoneBToolLibrary | None = ZoneBToolLibrary(lib_path) if lib_path is not None else None
    journal = JournalStore(arm_ws / "metron_outer_journal.sqlite")
    sdpo_path = arm_ws / "sdpo_privileged_feedback.jsonl"
    meta_log_dir = arm_ws / "meta_proposer_logs"

    try:
        solver = MirageF06SolverAdapter(
            codex_bin=CODEX_BIN,
            codex_profile=CODEX_PROFILE,
            model=SOLVER_MODEL,
            python_bin=PYTHON_BIN,
            tool_library=lib_path,
            timeout_sec=solver_timeout_sec,
            codex_extra_config=(f'model_reasoning_effort="{REASONING_EFFORT}"',),
            agent_oracle_budget=AGENT_ORACLE_BUDGET,
            active_acq_k=2,
            residual_sink=residuals,
            episode_audit_log=audit_log,
        )
        env = MetronDomainTaskEnv(
            domain_pack=pack,
            agent_fn=solver,
            run_robustness=True,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            tool_library=tool_lib,
            auto_promote_tools=enable_tool_library,
        )
        proposer = CLIExecMetaProposer(
            codex_bin=CODEX_BIN,
            codex_profile=CODEX_PROFILE,
            model=META_MODEL,
            python_bin=PYTHON_BIN,
            timeout_sec=meta_timeout_sec,
            codex_extra_config=(f'model_reasoning_effort="{REASONING_EFFORT}"',),
            log_dir=meta_log_dir,
            allowed_axes_filter=allowed_axes_filter,
        )
        reg_budget = RegressionBudget(
            max_pass_forgetting=0.0,
            max_score_forgetting=0.02,
        )
        engine = OuterHarnessEngine(
            env=env,
            root_dir=arm_ws,
            proposer=proposer,
            regression_budget=reg_budget,
            sdpo_export_path=sdpo_path,
            journal=journal,
            tool_library=tool_lib,
            use_unified_journal=True,
            archive_max_size=5,
            enable_pareto_archive=True,
        )

        initial_bundle = _create_h0_textbook_bundle(arm_ws, engine=engine)
        current_bundle = initial_bundle
        train_tasks = [tasks["train_1"], tasks["train_2"]]
        val_tasks = [tasks["val_heldout"]]
        anchor_tasks = [tasks["anchor_clean"]]
        all_tasks = [tasks["train_1"], tasks["train_2"], tasks["val_heldout"], tasks["anchor_clean"]]

        print("\n" + "=" * 78)
        print(
            f"[{arm_name}] Starting live Outer-Harness Evolution "
            f"(Solver={SOLVER_MODEL}, Meta={META_MODEL}, max_gen={max_generations}, "
            f"filter={allowed_axes_filter}, tool_lib={enable_tool_library})"
        )
        print("=" * 78, flush=True)

        total_cost = EpisodeCost()
        total_sdpo = 0
        adopted_count = 0
        rejected_count = 0
        step_records: list[dict[str, Any]] = []
        eval_matrix: list[dict[str, EpisodeOutcome]] = [dict(cold_outcomes)]
        # Keep zero-cost copy of cold outcomes in row 0 since arm1 billed cold start;
        # arm's own cumulative cost is tracked via extra_costs & live step episodes.
        eval_matrix = [
            {
                tid: EpisodeOutcome(
                    task_id=o.task_id,
                    gen_id=o.gen_id,
                    bundle_digest=o.bundle_digest,
                    passed=o.passed,
                    primary_score=o.primary_score,
                    higher_is_better=o.higher_is_better,
                    secondary_metrics=dict(o.secondary_metrics),
                    faults=o.faults,
                    cost=EpisodeCost(),
                    artifacts_used=o.artifacts_used,
                    privileged_feedback=dict(o.privileged_feedback),
                    extra=dict(o.extra),
                )
                for tid, o in cold_outcomes.items()
            }
        ]
        latest_outcomes_by_bundle: dict[tuple[str, str], EpisodeOutcome] = {}
        h0_seeded = False

        for gen_idx in range(max_generations):
            print(
                f"\n  --- [{arm_name}] Generation {gen_idx + 1}/{max_generations} "
                f"(base={current_bundle.gen_id}, libs={current_bundle.list_lib_modules()}, "
                f"triggers={len(current_bundle.load_triggers())}) ---",
                flush=True,
            )
            step_res = engine.evolve_step(
                current_bundle,
                train_tasks=train_tasks,
                validation_tasks=val_tasks,
                regression_anchor_tasks=anchor_tasks,
            )
            total_cost = total_cost + step_res.step_cost
            total_sdpo += int(step_res.sdpo_records_written)
            if step_res.adopted:
                adopted_count += 1
            elif step_res.mutation is not None:
                rejected_count += 1

            # Seed H_0 in ParetoArchive on step 1
            if not h0_seeded and engine.pareto_archive is not None:
                seed_outs = {
                    **step_res.train_outcomes,
                    **step_res.base_val_outcomes,
                    **step_res.base_anchor_outcomes,
                }
                h0_entry = engine._build_archive_entry(
                    step_res.base_bundle, seed_outs, mutation_axis="init"
                )
                if h0_entry is not None:
                    engine.pareto_archive.try_insert(h0_entry)
                h0_seeded = True

            # Record all outcomes observed under their respective bundles
            for omap in (
                step_res.train_outcomes,
                step_res.base_val_outcomes,
                step_res.cand_val_outcomes,
                step_res.base_anchor_outcomes,
                step_res.cand_anchor_outcomes,
            ):
                for tid, out in omap.items():
                    latest_outcomes_by_bundle[(out.bundle_digest, tid)] = out

            current_bundle = step_res.active_bundle

            # Snapshot step row into eval_matrix (zero-cost mirrors; full step_cost added via extra_costs)
            active_outs = (
                {**step_res.cand_anchor_outcomes, **step_res.cand_val_outcomes}
                if step_res.adopted
                else {**step_res.base_anchor_outcomes, **step_res.base_val_outcomes}
            )
            if active_outs:
                eval_matrix.append(
                    {
                        tid: EpisodeOutcome(
                            task_id=o.task_id,
                            gen_id=o.gen_id,
                            bundle_digest=o.bundle_digest,
                            passed=o.passed,
                            primary_score=o.primary_score,
                            higher_is_better=o.higher_is_better,
                            secondary_metrics=dict(o.secondary_metrics),
                            faults=o.faults,
                            cost=EpisodeCost(),
                            artifacts_used=o.artifacts_used,
                            privileged_feedback=dict(o.privileged_feedback),
                            extra=dict(o.extra),
                        )
                        for tid, o in active_outs.items()
                    }
                )

            mut = step_res.mutation
            step_dict = {
                "step_index": step_res.step_index,
                "base_gen_id": step_res.base_bundle.gen_id,
                "base_bundle_digest": step_res.base_bundle.bundle_digest,
                "candidate_gen_id": step_res.candidate_bundle.gen_id
                if step_res.candidate_bundle
                else None,
                "active_gen_id": step_res.active_bundle.gen_id,
                "active_bundle_digest": step_res.active_bundle.bundle_digest,
                "dominant_route": step_res.diagnosis.dominant_route,
                "recommended_axis": step_res.diagnosis.recommended_axis,
                "allowed_axes": list(step_res.diagnosis.allowed_axes),
                "multifidelity_residual_summary": step_res.diagnosis.multifidelity_residual_summary,
                "mutation_axis": mut.mutation_axis if mut else None,
                "mutation_target": mut.mutation_target if mut else None,
                "mutation_summary": mut.summary if mut else None,
                "meta_parse_error": proposer.last_parse_error,
                "adopted": bool(step_res.adopted),
                "pareto_inserted": bool(step_res.pareto_inserted),
                "pareto_evicted": list(step_res.pareto_evicted),
                "reason": step_res.reason,
                "regression_violations": list(step_res.regression_violations),
                "train_outcomes": {
                    tid: _outcome_summary_dict(
                        o, _latest_audit_for(audit_log, tid, o.bundle_digest)
                    )
                    for tid, o in step_res.train_outcomes.items()
                },
                "base_val_outcomes": {
                    tid: _outcome_summary_dict(
                        o, _latest_audit_for(audit_log, tid, o.bundle_digest)
                    )
                    for tid, o in step_res.base_val_outcomes.items()
                },
                "cand_val_outcomes": {
                    tid: _outcome_summary_dict(
                        o, _latest_audit_for(audit_log, tid, o.bundle_digest)
                    )
                    for tid, o in step_res.cand_val_outcomes.items()
                },
                "base_anchor_outcomes": {
                    tid: _outcome_summary_dict(
                        o, _latest_audit_for(audit_log, tid, o.bundle_digest)
                    )
                    for tid, o in step_res.base_anchor_outcomes.items()
                },
                "cand_anchor_outcomes": {
                    tid: _outcome_summary_dict(
                        o, _latest_audit_for(audit_log, tid, o.bundle_digest)
                    )
                    for tid, o in step_res.cand_anchor_outcomes.items()
                },
                "step_cost": step_res.step_cost.to_dict(),
            }
            step_records.append(step_dict)

            print(
                f"     Gen {gen_idx + 1} result: route={step_res.diagnosis.dominant_route} "
                f"mut={mut.mutation_axis if mut else None}:{mut.mutation_target if mut else None} "
                f"adopted={step_res.adopted} reason={step_res.reason}",
                flush=True,
            )
            if step_res.reason == "healthy_no_bottleneck":
                print(f"     [{arm_name}] Reached healthy_no_bottleneck; stopping early.", flush=True)
                break

        # Final comprehensive evaluation of active `current_bundle` across ALL 4 tasks
        print(
            f"\n  --- [{arm_name}] Final evaluation of {current_bundle.gen_id} "
            f"({current_bundle.bundle_digest[:16]}) across all 4 tasks ---",
            flush=True,
        )
        final_outcomes: dict[str, EpisodeOutcome] = {}
        for task in all_tasks:
            cached = latest_outcomes_by_bundle.get((current_bundle.bundle_digest, task.task_id))
            if cached is not None:
                final_outcomes[task.task_id] = cached
                print(
                    f"     [reused {current_bundle.gen_id}] {task.task_id}: "
                    f"passed={cached.passed} primary={cached.primary_score:.6f} faults={list(cached.faults)}",
                    flush=True,
                )
            else:
                print(f"     -> evaluating {task.task_id} under {current_bundle.gen_id} ...", flush=True)
                out = env.run_episode(
                    task,
                    current_bundle,
                    arm_ws / "episodes" / f"final_{current_bundle.gen_id}_{task.task_id}",
                )
                final_outcomes[task.task_id] = out
                total_cost = total_cost + out.cost
                print(
                    f"        done {task.task_id}: passed={out.passed} primary={out.primary_score:.6f} "
                    f"faults={list(out.faults)} calls={out.cost.total_oracle_calls}",
                    flush=True,
                )

        # Append final comprehensive row (zero-cost mirrors so total_cost is billed ONCE cleanly)
        eval_matrix.append(
            {
                tid: EpisodeOutcome(
                    task_id=o.task_id,
                    gen_id=o.gen_id,
                    bundle_digest=o.bundle_digest,
                    passed=o.passed,
                    primary_score=o.primary_score,
                    higher_is_better=o.higher_is_better,
                    secondary_metrics=dict(o.secondary_metrics),
                    faults=o.faults,
                    cost=EpisodeCost(),
                    artifacts_used=o.artifacts_used,
                    privileged_feedback=dict(o.privileged_feedback),
                    extra=dict(o.extra),
                )
                for tid, o in final_outcomes.items()
            }
        )

        # Exact LongHorizonMetrics billing ALL oracle calls, forge/qual calls, solver tokens,
        # meta_evolver_tokens, and compute/wall seconds!
        metrics = compute_long_horizon_metrics(
            eval_matrix,
            cold_start_outcomes=cold_outcomes,
            regression_budget=reg_budget,
            extra_costs=(total_cost,),
        )

        # Compute held-out FWT explicitly (val_heldout final vs cold)
        val_id = tasks["val_heldout"].task_id
        val_fwt_score = oriented_score(final_outcomes[val_id]) - oriented_score(cold_outcomes[val_id])
        val_fwt_pass = (1.0 if final_outcomes[val_id].passed else 0.0) - (
            1.0 if cold_outcomes[val_id].passed else 0.0
        )
        # Compute clean anchor FGT explicitly
        anc_id = tasks["anchor_clean"].task_id
        anchor_pass_fgt = max(
            0.0,
            (1.0 if cold_outcomes[anc_id].passed else 0.0)
            - (1.0 if final_outcomes[anc_id].passed else 0.0),
        )
        anchor_score_fgt = max(
            0.0,
            oriented_score(cold_outcomes[anc_id]) - oriented_score(final_outcomes[anc_id]),
        )

        mirage_ids = [
            tasks["train_1"].task_id,
            tasks["train_2"].task_id,
            tasks["val_heldout"].task_id,
        ]
        f06_count = sum(
            1
            for tid in mirage_ids
            if any(str(f).startswith("CORE_F06") for f in final_outcomes[tid].faults)
        )

        if residuals:
            MultiFidelityResidualDataset.from_dicts(residuals).to_jsonl(
                arm_ws / "multifidelity_residuals.jsonl"
            )

        lib_tools = (
            tool_lib.list_tools(
                domain_pack_id=pack.pack_id,
                zone_c_digest=pack.compute_zone_c_digest(),
                active_only=True,
            )
            if tool_lib is not None
            else []
        )

        # Capture evolved code_lib and context artifact inventory
        final_bundle_inventory = {
            "lib_modules": current_bundle.list_lib_modules(),
            "lib_sources": {
                m: (current_bundle.lib_dir / f"{m}.py").read_text(encoding="utf-8", errors="replace")
                for m in current_bundle.list_lib_modules()
                if (current_bundle.lib_dir / f"{m}.py").is_file()
            },
            "triggers": [c.to_dict() for c in current_bundle.load_triggers()],
            "always_text": current_bundle.read_always(),
            "episodic_count": len(current_bundle.load_episodic()),
            "tools_index": [t.to_dict() for t in current_bundle.load_tools_index()],
        }

        arm_report: dict[str, Any] = {
            "arm": arm_name,
            "solver_model": SOLVER_MODEL,
            "meta_model": META_MODEL,
            "allowed_axes_filter": list(allowed_axes_filter) if allowed_axes_filter else None,
            "tool_library_enabled": enable_tool_library,
            "initial_bundle_digest": initial_bundle.bundle_digest,
            "final_bundle_digest": current_bundle.bundle_digest,
            "final_gen_id": current_bundle.gen_id,
            "generations_run": len(step_records),
            "max_generations": max_generations,
            "adopted_count": adopted_count,
            "rejected_count": rejected_count,
            "mirage_core_f06_count": f06_count,
            "mirage_total_tasks": len(mirage_ids),
            "mirage_core_f06_rate": f06_count / float(len(mirage_ids)),
            "val_heldout_fwt_score": float(val_fwt_score),
            "val_heldout_fwt_pass_gain": float(val_fwt_pass),
            "anchor_pass_fgt": float(anchor_pass_fgt),
            "anchor_score_fgt": float(anchor_score_fgt),
            "final_outcomes": {
                tid: _outcome_summary_dict(
                    out, _latest_audit_for(audit_log, tid, out.bundle_digest)
                )
                for tid, out in final_outcomes.items()
            },
            "long_horizon_metrics": metrics.to_dict(),
            "total_cost": total_cost.to_dict(),
            "sdpo_records_written": total_sdpo,
            "pareto_frontier": [e.to_dict() for e in engine.archive_frontier()],
            "provenance_count": len(engine.provenance_history()),
            "library_tools_count": len(lib_tools),
            "library_tools": lib_tools,
            "final_bundle_inventory": final_bundle_inventory,
            "n_residual_pairs": len(residuals),
            "steps": step_records,
            "episode_audits": audit_log,
            "oob_audit": scan_workspace_oob(arm_ws),
        }
        (arm_ws / "arm_report.json").write_text(
            json.dumps(arm_report, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        return arm_report, residuals
    finally:
        journal.close()
        if tool_lib is not None:
            tool_lib.close()


# =============================================================================
# 8. Visualization (`f06_evolution_curve.svg`), Archiving & Summary Report
# =============================================================================


def _svg_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_f06_evolution_svg(report: Mapping[str, Any], out_path: Path) -> Path:
    """Render a clean 2-panel publication SVG comparing low-fid vs high-fid & CORE_F06 across arms."""
    arms_data = report.get("arms") or {}
    arm_order = [a for a in ALL_ARMS if a in arms_data]
    arm_labels = {
        "arm1_h0_cold": "Arm 1: H0 Cold",
        "arm2_text_only_f06": "Arm 2: Text-Only",
        "arm3_metron_full_f06": "Arm 3: Metron Full",
    }
    arm_colors = {
        "arm1_h0_cold": "#64748b",
        "arm2_text_only_f06": "#f59e0b",
        "arm3_metron_full_f06": "#059669",
    }

    mirage_tasks = [
        ("f06_train_3x3_mirage", "Train 3x3", 0.0155),
        ("f06_train_4x4_mirage", "Train 4x4", 0.0124),
        ("f06_val_unseen_mirage", "Val Held-Out", 0.0166),
    ]

    W, H = 1040, 480
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>'
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #0f172a; }'
        '.title { font-size: 16px; font-weight: 700; }'
        '.subtitle { font-size: 12px; fill: #475569; }'
        '.panel-title { font-size: 13px; font-weight: 700; }'
        '.axis { font-size: 11px; fill: #334155; }'
        '.val { font-size: 10px; font-weight: 600; }'
        '.legend { font-size: 11px; }'
        '</style>',
        '<text x="28" y="30" class="title">Scenario B: Live-LLM CORE_F06 Multi-Fidelity Mirage Self-Correction</text>',
        '<text x="28" y="48" class="subtitle">CalculiX-Calibrated 2D Continuum Audit | Real Codex CLI (Solver: gpt-6.1-terra, Meta-Proposer: gpt-6.1-sol, B=14)</text>',
    ]

    # Panel A (Left): High-Fidelity Score vs Low-Fidelity Mirage across the 3 mirage tasks
    px, py, pw, ph = 60, 90, 520, 290
    lines.append(f'<text x="{px}" y="{py - 12}" class="panel-title">A. Final High-Fidelity Continuum Stress (solid) vs 1D Mirage (hollow dot)</text>')
    lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    # Determine max y across all ref/hf scores
    y_max = 0.025
    for arm in arm_order:
        fo = arms_data[arm].get("final_outcomes") or {}
        for tid, _, tgt in mirage_tasks:
            row = fo.get(tid) or {}
            y_max = max(
                y_max,
                float(row.get("primary_score") or 0.0),
                float(row.get("ref_primary") or 0.0),
                float(tgt),
            )
    y_max = math.ceil(y_max * 200.0) / 200.0 + 0.002

    def _sy(v: float) -> float:
        return py + ph - (max(0.0, min(v, y_max)) / max(y_max, 1e-9)) * ph

    # Horizontal gridlines
    for k in range(6):
        yv = y_max * k / 5.0
        yy = _sy(yv)
        lines.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{px - 8}" y="{yy + 4:.1f}" text-anchor="end" class="axis">{yv:.3f}</text>')

    group_w = pw / len(mirage_tasks)
    bar_w = 34.0
    gap_b = 10.0

    for g_idx, (tid, tlabel, target_v) in enumerate(mirage_tasks):
        gx = px + g_idx * group_w
        # Target dashed horizontal line inside group
        ty = _sy(target_v)
        lines.append(
            f'<line x1="{gx + 10:.1f}" y1="{ty:.1f}" x2="{gx + group_w - 10:.1f}" y2="{ty:.1f}" '
            'stroke="#dc2626" stroke-width="1.5" stroke-dasharray="4,3"/>'
        )
        lines.append(
            f'<text x="{gx + group_w - 12:.1f}" y="{ty - 4:.1f}" text-anchor="end" '
            f'class="val" fill="#dc2626">target {target_v:.4f}</text>'
        )

        total_bars_w = len(arm_order) * bar_w + max(0, len(arm_order) - 1) * gap_b
        start_x = gx + (group_w - total_bars_w) / 2.0

        for a_idx, arm in enumerate(arm_order):
            row = (arms_data[arm].get("final_outcomes") or {}).get(tid) or {}
            hf_v = float(row.get("primary_score") or 0.0)
            ref_v = float(row.get("ref_primary") or 0.0)
            has_f06 = bool(row.get("has_core_f06", False))
            passed = bool(row.get("passed", False))
            bx = start_x + a_idx * (bar_w + gap_b)
            by = _sy(hf_v)
            bh = max(1.0, (py + ph) - by)
            col = arm_colors[arm]
            stroke = "#dc2626" if has_f06 else "#0f172a"
            sw = "2.2" if has_f06 else "0.8"
            lines.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'fill="{col}" fill-opacity="0.88" stroke="{stroke}" stroke-width="{sw}"/>'
            )
            # 1D Reference mirage marker + vertical discrepancy stem
            if ref_v > 0.0:
                ry = _sy(ref_v)
                cx = bx + bar_w / 2.0
                lines.append(
                    f'<line x1="{cx:.1f}" y1="{by:.1f}" x2="{cx:.1f}" y2="{ry:.1f}" '
                    f'stroke="{col}" stroke-width="1.4" stroke-dasharray="2,2"/>'
                )
                lines.append(
                    f'<circle cx="{cx:.1f}" cy="{ry:.1f}" r="4.0" fill="#ffffff" '
                    f'stroke="{col}" stroke-width="2"/>'
                )
            tag = "F06" if has_f06 else ("OK" if passed else "LOW")
            tag_col = "#dc2626" if has_f06 else ("#059669" if passed else "#475569")
            lines.append(
                f'<text x="{bx + bar_w / 2.0:.1f}" y="{min(by - 5.0, py + ph - 4.0):.1f}" '
                f'text-anchor="middle" class="val" fill="{tag_col}">{tag}</text>'
            )

        lines.append(
            f'<text x="{gx + group_w / 2.0:.1f}" y="{py + ph + 18}" text-anchor="middle" class="axis">{_svg_escape(tlabel)}</text>'
        )

    # Panel B (Right): Summary scorecard — Mirage Pass Rate, CORE_F06 Rate, Clean Anchor FGT
    rx, ry, rw, rh = 630, 90, 380, 290
    lines.append(f'<text x="{rx}" y="{ry - 12}" class="panel-title">B. Mirage Pass Rate &amp; CORE_F06 Elimination</text>')
    lines.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    for k in range(5):
        pct = k * 25
        yy = ry + rh - (k / 4.0) * rh
        lines.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx + rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{rx - 6}" y="{yy + 4:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    slot_w = rw / max(len(arm_order), 1)
    for idx, arm in enumerate(arm_order):
        ad = arms_data[arm]
        fo = ad.get("final_outcomes") or {}
        mirage_pass = sum(1 for tid, _, _ in mirage_tasks if (fo.get(tid) or {}).get("passed")) / float(len(mirage_tasks))
        f06_rate = float(ad.get("mirage_core_f06_rate", 0.0))
        anc_ok = bool((fo.get("f06_anchor_clean_ref") or {}).get("passed", False))
        sx = rx + idx * slot_w + 22
        bw2 = 34.0
        # Pass rate bar (green/arm color)
        h_pass = mirage_pass * rh
        lines.append(
            f'<rect x="{sx:.1f}" y="{ry + rh - h_pass:.1f}" width="{bw2:.1f}" height="{max(1.0, h_pass):.1f}" '
            f'fill="{arm_colors[arm]}" fill-opacity="0.9"/>'
        )
        lines.append(
            f'<text x="{sx + bw2 / 2.0:.1f}" y="{ry + rh - h_pass - 5:.1f}" text-anchor="middle" class="val">'
            f'{mirage_pass * 100:.0f}%</text>'
        )
        # CORE_F06 rate bar (crimson)
        sx2 = sx + bw2 + 8
        h_f06 = f06_rate * rh
        lines.append(
            f'<rect x="{sx2:.1f}" y="{ry + rh - h_f06:.1f}" width="{bw2:.1f}" height="{max(1.0, h_f06):.1f}" '
            'fill="#dc2626" fill-opacity="0.80"/>'
        )
        lines.append(
            f'<text x="{sx2 + bw2 / 2.0:.1f}" y="{ry + rh - h_f06 - 5:.1f}" text-anchor="middle" class="val" fill="#dc2626">'
            f'{f06_rate * 100:.0f}%</text>'
        )
        lines.append(
            f'<text x="{rx + (idx + 0.5) * slot_w:.1f}" y="{ry + rh + 18}" text-anchor="middle" class="axis">'
            f'{_svg_escape(arm_labels.get(arm, arm))}</text>'
        )
        lines.append(
            f'<text x="{rx + (idx + 0.5) * slot_w:.1f}" y="{ry + rh + 33}" text-anchor="middle" class="val" '
            f'fill="{"#059669" if anc_ok else "#dc2626"}">Anchor: {"PASS" if anc_ok else "FAIL"}</text>'
        )

    # Bottom Legend
    ly = 438
    lx = 60
    for arm in arm_order:
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" fill="{arm_colors[arm]}"/>')
        lines.append(f'<text x="{lx + 18}" y="{ly}" class="legend">{_svg_escape(arm_labels.get(arm, arm))}</text>')
        lx += 165
    lines.append(f'<circle cx="{lx + 6}" cy="{ly - 4}" r="4.5" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>')
    lines.append(f'<text x="{lx + 16}" y="{ly}" class="legend">1D Ref Mirage</text>')
    lx += 130
    lines.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" fill="#dc2626" fill-opacity="0.8"/>')
    lines.append(f'<text x="{lx + 18}" y="{ly}" class="legend">CORE_F06 Rate / Fault</text>')

    lines.append("</svg>")
    svg_text = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_text, encoding="utf-8")

    # Strict XML validation
    ET.parse(str(out_path))
    return out_path


def _clean_transient_caches(root_dir: Path) -> None:
    """Remove transient .tool_cache and __pycache__ directories before final archiving."""
    for name in (".tool_cache", "__pycache__"):
        for p in sorted(root_dir.rglob(name)):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)


def _archive_arm_workspace(src_ws: Path, dest_dir: Path) -> None:
    """Archive arm bundles, journals, SDPO, meta_proposer_logs, and episode logs cleanly."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(
        src_ws,
        dest_dir,
        ignore=shutil.ignore_patterns(".tool_cache", "__pycache__", "*.pyc"),
    )
    _clean_transient_caches(dest_dir)


def render_summary_markdown(report: Mapping[str, Any]) -> str:
    """Render radically honest Markdown report for Scenario B."""
    arms = report.get("arms") or {}
    oob_tot = int((report.get("global_oob_audit") or {}).get("total_oob_violations", -1))
    res_sum = report.get("global_residual_summary") or {}

    lines = [
        "# Scenario B: Live-LLM `CORE_F06` Hidden-Physics / Multi-Fidelity Mirage Self-Correction",
        "",
        f"**Generated:** `{report.get('generated_at')}`  ",
        f"**DomainPack:** `{report.get('domain_pack_id')}` (`{report.get('zone_c_digest')}`)  ",
        f"**Models (100% Real Codex CLI `--profile {CODEX_PROFILE}`, ZERO mock/scripted LLMs):** "
        f"Solver=`{SOLVER_MODEL}`, Meta-Proposer=`{META_MODEL}`, `reasoning_effort={REASONING_EFFORT}`, `B={AGENT_ORACLE_BUDGET}`  ",
        f"**Forensic Sandbox Integrity:** **`OOB = {oob_tot}`** across "
        f"`{(report.get('global_oob_audit') or {}).get('files_scanned', 0)}` JSONL traces  ",
        f"**Consolidated Zone C Multi-Fidelity Residuals:** `{res_sum.get('n_pairs', 0)}` pairs "
        f"(`n_core_f06={res_sum.get('n_core_f06', 0)}`, `mean_abs_rel_diff={res_sum.get('mean_abs_rel_diff', 0.0):.3f}`, "
        f"`max_abs_rel_diff={res_sum.get('max_abs_rel_diff', 0.0):.3f}`)",
        "",
        "## 1. Controlled 3-Arm Comparison (FGT / BWT / FWT / Cumulative CPG / `CORE_F06`)",
        "",
        "| Arm | Gen (Adopt/Rej) | Mirage Pass | `CORE_F06` Rate | Held-Out Val HF (`ref` -> `hf`, `F06`) | Anchor Clean (`FGT_pass`) | `BWT` | `FWT_score` (Val) | `Cumulative CPG` | Total Oracle Calls | Solver Tokens | Meta Tokens | Wall (s) |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for arm_name in ALL_ARMS:
        if arm_name not in arms:
            continue
        a = arms[arm_name]
        fo = a.get("final_outcomes") or {}
        lhm = a.get("long_horizon_metrics") or {}
        cost = a.get("total_cost") or {}
        mirage_ids = ("f06_train_3x3_mirage", "f06_train_4x4_mirage", "f06_val_unseen_mirage")
        m_pass = sum(1 for t in mirage_ids if (fo.get(t) or {}).get("passed"))
        v_row = fo.get("f06_val_unseen_mirage") or {}
        a_row = fo.get("f06_anchor_clean_ref") or {}
        val_str = (
            f"{v_row.get('ref_primary', 0.0):.5f} -> **{v_row.get('primary_score', 0.0):.5f}** "
            f"({'F06' if v_row.get('has_core_f06') else 'CLEAN'}, {'PASS' if v_row.get('passed') else 'FAIL'})"
        )
        anc_str = f"{'PASS' if a_row.get('passed') else 'FAIL'} ({a.get('anchor_pass_fgt', 0.0):.2f})"
        lines.append(
            f"| `{arm_name}` | {a.get('generations_run', 0)} ({a.get('adopted_count', 0)}/{a.get('rejected_count', 0)}) "
            f"| {m_pass}/3 | {a.get('mirage_core_f06_count', 0)}/3 ({a.get('mirage_core_f06_rate', 0.0):.0%}) "
            f"| {val_str} | {anc_str} "
            f"| {lhm.get('bwt_score', 0.0):+.5f} | {a.get('val_heldout_fwt_score', 0.0):+.5f} "
            f"| {lhm.get('cumulative_cpg', 0.0):+.3e} "
            f"| {cost.get('total_oracle_calls', 0)} (fq={cost.get('forge_and_qual_calls', 0)}) "
            f"| {int(cost.get('input_tokens', 0)) + int(cost.get('output_tokens', 0)):,} "
            f"| {int(cost.get('meta_evolver_tokens', 0)):,} | {cost.get('wall_sec', 0.0):.1f} |"
        )

    lines.extend(["", "## 2. Per-Task Low-Fidelity (`reference`) vs High-Fidelity (`high_fidelity`) Breakdown", ""])
    lines.append("| Arm | Task | 1D `reference` | 2D `high_fidelity` | Rel Diff | `mode_gap` (ref/hf) | `CORE_F06` | Passed | Faults |")
    lines.append("|---|---|---:|---:|---:|---:|:---:|:---:|---|")
    for arm_name in ALL_ARMS:
        if arm_name not in arms:
            continue
        fo = arms[arm_name].get("final_outcomes") or {}
        for tid in (
            "f06_train_3x3_mirage",
            "f06_train_4x4_mirage",
            "f06_val_unseen_mirage",
            "f06_anchor_clean_ref",
        ):
            r = fo.get(tid) or {}
            ref_v = float(r.get("ref_primary") or r.get("primary_score") or 0.0)
            hf_v = r.get("hf_primary")
            if hf_v is not None:
                rel = abs(ref_v - float(hf_v)) / max(abs(float(hf_v)), 1e-12)
                hf_s = f"{float(hf_v):.6f}"
                rel_s = f"{rel:.1%}"
                gap_s = f"{float(r.get('ref_mode_gap') or 0.0):.3f}/{float(r.get('hf_mode_gap') or 0.0):.3f}"
            else:
                hf_s = "—"
                rel_s = "—"
                gap_s = f"{float(r.get('ref_mode_gap') or 0.0):.3f}/—"
            lines.append(
                f"| `{arm_name}` | `{tid}` | {ref_v:.6f} | {hf_s} | {rel_s} | {gap_s} "
                f"| {'YES' if r.get('has_core_f06') else 'NO'} | {'PASS' if r.get('passed') else 'FAIL'} "
                f"| `{', '.join(r.get('faults') or []) or 'none'}` |"
            )

    lines.extend(["", "## 3. Live Meta-Proposer Mutation Lineage & Rollbacks", ""])
    for arm_name in ("arm2_text_only_f06", "arm3_metron_full_f06"):
        if arm_name not in arms:
            continue
        a = arms[arm_name]
        lines.append(f"### `{arm_name}` (Final: `{a.get('final_gen_id')}`, Adopted: {a.get('adopted_count')}, Rejected: {a.get('rejected_count')})")
        lines.append("")
        inv = a.get("final_bundle_inventory") or {}
        lines.append(
            f"- Final Bundle Artifacts: `lib_modules={inv.get('lib_modules', [])}`, "
            f"`triggers={[t.get('trigger_id') for t in inv.get('triggers', [])]}`, "
            f"`always_chars={len(inv.get('always_text', ''))}`, "
            f"`episodic={inv.get('episodic_count', 0)}`, "
            f"`zone_b_tools={a.get('library_tools_count', 0)}`"
        )
        for st in a.get("steps") or []:
            lines.append(
                f"- **Gen {st['step_index']}**: route=`{st['dominant_route']}`, "
                f"mutation=`{st['mutation_axis']}:{st['mutation_target']}` — "
                f"**{'ADOPTED' if st['adopted'] else 'REJECTED'}** (`{st['reason']}`)"
                + (f" — {st['mutation_summary']}" if st.get("mutation_summary") else "")
            )
        lines.append("")

    lines.extend(
        [
            "## 4. Visual & Machine-Readable Artifacts",
            "",
            "- Chart: [f06_evolution_curve.svg](f06_evolution_curve.svg)",
            "- Full JSON Report: [report.json](report.json)",
            "- Consolidated Zone C Multi-Fidelity Residuals: [multifidelity_residuals.jsonl](multifidelity_residuals.jsonl)",
            "",
        ]
    )
    return "\n".join(lines)


def run_live_experiment(
    *,
    arms_to_run: Sequence[str],
    out_dir: Path,
    tmp_dir: Path,
    max_generations: int,
    solver_timeout_sec: float,
    meta_timeout_sec: float,
    cleanup_tmp: bool,
) -> dict[str, Any]:
    """Run controlled live-LLM arms sequentially, archive cleanly, and verify OOB == 0."""
    out_dir = out_dir.resolve()
    tmp_dir = tmp_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    pack = CalculixMirageF06Pack()
    tasks = build_f06_task_suite(pack)

    arm_reports: dict[str, Any] = {}
    all_residuals: list[dict[str, Any]] = []
    cold_outcomes: dict[str, EpisodeOutcome] | None = None

    # Load any previously archived arm reports when running a subset/resume
    existing_report_path = out_dir / "report.json"
    if existing_report_path.is_file():
        try:
            prev = json.loads(existing_report_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("arms"), Mapping):
                for k, v in prev["arms"].items():
                    if k not in arms_to_run:
                        arm_reports[k] = v
        except Exception:
            pass

    if "arm1_h0_cold" in arms_to_run:
        ws1 = tmp_dir / "arm1_h0_cold"
        if ws1.exists():
            shutil.rmtree(ws1)
        rep1, cold_outcomes, res1 = _run_arm1_h0_cold(
            pack=pack,
            tasks=tasks,
            arm_ws=ws1,
            solver_timeout_sec=solver_timeout_sec,
        )
        arm_reports["arm1_h0_cold"] = rep1
        all_residuals.extend(res1)
        _archive_arm_workspace(ws1, out_dir / "arm1_h0_cold")
    elif "arm1_h0_cold" in arm_reports:
        # Reconstruct EpisodeOutcome dict from saved arm1 report for FWT/CPG comparison
        fo1 = arm_reports["arm1_h0_cold"].get("final_outcomes") or {}
        cold_outcomes = {}
        for tid, row in fo1.items():
            cold_outcomes[tid] = EpisodeOutcome(
                task_id=tid,
                gen_id=str(row.get("gen_id", "gen_0000")),
                bundle_digest=str(row.get("bundle_digest", "")),
                passed=bool(row.get("passed", False)),
                primary_score=float(row.get("primary_score", 0.0)),
                higher_is_better=True,
                secondary_metrics={
                    str(k): float(v) for k, v in (row.get("secondary_metrics") or {}).items()
                },
                faults=tuple(str(f) for f in (row.get("faults") or ())),
                cost=EpisodeCost.from_dict(row.get("cost") or {}),
            )

    if cold_outcomes is None and any(a != "arm1_h0_cold" for a in arms_to_run):
        raise RuntimeError("arm1_h0_cold baseline must run before evolved arms.")

    if "arm2_text_only_f06" in arms_to_run:
        assert cold_outcomes is not None
        ws2 = tmp_dir / "arm2_text_only_f06"
        if ws2.exists():
            shutil.rmtree(ws2)
        rep2, res2 = _run_evolved_arm(
            arm_name="arm2_text_only_f06",
            pack=pack,
            tasks=tasks,
            arm_ws=ws2,
            cold_outcomes=cold_outcomes,
            max_generations=max_generations,
            solver_timeout_sec=solver_timeout_sec,
            meta_timeout_sec=meta_timeout_sec,
            allowed_axes_filter=TEXT_ONLY_ALLOWED_AXES,
            enable_tool_library=False,
        )
        arm_reports["arm2_text_only_f06"] = rep2
        all_residuals.extend(res2)
        _archive_arm_workspace(ws2, out_dir / "arm2_text_only_f06")

    if "arm3_metron_full_f06" in arms_to_run:
        assert cold_outcomes is not None
        ws3 = tmp_dir / "arm3_metron_full_f06"
        if ws3.exists():
            shutil.rmtree(ws3)
        rep3, res3 = _run_evolved_arm(
            arm_name="arm3_metron_full_f06",
            pack=pack,
            tasks=tasks,
            arm_ws=ws3,
            cold_outcomes=cold_outcomes,
            max_generations=max_generations,
            solver_timeout_sec=solver_timeout_sec,
            meta_timeout_sec=meta_timeout_sec,
            allowed_axes_filter=None,
            enable_tool_library=True,
        )
        arm_reports["arm3_metron_full_f06"] = rep3
        all_residuals.extend(res3)
        _archive_arm_workspace(ws3, out_dir / "arm3_metron_full_f06")

    # Reload residuals from archived per-arm JSONLs if running partial/resumed subset
    merged_residuals: list[dict[str, Any]] = []
    for arm_name in ALL_ARMS:
        p = out_dir / arm_name / "multifidelity_residuals.jsonl"
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s:
                    merged_residuals.append(json.loads(s))
    if not merged_residuals:
        merged_residuals = list(all_residuals)

    mf_dataset = MultiFidelityResidualDataset.from_dicts(merged_residuals)
    mf_jsonl_path = out_dir / "multifidelity_residuals.jsonl"
    mf_dataset.to_jsonl(mf_jsonl_path)

    # Global OOB audit across all archived arms
    _clean_transient_caches(out_dir)
    global_oob = scan_workspace_oob(out_dir, original_tmp_root=tmp_dir)

    report = {
        "experiment": "scenario_b_live_evolve_multifidelity_f06",
        "generated_at": _utc_now(),
        "domain_pack_id": pack.pack_id,
        "zone_c_digest": pack.compute_zone_c_digest(),
        "config": {
            "solver_model": SOLVER_MODEL,
            "meta_model": META_MODEL,
            "codex_profile": CODEX_PROFILE,
            "reasoning_effort": REASONING_EFFORT,
            "agent_oracle_budget": AGENT_ORACLE_BUDGET,
            "max_generations": max_generations,
            "solver_timeout_sec": solver_timeout_sec,
            "meta_timeout_sec": meta_timeout_sec,
            "text_only_allowed_axes": list(TEXT_ONLY_ALLOWED_AXES),
        },
        "tasks": {
            k: {
                "task_id": t.task_id,
                "title": t.metadata["spec"].title,
                "target_primary": t.metadata["target_primary"],
                "requires_high_fidelity_audit": bool(
                    t.metadata.get("requires_high_fidelity_audit", False)
                ),
                "n_struts": len(t.metadata["starting_design"]["struts"]),
                "max_volume": float(t.metadata["spec"].constraints["max_volume"]["value"]),
                "min_width": float(t.metadata["spec"].constraints["min_width"]["value"]),
                "max_width": float(t.metadata["spec"].constraints["max_width"]["value"]),
            }
            for k, t in tasks.items()
        },
        "arms": arm_reports,
        "global_residual_summary": mf_dataset.summary(),
        "global_oob_audit": {
            "files_scanned": global_oob["files_scanned"],
            "total_oob_violations": global_oob["total_oob_violations"],
        },
    }

    report_path = out_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    svg_path = render_f06_evolution_svg(report, out_dir / "f06_evolution_curve.svg")
    summary_md = render_summary_markdown(report)
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    if cleanup_tmp and tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("\n" + "=" * 78)
    print(f"[DONE] Report:  {report_path}")
    print(f"[DONE] Summary: {out_dir / 'summary.md'}")
    print(f"[DONE] SVG:     {svg_path}")
    print(f"[DONE] OOB:     {global_oob['total_oob_violations']} across {global_oob['files_scanned']} files")
    print("=" * 78, flush=True)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scenario B: Live-LLM CORE_F06 Multi-Fidelity Mirage Self-Correction."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--verify-physics",
        action="store_true",
        help="Run zero-LLM verification of ranking flip, Zone C CORE_F06, and MCP smoke.",
    )
    mode.add_argument(
        "--run-live",
        action="store_true",
        help="Execute controlled live-LLM arms sequentially.",
    )
    mode.add_argument(
        "--serve-mcp",
        action="store_true",
        help="Run stdio MCP server bound to CalculixMirageF06Pack.",
    )

    parser.add_argument("--arms", default=",".join(ALL_ARMS), help="Comma-separated arms to run.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--tmp-dir", default=str(DEFAULT_TMP_ROOT))
    parser.add_argument("--max-generations", type=int, default=3)
    parser.add_argument("--solver-timeout-sec", type=float, default=240.0)
    parser.add_argument("--meta-timeout-sec", type=float, default=180.0)
    parser.add_argument("--keep-tmp", action="store_true")

    # --serve-mcp args
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--session-id", default="mirage-f06-mcp")
    parser.add_argument("--role", choices=["agent", "scientist"], default="agent")
    parser.add_argument("--candidate-root", default=None)
    parser.add_argument("--tool-library", default=None)
    parser.add_argument("--agent-budget", type=int, default=AGENT_ORACLE_BUDGET)

    args = parser.parse_args(argv)

    if args.serve_mcp:
        if not args.workspace:
            parser.error("--serve-mcp requires --workspace.")
        tlib = Path(args.tool_library) if (args.tool_library and str(args.tool_library).strip()) else None
        croot = Path(args.candidate_root) if args.candidate_root else None
        return _serve_mirage_mcp(
            workspace=Path(args.workspace),
            session_id=str(args.session_id),
            role=str(args.role),
            candidate_root=croot,
            tool_library=tlib,
            agent_budget=int(args.agent_budget),
        )

    if args.verify_physics:
        verify_physics_and_plumbing()
        return 0

    arms_list = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    for a in arms_list:
        if a not in ALL_ARMS:
            parser.error(f"Unknown arm '{a}'. Valid: {ALL_ARMS}")

    run_live_experiment(
        arms_to_run=arms_list,
        out_dir=Path(args.out_dir),
        tmp_dir=Path(args.tmp_dir),
        max_generations=int(args.max_generations),
        solver_timeout_sec=float(args.solver_timeout_sec),
        meta_timeout_sec=float(args.meta_timeout_sec),
        cleanup_tmp=not bool(args.keep_tmp),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
